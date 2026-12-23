"""Hardware errors since the server started, for the monitor: what the kernel says about the GPUs (ring timeouts,
resets, page faults), the CPU (machine checks), the disks (I/O errors, NVMe resets), and the error counters the
machine has (EDAC for ECC RAM, amdgpu RAS where a card has it; an RX 7900 XTX has none, and non-ECC RAM no EDAC).

It runs in its own thread every POLL_S seconds and reads the kernel's journal from a cursor (journalctl -k, no root
needed on most distributions): nothing in the engine's process, nothing on its path.  A machine without journalctl
or without the right to read it gets None for those counts, not zeros."""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import threading
import time

POLL_S = 10.0
KEEP = 20                       # the last lines kept, newest last

# (kind, pattern): the first that matches a kernel line counts it.  Kept narrow: a false alarm in red is worse than
# a line missed, and the full text of each is shown.
RULES = (
    ("gpu", re.compile(r"amdgpu.*(ring \S+ timeout|GPU reset|gpu reset|page fault|VM_L2_PROTECTION_FAULT|"
                       r"\bRAS\b|uncorrectable|ECC|hang|MES failed|failed to (re)?initialize)", re.I)),
    ("gpu", re.compile(r"\[drm\].*(GPU reset|ring .* timeout)", re.I)),
    ("cpu", re.compile(r"\bmce:|Machine Check|Hardware Error", re.I)),
    ("ram", re.compile(r"\bEDAC\b.*(CE|UE|error)", re.I)),
    ("disk", re.compile(r"(I/O error|nvme\S* .*(timeout|reset|I/O \d+ QID|failed)|blk_update_request|"
                        r"Buffer I/O error|critical medium error|EXT4-fs error|BTRFS (error|warning).*csum)", re.I)),
)
KINDS = ("gpu", "cpu", "ram", "disk")


def classify(line: str) -> str | None:
    for kind, rx in RULES:
        if rx.search(line):
            return kind
    return None


def edac_counts(root="/sys/devices/system/edac/mc") -> dict | None:
    """ECC RAM: corrected / uncorrected since boot over every memory controller, None without EDAC."""
    mcs = glob.glob(os.path.join(root, "mc[0-9]*"))
    if not mcs:
        return None
    ce = ue = 0
    for d in mcs:
        try:
            ce += int(open(os.path.join(d, "ce_count")).read())
            ue += int(open(os.path.join(d, "ue_count")).read())
        except (OSError, ValueError):
            pass
    return {"corrected": ce, "uncorrected": ue}


def amdgpu_ras(root="/sys/class/drm") -> dict | None:
    """amdgpu's RAS counters (cards with ECC VRAM; none on an RX 7900 XTX): ue / ce summed per card."""
    out = {}
    for f in glob.glob(os.path.join(root, "card[0-9]*", "device", "ras", "*_err_count")):
        card = f.split(os.sep)[-4]
        try:
            with open(f) as fh:
                txt = fh.read()
        except OSError:
            continue
        ue = sum(int(x) for x in re.findall(r"ue:\s*(\d+)", txt))
        ce = sum(int(x) for x in re.findall(r"ce:\s*(\d+)", txt))
        c = out.setdefault(card, {"corrected": 0, "uncorrected": 0})
        c["corrected"] += ce
        c["uncorrected"] += ue
    return out or None


def amdgpu_od(root="/sys/class/drm") -> dict | None:
    """amdgpu's pp_od_clk_voltage settings per discrete card (max SCLK/MCLK and VDDGFX voltage offset in mV)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "card[0-9]*", "device", "pp_od_clk_voltage"))):
        card = f.split(os.sep)[-3]
        try:
            with open(f) as fh:
                txt = fh.read()
        except OSError:
            continue
        sec, sclk, mclk, voff = None, None, None, None
        for line in txt.splitlines():
            s = line.strip()
            if s.endswith(":"):
                sec = s[:-1]
                continue
            if sec == "OD_SCLK":
                m = re.match(r"1:\s*(\d+)\s*mhz", s, re.I)
                if m:
                    sclk = int(m.group(1))
            elif sec == "OD_MCLK":
                m = re.match(r"1:\s*(\d+)\s*mhz", s, re.I)
                if m:
                    mclk = int(m.group(1))
            elif sec == "OD_VDDGFX_OFFSET":
                m = re.match(r"([+-]?\d+)\s*mv", s, re.I)
                if m:
                    voff = int(m.group(1))
        if voff is not None or mclk is not None:
            out[card] = {"sclk_max_mhz": sclk, "mclk_max_mhz": mclk, "vddgfx_offset_mv": voff}
    return out or None


class HwErrors:
    def __init__(self, poll_s=POLL_S, run=subprocess.run, start=True):
        self.poll_s, self.run = poll_s, run
        self.lock = threading.Lock()
        self.counts = {k: 0 for k in KINDS}
        self.last: list[dict] = []
        self.cursor = None
        self.journal = shutil.which("journalctl") is not None
        self.journal_error = None if self.journal else "no journalctl"
        self.edac0, self.ras0 = edac_counts(), amdgpu_ras()
        self.since = time.time()
        self._stop = threading.Event()
        if self.journal:
            self._read(first=True)          # the cursor of now: what came before the start is not counted
        if start:
            threading.Thread(target=self._loop, name="hw-errors", daemon=True).start()

    def close(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.wait(self.poll_s):
            if self.journal:
                self._read()

    def _read(self, first=False):
        cmd = ["journalctl", "-k", "--no-pager", "-o", "short-iso", "--show-cursor", "-q"]
        cmd += ["-n", "0"] if first or not self.cursor else ["--after-cursor", self.cursor]
        try:
            r = self.run(cmd, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError) as e:
            self.journal_error = str(e)
            return
        if r.returncode != 0 and not r.stdout:
            self.journal_error = (r.stderr or "").strip()[:200] or f"journalctl: {r.returncode}"
            return
        self.journal_error = None
        lines = r.stdout.splitlines()
        if lines and lines[-1].startswith("-- cursor: "):
            self.cursor = lines.pop()[len("-- cursor: "):].strip()
        if first:
            return
        with self.lock:
            for line in lines:
                kind = classify(line)
                if kind:
                    self.counts[kind] += 1
                    self.last.append({"kind": kind, "line": line[:300]})
            del self.last[:-KEEP]

    def snapshot(self) -> dict:
        def delta(now, then):
            if now is None:
                return None
            return {k: v - ((then or {}).get(k) or 0) for k, v in now.items()}
        edac, ras = edac_counts(), amdgpu_ras()
        with self.lock:
            counts = dict(self.counts) if self.journal and self.journal_error is None or any(self.counts.values()) \
                else {k: None for k in KINDS}
            out = {"since": self.since, "kernel": counts, "last": list(self.last), "journal_error": self.journal_error}
        out["ecc_ram"] = delta(edac, self.edac0)
        out["ecc_vram"] = {c: delta(v, (self.ras0 or {}).get(c)) for c, v in ras.items()} if ras else None
        out["gpu_od"] = amdgpu_od()
        return out
