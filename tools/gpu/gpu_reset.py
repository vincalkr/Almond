#!/usr/bin/env python3
"""gpu_reset.py - list the AMD GPUs with a health flag and reset the ones chosen.

Flags, read from sysfs, the KFD process list and the kernel log (no root needed to read):
  ok        answers, and is idle or used by a running process
  STUCK     answers, but is busy or holds VRAM with no compute process left on it,
            or the kernel logged a ring timeout / hang after the last successful reset
  CRASH     the driver does not answer (sysfs reads fail, PCI reads 0xffff) or the kernel
            logged a failed reset / lost device after the last successful reset

The reset itself needs root: it runs through pkexec (sudo -n if pkexec is missing),
first the driver's recovery (debugfs amdgpu_gpu_recover), then amd-smi's reset as fallback.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

DRM = Path("/sys/class/drm")
KFD = Path("/sys/class/kfd/kfd")
BUSY_PCT = 20                 # above this with no process: blocked
VRAM_IDLE = 1 << 30           # VRAM held with no process above this: blocked
HANG_RE = re.compile(r"ring \S+ timeout|GPU hang|job timed out|page fault|GPU reset begin|MES failed to respond|device wedged", re.I)
DEAD_RE = re.compile(r"GPU reset\(\d+\) failed|device lost|GPU recovery failed|"
                     r"Failed to initialize|ASIC reset failed|probe of .* failed", re.I)
OK_RE = re.compile(r"GPU reset\(\d+\) succeeded", re.I)


def rd(p):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return None


def kernel_log():
    try:
        out = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat"],
                             capture_output=True, text=True, timeout=20).stdout
        if out:
            return out.splitlines()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        return subprocess.run(["dmesg"], capture_output=True, text=True, timeout=10).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


def kfd_users():
    """gpu_id -> set of pids holding VRAM on it."""
    users = {}
    for proc in (KFD / "proc").glob("*"):
        for f in proc.glob("vram_*"):
            try:
                if int(f.read_text()) > 0:
                    users.setdefault(f.name[5:], set()).add(proc.name)
            except (OSError, ValueError):
                pass
    return users


def kfd_gpu_ids():
    """PCI location_id -> KFD gpu_id."""
    ids = {}
    for node in (KFD / "topology" / "nodes").glob("*"):
        gid = rd(node / "gpu_id")
        props = rd(node / "properties") or ""
        m = re.search(r"location_id (\d+)", props)
        if gid and gid != "0" and m:
            ids[int(m.group(1))] = gid
    return ids


def pci_name(bdf):
    try:
        out = subprocess.run(["lspci", "-s", bdf], capture_output=True, text=True, timeout=5).stdout
        name = out.split(": ", 1)[1].strip() if ": " in out else ""
        m = re.search(r"\[([^\]]*)\]\s*(\(rev|$)", name)
        return (m.group(1) if m else name).split("/")[0].strip() or "AMD GPU"
    except (OSError, subprocess.SubprocessError):
        return "AMD GPU"


def gpus():
    cards = []
    for c in sorted(DRM.glob("card[0-9]*")):
        if not re.fullmatch(r"card\d+", c.name):
            continue
        dev = c / "device"
        if os.path.basename(os.path.realpath(dev / "driver")) != "amdgpu":
            continue
        bdf = os.path.basename(os.path.realpath(dev))
        cards.append({"card": c.name, "minor": int(c.name[4:]), "dev": dev, "bdf": bdf})
    cards.sort(key=lambda g: g["bdf"])           # HIP / amd-smi order: by PCI address
    log = kernel_log()
    users = kfd_users()
    ids = kfd_gpu_ids()
    for i, g in enumerate(cards):
        g["index"] = i
        g["name"] = pci_name(g["bdf"])
        bus, dv, fn = (int(x, 16) for x in re.split(r"[:.]", g["bdf"])[1:])
        g["pids"] = sorted(users.get(ids.get((bus << 8) | (dv << 3) | fn, ""), ()))
        busy = rd(g["dev"] / "gpu_busy_percent")
        if busy and busy.isdigit():          # a single read is a snapshot: keep the minimum over ~1 s
            for _ in range(10):
                time.sleep(0.1)
                b = rd(g["dev"] / "gpu_busy_percent")
                busy = str(min(int(busy), int(b))) if b and b.isdigit() else None
                if busy is None:
                    break
        vram = rd(g["dev"] / "mem_info_vram_used")
        vendor = rd(g["dev"] / "vendor")
        g["busy"] = int(busy) if busy and busy.isdigit() else None
        g["vram"] = int(vram) if vram and vram.isdigit() else None
        # the kernel's story for this card since its last successful reset
        mine = [l for l in log if g["bdf"] in l]
        last_ok = max((k for k, l in enumerate(mine) if OK_RE.search(l)), default=-1)
        after = mine[last_ok + 1:]
        dead = [l for l in after if DEAD_RE.search(l)]
        hang = [l for l in after if HANG_RE.search(l) and "no recovery needed" not in l]
        reasons = []
        if vendor in (None, "0xffff") or busy is None:
            state = "CRASH"
            reasons.append("the driver does not answer (sysfs unreadable)")
        elif dead:
            state = "CRASH"
            reasons.append(dead[-1].split(": ", 1)[-1][:90])
        else:
            state = "ok"
            if not g["pids"] and g["busy"] is not None and g["busy"] > BUSY_PCT:
                state = "STUCK"
                reasons.append(f"{g['busy']}% busy with no process")
            if not g["pids"] and g["vram"] is not None and g["vram"] > VRAM_IDLE:
                state = "STUCK"
                reasons.append(f"{g['vram'] / 2**30:.1f} GiB of VRAM held with no process")
            if hang:
                state = "STUCK"
                reasons.append(hang[-1].split(": ", 1)[-1][:90])
        g["state"], g["reasons"] = state, reasons
    return cards


COLORS = {"ok": "\033[32m", "STUCK": "\033[33m", "CRASH": "\033[31m"}


def show(cards):
    tty = sys.stdout.isatty()
    for g in cards:
        st = g["state"]
        flag = f"{COLORS[st]}{st:<8}\033[0m" if tty else f"{st:<8}"
        vram = f"{g['vram'] / 2**30:5.1f} GiB" if g["vram"] is not None else "    ?    "
        busy = f"{g['busy']:3d}%" if g["busy"] is not None else "  ?"
        procs = f"pid {','.join(g['pids'])}" if g["pids"] else "no process"
        print(f"  [{g['index']}] {flag} {g['name']:<34} {g['bdf']}  {busy}  VRAM {vram}  {procs}")
        for r in g["reasons"]:
            print(f"        - {r}")


def root_cmd(script):
    if shutil.which("pkexec") and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return ["pkexec", "sh", "-c", script]
    return ["sudo", "sh", "-c", script]


def reset(g):
    if g["pids"]:
        print(f"GPU {g['index']}: in use by pid {','.join(g['pids'])}; stop them first (./stop.sh) "
              "or pass --force.")
        return False
    smi = shutil.which("amd-smi")
    rsmi = shutil.which("rocm-smi")
    steps = [f"cat /sys/kernel/debug/dri/{g['minor']}/amdgpu_gpu_recover"]
    if smi:
        steps.append(f"{smi} reset --gpureset -g {g['index']}")
    elif rsmi:
        steps.append(f"{rsmi} --gpureset -d {g['index']}")
    script = " || ".join(f"({s})" for s in steps)
    print(f"GPU {g['index']} ({g['bdf']}): reset ...")
    r = subprocess.run(root_cmd(script))
    ok = r.returncode == 0
    print(f"GPU {g['index']}: " + ("reset done" if ok else f"reset failed (exit code {r.returncode})"))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tools/gpu/gpu_reset.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gpus", nargs="*", type=int, help="indexes of the GPUs to reset (none: a menu)")
    ap.add_argument("-l", "--list", action="store_true", help="show the state and exit")
    ap.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--force", action="store_true", help="reset a GPU even with processes on it")
    a = ap.parse_args(argv)

    cards = gpus()
    if not cards:
        print("no amdgpu GPU found")
        return 1
    print("AMD GPUs:")
    show(cards)
    if a.list:
        return 0
    chosen = a.gpus
    if not chosen:
        bad = [str(g["index"]) for g in cards if g["state"] != "ok"]
        hint = f" [Enter = {','.join(bad)}]" if bad else ""
        try:
            ans = input(f"\nGPUs to reset (e.g. 0 or 0,1; q to quit){hint}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if ans.lower() in ("q", "quit") or (not ans and not bad):
            return 0
        try:
            chosen = [int(x) for x in re.split(r"[,\s]+", ans or ",".join(bad)) if x]
        except ValueError:
            print("invalid indexes")
            return 1
    by_idx = {g["index"]: g for g in cards}
    if any(i not in by_idx for i in chosen):
        print(f"valid indexes: {', '.join(map(str, by_idx))}")
        return 1
    if not a.yes:
        ans = input(f"Reset GPU {', '.join(map(str, chosen))}? [y/N] ").strip().lower()
        if ans not in ("y", "yes"):
            return 0
    ok = True
    for i in chosen:
        g = by_idx[i]
        if a.force:
            g["pids"] = []
        ok &= reset(g)
    print("\nAfter the reset:")
    show(gpus())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
