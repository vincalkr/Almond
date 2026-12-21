#!/usr/bin/env python3
"""almond-tune: audit, sweep, verify parity, and run ABBA A/B for zero-loss Almond engine optimizations.

Subcommands:
  audit [CONFIG...]   Inspect hardware, config flags, and recent engine logs (instant, no GPU needed).
  list                Show all registered zero-loss optimization packs and known non-winners.
  sweep CONFIG        Benchmark baseline and applicable zero-loss packs through the server.
  ab CONFIG           Run 2-round alternated ABBA server A/B (+ optional greedy parity check & --apply).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import glob
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Hardware probing (read-only Linux sysfs / procfs)
# ---------------------------------------------------------------------------

@dataclass
class GpuInfo:
    index: int
    card: str
    vendor: str
    vram_gib: float
    pcie_width: int
    pcie_speed: str
    arch: str = ""


@dataclass
class HostHardware:
    ram_total_gib: float
    ram_avail_gib: float
    swap_total_gib: float
    phys_cores: int
    logical_cpus: int
    ccd_count: int
    gpus: List[GpuInfo] = field(default_factory=list)

    @property
    def asymmetric_pcie(self) -> bool:
        widths = [g.pcie_width for g in self.gpus if g.pcie_width > 0]
        return len(widths) >= 2 and max(widths) >= 2 * min(widths)

    @property
    def has_amd_rdna3(self) -> bool:
        return any(g.arch.startswith("gfx11") or g.vendor == "0x1002" for g in self.gpus)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""


def probe_hardware() -> HostHardware:
    ram_total = ram_avail = swap_total = 0.0
    for line in _read_text(Path("/proc/meminfo")).splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        k, v = parts[0], int(parts[1])
        if k == "MemTotal:":
            ram_total = v / (1024.0 * 1024.0)
        elif k == "MemAvailable:":
            ram_avail = v / (1024.0 * 1024.0)
        elif k == "SwapTotal:":
            swap_total = v / (1024.0 * 1024.0)

    logical_cpus = os.cpu_count() or 1
    core_ids = set()
    l3_ids = set()
    for cpu_dir in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*")):
        cid = _read_text(cpu_dir / "topology/core_id")
        pid = _read_text(cpu_dir / "topology/physical_package_id")
        if cid:
            core_ids.add((pid, cid))
        l3 = _read_text(cpu_dir / "cache/index3/id")
        if l3:
            l3_ids.add((pid, l3))
    phys_cores = len(core_ids) if core_ids else max(1, logical_cpus // 2)
    ccd_count = len(l3_ids) if l3_ids else 1

    # Detect AMD / discrete GPUs via DRM sysfs
    gpus: List[GpuInfo] = []
    idx = 0
    for card_dir in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        if "-" in card_dir.name:
            continue
        dev = card_dir / "device"
        vendor = _read_text(dev / "vendor")
        vram_raw = _read_text(dev / "mem_info_vram_total")
        if not vram_raw:
            continue
        vram_gib = int(vram_raw) / float(1024 ** 3)
        if vram_gib < 4.0:
            # Skip tiny integrated display adapters when discrete GPUs are present
            continue
        # Walk upstream PCIe bridges to capture chipset link bottlenecks (e.g. x16 GPU in an x2 chipset slot)
        pcie_w = 0
        pcie_s = _read_text(dev / "current_link_speed")
        cur = dev.resolve()
        for _ in range(8):
            w_raw = _read_text(cur / "current_link_width")
            if w_raw.isdigit() and int(w_raw) > 0:
                w = int(w_raw)
                pcie_w = w if pcie_w == 0 else min(pcie_w, w)
            parent = cur.parent
            if parent == cur or not (parent / "vendor").exists():
                break
            cur = parent
        gpus.append(GpuInfo(index=idx, card=card_dir.name, vendor=vendor,
                            vram_gib=vram_gib, pcie_width=pcie_w, pcie_speed=pcie_s))
        idx += 1

    # Best-effort gfx arch lookup from rocminfo (fast, no GPU memory alloc)
    try:
        out = subprocess.check_output(["rocminfo"], stderr=subprocess.DEVNULL, text=True, timeout=3)
        arches = re.findall(r"Name:\s+(gfx[0-9a-z]+)", out)
        for i, arch in enumerate(arches):
            if i < len(gpus):
                gpus[i].arch = arch
    except Exception:
        pass

    return HostHardware(
        ram_total_gib=ram_total,
        ram_avail_gib=ram_avail,
        swap_total_gib=swap_total,
        phys_cores=phys_cores,
        logical_cpus=logical_cpus,
        ccd_count=ccd_count,
        gpus=gpus,
    )


# ---------------------------------------------------------------------------
# Engine & config helpers
# ---------------------------------------------------------------------------

ENGINE_SHIMS: Dict[str, str] = {
    "ds41": "tools/v41/serve/serve_ds41.py",
    "glm": "tools/glm/serve/serve_glm.py",
    "hy4": "tools/hy4/serve/serve_hy4.py",
    "qwen": "tools/qwen/serve/serve_qwen.py",
    "qwen35": "tools/qwen/serve/serve_qwen.py",
    "glimmer": "tools/glimmer/serve/serve_glimmer.py",
    "mistral": "tools/mistral/serve/serve_mistral.py",
}


def detect_engine(cfg: Dict[str, Any]) -> str:
    args = [str(a) for a in cfg.get("args", [])]
    exe = str(cfg.get("exe", ""))
    if "--glm-pack" in args:
        return "glm"
    if "--hy4" in args:
        return "hy4"
    if "--qwen35" in args:
        return "qwen35"
    if "--qwen" in args:
        return "qwen"
    if "--glimmer" in args:
        return "glimmer"
    if "--mistral" in args:
        return "mistral"
    return "ds41"


def get_arg_value(args: Sequence[str], flag: str) -> Optional[str]:
    for i in range(len(args) - 1):
        if args[i] == flag:
            return str(args[i + 1])
    return None


def set_arg_value(args: Sequence[str], flag: str, value: str) -> List[str]:
    out = [str(a) for a in args]
    for i in range(len(out) - 1):
        if out[i] == flag:
            out[i + 1] = value
            return out
    return out + [flag, value]


def has_flag(args: Sequence[str], flag: str) -> bool:
    return flag in args


def config_gpu_count(cfg: Dict[str, Any]) -> int:
    g = cfg.get("gpu")
    if isinstance(g, list):
        return len(g)
    if isinstance(g, int):
        return 1
    return 1


def is_qwen4_config(cfg: Dict[str, Any]) -> bool:
    exe = str(cfg.get("exe", ""))
    model = str(cfg.get("model_name", ""))
    return "qwen4" in exe.lower() or "qwen4" in model.lower()


# ---------------------------------------------------------------------------
# Optimization catalog (strictly zero-loss, opt-in, measured on RX 7900 XTX)
# ---------------------------------------------------------------------------

@dataclass
class OptPack:
    id: str
    engine: str
    title: str
    env: Dict[str, str] = field(default_factory=dict)
    arg_values: Dict[str, str] = field(default_factory=dict)
    arg_flags: List[str] = field(default_factory=list)
    zero_loss: str = "identical arithmetic / zero quality loss"
    when: Optional[Callable[[Dict[str, Any], HostHardware], Tuple[bool, str]]] = None

    def applicable(self, cfg: Dict[str, Any], hw: HostHardware) -> Tuple[bool, str]:
        if self.when is None:
            return True, ""
        return self.when(cfg, hw)

    def missing_changes(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        env = cfg.get("env") or {}
        args = [str(a) for a in cfg.get("args", [])]
        miss_env = {k: v for k, v in self.env.items() if str(env.get(k, "")) != str(v)}
        miss_args = {k: v for k, v in self.arg_values.items() if get_arg_value(args, k) != str(v)}
        miss_flags = [f for f in self.arg_flags if not has_flag(args, f)]
        out: Dict[str, Any] = {}
        if miss_env:
            out["env"] = miss_env
        if miss_args:
            out["arg_values"] = miss_args
        if miss_flags:
            out["arg_flags"] = miss_flags
        return out


@dataclass
class AntiPattern:
    engine: str
    key: str
    bad_value: Optional[str]  # None means any truthy / non-zero value
    reason: str


def _multi_gpu(cfg: Dict[str, Any], _hw: HostHardware) -> Tuple[bool, str]:
    ok = config_gpu_count(cfg) >= 2
    return ok, "" if ok else "single-GPU config"


def _asymmetric_2gpu(cfg: Dict[str, Any], hw: HostHardware) -> Tuple[bool, str]:
    if config_gpu_count(cfg) != 2:
        return False, "requires 2-GPU split"
    if not hw.asymmetric_pcie:
        return True, "symmetric PCIe (still beneficial for single-chunk prompts)"
    return True, ""


def _amd_rdna3(_cfg: Dict[str, Any], hw: HostHardware) -> Tuple[bool, str]:
    return (hw.has_amd_rdna3, "" if hw.has_amd_rdna3 else "requires AMD RDNA3/3.5 (gfx11xx)")


def _hy4_dfly(cfg: Dict[str, Any], _hw: HostHardware) -> Tuple[bool, str]:
    ok = has_flag(cfg.get("args", []), "--dfly")
    return ok, "" if ok else "--dfly not enabled"


def _qwen_flash_next(cfg: Dict[str, Any], _hw: HostHardware) -> Tuple[bool, str]:
    ok = not is_qwen4_config(cfg)
    return ok, "" if ok else "Qwen4-35B fits all experts on GPUs without a 70 GiB RAM complement"


def _qwen_ram_budget_low(cfg: Dict[str, Any], hw: HostHardware) -> Tuple[bool, str]:
    if is_qwen4_config(cfg):
        return False, "Qwen4-35B does not use --resident-budget-gib"
    cur = get_arg_value(cfg.get("args", []), "--resident-budget-gib")
    if cur is None:
        return False, "--resident-budget-gib not set"
    if hw.ram_total_gib < 96.0:
        return False, f"host RAM {hw.ram_total_gib:.0f} GiB < 96 GiB"
    return True, ""


def _mistral_native(cfg: Dict[str, Any], _hw: HostHardware) -> Tuple[bool, str]:
    ok = "--mistral" in [str(a) for a in cfg.get("args", [])]
    return ok, "" if ok else "applies to native --mistral configs"


def _mistral_flash(cfg: Dict[str, Any], _hw: HostHardware) -> Tuple[bool, str]:
    args = [str(a) for a in cfg.get("args", [])]
    if "--mistral" not in args:
        return False, "applies to native --mistral configs"
    blob = " ".join(args).lower() + " " + str(cfg.get("model_name", "")).lower()
    ok = "flash" in blob or "422b" in blob
    return ok, "" if ok else "applies to 52-layer Mistral 5 Flash"


def _mistral_nano(cfg: Dict[str, Any], _hw: HostHardware) -> Tuple[bool, str]:
    args = [str(a) for a in cfg.get("args", [])]
    if "--mistral" not in args:
        return False, "applies to native --mistral configs"
    is_flash = _mistral_flash(cfg, _hw)[0]
    return (not is_flash), "" if not is_flash else "tuned for 40-layer Mistral 5 Nano (Flash uses 27,25)"


def _not_mtp_verify(cfg: Dict[str, Any], _hw: HostHardware) -> Tuple[bool, str]:
    if has_flag(cfg.get("args", []), "--mtp"):
        return False, "4-token MTP verify batch is slower with ALMOND_MMVQ_ROWS=1"
    return True, ""


CATALOG: List[OptPack] = [
    # ---- DeepSeek-V4.1 (ds41) ----
    OptPack(
        id="ds41-pass1-core",
        engine="ds41",
        title="ROCm pool flush, async decode syncs, NVMe/CPU overlap, pinned host IO",
        env={
            "ALMOND_CLEAR_POOL": "1",
            "ALMOND_PIN_HOST_IO": "1",
            "ALMOND_ASYNC_GRAPH": "1",
            "ALMOND_ASYNC_SUM": "1",
            "ALMOND_DEC_XDEV": "1",
            "ALMOND_FILE_OVERLAP": "1",
        },
        zero_loss="64/64 greedy tokens identical on huge17k.i32",
    ),
    OptPack(
        id="ds41-pass1-peer",
        engine="ds41",
        title="Packed single-H2D peer hand-off and 23.4 GiB card 1 peer cache",
        env={
            "ALMOND_PEER_FAST": "1",
            "ALMOND_PEER_GIB": "23.4",
            "ALMOND_PEER_MARGIN_GIB": "0.4",
        },
        when=_multi_gpu,
        zero_loss="identical peer expert computation, packed metadata transfer",
    ),
    OptPack(
        id="ds41-pass2-kernels",
        engine="ds41",
        title="Shared-expert stream overlap, 1-wave Q8_0 row MMVQ, fused norm+RoPE",
        env={
            "ALMOND_SHEXP_OVERLAP": "1",
            "ALMOND_MMVQ_ROWS": "1",
            "ALMOND_NORM_ROPE": "1",
            "GGML_CUDA_ROPE_OFFS_FUSE": "1",
        },
        zero_loss="65/65 greedy tokens identical on sposi.i32",
    ),
    # ---- GLM-5.3-Flash (glm) ----
    OptPack(
        id="glm-prefill-calc",
        engine="glm",
        title="Offload slow-PCIe GPU's RAM-tier prefill experts to waiting fast GPU",
        env={
            "ALMOND_GLM_PREFILL_CALC": "1",
            "ALMOND_GLM_PREFILL_SERIAL": "1",
        },
        when=_asymmetric_2gpu,
        zero_loss="100.0000% bit-identical via ALMOND_GLM_PREFILL_CALC_CHECK=1 (rel L2 0.000e+00)",
    ),
    OptPack(
        id="glm-rdna3-decode",
        engine="glm",
        title="Exact RDNA3 dense GEMV + DPP take-two DSA/MLA attention + CCD CPU pinning",
        env={
            "ALMOND_GLM_MV_RDNA": "1",
            "ALMOND_GLM_DSA_SCORE2": "rl2b4",
            "ALMOND_GLM_MLA_ATTN2": "h64lvc",
            "ALMOND_GLM_CPU_PIN": "1",
        },
        when=_amd_rdna3,
        zero_loss="exact RDNA3 decode kernels and CCD thread pinning",
    ),
    # ---- Hy4-flash (hy4) ----
    OptPack(
        id="hy4-gather-pin",
        engine="hy4",
        title="Enable gather-attn on non-DFly sparse layers and single pinned EXL3 metadata H2D",
        env={
            "HY4_GATHER_NON_DFLY": "1",
            "HY4_EXL3_PIN_META": "1",
        },
        when=_hy4_dfly,
        zero_loss="64/64 greedy tokens byte-identical",
    ),
    # ---- Qwen3.8-Flash-Next / Qwen4-35B (qwen) ----
    OptPack(
        id="qwen-ram-lend",
        engine="qwen",
        title="Raise --resident-budget-gib to 70 so 100% of prompt lendable slots stay in pinned RAM",
        arg_values={"--resident-budget-gib": "70"},
        when=_qwen_ram_budget_low,
        zero_loss="pure RAM residency change (eliminates disk reads during prompt lend)",
    ),
    OptPack(
        id="qwen-rdna3-prompt",
        engine="qwen",
        title="Exact bitwise RDNA3 prompt switches from arch_defaults (GDN/CVEC/PF_PAD/TOPK)",
        env={
            "ALMOND_GDN_HEAD": "1",
            "ALMOND_GDN_PP": "2",
            "ALMOND_GDN_CONVL2": "1",
            "ALMOND_GDN_NOY": "1",
            "ALMOND_CVEC_FUSE": "1",
            "ALMOND_PF_PAD": "1",
            "ALMOND_TOPK_REG_MIN_BLOCKS": "4096",
        },
        when=_amd_rdna3,
        zero_loss="bitwise exact prompt kernels from src/qwen/core/arch_defaults.cpp",
    ),
    OptPack(
        id="qwen-rdna3-decode",
        engine="qwen",
        title="Zero-VRAM exact bitwise RDNA3 decode switches (ATTN_LANECELL/MERGE_V2, TSUM, LFUSE, GDN_SPLIT, QFUSE, MMVF_ROWS, Q6_PACKED, PLE_BATCH, SH_STREAM)",
        env={
            "ALMOND_ATTN_LANECELL": "1",
            "ALMOND_ATTN_MERGE_V2": "1",
            "ALMOND_TSUM": "1",
            "ALMOND_MMVF_ROWS": "1",
            "ALMOND_Q6_PACKED": "1",
            "ALMOND_LFUSE": "1",
            "ALMOND_GDN_SPLIT": "1",
            "ALMOND_QFUSE": "1",
            "ALMOND_PLE_BATCH": "1",
            "ALMOND_SH_STREAM": "1",
        },
        when=_amd_rdna3,
        zero_loss="bitwise exact decode kernels from src/qwen/core/arch_defaults.cpp",
    ),
    OptPack(
        id="qwen-q8-packed",
        engine="qwen",
        title="Packed Q8_0 decode matrices (+1.9 GiB VRAM on Card 0; Flash-Next 2-GPU only)",
        env={"ALMOND_Q8_PACKED": "1"},
        when=lambda cfg, hw: (
            hw.has_amd_rdna3 and config_gpu_count(cfg) >= 2 and not is_qwen4_config(cfg),
            "" if (hw.has_amd_rdna3 and config_gpu_count(cfg) >= 2 and not is_qwen4_config(cfg))
            else "uses ~1.9 GiB VRAM on Card 0 (wins on Flash-Next 2-GPU, pushes experts to peer on Qwen4-35B)",
        ),
        zero_loss="bitwise exact packed Q8_0 decode layout from arch_defaults.cpp",
    ),
    # ---- Mistral 5 Nano / Flash (native --mistral) ----
    OptPack(
        id="mistral-layer-split-22-18",
        engine="mistral",
        title="Balance CPU experts across GPUs (--layer-split 22,18 --reserve-gb 0.25)",
        arg_values={"--layer-split": "22,18", "--reserve-gb": "0.25"},
        when=_mistral_nano,
        zero_loss="same Q8_0/MXFP4 weights and resident 256K q8_0 KV; overlaps CPU/GPU experts on every layer",
    ),
    OptPack(
        id="mistral-flash-layer-split-27-25",
        engine="mistral",
        title="Balance 52-layer Flash experts across GPUs (--layer-split 27,25 --reserve-gb 0.25)",
        arg_values={"--layer-split": "27,25", "--reserve-gb": "0.25"},
        when=_mistral_flash,
        zero_loss="same IQ2_XXS weights and resident 256K q8_0 KV; won Flash layer-split sweep",
    ),
    # ---- Qwen3.8-27B dense (qwen35) ----
    OptPack(
        id="qwen35-mmvq-rows",
        engine="qwen35",
        title="1-wave/row Q8_0 MMVQ (only when --mtp is off)",
        env={"ALMOND_MMVQ_ROWS": "1"},
        when=_not_mtp_verify,
        zero_loss="same Q8_0 dot product with RDNA3 DPP",
    ),
]

ANTI_PATTERNS: List[AntiPattern] = [
    AntiPattern("ds41", "ALMOND_PEER_TIER2", None, "Evicts hot Tier-2 experts to NVMe; lost A/B (-15% decode)"),
    AntiPattern("ds41", "ALMOND_PEER_ADAPT_INFLIGHT", "1", "Slows card 1 warm-up (+2.8K-4.7K CPU experts); lost A/B"),
    AntiPattern("qwen35", "GGML_CUDA_Q8_REUSE", None, "Interferes with single-graph HIP capture (-3.5% decode)"),
    AntiPattern("qwen35", "ALMOND_MMVQ_ROWS", None, "Hurts 4-token MTP verify batches on Qwen3.8-27B Q8_0"),
    AntiPattern("qwen", "ALMOND_HIP_WMMA", None, "Measured slower at 18K on Qwen3.8-Flash-Next (keep on Qwen4-35B only)"),
]


def packs_for_engine(engine: str) -> List[OptPack]:
    return [p for p in CATALOG if p.engine == engine]


# ---------------------------------------------------------------------------
# Log diagnostics (reads only the tail after the last "engine started:")
# ---------------------------------------------------------------------------

def read_last_session_log(log_path: Path, max_bytes: int = 512 * 1024) -> str:
    if not log_path.exists():
        return ""
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
            text = f.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""
    marker = "engine started:"
    idx = text.rfind(marker)
    return text[idx:] if idx >= 0 else text


def audit_log(engine: str, cfg: Dict[str, Any], log_text: str) -> List[str]:
    findings: List[str] = []
    if not log_text:
        return ["No engine log found yet (run the server once for runtime diagnostics)."]

    if engine == "qwen":
        m = re.search(r"(\d+) of the prompt path's (\d+) lendable slots keep their experts in RAM", log_text)
        if m:
            kept, total = int(m.group(1)), int(m.group(2))
            if total > 0 and kept < total:
                pct = 100.0 * (total - kept) / total
                findings.append(
                    f"PROMPT BOTTLENECK: only {kept}/{total} lendable slots ({100 - pct:.1f}%) are backed in RAM; "
                    f"{total - kept} experts ({pct:.0f}%) read from disk on long prompts. Raise --resident-budget-gib."
                )
        if "only " in log_text and "MiB of VRAM free at the start of this request (below 512 MiB)" in log_text:
            findings.append("VRAM HEADROOM: free VRAM dipped below 512 MiB (watch for paging on long contexts).")
        waits = [float(x) for x in re.findall(r"decode waited ([0-9.]+) ms in (\d+) fetches", log_text) for x in [x[0]]]
        if waits and max(waits) > 500.0:
            findings.append(f"FILE TIER STALL: max decode file wait {max(waits):.0f} ms.")

    elif engine == "glm":
        if "dense GEMVs on the original kernels" in log_text:
            findings.append("DECODE KERNELS: running original dense GEMV (try ALMOND_GLM_MV_RDNA=1 on gfx11xx).")
        if "dsa scores: ROCm0 on the original kernels" in log_text:
            findings.append("DECODE KERNELS: running original DSA/MLA attention (try ALMOND_GLM_DSA_SCORE2=rl2b4 + ALMOND_GLM_MLA_ATTN2=h64lvc).")
        m = re.findall(r"ROCm0 (\d+) ms, ROCm1 (\d+) ms", log_text)
        if m:
            r0, r1 = int(m[-1][0]), int(m[-1][1])
            if r0 > 0 and r1 > 1.5 * r0:
                findings.append(
                    f"ASYMMETRIC PREFILL: ROCm1 ({r1} ms) is {r1 / r0:.2f}x slower than ROCm0 ({r0} ms). "
                    f"Enable ALMOND_GLM_PREFILL_CALC=1 + ALMOND_GLM_PREFILL_SERIAL=1."
                )
        disks = [float(x) for x in re.findall(r"disk [0-9.]+ reads/tok in [0-9.]+ waits/tok, ([0-9.]+) ms/tok", log_text)]
        if disks and max(disks) > 3.0:
            findings.append(f"DECODE DISK WAIT: up to {max(disks):.2f} ms/tok waiting on disk reads.")

    elif engine == "hy4":
        m = re.search(r"ROCm0.*compute buffers.*?(\d+)\s*MiB", log_text, re.IGNORECASE)
        if m and int(m.group(1)) > 1500:
            findings.append(
                f"COMPUTE BUFFER BLOAT: ROCm0 compute buffers {m.group(1)} MiB (>1.5 GiB). "
                f"Enable HY4_GATHER_NON_DFLY=1 and revisit --reserve-mib."
            )

    elif engine == "ds41":
        free_vals = [float(x) for x in re.findall(r"card 0.*?([0-9.]+)\s*GiB free", log_text, re.IGNORECASE)]
        if len(free_vals) >= 2 and (max(free_vals) - min(free_vals)) > 1.0:
            findings.append(
                f"TRAPPED VRAM POOL: card 0 free VRAM dropped {max(free_vals):.2f} -> {min(free_vals):.2f} GiB across requests. "
                f"Enable ALMOND_CLEAR_POOL=1."
            )

    if re.search(r"page fault|GPU reset|out of memory|hipErrorOutOfMemory", log_text, re.IGNORECASE):
        findings.append("HARDWARE/OOM ERROR detected in recent engine log — inspect log and journalctl -k!")

    return findings


# ---------------------------------------------------------------------------
# Audit report
# ---------------------------------------------------------------------------

def audit_config(cfg_path: Path, hw: HostHardware) -> Dict[str, Any]:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    engine = detect_engine(cfg)
    env = cfg.get("env") or {}
    missing_packs = []
    applied_packs = []
    skipped_packs = []
    for pack in packs_for_engine(engine):
        ok, why = pack.applicable(cfg, hw)
        if not ok:
            skipped_packs.append({"id": pack.id, "reason": why})
            continue
        diff = pack.missing_changes(cfg)
        if diff:
            missing_packs.append({"id": pack.id, "title": pack.title, "diff": diff, "zero_loss": pack.zero_loss})
        else:
            applied_packs.append(pack.id)

    warnings = []
    for ap in ANTI_PATTERNS:
        if ap.engine != engine:
            continue
        if ap.engine == "qwen" and ap.key == "ALMOND_HIP_WMMA" and is_qwen4_config(cfg):
            continue
        val = env.get(ap.key)
        if val is not None and str(val) not in ("", "0", "false", "False"):
            if ap.bad_value is None or str(val) == ap.bad_value:
                warnings.append(f"ANTI-PATTERN {ap.key}={val}: {ap.reason}")

    log_rel = cfg.get("log")
    log_path = (ROOT / log_rel) if log_rel else Path("")
    log_findings = audit_log(engine, cfg, read_last_session_log(log_path)) if log_rel else []

    return {
        "config": str(cfg_path.relative_to(ROOT) if cfg_path.is_relative_to(ROOT) else cfg_path),
        "model_name": cfg.get("model_name", cfg_path.stem),
        "engine": engine,
        "gpus": cfg.get("gpu", [0]),
        "applied_packs": applied_packs,
        "missing_packs": missing_packs,
        "skipped_packs": skipped_packs,
        "anti_pattern_warnings": warnings,
        "log_findings": log_findings,
    }


def print_audit_report(reports: List[Dict[str, Any]], hw: HostHardware) -> None:
    gpu_desc = ", ".join(
        f"GPU{g.index}({g.arch or g.card}, {g.vram_gib:.0f} GiB, PCIe x{g.pcie_width} {g.pcie_speed})"
        for g in hw.gpus
    ) or "none detected"
    print(f"Host: {hw.phys_cores}c/{hw.logical_cpus}t ({hw.ccd_count} CCD), "
          f"RAM {hw.ram_avail_gib:.1f}/{hw.ram_total_gib:.1f} GiB avail (swap {hw.swap_total_gib:.1f} GiB)")
    print(f"GPUs: {gpu_desc}" + (" [asymmetric PCIe]" if hw.asymmetric_pcie else ""))
    print()
    for rep in reports:
        status = "OPTIMIZED" if not rep["missing_packs"] and not rep["anti_pattern_warnings"] else "OPPORTUNITIES FOUND"
        print(f"== {rep['config']} ({rep['model_name']}, engine={rep['engine']}, gpu={rep['gpus']}) — {status}")
        if rep["applied_packs"]:
            print(f"  Applied: {', '.join(rep['applied_packs'])}")
        for mp in rep["missing_packs"]:
            print(f"  + Missing pack [{mp['id']}]: {mp['title']}")
            for k, v in mp["diff"].get("env", {}).items():
                print(f"      env  {k}={v}")
            for k, v in mp["diff"].get("arg_values", {}).items():
                print(f"      arg  {k} {v}")
            for f in mp["diff"].get("arg_flags", []):
                print(f"      flag {f}")
        for w in rep["anti_pattern_warnings"]:
            print(f"  ! {w}")
        for lf in rep["log_findings"]:
            print(f"  * {lf}")
        print()


# ---------------------------------------------------------------------------
# Non-destructive config preparation & server benchmark runner
# ---------------------------------------------------------------------------

def apply_packs_to_cfg(cfg: Dict[str, Any], packs: Sequence[OptPack]) -> Dict[str, Any]:
    out = copy.deepcopy(cfg)
    env = out.setdefault("env", {})
    args = [str(a) for a in out.get("args", [])]
    for p in packs:
        for k, v in p.env.items():
            env[k] = str(v)
        for k, v in p.arg_values.items():
            args = set_arg_value(args, k, str(v))
        for fl in p.arg_flags:
            if not has_flag(args, fl):
                args.append(fl)
    out["args"] = args
    return out


def make_benchmark_cfg(cfg: Dict[str, Any], engine: str, log_path: Path, port: int) -> Dict[str, Any]:
    """Strip state-mutating flags (profile save, disk slots, fit_max_tokens) for clean A/B runs."""
    out = copy.deepcopy(cfg)
    out["port"] = port
    out["log"] = str(log_path)
    out["fit_max_tokens"] = False
    out.pop("min_max_tokens", None)
    out.pop("conversation_dir", None)
    out.pop("conversation_dir_gib", None)

    args = [str(a) for a in out.get("args", [])]
    clean_args: List[str] = []
    i = 0
    while i < len(args):
        if args[i] in ("--expert-profile-save", "--rank-save"):
            i += 2
            continue
        clean_args.append(args[i])
        i += 1
    if engine == "qwen":
        clean_args = set_arg_value(clean_args, "--conversation-cache-mib", "0")
    out["args"] = clean_args

    env = out.setdefault("env", {})
    if engine == "glm":
        env["ALMOND_GLM_SLOTS"] = "0"
        env["ALMOND_GLM_SLOT_KEEP"] = "0"
    return out


def _http_json(url: str, body: Optional[Dict[str, Any]] = None, timeout: float = 3600.0) -> Dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_server_down(port: int, timeout: int = 30) -> None:
    for _ in range(timeout):
        try:
            _http_json(f"http://127.0.0.1:{port}/v1/status", timeout=1.0)
            time.sleep(1.0)
        except Exception:
            return


def _load_corpus() -> str:
    files = sorted(glob.glob(str(ROOT / "docs" / "**" / "*.md"), recursive=True))
    return "".join(Path(f).read_text(encoding="utf-8", errors="ignore") for f in files)


def run_server_trial(
    cfg: Dict[str, Any],
    engine: str,
    tag: str,
    cases: Sequence[str],
    max_tokens: int,
    port: int,
    work_dir: Path,
    parity_prompt: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, float]], Optional[str]]:
    shim = ROOT / ENGINE_SHIMS[engine]
    py = ROOT / ".venv/bin/python"
    python_exe = str(py) if py.exists() else sys.executable

    subprocess.run([str(ROOT / "stop.sh")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    _wait_server_down(port, timeout=30)
    time.sleep(1.5)

    # Enable power-tune if available without prompting
    if Path("/usr/local/sbin/almond-power-tune").exists():
        subprocess.run(["sudo", "-n", "/usr/local/sbin/almond-power-tune", "on"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

    eng_log = work_dir / f"engine-{tag}.log"
    srv_log = work_dir / f"server-{tag}.log"
    bench_cfg = make_benchmark_cfg(cfg, engine, eng_log, port)
    cfg_file = work_dir / f"cfg-{tag}.json"
    cfg_file.write_text(json.dumps(bench_cfg, indent=2), encoding="utf-8")

    model = bench_cfg["model_name"]
    results: Dict[str, Dict[str, float]] = {}
    parity_text: Optional[str] = None

    with srv_log.open("w", encoding="utf-8") as sf:
        proc = subprocess.Popen(
            [python_exe, str(shim), "--engine", "almond", "--config", str(cfg_file), "--port", str(port)],
            cwd=str(ROOT),
            stdout=sf,
            stderr=subprocess.STDOUT,
        )
        try:
            ready = False
            for _ in range(300):
                if proc.poll() is not None:
                    tail = srv_log.read_text(encoding="utf-8", errors="ignore")[-2000:]
                    raise RuntimeError(f"Server exited early for {tag}:\n{tail}")
                try:
                    _http_json(f"http://127.0.0.1:{port}/v1/status", timeout=2.0)
                    ready = True
                    break
                except Exception:
                    time.sleep(1.0)
            if not ready:
                raise RuntimeError(f"Server did not become ready on port {port} within 300s ({tag})")

            corpus = _load_corpus()
            case_chars = {"short": 400, "18k": 60000, "64k": 200000}
            rng_seed = int(time.time() * 1000) % 10**9

            if parity_prompt is not None:
                body = {
                    "model": model,
                    "max_tokens": 64,
                    "temperature": 0,
                    "reasoning_effort": "none",
                    "messages": [{"role": "user", "content": parity_prompt}],
                }
                resp = _http_json(f"http://127.0.0.1:{port}/v1/chat/completions", body=body, timeout=1800.0)
                parity_text = resp["choices"][0]["message"].get("content", "")

            for case in cases:
                if case not in case_chars:
                    raise ValueError(f"Unknown benchmark case '{case}' (expected short, 18k, 64k)")
                rng_seed = (rng_seed * 1103515245 + 12345) & 0x7FFFFFFF
                prompt = f"Session {rng_seed}.\n{corpus[:case_chars[case]]}\n\nWrite a long, detailed summary of the text above."
                body = {
                    "model": model,
                    "max_tokens": max_tokens,
                    "temperature": 0,
                    "reasoning_effort": "none",
                    "messages": [{"role": "user", "content": prompt}],
                }
                _http_json(f"http://127.0.0.1:{port}/v1/chat/completions", body=body, timeout=7200.0)
                st = _http_json(f"http://127.0.0.1:{port}/v1/status", timeout=10.0).get("last_timings") or {}
                results[case] = {
                    "prompt_n": float(st.get("prompt_n") or 0),
                    "prefill_tps": float(st.get("prompt_per_second") or 0.0),
                    "decode_n": float(st.get("predicted_n") or 0),
                    "decode_tps": float(st.get("predicted_per_second") or 0.0),
                }
                print(
                    f"  {tag:16s} {case:5s}  prompt={int(results[case]['prompt_n']):6d} "
                    f"prefill={results[case]['prefill_tps']:7.1f} tok/s  "
                    f"decode={results[case]['decode_tps']:6.1f} tok/s ({int(results[case]['decode_n'])} tok)",
                    flush=True,
                )
        finally:
            try:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
            subprocess.run([str(ROOT / "stop.sh")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            _wait_server_down(port, timeout=15)

    return results, parity_text


def summarize_abba(
    base_rounds: List[Dict[str, Dict[str, float]]],
    opt_rounds: List[Dict[str, Dict[str, float]]],
    cases: Sequence[str],
    min_reg_pct: float = -2.0,
) -> Tuple[bool, List[Dict[str, Any]]]:
    rows = []
    any_win = False
    any_reg = False
    for case in cases:
        for metric in ("prefill_tps", "decode_tps"):
            b_vals = [r[case][metric] for r in base_rounds if case in r]
            o_vals = [r[case][metric] for r in opt_rounds if case in r]
            b_avg = sum(b_vals) / max(1, len(b_vals))
            o_avg = sum(o_vals) / max(1, len(o_vals))
            pct = (100.0 * (o_avg - b_avg) / b_avg) if b_avg > 0 else 0.0
            if pct >= 1.5:
                any_win = True
            if pct < min_reg_pct:
                any_reg = True
            rows.append({
                "case": case,
                "metric": metric,
                "base_rounds": b_vals,
                "opt_rounds": o_vals,
                "base_avg": b_avg,
                "opt_avg": o_avg,
                "delta_pct": pct,
            })
    return (any_win and not any_reg), rows


# ---------------------------------------------------------------------------
# CLI subcommands
# ---------------------------------------------------------------------------

def cmd_list(_args: argparse.Namespace) -> int:
    by_eng: Dict[str, List[OptPack]] = {}
    for p in CATALOG:
        by_eng.setdefault(p.engine, []).append(p)
    for eng, packs in sorted(by_eng.items()):
        print(f"Engine: {eng} (shim: {ENGINE_SHIMS[eng]})")
        for p in packs:
            print(f"  - {p.id:22s}  {p.title}")
            print(f"      zero-loss: {p.zero_loss}")
    print("\nKnown non-winners (audited as anti-patterns):")
    for ap in ANTI_PATTERNS:
        print(f"  - [{ap.engine}] {ap.key}: {ap.reason}")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    hw = probe_hardware()
    if args.configs:
        paths = [Path(p).resolve() for p in args.configs]
    else:
        paths = sorted(
            p for p in (ROOT / "local").glob("*-local.json")
            if not p.name.startswith(".") and "test" not in p.name
        )
    reports = [audit_config(p, hw) for p in paths]
    if args.json:
        print(json.dumps({"hardware": hw.__dict__ | {"gpus": [g.__dict__ for g in hw.gpus]}, "reports": reports}, indent=2))
    else:
        print_audit_report(reports, hw)
    return 0


def _select_packs(cfg: Dict[str, Any], engine: str, hw: HostHardware, pack_ids: Optional[str]) -> List[OptPack]:
    avail = packs_for_engine(engine)
    if pack_ids:
        want = [s.strip() for s in pack_ids.split(",") if s.strip()]
        by_id = {p.id: p for p in avail}
        unknown = [w for w in want if w not in by_id]
        if unknown:
            raise SystemExit(f"Unknown pack(s) for engine '{engine}': {', '.join(unknown)}")
        return [by_id[w] for w in want]
    selected = []
    for p in avail:
        ok, _ = p.applicable(cfg, hw)
        if ok and p.missing_changes(cfg):
            selected.append(p)
    return selected


def cmd_sweep(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    engine = detect_engine(cfg)
    hw = probe_hardware()
    packs = _select_packs(cfg, engine, hw, args.packs)
    if not packs:
        print(f"No missing applicable packs for {cfg_path.name} (engine={engine}).")
        return 0
    cases = [c.strip() for c in args.only.split(",") if c.strip()]
    out_dir = ROOT / "local/tune"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    work_dir = Path(tempfile.mkdtemp(prefix=f"almond-tune-sweep-{ts}-"))
    print(f"Sweep on {cfg_path.name} (engine={engine}, cases={cases}, packs={[p.id for p in packs]})")

    all_runs: Dict[str, Dict[str, Dict[str, float]]] = {}
    base_res, _ = run_server_trial(cfg, engine, "base", cases, args.max_tokens, args.port, work_dir)
    all_runs["base"] = base_res
    for p in packs:
        cand = apply_packs_to_cfg(cfg, [p])
        all_runs[p.id], _ = run_server_trial(cand, engine, p.id, cases, args.max_tokens, args.port, work_dir)
    if len(packs) > 1:
        cand_all = apply_packs_to_cfg(cfg, packs)
        all_runs["all"], _ = run_server_trial(cand_all, engine, "all", cases, args.max_tokens, args.port, work_dir)

    report_path = out_dir / f"sweep-{cfg.get('model_name', cfg_path.stem)}-{ts}.json"
    report_path.write_text(json.dumps({"config": str(cfg_path), "cases": cases, "runs": all_runs}, indent=2), encoding="utf-8")
    print(f"\nSaved sweep report to {report_path}")
    return 0


def cmd_ab(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    engine = detect_engine(cfg)
    hw = probe_hardware()
    packs = _select_packs(cfg, engine, hw, args.packs)
    if not packs:
        print(f"No missing applicable packs for {cfg_path.name} (engine={engine}).")
        return 0
    cand_cfg = apply_packs_to_cfg(cfg, packs)
    cases = [c.strip() for c in args.only.split(",") if c.strip()]
    out_dir = ROOT / "local/tune"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    work_dir = Path(tempfile.mkdtemp(prefix=f"almond-tune-ab-{ts}-"))
    print(f"ABBA {args.rounds}-round A/B on {cfg_path.name} (engine={engine}, packs={[p.id for p in packs]}, cases={cases})")

    parity_prompt = "List the first 15 prime numbers, one per line, with no extra text." if args.parity else None
    # Build ABBA schedule per 2 rounds (or AB for 1 round)
    schedule: List[Tuple[str, Dict[str, Any]]] = []
    for r in range(args.rounds):
        if r % 2 == 0:
            schedule.extend([(f"base-r{r + 1}", cfg), (f"opt-r{r + 1}", cand_cfg)])
        else:
            schedule.extend([(f"opt-r{r + 1}", cand_cfg), (f"base-r{r + 1}", cfg)])

    base_rounds: List[Dict[str, Dict[str, float]]] = []
    opt_rounds: List[Dict[str, Dict[str, float]]] = []
    base_parity: Optional[str] = None
    opt_parity: Optional[str] = None

    for tag, run_cfg in schedule:
        ask_parity = parity_prompt if (parity_prompt and ((tag.startswith("base") and base_parity is None) or (tag.startswith("opt") and opt_parity is None))) else None
        res, ptxt = run_server_trial(run_cfg, engine, tag, cases, args.max_tokens, args.port, work_dir, parity_prompt=ask_parity)
        if tag.startswith("base"):
            base_rounds.append(res)
            if ptxt is not None:
                base_parity = ptxt
        else:
            opt_rounds.append(res)
            if ptxt is not None:
                opt_parity = ptxt

    passed, rows = summarize_abba(base_rounds, opt_rounds, cases)
    parity_ok = True
    if parity_prompt is not None:
        parity_ok = (base_parity == opt_parity)
        print(f"\nGreedy parity check (temp=0): {'IDENTICAL' if parity_ok else 'DIFFERS'}")

    print("\nABBA Summary:")
    for row in rows:
        print(
            f"  {row['case']:5s} {row['metric']:11s}  "
            f"base={row['base_avg']:7.1f}  opt={row['opt_avg']:7.1f}  delta={row['delta_pct']:+6.1f}%"
        )

    verdict = passed and parity_ok
    print(f"\nVerdict: {'PROMOTE (clear win, no regression)' if verdict else 'KEEP BASELINE (did not beat cleanly or parity mismatch)'}")

    report_path = out_dir / f"ab-{cfg.get('model_name', cfg_path.stem)}-{ts}.json"
    report_path.write_text(json.dumps({
        "config": str(cfg_path),
        "packs": [p.id for p in packs],
        "cases": cases,
        "verdict": verdict,
        "parity_ok": parity_ok,
        "summary": rows,
    }, indent=2), encoding="utf-8")
    print(f"Saved A/B report to {report_path}")

    if args.apply:
        if not verdict:
            print("Not applying changes because A/B verdict did not pass.")
            return 1
        updated = apply_packs_to_cfg(cfg, packs)
        cfg_path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
        print(f"Applied {[p.id for p in packs]} to {cfg_path}")
        if args.with_vision:
            vis = cfg_path.with_name(cfg_path.stem + "-vision.json")
            if vis.exists():
                vcfg = json.loads(vis.read_text(encoding="utf-8"))
                vis.write_text(json.dumps(apply_packs_to_cfg(vcfg, packs), indent=2) + "\n", encoding="utf-8")
                print(f"Applied {[p.id for p in packs]} to {vis}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="almond-tune", description="Audit and A/B test zero-loss Almond engine optimizations.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("audit", help="Audit hardware, config flags, and recent engine logs (no GPU needed)")
    pa.add_argument("configs", nargs="*", help="Config JSON paths (default: all local/*-local.json)")
    pa.add_argument("--json", action="store_true", help="Output JSON")
    pa.set_defaults(func=cmd_audit)

    pl = sub.add_parser("list", help="List all registered zero-loss optimization packs")
    pl.set_defaults(func=cmd_list)

    ps = sub.add_parser("sweep", help="Benchmark baseline and each applicable pack")
    ps.add_argument("config", help="Model config JSON path")
    ps.add_argument("--only", default="short,18k,64k", help="Comma-separated cases (short,18k,64k)")
    ps.add_argument("--packs", default=None, help="Comma-separated pack IDs (default: all missing applicable)")
    ps.add_argument("--max-tokens", type=int, default=300, help="Generated tokens per case")
    ps.add_argument("--port", type=int, default=8150, help="Server port")
    ps.set_defaults(func=cmd_sweep)

    pab = sub.add_parser("ab", help="Run alternated ABBA server A/B (+ optional parity check and --apply)")
    pab.add_argument("config", help="Model config JSON path")
    pab.add_argument("--only", default="short,18k,64k", help="Comma-separated cases (short,18k,64k)")
    pab.add_argument("--packs", default=None, help="Comma-separated pack IDs (default: all missing applicable)")
    pab.add_argument("--rounds", type=int, default=2, help="Number of rounds (2 = ABBA)")
    pab.add_argument("--max-tokens", type=int, default=300, help="Generated tokens per case")
    pab.add_argument("--port", type=int, default=8150, help="Server port")
    pab.add_argument("--parity", action="store_true", help="Also run deterministic greedy output parity check")
    pab.add_argument("--apply", action="store_true", help="Write winning packs to config if A/B passes")
    pab.add_argument("--no-vision", dest="with_vision", action="store_false", help="Do not also update sibling -vision.json")
    pab.set_defaults(func=cmd_ab, with_vision=True)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
