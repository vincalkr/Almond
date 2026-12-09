"""almond_target: what Almond's own engine needs to run a GGUF almond-quant made ("Prepare for Almond").

The engine does not run a GGUF as it is: `src/qwen` reads a pack made from it (tools/qwen/iq_pack.py: the expert
offsets, the float tensors in the form its kernels read, the tokenizer) and serves the quantized tensors natively from
the GGUF. So a new GGUF needs (1) types the engine's kernels have, (2) its own pack, (3) a configuration.

Only the architectures `src/qwen` runs are prepared, chosen by the GGUF's shape (one engine build per shape):
Qwen4-35B-A3B (qwen4exp, n_embd 2048, build-qwen4) and Qwen3.8-Flash-Next (n_embd 2560, build-hip-fused). The
configuration is the existing one for that model (local/qwen4-local.json, local/qwen-local.json) with the paths
changed; MTP and image encoder stay the ones that configuration names.

The type lists are copied from the engine (2026-12-09); keep them in step:
  experts gate/up  ALMOND_GU_FMTS, experts down ALMOND_D_FMTS  (src/qwen/kernels/cuda/iq_kernels.cu, with
                   ALMOND_Q6K_EXPERTS, which src/qwen/CMakeLists.txt sets); generate.cpp refuses any other at load
  PLE table        kPleFormats (src/qwen/kernels/ngram.cpp)
  dense matrices   ALMOND_MMVQ_FMTS (native_mmvq_supported): native_dense.cpp skips a tensor of another type
                   instead of serving it, so that is a warning, not a refusal (token_embd and output not checked:
                   their own paths; Unsloth's UD-Q4_K_XL runs with output Q6_K)
"""
import json
import os
import re
import shutil
import sys

import quant_core as qc

GGML = {2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
        16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M",
        40: "NVFP4", 42: "Q2_0"}
EXPERT_GU = {GGML[i] for i in (16, 17, 18, 21, 22, 23, 29, 42, 12, 13, 14, 6, 2, 3, 8, 40)}
EXPERT_DOWN = {GGML[i] for i in (20, 23, 42, 7, 6, 2, 3, 8, 13, 14, 40)}
PLE = {"IQ4_NL", "Q5_0", "Q5_1", "Q8_0", "Q4_0", "BF16"}
DENSE = {GGML[i] for i in (16, 17, 18, 20, 21, 22, 23, 29, 42, 12, 13, 7, 6, 2, 3, 8, 40)} | {"F32", "F16", "BF16"}

TARGETS = {  # n_embd -> what runs that shape
    2048: {"name": "Qwen4-35B-A3B", "template": "local/qwen4-local.json"},
    2560: {"name": "Qwen3.8-Flash-Next", "template": "local/qwen-local.json"},
}
PACK = os.path.join(qc.ROOT, "tools", "qwen", "iq_pack.py")


def target(model):
    """The engine target for this model, or None (with the reason) when Almond's engine does not run it."""
    if model.arch != "qwen4exp":
        return None, f"{model.arch}: Almond's pack is for src/qwen (qwen4exp) models only"
    n = model.meta.get("qwen4exp.embedding_length")
    t = TARGETS.get(n)
    if t is None:
        return None, f"qwen4exp with n_embd {n}: no engine build for this shape"
    if not os.path.exists(os.path.join(qc.ROOT, t["template"])):
        return None, f"{t['template']} is missing (the {t['name']} configuration the new one is made from)"
    return t, None


def mtp_layers(names):
    return {int(n.split(".")[1]) for n in names if n.startswith("blk.") and ".nextn." in n}


def check(types):
    """types: {tensor name: result type}. Returns (errors, warnings): errors are what the engine refuses at load."""
    errors, warnings = [], []
    skip = mtp_layers(types)           # the in-file MTP block is left out of the pack (models/*-mtp serves MTP)
    bad = {}
    for name, ty in types.items():
        m = re.match(r"blk\.(\d+)\.(.+)$", name)
        if m and int(m.group(1)) in skip:
            continue
        kind = m.group(2) if m else name
        if kind in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_gate_up_exps.weight"):
            if ty not in EXPERT_GU:
                bad.setdefault(("experts gate/up", ty), []).append(name)
        elif kind == "ffn_down_exps.weight":
            if ty not in EXPERT_DOWN:
                bad.setdefault(("experts down", ty), []).append(name)
        elif name == "per_layer_token_embd.weight":
            if ty not in PLE:
                errors.append(f"PLE table {ty}: the engine reads {', '.join(sorted(PLE))}")
        elif ty not in DENSE and name not in ("output.weight", "token_embd.weight"):
            # token_embd and output have paths of their own (Unsloth's UD-Q4_K_XL runs with output Q6_K)
            warnings.append(f"{name} {ty}: no native mat-vec kernel (the engine leaves it to the pack's path)")
    for (what, ty), names in sorted(bad.items()):
        ok = EXPERT_GU if "gate" in what else EXPERT_DOWN
        errors.append(f"{what} {ty} in {len(names)} layer(s): the engine has GPU kernels for "
                      f"{', '.join(sorted(ok))}")
    if len(warnings) > 4:
        warnings = warnings[:3] + [f"... and {len(warnings) - 3} more tensors without a native kernel"]
    return errors, warnings


def names_for(gguf):
    """Pack folder, configuration path and model name for a GGUF made by almond-quant."""
    base = os.path.basename(gguf).split("-0000")[0].removesuffix(".gguf")
    slug = re.sub(r"[^a-z0-9.]+", "-", base.lower()).strip("-")
    return {"pack": os.path.join(os.path.dirname(os.path.abspath(gguf)), base + "-pack"),
            "config": os.path.join(qc.ROOT, "local", slug + "-local.json"), "slug": slug}


def pack_cmd(gguf, pack_dir):
    return [sys.executable, "-u", PACK, "--gguf", gguf, "--out", pack_dir, "--compat-bf16"]


def rel(p):
    p = os.path.abspath(p)
    return os.path.relpath(p, qc.ROOT) if p.startswith(qc.ROOT + os.sep) else p


def write_config(tgt, gguf, pack_dir, add_router=True):
    """The target's configuration with this GGUF and pack. Returns (config path, notes). Never overwrites."""
    nm = names_for(gguf)
    path, slug = nm["config"], nm["slug"]
    if os.path.exists(path):
        raise FileExistsError(f"{rel(path)} exists: nothing is overwritten")
    with open(os.path.join(qc.ROOT, tgt["template"])) as f:
        c = json.load(f)
    notes = []
    args, out = c["args"], []
    i = 0
    while i < len(args):
        a = args[i]
        v = args[i + 1] if i + 1 < len(args) else None
        if a == "--ple-gguf":            # the table stays inside the new GGUF, where the engine finds it
            i += 2
            continue
        if a == "--pack":
            v = rel(pack_dir)
        elif a == "--native":
            v = rel(gguf)
        elif a in ("--expert-profile", "--expert-profile-save"):
            new = os.path.join("local", slug + "-expert-profile.bin")
            src = os.path.join(qc.ROOT, v)
            dst = os.path.join(qc.ROOT, new)
            # the ranking of which experts are used most is the model's routing, unchanged by the quantization
            # (the routers stay float): the source model's file is the starting point, then the engine updates it
            if a == "--expert-profile" and not os.path.exists(dst):
                if os.path.exists(src):
                    shutil.copyfile(src, dst)
                    notes.append(f"expert profile copied from {v}")
                else:
                    notes.append(f"{v} missing: --expert-profile left out")
                    i += 2
                    continue
            v = new
        else:
            out.append(a)
            i += 1
            continue
        out += [a, v]
        i += 2
    c["args"] = out
    c["tokenizer"] = rel(os.path.join(pack_dir, "tokenizer"))
    c["model_name"] = slug
    c["log"] = f"local/serve-{slug}-engine.log"
    if "conversation_dir" in c:
        c["conversation_dir"] = f"local/{slug}-slots"
    for k in ("ALMOND_EXPERT_MAP", "ALMOND_H2D_COUNTER"):
        if c.get("env", {}).get(k):
            ext = ".json" if k == "ALMOND_EXPERT_MAP" else ".counter"
            c["env"][k] = f"local/{'expert-map' if ext == '.json' else 'h2d'}-{slug}{ext}"
    with open(path, "w") as f:
        json.dump(c, f, indent=2)
        f.write("\n")
    if add_router:
        rp = os.path.join(qc.ROOT, "local", "router.json")
        try:
            with open(rp) as f:
                r = json.load(f)
            entry = {"model": "qwen", "config": rel(path)}
            if entry not in r["models"]:
                r["models"].append(entry)
                # the file's own layout: one entry per line
                parts = ['  "models": [\n' + ",\n".join("    " + json.dumps(e) for e in r["models"]) + "\n  ]"]
                parts += [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in r.items() if k != "models"]
                with open(rp, "w") as f:
                    f.write("{\n" + ",\n".join(parts) + "\n}\n")
                notes.append(f"added to local/router.json ({slug})")
        except (OSError, ValueError, KeyError) as e:
            notes.append(f"router.json not changed: {e}")
    return path, notes


def refusal(kind, ty):
    """Why the engine would refuse type `ty` for tensors of `kind` (no `blk.N.`), or None. For the type menus."""
    kind = kind.removesuffix(".weight")
    if ty in ("keep",):
        return None
    if kind in ("ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps") and ty not in EXPERT_GU:
        return "no GPU expert kernel"
    if kind == "ffn_down_exps" and ty not in EXPERT_DOWN:
        return "no GPU expert kernel (down)"
    if kind == "per_layer_token_embd" and ty not in PLE:
        return "the PLE reader does not take it"
    return None
