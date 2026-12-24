"""almond_target: what Almond's own engine needs to run a GGUF almond-quant made ("Prepare for Almond").

The engine does not run a GGUF as it is: `src/qwen` reads a pack made from it (tools/models/qwen/iq_pack.py: the expert
offsets, the float tensors in the form its kernels read, the tokenizer) and serves the quantized tensors natively from
the GGUF. So a new GGUF needs (1) types the engine's kernels have, (2) its own pack, (3) a configuration.

Prepared (TARGETS, chosen by the GGUF's architecture and shape): on src/qwen Qwen4-35B-A3B (qwen4exp, n_embd 2048,
build-qwen4) and Qwen3.8-Flash-Next (n_embd 2560), which need a pack; on src/qwen35 Qwen3.8-27B,
which reads the GGUF as it is, so their step is the configuration alone. The configuration is the existing one for
that model with the paths changed; MTP, drafter and image encoder stay the ones that configuration names (the
in-file MTP block of a qwen35 GGUF comes along when the source had it).

The type lists are not here: engine_types.py reads them from each engine's sources, for every engine (the
checks below cover all of them; the prepare step only src/qwen).
"""
import json
import os
import re
import shutil
import sys

import engine_types as E
import quant_core as qc

# What "Prepare for Almond" can make a configuration for: the model's shape picks the target, the target's
# template is the configuration the new one is copied from. "templates": (largest GGUF in GiB, template), the first
# that holds the file (a 27B one card up to 18 GiB, two cards above: the KV cache needs the rest of the 24 GB).
# "pack": src/qwen reads a pack made from the GGUF; src/qwen35 reads the GGUF as it is. "router": the model key the
# router entry takes (local/router.json). The shapes are those of the files the templates run (2026-12-09).
TARGETS = [
    {"name": "Qwen4-35B-A3B", "arch": {"qwen4exp"}, "n_embd": 2048, "pack": True, "router": "qwen",
     "templates": [(None, "local/qwen4-q8-local.json")]},
    {"name": "Qwen3.8-Flash-Next", "arch": {"qwen4exp"}, "n_embd": 2560, "pack": True, "router": "qwen",
     "templates": [(None, "local/qwen-local.json")]},
    {"name": "Qwen3.8-27B", "arch": {"qwen35"}, "n_embd": 5120, "n_layer": 65, "pack": False, "router": "qwen27",
     "templates": [(18, "local/qwen27-local.json"), (None, "local/qwen27-q8-local.json")]},
]
PACK = os.path.join(qc.ROOT, "tools", "qwen", "iq_pack.py")


def target(model, size=None):
    """(target, None) for a model "Prepare for Almond" handles, its template chosen for a GGUF of `size` bytes (the
    first template when unknown); (None, reason) otherwise."""
    meta = lambda k: model.meta.get(f"{model.arch}.{k}")  # noqa: E731
    for t in TARGETS:
        if model.arch in t["arch"] and meta("embedding_length") == t["n_embd"] and \
                t.get("n_layer", meta("block_count")) == meta("block_count"):
            break
    else:
        if any(model.arch in t["arch"] for t in TARGETS):
            return None, (f"{model.arch} with n_embd {meta('embedding_length')}, {meta('block_count')} layers: "
                          "no configuration for this shape")
        return None, f"{model.arch}: no prepare step for this engine yet (docs/QUANT_ENGINES_PLAN.md)"
    tpl = next(tp for lim, tp in t["templates"] if lim is None or size is None or size <= lim * 2**30)
    if not os.path.exists(os.path.join(qc.ROOT, tpl)):
        return None, f"{tpl} is missing (the {t['name']} configuration the new one is made from)"
    return dict(t, template=tpl), None


def mtp_layers(names):
    return {int(n.split(".")[1]) for n in names if n.startswith("blk.") and ".nextn." in n}


ROLE_NAME = {"gate_up": "experts gate/up", "down": "experts down", "ple": "PLE table", "dense": "matrix"}


def check(model, types):
    """types: {tensor name: result type}. Returns (engine or None, errors, warnings): errors are what that engine
    refuses at load, read from its sources (engine_types)."""
    eng = E.engine_for(model)
    errors, warnings = [], []
    if eng is None:
        return None, errors, warnings
    # src/qwen's pack leaves the in-file MTP block out (models/*-mtp serves MTP)
    skip = mtp_layers(types) if eng.key == "qwen" else set()
    bad = {}
    for name, ty in types.items():
        m = re.match(r"blk\.(\d+)\.", name)
        if m and int(m.group(1)) in skip:
            continue
        role = E.role_of(name)
        if eng.runs(role, ty) is not False:
            continue
        if role == "dense" and eng.key == "qwen":
            # native_dense skips it rather than refusing; token_embd and output have paths of their own
            if name not in ("output.weight", "token_embd.weight"):
                warnings.append(f"{name} {ty}: no native mat-vec kernel (the engine leaves it to the pack's path)")
            continue
        bad.setdefault((role, ty), []).append(name)
    for (role, ty), names in sorted(bad.items()):
        errors.append(f"{ROLE_NAME[role]} {ty} in {len(names)} tensor(s): {eng.title} runs "
                      f"{', '.join(sorted(eng.roles[role]))}")
    if len(warnings) > 4:
        warnings = warnings[:3] + [f"... and {len(warnings) - 3} more tensors without a native kernel"]
    return eng, errors, warnings


def refusal(eng, kind, ty):
    """Why `eng` would refuse type `ty` for tensors of `kind`, or None. For the type menus."""
    if eng is None or ty == qc.KEEP:
        return None
    role = E.role_of(kind)
    if eng.runs(role, ty) is not False or (role == "dense" and eng.key == "qwen"):
        return None
    return "no kernel for it yet"


def impossible(ty, row_lengths):
    """Why `ty` cannot be used at all on rows of these lengths (its block does not divide them), or None: then
    llama-quantize writes another type there, whatever the engine."""
    if ty == qc.KEEP:
        return None
    try:
        blk = qc.block(ty)
    except KeyError:
        return None
    bad = sorted(n for n in row_lengths if n % blk)
    return f"rows of {bad[0]} values, blocks of {blk}" if bad else None


def names_for(gguf):
    """Pack folder, configuration path and model name for a GGUF made by almond-quant."""
    base = os.path.basename(gguf).split("-0000")[0].removesuffix(".gguf")
    slug = re.sub(r"[^a-z0-9.]+", "-", base.lower()).strip("-")
    return {"pack": os.path.join(os.path.dirname(os.path.abspath(gguf)), base + "-pack"),
            "config": os.path.join(qc.ROOT, "local", slug + "-local.json"), "slug": slug}


def pack_cmd(gguf, pack_dir):
    """src/qwen only (TARGETS "pack")."""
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
        elif a == "-m" or a == "--native":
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
    # float experts (BF16 / F16): blobs 4x a Q4's, so the prompt path's buffers need more room than the template's
    # reserve leaves (Qwen4-35B BF16, 2026-12-10: 700 MiB -> "device buffers for a chunk of 2048 tokens do not fit";
    # 4000 MiB ran: prompt 8K 1,312 tok/s, decode 42 tok/s)
    try:
        exp = {t.src_type for t in qc.Model(gguf).tensors if t.name.endswith("_exps.weight")}
    except Exception:
        exp = set()
    if exp & {"BF16", "F16"} and "--vram-reserve-mib" in out:
        i = out.index("--vram-reserve-mib")
        if int(out[i + 1]) < 4000:
            out[i + 1] = "4000"
            notes.append("--vram-reserve-mib 4000 (float experts: the prompt path's buffers)")
    c["args"] = out
    if pack_dir:   # src/qwen's tokenizer comes with the pack; src/qwen35's stays the template's (same model)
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
            entry = {"model": tgt["router"], "config": rel(path)}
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

