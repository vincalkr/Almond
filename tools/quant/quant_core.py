#!/usr/bin/env python3
"""quant_core: per-layer quantization recipes for GGUF models, made into a GGUF by llama.cpp's llama-quantize.

A recipe is a base type plus rules; a rule names tensor kinds (attn_q, ffn_down_exps, ...), a layer range and a
type, and a later rule wins over an earlier one. The recipe is resolved to one type per tensor, written as anchored
patterns to a --tensor-type-file, so llama-quantize does exactly what the plan shows (its own mixture never decides).

  python tools/quant/quant_core.py plan   SRC.gguf RECIPE.json             per-tensor types, size and bpw
  python tools/quant/quant_core.py run    SRC.gguf RECIPE.json OUT.gguf    quantize (the recipe's imatrix if set)
  python tools/quant/quant_core.py imatrix SRC.gguf CALIB.txt OUT.imatrix [--ngl 99] [--chunks N]
  python tools/quant/quant_core.py convert HF_DIR OUT.gguf [--outtype bf16]  safetensors -> GGUF (llama.cpp's script)

Recipes live in local/quant/recipes/ (JSON), the tools in build-llama-latest/build/bin (./build.sh builds them).
docs/QUANT.md.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from collections import OrderedDict, defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "third_party", "llama.cpp", "gguf-py"))
from gguf import GGUFReader  # noqa: E402
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as QT  # noqa: E402

LLAMA = os.environ.get("ALMOND_LLAMA_CPP", os.path.join(ROOT, "build-llama-latest", "llama.cpp"))
BIN = (os.path.join(ROOT, "build-llama-latest", "build", "bin")
       if os.path.abspath(LLAMA) == os.path.abspath(os.path.join(ROOT, "build-llama-latest", "llama.cpp"))
       else os.path.join(LLAMA, "build", "bin"))
RECIPES = os.path.join(ROOT, "local", "quant", "recipes")
WORK = os.path.join(ROOT, "local", "quant", "work")

# the types offered, lowest to highest bits; (name, needs an imatrix to be usable)
TYPES = ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S", "Q3_K", "IQ4_NL", "IQ4_XS",
         "Q4_0", "Q4_1", "Q4_K", "MXFP4", "Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0", "BF16", "F16", "F32"]
# the types llama-quantize refuses without imatrix data (tensor_requires_imatrix in src/llama-quant.cpp; token_embd
# and output are exempt there, and Q2_K only inside a Q2_K_S file, which almond-quant never asks for)
NEED_IMATRIX = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS"}
# the types ggml itself cannot make without imatrix data (ggml_quantize_requires_imatrix: an assert), for every
# tensor, token_embd and output included, which llama-quantize's own check lets through
HARD_IMATRIX = {"IQ1_S", "IQ2_XXS", "IQ2_XS"}
EXEMPT_IMATRIX = ("token_embd.weight", "output.weight")


_imatrix_cache = {}


def imatrix_names(path):
    """The tensor names an imatrix file has data for, or None when it cannot be read (a legacy .dat)."""
    try:
        key = (os.path.abspath(path), os.path.getmtime(path))
    except OSError:
        return None
    if key not in _imatrix_cache:
        try:
            r = GGUFReader(path)
            _imatrix_cache[key] = {t.name.removesuffix(".in_sum2") for t in r.tensors if t.name.endswith(".in_sum2")}
        except Exception:
            _imatrix_cache[key] = None
    return _imatrix_cache[key]


def imatrix_gaps(types, imatrix, dry_list=()):
    """Tensors (name -> type) llama-quantize or ggml would stop on for lack of imatrix data: a type in
    NEED_IMATRIX the imatrix has no data for (token_embd and output only for the HARD_IMATRIX types, as
    llama-quantize exempts them from its own check). Without a readable imatrix, the dry run's list."""
    have = imatrix_names(imatrix) if imatrix else None
    out = []
    for name, ty in types.items():
        if ty not in NEED_IMATRIX:
            continue
        exempt = name in EXEMPT_IMATRIX and ty not in HARD_IMATRIX
        if exempt:
            continue
        if have is not None:
            if name not in have:
                out.append(name)
        elif name in dry_list or (not imatrix and name not in EXEMPT_IMATRIX) or \
                (name in EXEMPT_IMATRIX and ty in HARD_IMATRIX):
            out.append(name)
    return out
KEEP = "keep"   # leave the tensor in the source's type


def bpw(tname):
    bs, ts = GGML_QUANT_SIZES[QT[tname]]
    return 8.0 * ts / bs


def block(tname):
    return GGML_QUANT_SIZES[QT[tname]][0]


# --- the model ---------------------------------------------------------------------------------------------------

# blk.N.kind (a model), v.blk.N.kind / a.blk.N.kind (an mmproj's vision / audio encoder: the kind keeps the prefix)
LAYER_RE = re.compile(r"^((?:[a-z]+\.)?)blk\.(\d+)\.(.+?)(\.weight|\.bias)?$")


class Tensor:
    __slots__ = ("name", "shape", "n", "src_type", "layer", "kind", "quantizable")

    def __init__(self, name, shape, src_type):
        self.name, self.shape, self.src_type = name, shape, src_type
        self.n = 1
        for d in shape:
            self.n *= int(d)
        m = LAYER_RE.match(name)
        if m:
            self.layer, self.kind = int(m.group(2)), m.group(1) + m.group(3)
        else:
            self.layer, self.kind = None, re.sub(r"\.(weight|bias)$", "", name)
        # what llama-quantize quantizes: 2D+ weights; norms, biases and 1D vectors stay as they are
        self.quantizable = name.endswith(".weight") and len(shape) >= 2 and "norm" not in self.kind


def shards(path):
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    return [f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf" for i in range(1, int(m.group(3)) + 1)]


def find_sources(root=None):
    """Model GGUFs under models/ (or root): one entry per model, a split one by its first shard, only when every shard
    is there and none is still being downloaded (aria2c's .aria2 file beside it); mmproj (image encoder) and MTP
    files included, llama-quantize takes them too. Leaves out imatrix files, hidden files and GGUFs under 64 MiB
    (vocabulary-only). Returns [(path, bytes)], sorted by path."""
    root = root or os.path.join(ROOT, "models")
    out = []
    for dirpath, dirs, files in os.walk(root, followlinks=True):
        dirs.sort()
        for f in sorted(files):
            low = f.lower()
            if not low.endswith(".gguf") or f.startswith(".") or "imatrix" in low:
                continue
            if re.search(r"-\d{5}-of-\d{5}\.gguf$", f) and not re.search(r"-00001-of-\d{5}\.gguf$", f):
                continue
            path = os.path.join(dirpath, f)
            parts = shards(path)
            if not all(os.path.exists(x) and not os.path.exists(x + ".aria2") for x in parts):
                continue
            size = sum(os.path.getsize(x) for x in parts)
            if size >= 64 << 20:  # vocabulary-only and geometry GGUFs carry no weights to quantize
                out.append((path, size))
    return out


def find_imatrix(source=None):
    """imatrix files (`*imatrix*.gguf`, `*.imatrix`, `*imatrix*.dat`) under models/ and local/quant/, the ones in
    the source's own models/<folder> first (an imatrix is made from one model: another model's would not match)."""
    found = []
    for base in (os.path.join(ROOT, "models"), os.path.join(ROOT, "local", "quant")):
        for dirpath, dirs, files in os.walk(base, followlinks=True):
            dirs.sort()
            for f in sorted(files):
                low = f.lower()
                if low.endswith(".imatrix") or ("imatrix" in low and low.endswith((".gguf", ".dat"))):
                    found.append(os.path.join(dirpath, f))
    if source:
        top = model_folder(source)
        found.sort(key=lambda p: not (top and p.startswith(top + os.sep)))
    return found


def model_folder(path):
    """models/<folder> a file is in, or None (the folder a download or a model's files share)."""
    models = os.path.join(ROOT, "models")
    rel = os.path.relpath(os.path.abspath(path), models)
    return None if rel.startswith("..") else os.path.join(models, rel.split(os.sep)[0])


def source_kind(path):
    """"mmproj", "mtp" or "" (a model) from the file name."""
    low = os.path.basename(path).lower()
    return "mmproj" if "mmproj" in low else "mtp" if low.startswith("mtp") or "-mtp-" in low or "nextn" in low else ""


class Model:
    def __init__(self, path):
        self.path = path
        self.tensors = []
        self.meta = OrderedDict()
        for i, p in enumerate(shards(path)):
            r = GGUFReader(p)
            if i == 0:
                for k, f in r.fields.items():
                    if k.startswith("tokenizer.ggml.") and k not in ("tokenizer.ggml.model", "tokenizer.ggml.pre"):
                        continue
                    try:
                        v = f.contents()
                    except Exception:
                        continue
                    self.meta[k] = v
            for t in r.tensors:
                self.tensors.append(Tensor(t.name, [int(x) for x in t.shape], t.tensor_type.name))
        self.arch = self.meta.get("general.architecture", "?")
        self.n_layers = 1 + max((t.layer for t in self.tensors if t.layer is not None), default=-1)
        self.kinds = sorted({t.kind for t in self.tensors if t.quantizable},
                            key=lambda k: (0 if k in ("token_embd",) else 2 if k == "output" else 1, k))
        self.n_params = sum(t.n for t in self.tensors)

    def src_bytes(self):
        return sum(tensor_bytes(t, t.src_type) for t in self.tensors)


def tensor_bytes(t, tname):
    bs, ts = GGML_QUANT_SIZES[QT[tname]]
    return t.n // bs * ts


def kind_group(kind):
    """a family for the interface's presets: attention, dense FFN, routed experts, shared expert, other"""
    if kind in ("token_embd", "output"):
        return kind
    if "exps" in kind:
        return "experts"
    if "shexp" in kind or "shared" in kind:
        return "shared"
    if kind.startswith("ffn"):
        return "ffn"
    if kind.startswith(("attn", "ssm", "linear_attn", "time_mix", "indexer")) or "_attn" in kind:
        return "attn"
    return "other"


# --- recipes -----------------------------------------------------------------------------------------------------

def new_recipe(base="Q4_K"):
    return {"name": "", "base": base, "rules": [], "imatrix": "", "keep_source_above_bits": False}


def parse_layers(spec, n_layers):
    """'' or 'all' -> every layer; '0-3,60-63', 'first:2', 'last:4', 'every:4' (0,4,8...) -> a set; None for no layer"""
    spec = (spec or "").replace(" ", "").lower()
    if spec in ("", "all", "*"):
        return set(range(n_layers))
    out = set()
    for part in spec.split(","):
        if not part:
            continue
        if part.startswith("first:"):
            out |= set(range(min(n_layers, int(part[6:]))))
        elif part.startswith("last:"):
            out |= set(range(max(0, n_layers - int(part[5:])), n_layers))
        elif part.startswith("every:"):
            out |= set(range(0, n_layers, max(1, int(part[6:]))))
        elif "-" in part:
            a, b = part.split("-", 1)
            out |= set(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return {x for x in out if 0 <= x < n_layers}


def rule_matches(rule, t, n_layers):
    kinds = rule.get("kinds") or []
    if kinds and t.kind not in kinds and kind_group(t.kind) not in kinds:
        return False
    if t.layer is None:
        # embeddings/output: only a rule naming them (or their group) applies, whatever its layers
        return bool(kinds)
    return t.layer in parse_layers(rule.get("layers", ""), n_layers)


def fallback(t, tname):
    """llama-quantize's own fallback when a row is not a whole number of blocks (its tensor_type_fallback)"""
    if tname in (KEEP,) or t.shape[0] % block(tname) == 0:
        return tname, False
    for alt in ("IQ4_NL", "Q5_0", "Q8_0", "F16"):
        if t.shape[0] % block(alt) == 0 and bpw(alt) >= min(bpw(tname), 4.5):
            return alt, True
    return "F16", True


def resolve(model, recipe):
    """one entry per tensor: (tensor, type it gets, why, fell back)"""
    out = []
    for t in model.tensors:
        if not t.quantizable:
            out.append((t, t.src_type, "not quantized", False))
            continue
        tname, why = recipe["base"], "base"
        for i, r in enumerate(recipe.get("rules", [])):
            if rule_matches(r, t, model.n_layers):
                tname, why = r["type"], f"rule {i + 1}"
        if tname == KEEP:
            out.append((t, t.src_type, why + " (kept)", False))
            continue
        if bpw(tname) > bpw(t.src_type):
            tname = t.src_type          # never "up" from the source
        tname, fb = fallback(t, tname)
        out.append((t, tname, why, fb))
    return out


def summary(model, plan):
    total = sum(tensor_bytes(t, ty) for t, ty, _, _ in plan)
    params = sum(t.n for t, _, _, _ in plan)
    by_type = defaultdict(lambda: [0, 0])
    for t, ty, _, _ in plan:
        by_type[ty][0] += t.n
        by_type[ty][1] += tensor_bytes(t, ty)
    return {"bytes": total, "bpw": 8.0 * total / max(1, params), "by_type": dict(by_type),
            "fallbacks": [t.name for t, _, _, fb in plan if fb],
            "needs_imatrix": sorted({ty for _, ty, _, _ in plan if ty in NEED_IMATRIX})}


def type_file(plan, path):
    """anchored, escaped patterns, one per quantized tensor: llama-quantize's first match is the only match"""
    with open(path, "w") as f:
        for t, ty, why, _ in plan:
            if t.quantizable and "kept" not in why:
                f.write(f"^{re.escape(t.name)}$={ty.lower()}\n")
    return path


def load_recipe(path):
    with open(path) as f:
        r = json.load(f)
    base = new_recipe()
    base.update(r)
    return base


def save_recipe(recipe, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(recipe, f, indent=2)


# presets: a starting point to edit, not a measured recommendation
def preset(name, model):
    n = model.n_layers
    edge = max(1, n // 16)
    edges = f"first:{edge},last:{edge}"
    moe = any(kind_group(k) == "experts" for k in model.kinds)
    r = new_recipe()
    if name == "uniform-q4":
        r.update(base="Q4_K")
    elif name == "uniform-q8":
        r.update(base="Q8_0")
    elif name == "dynamic-q4":
        # the usual shape of a 'dynamic' mix: attention and the edges higher, ffn_down above gate/up
        r.update(base="Q4_K", rules=[
            {"kinds": ["attn"], "layers": "all", "type": "Q5_K"},
            {"kinds": ["ffn_down", "ffn_down_exps"], "layers": "all", "type": "Q5_K"},
            {"kinds": ["attn", "ffn", "shared"], "layers": edges, "type": "Q6_K"},
            {"kinds": ["token_embd"], "type": "Q4_K"},
            {"kinds": ["output"], "type": "Q6_K"},
        ])
    elif name == "dynamic-q3":
        r.update(base="IQ3_S" if moe else "Q3_K", rules=[
            {"kinds": ["attn", "shared"], "layers": "all", "type": "Q5_K"},
            {"kinds": ["ffn_down_exps", "ffn_down"], "layers": "all", "type": "Q4_K"},
            {"kinds": ["attn", "ffn", "shared", "experts"], "layers": edges, "type": "Q5_K"},
            {"kinds": ["output"], "type": "Q6_K"},
        ])
    elif name == "moe-experts-low":
        # everything that runs every token at Q8_0, the routed experts low
        r.update(base="Q8_0", rules=[
            {"kinds": ["experts"], "layers": "all", "type": "IQ2_XXS"},
            {"kinds": ["ffn_down_exps"], "layers": "all", "type": "IQ3_XXS"},
            {"kinds": ["experts"], "layers": edges, "type": "IQ4_XS"},
        ])
    else:
        raise ValueError(name)
    r["name"] = name
    return r


PRESETS = ["uniform-q4", "uniform-q8", "dynamic-q4", "dynamic-q3", "moe-experts-low"]


# --- the tools ---------------------------------------------------------------------------------------------------

def tool(name):
    p = os.path.join(BIN, name)
    if not os.access(p, os.X_OK):
        raise FileNotFoundError(f"{p} missing: ./build.sh, or cmake --build {LLAMA}/build --target {name}")
    return p


def quantize_cmd(model, recipe, out, threads=None, plan=None):
    plan = plan or resolve(model, recipe)
    os.makedirs(WORK, exist_ok=True)
    tf = type_file(plan, os.path.join(WORK, os.path.basename(out) + ".types.txt"))
    cmd = [tool("llama-quantize"), "--tensor-type-file", tf]
    if recipe.get("imatrix"):
        cmd += ["--imatrix", recipe["imatrix"]]
    if any(t.src_type not in ("F32", "F16", "BF16") for t in model.tensors if t.quantizable):
        cmd.append("--allow-requantize")
    cmd += [model.path, out, recipe["base"].lower() if recipe["base"] != KEEP else "copy"]
    if threads:
        cmd.append(str(threads))
    return cmd


def imatrix_cmd(src, calib, out, ngl=99, chunks=None, ctx=512):
    cmd = [tool("llama-imatrix"), "-m", src, "-f", calib, "-o", out, "-ngl", str(ngl), "-c", str(ctx)]
    if chunks:
        cmd += ["--chunks", str(chunks)]
    return cmd


def convert_cmd(hf_dir, out, outtype="bf16"):
    py = os.path.join(ROOT, ".venv", "bin", "python")
    return [py if os.access(py, os.X_OK) else sys.executable, os.path.join(LLAMA, "convert_hf_to_gguf.py"),
            hf_dir, "--outfile", out, "--outtype", outtype]


PROGRESS_RE = re.compile(r"\[\s*(\d+)/\s*(\d+)\]")
DRY_RE = re.compile(r"^\[\s*\d+/\s*\d+\]\s+(\S+)\s+-\s+\[.*\],\s+type\s+=\s+(\S+),\s+size\s+=\s+([\d.]+) MiB"
                    r"(?:\s+->\s+([\d.]+) MiB \((\S+)\))?")
SIZE_RE = re.compile(r"quant size\s+=\s+([\d.]+) MiB \(\s*([\d.]+) BPW\)")


def dry_run(model, recipe, plan=None):
    """llama-quantize --dry-run on the recipe: what it will really do (its exclusions and fallbacks included).
    {name: (type, bytes)}, total bytes, bpw; raises RuntimeError with its message when it refuses the model"""
    plan = plan or resolve(model, recipe)
    cmd = quantize_cmd(model, recipe, os.path.join(WORK, "dry-run.gguf"), plan=plan)
    cmd.insert(1, "--dry-run")
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout + p.stderr
    types, total, bits = {}, None, None
    # the tensors the imatrix has no data for: llama-quantize stops on one of them in an IQ1/IQ2 type
    no_imatrix, lines = [], out.splitlines()
    for i, line in enumerate(lines):
        if "have no imatrix data" in line:
            for ln in lines[i + 1:]:
                m = re.match(r"\S+:\s{3,}(\S+)$", ln)
                if not m:
                    break
                no_imatrix.append(m.group(1))
    for line in lines:
        m = DRY_RE.match(line)
        if m:
            name, src, mib, qmib, qt = m.groups()
            types[name] = ((qt or src).upper(), int(float(qmib or mib) * 1024 * 1024))
            continue
        m = SIZE_RE.search(line)
        if m:
            total, bits = int(float(m.group(1)) * 1024 * 1024), float(m.group(2))
    if p.returncode != 0 or total is None:
        err = [ln for ln in out.splitlines() if "fail" in ln or "error" in ln.lower()]
        raise RuntimeError("; ".join(err[-2:]) or f"llama-quantize exited {p.returncode}")
    return {"types": types, "bytes": total, "bpw": bits, "no_imatrix": no_imatrix}


def stream(cmd, on_line=None, env=None):
    """runs cmd, hands each output line to on_line, returns the exit code; the process is in .proc while it runs"""
    e = dict(os.environ, **(env or {}))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=e)
    stream.proc = p
    for line in p.stdout:
        if on_line:
            on_line(line.rstrip("\n"))
        else:
            print(line, end="")
    stream.proc = None
    return p.wait()


stream.proc = None


def human(b):
    for u in ("B", "KiB", "MiB", "GiB", "TiB"):
        if b < 1024 or u == "TiB":
            return f"{b:.2f} {u}" if u != "B" else f"{b} B"
        b /= 1024


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan"); p.add_argument("src"); p.add_argument("recipe"); p.add_argument("--all", action="store_true")
    p = sp.add_parser("run"); p.add_argument("src"); p.add_argument("recipe"); p.add_argument("out")
    p.add_argument("--threads", type=int)
    p = sp.add_parser("imatrix"); p.add_argument("src"); p.add_argument("calib"); p.add_argument("out")
    p.add_argument("--ngl", type=int, default=99); p.add_argument("--chunks", type=int); p.add_argument("--ctx", type=int, default=512)
    p = sp.add_parser("convert"); p.add_argument("hf_dir"); p.add_argument("out"); p.add_argument("--outtype", default="bf16")
    a = ap.parse_args()
    if a.cmd == "convert":
        sys.exit(stream(convert_cmd(a.hf_dir, a.out, a.outtype)))
    if a.cmd == "imatrix":
        sys.exit(stream(imatrix_cmd(a.src, a.calib, a.out, a.ngl, a.chunks, a.ctx)))
    m = Model(a.src)
    r = preset(a.recipe[7:], m) if a.recipe.startswith("preset:") else load_recipe(a.recipe)
    plan = resolve(m, r)
    s = summary(m, plan)
    if a.cmd == "plan":
        for t, ty, why, fb in plan:
            if a.all or t.quantizable:
                print(f"{t.name:<48} {t.src_type:>6} -> {ty:<8} {why}{'  (fallback)' if fb else ''}")
        print(f"\n{m.arch}, {m.n_layers} layers, {m.n_params / 1e9:.2f} B params; source {human(m.src_bytes())}")
        print(f"result {human(s['bytes'])}, {s['bpw']:.3f} bpw")
        for ty, (n, b) in sorted(s["by_type"].items(), key=lambda x: -x[1][1]):
            print(f"  {ty:<8} {n / 1e9:7.3f} B params  {human(b)}")
        if s["needs_imatrix"] and not r.get("imatrix"):
            print(f"warning: {', '.join(s['needs_imatrix'])} want an imatrix")
        try:
            d = dry_run(m, r, plan)
            diff = [n for t, ty, _, _ in plan if (n := t.name) in d["types"] and d["types"][n][0] != ty]
            print(f"llama-quantize --dry-run: {human(d['bytes'])}, {d['bpw']:.3f} bpw"
                  + (f"; {len(diff)} tensors differ from the estimate (e.g. {diff[0]} -> {d['types'][diff[0]][0]})"
                     if diff else ""))
        except Exception as e:
            print(f"llama-quantize --dry-run failed: {e}")
        return
    if s["needs_imatrix"] and not r.get("imatrix"):
        sys.exit(f"{', '.join(s['needs_imatrix'])} need an imatrix: set \"imatrix\" in the recipe")
    sys.exit(stream(quantize_cmd(m, r, a.out, a.threads, plan)))


if __name__ == "__main__":
    main()
