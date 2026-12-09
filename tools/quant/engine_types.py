"""engine_types: which tensor types each Almond engine runs, read from the engine sources, not copied.

almond-quant's menus and "Prepare for Almond" ask this module whether an engine runs type T for a tensor of a given
role (experts gate/up, experts down, the PLE table, a dense matrix). The answers come from the C++/HIP sources the
engines are built from, parsed when asked, so a kernel added to an engine shows up here without an edit
(docs/QUANT_ENGINES_PLAN.md, step 0):

  src/qwen (Qwen4-35B-A3B, Qwen3.8-Flash-Next)  src/qwen/kernels/cuda/iq_kernels.cu: ALMOND_GU_FMTS / ALMOND_D_FMTS
      (the branch with ALMOND_Q6K_EXPERTS, which src/qwen/CMakeLists.txt sets) within is_iq() = the
      native_expert_supported() gate generate.cpp applies at load; ALMOND_MMVQ_FMTS for the dense matrices;
      src/qwen/kernels/ngram.cpp kPleFormats for the PLE table
  src/ds41 (DeepSeek-V4.1-Flash)  src/kernels/cuda/iq_kernels.cu (the shared kernels, without ALMOND_Q6K_EXPERTS)
      plus src/kernels/cuda/fork/fork_fmt.cuh's *_FORK lists, within is_iq(); dense through ggml
  src/glm (GLM-5.3-Flash)  src/glm/kernels/cuda/glm_fast.cu moe_supported(), the gate glm_fast_path.cu applies
      to every MoE layer
  src/inkling/native (Inkling 2 Mini)  src/inkling/native/ink_native.hip row_bytes(): every tensor
  src/qwen35 (Qwen3.8-27B, SenseNova), src/hy4 (Hy4 on its GGUF path), the image encoders (almond-vision, llama.cpp's
      mtmd) and the embedding model (llama-server): ggml, which runs every type llama-quantize writes

What is not parsed is said so (`Engine.note`). An engine may refuse a type later than these gates (a prompt-path dequantizer, say). The gates are the ones each engine checks
before it loads, which is what almond-quant has to match.
"""
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# ggml type ids (third_party/llama.cpp/gguf-py's GGMLQuantizationType; the fork's ids >= 143 have no GGUF name)
GGML = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
        13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
        22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0"}
ALL = set(GGML.values())        # what ggml runs: every type a GGUF can hold
ROLES = ("gate_up", "down", "ple", "dense")


def _read(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()


def _active(src, defines):
    """The source with #ifdef/#ifndef/#else/#endif resolved for `defines` (other directives left alone)."""
    out, stack = [], []          # stack of (this branch taken, any branch taken)
    for line in src.splitlines():
        s = line.strip()
        m = re.match(r"#\s*if(n?)def\s+(\w+)", s)
        if m:
            on = (m.group(2) in defines) != bool(m.group(1))
            stack.append([on, on])
            continue
        if re.match(r"#\s*if\b", s):
            stack.append([True, True])     # an #if expression: both branches kept would be wrong, take the first
            continue
        if re.match(r"#\s*else\b", s) and stack:
            stack[-1][0] = not stack[-1][1]
            continue
        if re.match(r"#\s*endif\b", s) and stack:
            stack.pop()
            continue
        if all(b[0] for b in stack):
            out.append(line)
    return "\n".join(out)


def macro_ids(src, name):
    """`#define NAME(X) X(16) X(17) ...` -> {16, 17, ...} (empty when the macro is absent)."""
    m = re.search(r"#define\s+" + re.escape(name) + r"\(X\)((?:\s*X\(\d+\))+)", src)
    return {int(x) for x in re.findall(r"X\((\d+)\)", m.group(1))} if m else set()


def func_ids(src, signature):
    """The ids a predicate function compares against (`t == 16 || t == 17`) in its body."""
    i = src.find(signature)
    if i < 0:
        return set()
    body = src[src.index("{", i):]
    depth = 0
    for j, ch in enumerate(body):
        depth += ch == "{"
        depth -= ch == "}"
        if depth == 0:
            body = body[:j]
            break
    return {int(x) for x in re.findall(r"\b(?:t|type)\s*==\s*(\d+)", body)}


def names(ids):
    return {GGML[i] for i in ids if i in GGML}


class Engine:
    def __init__(self, key, title, roles, note=""):
        self.key, self.title, self.roles, self.note = key, title, roles, note

    def runs(self, role, ty):
        """True / False, or None when this engine sets no limit for that role."""
        if ty in ("keep",):
            return True
        allowed = self.roles.get(role)
        return None if allowed is None else ty in allowed


def _qwen():
    src = _active(_read("src/qwen/kernels/cuda/iq_kernels.cu"), {"ALMOND_Q6K_EXPERTS"})
    iq = func_ids(src, "bool is_iq(int t)")
    # {format, name, GGUF type}: the GGUF type is what a file holds; "I8" marks a packed form (FP8, NVFP4) a tool
    # of ours writes with its own metadata, not a type llama-quantize makes
    ple = {g for _, g in re.findall(r'\{PleFormat::\w+, "(\w+)", "(\w+)"', _read("src/qwen/kernels/ngram.cpp"))
           if g != "I8"}
    return Engine("qwen", "src/qwen", {
        "gate_up": names(macro_ids(src, "ALMOND_GU_FMTS") & iq),
        "down": names(macro_ids(src, "ALMOND_D_FMTS") & iq),
        "ple": ple & ALL,
        # native_dense skips a matrix of another type rather than refusing it: a warning, not a refusal
        "dense": names(macro_ids(src, "ALMOND_MMVQ_FMTS")) | {"F32", "F16", "BF16"},
    })


def _ds41():
    src = _active(_read("src/kernels/cuda/iq_kernels.cu"), set())
    fork = _active(_read("src/kernels/cuda/fork/fork_fmt.cuh"), set())
    iq = func_ids(src, "bool is_iq(int t)")
    return Engine("ds41", "src/ds41 (shared src/kernels)", {
        "gate_up": names((macro_ids(src, "ALMOND_GU_FMTS") | macro_ids(fork, "ALMOND_GU_FMTS_FORK")) & iq),
        "down": names((macro_ids(src, "ALMOND_D_FMTS") | macro_ids(fork, "ALMOND_D_FMTS_FORK")) & iq),
    }, note="its pack is built for the GSQ-RCO GGUF (tools/v41/ds41_pack_meta.py); no prepare step for other GGUFs")


def _glm():
    # the gate glm_fast_path.cu applies to every MoE layer before it loads (moe_gate_up's / moe_down's instances)
    moe = names(func_ids(_read("src/glm/kernels/cuda/glm_fast.cu"), "bool moe_supported(int type)"))
    return Engine("glm", "src/glm", {"gate_up": moe, "down": moe})


def _inkling():
    src = _read("src/inkling/native/ink_native.hip")
    enum = {k: int(v) for k, v in re.findall(r"\b(T_\w+)\s*=\s*(\d+)", src)}
    body = src[src.index("size_t row_bytes(uint32_t type"):]
    body = body[:body.index("std::fprintf")]
    ids = {enum[c] for c in re.findall(r"case (T_\w+)", body) if c in enum}
    every = names(ids)
    return Engine("inkling", "src/inkling/native", {r: every for r in ROLES})


def _ggml(key, title, note=""):
    return Engine(key, title, {}, note=note or "ggml: every type")


def engines():
    """Fresh from the sources on every call (cheap: a few files)."""
    return {
        "qwen": _qwen(), "ds41": _ds41(), "glm": _glm(), "inkling": _inkling(),
        "qwen35": _ggml("qwen35", "src/qwen35"),
        "hy4": _ggml("hy4", "src/hy4", "the GGUF path (ggml); today's configurations read the EXL3 pack"),
        "ggml": _ggml("ggml", "llama.cpp (almond-vision / llama-server)"),
    }


ARCH = {   # general.architecture -> engine
    "qwen4exp": "qwen", "deepseek41": "ds41", "glm5-next": "glm", "glm5next": "glm", "inkling2_loop": "inkling",
    "qwen35": "qwen35", "sensenova_loop": "qwen35", "hy_v4_flash": "hy4", "hy4-dfly": "hy4",
    "clip": "ggml", "gemma-embedding2": "ggml", "deepseek4-vision": "ggml",
}


def engine_for(model):
    """The Engine that serves this model in Almond, or None (an architecture no Almond engine runs)."""
    key = ARCH.get(model.arch)
    return engines()[key] if key else None


def role_of(name):
    """The role of a tensor (its full name) for the engines' checks."""
    k = re.sub(r"^(?:[a-z]+\.)?blk\.\d+\.", "", name).removesuffix(".weight")
    if k in ("ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps"):
        return "gate_up"
    if k == "ffn_down_exps":
        return "down"
    if k == "per_layer_token_embd":
        return "ple"
    return "dense"


def check_models():
    """Every model GGUF in models/ against its engine's lists: the files that run today must pass (the parse is
    right), sources in BF16 may not (they are not served). Prints one line per file; returns the failures."""
    import quant_core as qc
    from collections import Counter
    fails = []
    for path, _ in qc.find_sources():
        try:
            m = qc.Model(path)
        except Exception as e:
            print(f"skip   {os.path.relpath(path, ROOT)}: {e.__class__.__name__}")
            continue
        eng = engine_for(m)
        if eng is None:
            print(f"-      {m.arch:16} no engine        {os.path.relpath(path, ROOT)}")
            continue
        bad = Counter((role_of(t.name), t.src_type) for t in m.tensors
                      if t.quantizable and eng.runs(role_of(t.name), t.src_type) is False)
        print(f"{'OK' if not bad else 'REFUSE':6} {m.arch:16} {eng.key:16} {os.path.relpath(path, ROOT)}"
              + ("" if not bad else "  " + ", ".join(f"{r} {t} x{n}" for (r, t), n in sorted(bad.items()))))
        if bad:
            fails.append(path)
    return fails


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if sys.argv[1:] == ["check"]:
        check_models()
    else:
        for k, e in engines().items():
            print(f"{k:8} {e.title}" + (f"  ({e.note})" if e.note else ""))
            for r, v in e.roles.items():
                print(f"    {r:8} {' '.join(sorted(v))}")
