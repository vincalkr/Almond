#!/usr/bin/env bash
# setup.sh - a new installation, or a check of an existing one, in order:
#
#   1. the tools the build and the downloads need (ROCm, cmake, a C++ compiler, python3, aria2c, curl)
#   2. .venv from requirements.txt
#   3. the models: local/fetch.sh shows what is in models/ and asks what to download (and builds what derives from
#      the downloads: DeepSeek's tokenizer and geometry overlay, GLM's and Qwen's packs and MTP blocks, Glimmer's
#      and Mistral's tokenizers); a model's quantizations are separate items there (GLM 3.5 bit, Qwen3.8-27B
#      IQ3_S / Q8_0, Muse Glimmer 1.5 Q4 / Q8), with a suggestion from this machine's cards and RAM
#   4. ./build.sh: the engine (all native model paths in build-hip-fused/almond-engine) and the image encoders
#   5. power-tune (optional, sudo once): auto full/cpu/off profile per model (local/install-power-tune.sh)
#   6. each model's context, written into its configurations
#
# Each step says what it finds and asks before it changes anything; a step with nothing to do is skipped.
#   ./setup.sh            all of them
#   ./setup.sh --check    only say what is there and what is missing
set -euo pipefail
R=$(cd "$(dirname "$0")" && pwd)
cd "$R"
CHECK=0; [ "${1:-}" = --check ] && CHECK=1
ROCM=${ROCM:-/opt/rocm}
ok()   { printf '  ok      %s\n' "$*"; }
miss() { printf '  MISSING %s\n' "$*"; }
ask()  { [ "$CHECK" = 1 ] && return 1; local a; read -r -p "$1 [y/N] " a; [[ $a =~ ^[YySs] ]]; }

echo "== 1. tools"
need=0
for t in cmake python3 curl aria2c git; do
    if command -v $t >/dev/null; then ok "$t"; else miss "$t"; need=1; fi
done
if [ -x "$ROCM/lib/llvm/bin/clang++" ]; then ok "ROCm ($ROCM)"; else miss "ROCm's clang++ in $ROCM (ROCM=... for another place)"; need=1; fi
[ $need = 0 ] || echo "  install what is missing (your distribution's packages; ROCm from AMD) and run setup.sh again"

echo "== 2. Python environment (.venv)"
if [ -x .venv/bin/python ] && .venv/bin/python -c "import numpy, yaml" 2>/dev/null; then ok ".venv"
else
    miss ".venv with requirements.txt"
    if ask "  create it now?"; then python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt && ok ".venv"; fi
fi

echo "== 3. models (models/)"
./local/fetch.sh --list
[ "$CHECK" = 1 ] || ./local/fetch.sh

echo "== 4. build"
built=1
for b in build-hip-fused/almond-engine build-vision/build/bin/almond-vision; do
    if [ -x "$b" ]; then ok "$b"; else miss "$b"; built=0; fi
done
if [ -x build-llama-latest/build/bin/llama-server ]; then ok "build-llama-latest/build/bin/llama-server (embedding, gui-agent, almond-quant)"
else miss "build-llama-latest/build/bin/llama-server (optional: LLAMA_TOOLS=1 ./build.sh)"; fi
if [ $built = 0 ] || [ "$CHECK" = 0 ]; then
    if ask "  run ./build.sh now (the first time ~30-60 minutes)?"; then ./build.sh; fi
fi

echo "== 5. power-tune (auto full/cpu/off per model; NVMe sleeps on models without SSD decode reads)"
if [ -x /usr/local/sbin/almond-power-tune ]; then
    if cmp -s local/power-tune.sh /usr/local/sbin/almond-power-tune; then
        ok "installed and up to date (full/cpu/off)"
    else
        miss "power-tune outdated (missing latest profiles from local/power-tune.sh)"
        if ask "  update it (asks for your sudo password once)?"; then sudo local/install-power-tune.sh; fi
    fi
else
    miss "power-tune (optional)"
    if ask "  install it (asks for your sudo password once)?"; then sudo local/install-power-tune.sh; fi
fi

echo "== 6. context"
ctx_of() {   # the context a configuration sets (the flag after which it is)
    python3 -c "import json,sys;a=json.load(open('$1'))['args'];f='$2';print(a[a.index(f)+1] if f in a else '')"
}
set_ctx() {  # set_ctx FLAG VALUE CONFIG...
    local flag=$1 v=$2; shift 2
    for c in "$@"; do
        [ -f "$c" ] || continue
        python3 - "$c" "$flag" "$v" <<'P'
import json, sys
p, flag, v = sys.argv[1:]
c = json.load(open(p)); a = c["args"]
if flag in a: a[a.index(flag) + 1] = v
else: a += [flag, v]
open(p, "w").write(json.dumps(c, indent=2) + "\n")
P
        ok "$c: $flag $v"
    done
}
ram=$(awk '/MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo)
gpus=$( { rocm-smi --showmeminfo vram 2>/dev/null || true; } | grep -c 'Total Memory (B)' || true)
echo "  this machine: ${ram} GB of RAM; ${gpus:-?} GPU(s)"
DS=(local/ds41-local.json local/ds41-local-1gpu.json local/ds41-local-vision.json local/ds41-local-1gpu-vision.json)
GL=(local/glm-local.json local/glm-local-vision.json)
QW=(local/qwen-local.json)
QW27=(local/qwen27-local.json local/qwen27-local-vision.json local/qwen27-q8-local.json)
QW4=(local/qwen4-q8-local.json)
HY4=(local/hy41-local.json local/hy41-local-vision.json)
GM=(local/glimmer-local.json local/glimmer-q8-local.json)
MS=(local/mistral-nano-local.json local/mistral-flash-local.json)
cur=$(ctx_of local/ds41-local.json --ctx)
echo "  DeepSeek-V4.1-Flash: $cur tokens now (trained for 1,048,576; KV in q8: ~the context costs little VRAM)"
if [ "$CHECK" = 0 ]; then
    read -r -p "  new context for DeepSeek (empty = keep $cur): " v
    [ -n "$v" ] && set_ctx --ctx "$v" "${DS[@]}"
fi
cur=$(ctx_of local/glm-local.json --max-context)
echo "  GLM-5.3-Flash: $cur tokens now (the API's output cap is 131,072)"
if [ "$CHECK" = 0 ]; then
    read -r -p "  new context for GLM (empty = keep $cur): " v
    [ -n "$v" ] && set_ctx --max-context "$v" "${GL[@]}"
fi
cur=$(ctx_of local/qwen-local.json --max-context)
echo "  Qwen3.8-Flash-Next: $cur tokens now (the model's 262,144; the KV past 32,768 cells streams from pinned RAM)"
if [ "$CHECK" = 0 ]; then
    read -r -p "  new context for Qwen (empty = keep $cur): " v
    [ -n "$v" ] && set_ctx --max-context "$v" "${QW[@]}"
fi
if [ -f local/qwen27-local.json ]; then
    cur=$(ctx_of local/qwen27-local.json --max-context)
    echo "  Qwen3.8-27B: $cur tokens now (q8_0 KV in VRAM)"
    if [ "$CHECK" = 0 ]; then
        read -r -p "  new context for Qwen3.8-27B (empty = keep $cur): " v
        [ -n "$v" ] && set_ctx --max-context "$v" "${QW27[@]}"
    fi
fi
if [ -f local/qwen4-q8-local.json ]; then
    cur=$(ctx_of local/qwen4-q8-local.json --max-context)
    echo "  Qwen4-35B-A3B: $cur tokens now (use qwen4-q8-1m-local.json for 1M)"
    if [ "$CHECK" = 0 ]; then
        read -r -p "  new context for Qwen4-35B-A3B (empty = keep $cur): " v
        [ -n "$v" ] && set_ctx --max-context "$v" "${QW4[@]}"
    fi
fi
if [ -f local/hy41-local.json ]; then
    cur=$(ctx_of local/hy41-local.json -c)
    echo "  Hy4.1-flash: $cur tokens now (use hy41-256k-local.json for 256K)"
    if [ "$CHECK" = 0 ]; then
        read -r -p "  new context for Hy4.1-flash (empty = keep $cur): " v
        [ -n "$v" ] && set_ctx -c "$v" "${HY4[@]}"
    fi
fi
if [ -f local/glimmer-local.json ]; then
    cur=$(ctx_of local/glimmer-local.json --ctx)
    echo "  Muse Glimmer 1.5: $cur tokens now (q8_0 KV: 1.89 GiB at 256K)"
    if [ "$CHECK" = 0 ]; then
        read -r -p "  new context for Muse Glimmer 1.5 (empty = keep $cur): " v
        [ -n "$v" ] && set_ctx --ctx "$v" "${GM[@]}"
    fi
fi
if [ -f local/mistral-nano-local.json ] || [ -f local/mistral-flash-local.json ]; then
    cur=$(ctx_of local/mistral-nano-local.json --ctx)
    echo "  Mistral 5 Nano / Flash: $cur tokens now (q8_0 KV: 1.49 / 1.86 GiB at 256K)"
    if [ "$CHECK" = 0 ]; then
        read -r -p "  new context for Mistral 5 Nano / Flash (empty = keep $cur): " v
        [ -n "$v" ] && set_ctx --ctx "$v" "${MS[@]}"
    fi
fi

echo
echo "done. ./almond serve starts the router (all models on demand), -m {ds41,glm,qwen,qwen27,hy4,glimmer,mistral}"
echo "(or --config FILE) starts one model; ./almond is the CLI."
