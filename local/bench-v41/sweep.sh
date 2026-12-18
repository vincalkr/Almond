#!/usr/bin/env bash
# local/bench-v41/sweep.sh OUTDIR PROMPT N TAG "ENV=.." [args...] - one greedy one-shot run of the engine (the GSQ-RCO pack by default).
# If OUTDIR/ref-PROMPTNAME.ids exists the run is FORCED on it (ALMOND_FORCE_IDS + ALMOND_DEC_MARGIN, unless NOFORCE=1):
# same text, so the speed is comparable, and the "margin:" lines count where this variant's argmax differs.
# Env: MODEL (default the GSQ-RCO pack), RANK, ENGRAM, ARENA (GiB, 90), THREADS (12), PIN (taskset cpu list).
set -u
cd "$(dirname "$0")/../.."
OUT=$1 PROMPT=$2 N=$3 TAG=$4 ENVS=$5; shift 5
MODEL="${MODEL:-models/unsloth-1214-ud-iq2xxs/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf}"
# the GSQ-RCO pack has no deepseek41.* keys of its own: the geometry overlay (tools/v41/ds41_pack_meta.py)
# travels with it.
export DS41_META="${DS41_META-local/unsloth-1214-ud-iq2xxs-meta/meta.gguf}"
RANK="${RANK:-local/rank-1214.bin}"
ENGRAM="${ENGRAM:-models/unsloth-1214-ud-iq2xxs/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf}"
ARENA="${ARENA:-90}"
PY="$PWD/.venv/bin/python"
mkdir -p "$OUT" ~/.quetza-data/conductor
pn=$(basename "$PROMPT" .i32)
ref="$OUT/ref-$pn.ids"
force=""
[ -s "$ref" ] && [ -z "${NOFORCE:-}" ] && force="ALMOND_FORCE_IDS=$ref ALMOND_DEC_MARGIN=1"
o="$OUT/$pn-$TAG"
env $force $ENVS bash tools/ds4/memguard.sh 110 82 -- ${PIN:+taskset -c $PIN} ./build-hip-fused/almond-engine -m "$MODEL" \
  --ids-file "$PROMPT" -n "$N" --temp 0 --backend cuda --experts gpu --arena-gib "$ARENA" --ctx 8192 --kv-q8 \
  --threads "${THREADS:-12}" --rank "$RANK" --engram "$ENGRAM" --arena-skip-vram "$@" > "$o.out" 2>&1
grep -E '^[0-9]+$' "$o.out" > "$o.ids"
[ -s "$ref" ] || cp "$o.ids" "$ref"
"$PY" local/detok.py < "$o.ids" > "$o.txt" 2>/dev/null
nd=$(grep -c '^margin:' "$o.out")
printf '%-28s %-14s diff=%-4s %s\n' "$TAG" "$pn" "$nd" "$(grep '^decode:' "$o.out" | tail -1 | cut -c1-170)" | tee -a "$OUT/summary.txt"
