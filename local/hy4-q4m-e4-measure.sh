#!/usr/bin/env bash
# Hy4-flash: AngelSlim's IQ2_AH (models/hy4-iq2ah) against Xylolabs' Q4M-E4 (models/hy4-q4m-e4, its MTP block read from
# the IQ2_AH shard 1 with --mtp-from), alternated, on cards 0 and 1 with the configuration of record's flags.
#   1. perplexity on a fixed real-text document (local/hy4-text-ids.py 16384) at 2,048- and 8,192-token chunks;
#      IQ2_AH saves its top-64 log-probs, Q4M-E4 is scored against them (KL between the two files, not against BF16)
#   2. speed at 256K, the 16K document as prompt, 500 greedy tokens, with and without MTP, A B A B
# Wants both cards and ~110 GiB of RAM free; refuses while an almond-engine --serve runs.  Results in docs/hy4/GGUF_NOTES.md.
#   bash local/hy4-q4m-e4-measure.sh [outdir]       (BFILE=another Xylolabs shard 1, e.g. the IQ3_M-E4: the same runs for it)
set -u
cd "$(dirname "$0")/.."
OUT="${1:-/tmp/hy4-q4m-e4}"; mkdir -p "$OUT"
DOC="$OUT/p16k.ids"
[ -s "$DOC" ] || .venv/bin/python local/hy4-text-ids.py 16384 "$DOC" || exit 1
if ps -eo args | grep -q "almond[-]-engine --serve"; then echo "an almond-engine --serve is running: unload it first"; exit 1; fi
A="--hy4 -m models/hy4-iq2ah/Hy4-flash-IQ2_AH-00001-of-00002.gguf"
BFILE="${BFILE:-models/hy4-q4m-e4/Hy4-flash-Q4M-E4-00001-of-00002.gguf}"
B="--hy4 -m $BFILE --mtp-from models/hy4-iq2ah/Hy4-flash-IQ2_AH-00001-of-00002.gguf"
STD="--gpus 0,1 -t 12 --fused-hc --dense-q8 --reserve-mib 2000 --fused-proj --fused-indexer --gather-attn --kv-q8 --ubatch 1024 --prefetch-experts --engram-place auto"
i=0
run() {   # $1 tag, rest: arguments
    local tag=$1; shift; i=$((i + 1))
    echo "----- $i $tag"
    env ALMOND_MMVF_ROWS=1 GGML_CUDA_GRAPH_RECAPTURE_MAX=16 GGML_CUDA_GRAPH_CAPTURE_MAX=128 \
        ./build-hip-fused/almond-engine "$@" > "$OUT/$i-$tag.log" 2>&1
    echo "(exit $?)"
    grep -E "^hy4: (against|ppl|perplexity|generated|prompt|MTP|placement|layers|Engram|--engram)|rror" "$OUT/$i-$tag.log"
}
for c in 2048 8192; do
    run "iq2ah-ppl$c" $A $STD -c $c --ppl "$DOC" --ppl-save "$OUT/iq2ah-$c.bin"
    run "q4m-ppl$c"   $B $STD -c $c --ppl "$DOC" --ppl-ref "$OUT/iq2ah-$c.bin"
done
for rep in 1 2; do
    for m in mtp nomtp; do
        x=; [ $m = mtp ] && x=--mtp
        run "iq2ah-$m-$rep" $A $STD $x -c 262144 --temp 0 -n 500 --prompt-ids @"$DOC"
        run "q4m-$m-$rep"   $B $STD $x -c 262144 --temp 0 -n 500 --prompt-ids @"$DOC"
    done
done
