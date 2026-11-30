#!/usr/bin/env bash
# Hy4-flash: Xylolabs' Q8_0 (models/hy4-q8, 229 GB, more than RAM + VRAM) as the quality reference.
#   1. Q8_0 perplexity on the ids of local/hy4-exl3-measure.sh, 2,048- and 8,192-token chunks, top-64 saved
#      (no --prefetch-experts: it would pin every expert page; the Engram table from the SSD; RAMEXP GiB of the experts
#      the cards do not hold read into RAM with O_DIRECT (--ram-experts-gib), the rest through the file mapping)
#   2. Maya-S against it with --ppl-ref (exact: Maya-S's full logits)
#   3. EXL3 against it from the top-64 files saved by the EXL3 runs (local/hy4-topk-kl.py; approximate)
#   bash local/hy4-q8-ref.sh ALMOND_DIR OUT          (OUT holds p16k.ids and exl3-*.bin)
#   ENGINE=path/to/almond-engine (default ALMOND_DIR's), RAMEXP=GiB of Q8_0 experts read into RAM with O_DIRECT (88)
set -u
A=$1; OUT=$2; ENGINE=${ENGINE:-$A/build-hip-fused/almond-engine}; RAMEXP=${RAMEXP:-88}; HERE=$(cd "$(dirname "$0")" && pwd)
if pgrep -x almond-engine >/dev/null || pgrep -x strata-hy4 >/dev/null; then echo "an engine is running"; exit 1; fi
BASE="--gpus 0,1 -t 12 --fused-hc --dense-q8 --reserve-mib 2000 --fused-proj --fused-indexer --gather-attn --kv-q8 --ubatch 1024"
run() { local tag=$1; shift; echo "== $(date +%T) $tag"
    (cd "$A" && env ALMOND_MMVF_ROWS=1 GGML_CUDA_GRAPH_RECAPTURE_MAX=16 GGML_CUDA_GRAPH_CAPTURE_MAX=128 \
        "$ENGINE" --hy4 "$@") > "$OUT/$tag.log" 2>&1
    echo "(exit $?)"; grep -E "^hy4: (against|ppl|layers|--engram)|rror" "$OUT/$tag.log"; free -g | sed -n 2p; }
for c in 2048 8192; do
    run "q8-ppl$c" -m models/hy4-q8/Hy4-flash-Q8_0-00001-of-00002.gguf $BASE --engram-place ssd --ram-experts-gib $RAMEXP --expert-readahead-gib ${RA:-4} -c $c \
        --ppl "$OUT/p16k.ids" --ppl-save "$OUT/q8-$c.bin"
    [ -s "$OUT/q8-$c.bin" ] || { echo "the Q8_0 run did not finish"; exit 1; }
    run "maya-vs-q8-$c" -m models/hy4-maya-s/Hy4-Flash-Maya-S-IQ2_S-00001-of-00002.gguf $BASE --prefetch-experts \
        --engram-place auto -c $c --ppl "$OUT/p16k.ids" --ppl-ref "$OUT/q8-$c.bin"
    echo "== EXL3 against Q8_0, $c"; python3 "$HERE/hy4-topk-kl.py" "$OUT/q8-$c.bin" "$OUT/exl3-$c.bin"
    echo "== Maya-S against Q8_0 from its saved top-64, $c (the same approximation as EXL3's)"
    python3 "$HERE/hy4-topk-kl.py" "$OUT/q8-$c.bin" "$OUT/maya-$c.bin"
done
