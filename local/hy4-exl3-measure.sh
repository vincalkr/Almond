#!/usr/bin/env bash
# Hy4-flash: Almond's Maya-S (local/hy4-local.json) against the Strata EXL3 fork (nasone32/Strata-EXL3-fork, branch
# amd-exl3-community, strata-hy4) on 0xBakeer/TandemLLM-Hy4-flash-EXL3-3.0, alternated, cards 0 and 1, nothing else on them.
#   speed: through each server (local/hy4-exl3-bench.py): decode 512 greedy tokens on a code and a prose prompt with and
#          without the drafter (Almond: MTP; Strata: DFly2), prefill at ~8K and ~64K tokens of real text
#   quality: perplexity on the same ids, 2,048- and 8,192-token chunks, Almond's --ppl and the fork's HY4_PPL_CTX patch
#            (a local measurement patch, see docs/hy4/EXL3_STRATA.md), top-64 saved for a KL between the two
#   bash local/hy4-exl3-measure.sh STRATA_DIR ALMOND_DIR OUT
set -u
S=$1; A=$2; OUT=$3; HERE=$(cd "$(dirname "$0")" && pwd)
B="python3 $HERE/hy4-exl3-bench.py"
EXL3=$A/models/hy4-exl3-3.0
log() { echo "== $(date +%T) $*" | tee -a "$OUT/progress.log"; }
wait_up() { for _ in $(seq 1 400); do curl -sf "$1/v1/models" >/dev/null && return 0; kill -0 "$2" 2>/dev/null || return 1; sleep 3; done; return 1; }
stop() { kill "$1" 2>/dev/null; for _ in $(seq 1 60); do kill -0 "$1" 2>/dev/null || break; sleep 1; done
         for _ in $(seq 1 30); do pgrep -x almond-engine >/dev/null || pgrep -x strata-hy4 >/dev/null || return 0; sleep 1; done; }
maya() {   # tag config what...
    local tag=$1 cfg=$2; shift 2
    log "maya $tag"
    (cd "$A" && exec .venv/bin/python tools/hy4/serve/serve_hy4.py --engine almond --config "$cfg" --port 8150) > "$OUT/$tag-server.log" 2>&1 &
    local p=$!
    if wait_up http://127.0.0.1:8150 $p; then grep -E "layers per card|engram-place" "$OUT"/*engine*.log 2>/dev/null | tail -2 >> "$OUT/progress.log"
        free -g | sed -n 2p >> "$OUT/progress.log"; $B http://127.0.0.1:8150 "$tag" "$@" >> "$OUT/results.jsonl"
    else log "maya $tag did not come up"; fi
    stop $p
}
exl3() {   # tag "server flags" what...
    local tag=$1 fl=$2; shift 2
    log "exl3 $tag ($fl)"
    (cd "$S" && exec .venv/bin/python tools/serve_hy4.py --model-dir "$EXL3" --port 8085 --log "$OUT/$tag-engine.log" $fl) > "$OUT/$tag-server.log" 2>&1 &
    local p=$!
    if wait_up http://127.0.0.1:8085 $p; then free -g | sed -n 2p >> "$OUT/progress.log"; $B http://127.0.0.1:8085 "$tag" "$@" >> "$OUT/results.jsonl"
    else log "exl3 $tag did not come up"; fi
    stop $p
}
P2="--gpu 0 --peer 1"
for rep in 1 2; do
    maya "maya-mtp-$rep" "$OUT/hy4-mtp.json" decode prefill:8192
    exl3 "exl3-2gpu-dfly-$rep" "$P2" decode prefill:8192
    maya "maya-nomtp-$rep" "$OUT/hy4-nomtp.json" decode
    exl3 "exl3-2gpu-nodraft-$rep" "$P2 --no-draft" decode
done
maya "maya-mtp-long" "$OUT/hy4-mtp.json" prefill:65536
exl3 "exl3-2gpu-long" "$P2 --max-context 81920" prefill:65536
exl3 "exl3-1gpu-dfly" "--gpu 0" decode prefill:8192
exl3 "exl3-1gpu-nodraft" "--gpu 0 --no-draft" decode
log "speed done"
# perplexity
STD="--gpus 0,1 -t 12 --fused-hc --dense-q8 --reserve-mib 2000 --fused-proj --fused-indexer --gather-attn --kv-q8 --ubatch 1024 --prefetch-experts --engram-place auto"
for c in 2048 8192; do
    log "maya ppl $c"
    (cd "$A" && env ALMOND_MMVF_ROWS=1 GGML_CUDA_GRAPH_RECAPTURE_MAX=16 GGML_CUDA_GRAPH_CAPTURE_MAX=128 ./build-hip-fused/almond-engine \
        --hy4 -m models/hy4-maya-s/Hy4-Flash-Maya-S-IQ2_S-00001-of-00002.gguf $STD -c $c --ppl "$OUT/p16k.ids" \
        --ppl-save "$OUT/maya-$c.bin") > "$OUT/maya-ppl$c.log" 2>&1
    grep -E "^hy4: (ppl|chunk)" "$OUT/maya-ppl$c.log" | tail -1 >> "$OUT/progress.log"
    log "exl3 ppl $c"
    (cd "$S" && tr ',' ' ' < "$OUT/p16k.ids" | env HY4_PPL_CTX=$c HY4_PPL_SAVE="$OUT/exl3-$c.bin" ./build-hy4-exl3-hip/strata-hy4 "$EXL3" \
        --tokens - --gpu 0 --peer 1 --expert-cache auto --peer-cache auto --threads 16 --prefill-batch 2048 \
        --dump-logits /dev/null) > "$OUT/exl3-ppl$c.log" 2>&1
    grep -E "^ppl: " "$OUT/exl3-ppl$c.log" | tail -1 >> "$OUT/progress.log"
done
log "all done"
