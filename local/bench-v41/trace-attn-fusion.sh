#!/usr/bin/env bash
# trace-attn-fusion.sh - phase 0 of docs/ds4/ATTN_FUSION_PLAN.md: a rocprofv3 kernel trace of the decode with the chat
# configuration's flags (ab-dense-levers.sh's E and R), forced on the reference streams, Promessi Sposi and the 17K
# prompt, 16 and 80 tokens each (the difference is 64 decode tokens, load and prompt cancelled).
# The chat server must be stopped.  Results in local/sweep-attn-trace/{sposi,huge17k}-{16,80}/.
cd "$(dirname "$0")/../.."
O=${OUT:-local/sweep-attn-trace}
if ss -ltn 2>/dev/null | grep -q ':8150 '; then echo "the chat server is running: stop it first (./stop.sh)" >&2; exit 3; fi
mkdir -p $O; cp -n local/sweep-rco-rq/ref-sposi.ids local/sweep-rco-rq/ref-huge17k.ids $O/
export DS41_META=${DS41_META-local/unsloth-1214-ud-iq2xxs-meta/meta.gguf}
R="--route-bias 0 --route-bias-file 0 --arena-adapt --vram-margin 0.5 --pf-b 0 --pcie 0 --peer-device 1"
E="ALMOND_NO_LARGEPAGES=1 ALMOND_PF_NO_DUMMY=1 ALMOND_VRAM_BG=1 ALMOND_DENSE_NOCONT=1 ALMOND_DENSE_ALIAS=1 ALMOND_DENSE_REQUANT=q6_K ALMOND_PRESTAGE_GIB=1.5 HIP_VISIBLE_DEVICES=0,1 ALMOND_PEER_GIB=22 ALMOND_PEER_ADAPT=1 ALMOND_PEER_ADAPT_INFLIGHT=8 ALMOND_PEER_ADAPT_WIN=16 ALMOND_PEER_DISJOINT=1 ALMOND_ARENA_EVICT_PEER=1 ALMOND_SUM_ZEROCOPY=1 ALMOND_HC_HEAD=1 ALMOND_ROUTER_FUSE=1 ALMOND_ELASTIC_COLS=1 ${EXTRA:-}"
for p in ${PROMPTS:-sposi huge17k}; do
    ctx=8192; [ $p = huge17k ] && ctx=24576
    for n in 16 80; do
        rm -rf $O/$p-$n
        env $E ALMOND_FORCE_IDS=$O/ref-$p.ids bash tools/ds4/memguard.sh 110 82 -- \
            /opt/rocm/core-10.2/bin/rocprofv3 --kernel-trace --output-format csv -d $O/$p-$n -o run -- \
            ./build-hip-fused/almond-engine -m models/unsloth-1214-ud-iq2xxs/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf \
            --ids-file local/prompts/$p.i32 -n $n --temp 0 --backend cuda --experts gpu --arena-gib 80 --ctx $ctx --kv-q8 \
            --threads 12 --rank local/rank-1214.bin --engram models/unsloth-1214-ud-iq2xxs/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf \
            --arena-skip-vram $R > $O/$p-$n.out 2>&1
        echo "$p $n: $(grep '^decode:' $O/$p-$n.out | tail -1 | cut -c1-90)"
    done
done
echo TRACEDONE
