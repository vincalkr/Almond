#!/usr/bin/env bash
# fetch-unsloth-1214.sh [DEST] - DeepSeek-V4.1-Flash-1214 as the engine runs it (since 2026-12-18):
#
#   DEST/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-0000{1..6}-of-00006.gguf   300.5 GB, Unsloth's UD-IQ2_XXS
#       (unsloth/DeepSeek-V4.1-Flash-1214-GGUF): routed experts IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / Q3_K, attention
#       Q6_K, shared experts Q8_0 / Q5_K, embeddings Q8_0, 165 GB without the Engram table; shard 1 metadata only,
#       shard 6 the Q5_K Engram table (135 GB), which --engram reads in place
#   DEST/tokenizer/        the server's tokenizer, from shard 1's metadata and the checkpoint's tokenizer.json
#                          (tools/models/ds41/gguf_tokenizer.py)
#   local/unsloth-1214-ud-iq2xxs-meta/meta.gguf   the geometry overlay (tools/models/ds41/ds41_pack_meta.py; in the repo,
#                          rebuilt here only when missing)
#
# The pack is in llama.cpp's upstream layout; the engine reads it through DS41_META with ALMOND_MMQ_IQ1S=1 and
# ALMOND_MMQ_Q3K=1 (docs/ds4/V41_EXACT_FAST.md, "DeepSeek-V4.1-Flash-1214").  The image encoder is a separate item
# (local/fetch.sh deepseek-vision); the pack carries the image routing bias.
#
# Resumable (aria2c -c); every shard is checked against the SHA256 Hugging Face lists for it.  Env: CONN=4, DRY_RUN=1.
set -euo pipefail
export LC_ALL=C LANG=C
HERE=$(cd "$(dirname "$0")/.." && pwd)
DEST=${1:-$HERE/models/unsloth-1214-ud-iq2xxs}
REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF
BASE=https://huggingface.co/$REPO/resolve/main
CONN=${CONN:-4}
DRY_RUN=${DRY_RUN:-0}
STEM=DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS
META=$HERE/local/unsloth-1214-ud-iq2xxs-meta/meta.gguf
PY=$HERE/.venv/bin/python
[ -x "$PY" ] || PY=python3
if [ "$DRY_RUN" = 1 ]; then
    echo "get    $REPO UD-IQ2_XXS/$STEM-0000{1..6}-of-00006.gguf (300.5 GB) into $DEST"
    exit 0
fi
mkdir -p "$DEST"
# the shard list and each shard's SHA256 from the Hub's tree API
curl -sf "https://huggingface.co/api/models/$REPO/tree/main/UD-IQ2_XXS" | python3 -c '
import json, sys
dest, base = sys.argv[1], sys.argv[2]
fs = json.load(sys.stdin)
with open(dest + "/urls.txt", "w") as u, open(dest + "/SHA256SUMS", "w") as s:
    for f in fs:
        n = f["path"].split("/")[-1]
        u.write("%s/%s\n  out=%s\n" % (base, f["path"], n))
        s.write("%s  %s\n" % (f["lfs"]["oid"], n))
print(len(fs), "files")' "$DEST" "$BASE"
( cd "$DEST" && aria2c -c -x"$CONN" -s"$CONN" -j2 -k4M --file-allocation=none --console-log-level=warn \
      --summary-interval=120 -i urls.txt )
( cd "$DEST" && sha256sum -c SHA256SUMS )
if [ ! -s "$DEST/tokenizer/vocab.json" ]; then
    T=$(mktemp -d)
    curl -sfL -o "$T/tokenizer.json" https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/tokenizer.json
    curl -sfL -o "$T/chat_template.jinja" \
        https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/resolve/main/chat_template.jinja
    "$PY" "$HERE/tools/models/ds41/gguf_tokenizer.py" "$DEST/$STEM-00001-of-00006.gguf" "$DEST/tokenizer" "$T/tokenizer.json" \
        "$T/chat_template.jinja"
    rm -rf "$T"
fi
mkdir -p "$(dirname "$META")"
[ -s "$META" ] || python3 "$HERE/tools/models/ds41/ds41_pack_meta.py" --pack "$DEST/$STEM-00001-of-00006.gguf" \
    --ref-keys "$HERE/local/rco-iq2xxs-meta/geometry-keys.json" --out "$META"
echo "DeepSeek-V4.1-Flash-1214 (Unsloth UD-IQ2_XXS): ready in $DEST"
