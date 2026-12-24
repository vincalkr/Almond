#!/usr/bin/env bash
# fetch-ista-1214.sh [VARIANT] [DEST] - Download ISTA-DASLab's DeepSeek-V4.1-Flash-1214 GSQ-RCO backbone shards (1..5)
# and build the geometry overlay (local/ista-1214-<id>-meta/meta.gguf).
#
#   VARIANT: IQ1_M (default, 121.04 GB / 112.7 GiB) or IQ2_XXS (138.81 GB / 129.3 GiB)
#   DEST:    default models/ista-1214-iq1m or models/ista-1214-iq2xxs
#   WITH_ENGRAM=1  also download DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf (110.60 GB).
#                  Default 0: reuse models/unsloth-1214-ud-iq2xxs/...-00006-of-00006.gguf (Q5_K, same 1214 tables).
#
# Resumable (aria2c -c); every shard is checked against the SHA256 Hugging Face lists for it.
# Env: CONN=4, DRY_RUN=1, WITH_ENGRAM=0.
set -euo pipefail
export LC_ALL=C LANG=C
HERE=$(cd "$(dirname "$0")/.." && pwd)
VARIANT=${1:-IQ1_M}
case "$VARIANT" in
    IQ1_M)   ID=iq1m;    SIZE="121.04 GB" ;;
    IQ2_XXS) ID=iq2xxs;  SIZE="138.81 GB" ;;
    *) echo "error: VARIANT must be IQ1_M or IQ2_XXS (got $VARIANT)" >&2; exit 2 ;;
esac
DEST=${2:-$HERE/models/ista-1214-$ID}
REPO=ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
BASE=https://huggingface.co/$REPO/resolve/main
STEM=DeepSeek-V4.1-Flash-1214-GSQ-RCO-$VARIANT
META=$HERE/local/ista-1214-$ID-meta/meta.gguf
CONN=${CONN:-4}
DRY_RUN=${DRY_RUN:-0}
WITH_ENGRAM=${WITH_ENGRAM:-0}

if [ "$DRY_RUN" = 1 ]; then
    echo "get    $REPO $STEM-0000{1..5}-of-00005.gguf ($SIZE) into $DEST"
    [ "$WITH_ENGRAM" = 1 ] && echo "get    $REPO DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf (110.60 GB) into $DEST"
    echo "meta   $META"
    exit 0
fi

mkdir -p "$DEST"
curl -sf "https://huggingface.co/api/models/$REPO/tree/main" | python3 -c '
import json, sys
dest, base, stem, with_engram = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
fs = json.load(sys.stdin)
picked = []
for f in fs:
    p = f.get("path", "")
    if f.get("type") != "file":
        continue
    if p.startswith(stem + "-") and p.endswith(".gguf"):
        picked.append(f)
    elif with_engram and p == "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf":
        picked.append(f)
if len(picked) < 5:
    sys.exit("error: expected at least 5 shards for " + stem + ", got " + str(len(picked)))
with open(dest + "/urls.txt", "w") as u, open(dest + "/SHA256SUMS", "w") as s:
    for f in sorted(picked, key=lambda x: x["path"]):
        n = f["path"].split("/")[-1]
        u.write("%s/%s\n  out=%s\n" % (base, f["path"], n))
        s.write("%s  %s\n" % (f["lfs"]["oid"], n))
print(len(picked), "files selected")' "$DEST" "$BASE" "$STEM" "$WITH_ENGRAM"

( cd "$DEST" && aria2c -c -x"$CONN" -s"$CONN" -j2 -k4M --file-allocation=none --console-log-level=warn \
      --summary-interval=60 -i urls.txt )
( cd "$DEST" && sha256sum -c SHA256SUMS )

mkdir -p "$(dirname "$META")"
if [ ! -s "$META" ]; then
    if [ "$WITH_ENGRAM" = 1 ]; then
        python3 "$HERE/tools/models/ds41/ds41_pack_meta.py" \
            --pack "$DEST/$STEM-00001-of-00005.gguf" \
            --ref-keys "$HERE/local/rco-iq2xxs-meta/geometry-keys.json" \
            --out "$META"
    elif [ -s "$HERE/local/unsloth-1214-ud-iq2xxs-meta/meta.gguf" ]; then
        cp "$HERE/local/unsloth-1214-ud-iq2xxs-meta/meta.gguf" "$META"
        echo "reused 1214 geometry overlay -> $META"
    fi
fi
echo "ISTA-DASLab DeepSeek-V4.1-Flash-1214 ($VARIANT): ready in $DEST"
