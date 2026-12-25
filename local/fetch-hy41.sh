#!/usr/bin/env bash
# fetch-hy41.sh [DEST] - Download Xylolabs/Hy4.1-flash-EXL3-3.0bpw (9 shards + combined K=4 ngram_embedding.safetensors,
# ~96.18 GB / 89.6 GiB) and build its tokenizer/ directory.
#
#   DEST:          default models/hy41-exl3-3.0
#   WITH_VISION=1  also download Xylolabs/Hy4.1-flash-GGUF mmproj-Hy4.1-flash-BF16.gguf (0.97 GiB)
#
# Resumable (aria2c -c); every large file is checked against the SHA256 Hugging Face lists for it.
# Note: Xylolabs EXL3-3.0bpw does not ship MTP/DFly2.1; local/hy41-local.json reuses models/hy4-mtp/Hy4-Flash-mtp-BF16.gguf
# for the required --mtp-from shape/vocab metadata and runs without stale speculative drafting until DFly2.1 is converted.
# Env: CONN=4, DRY_RUN=0, WITH_VISION=0, HF_TOKEN.
set -euo pipefail
export LC_ALL=C LANG=C
HERE=$(cd "$(dirname "$0")/.." && pwd)
DEST=${1:-$HERE/models/hy41-exl3-3.0}
REPO=Xylolabs/Hy4.1-flash-EXL3-3.0bpw
VIS_REPO=Xylolabs/Hy4.1-flash-GGUF
BASE=https://huggingface.co/$REPO/resolve/main
CONN=${CONN:-4}
DRY_RUN=${DRY_RUN:-0}
WITH_VISION=${WITH_VISION:-0}
PY=${PY:-$HERE/.venv/bin/python}
[ -x "$PY" ] || PY=python3

if [ "$DRY_RUN" = 1 ]; then
    echo "get    $REPO model-0000{1..9}-of-00009.safetensors + ngram_embedding.safetensors + configs (~96.2 GB) into $DEST"
    [ "$WITH_VISION" = 1 ] && echo "get    $VIS_REPO mmproj-Hy4.1-flash-BF16.gguf (0.97 GiB) into $DEST"
    echo "tok    $DEST/tokenizer"
    exit 0
fi

mkdir -p "$DEST"
curl -sf "https://huggingface.co/api/models/$REPO/tree/main" | python3 -c '
import json, sys
dest, base = sys.argv[1], sys.argv[2]
fs = json.load(sys.stdin)
want_exact = {
    "chat_template.jinja", "config.json", "generation_config.json",
    "model.safetensors.index.json", "ngram_embedding.safetensors",
    "processor_config.json", "quantization_config.json",
    "tokenizer.json", "tokenizer_config.json",
}
picked = []
for f in fs:
    p = f.get("path", "")
    if f.get("type") != "file":
        continue
    if p in want_exact or (p.startswith("model-") and p.endswith(".safetensors")):
        picked.append(f)
if len(picked) < 10:
    sys.exit("error: expected at least 10 files from repo, got " + str(len(picked)))
with open(dest + "/urls.txt", "w") as u, open(dest + "/SHA256SUMS", "w") as s:
    for f in sorted(picked, key=lambda x: x["path"]):
        n = f["path"].split("/")[-1]
        u.write("%s/%s\n  out=%s\n" % (base, f["path"], n))
        oid = (f.get("lfs") or {}).get("oid")
        if oid:
            s.write("%s  %s\n" % (oid, n))
print(len(picked), "files selected")' "$DEST" "$BASE"

( cd "$DEST" && aria2c -c -x"$CONN" -s"$CONN" -j2 -k4M --file-allocation=none --console-log-level=warn \
    --summary-interval=30 -i urls.txt )
if [ -s "$DEST/SHA256SUMS" ]; then
    echo "checking SHA256..."
    ( cd "$DEST" && sha256sum -c SHA256SUMS )
fi

if [ "$WITH_VISION" = 1 ]; then
    aria2c -c -x"$CONN" -s"$CONN" -k4M --file-allocation=none --console-log-level=warn \
        -d "$DEST" -o mmproj-Hy4.1-flash-BF16.gguf \
        "https://huggingface.co/$VIS_REPO/resolve/main/mmproj-Hy4.1-flash-BF16.gguf"
fi

"$PY" "$HERE/tools/models/hy4/pack_tokenizer.py" "$DEST" "$DEST"
echo "done: $DEST (config: local/hy41-local.json)"
