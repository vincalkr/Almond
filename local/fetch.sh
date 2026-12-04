#!/usr/bin/env bash
# fetch.sh [ITEM ...] - what Almond can download, what is already in models/, and the download of the items chosen.
#
#   ./local/fetch.sh            the list with each item's state, then asks which to download (numbers or names)
#   ./local/fetch.sh glm glm-mtp   those items, no question
#   ./local/fetch.sh qwen qwen-mtp  Qwen3.8-Flash-Next and its draft block
#   ./local/fetch.sh qwen27-q8   the dense Qwen3.8-27B at Q8_0 (the quantization is chosen here: qwen27 or qwen27-q8)
#   ./local/fetch.sh hy4        Hy4-flash: the EXL3 3.0 bpw pack, Tencent's MTP block, the DFly2 drafter, the tokenizer
#   ./local/fetch.sh hy4-vision Hy4-flash's image encoder (mmproj BF16)
#   ./local/fetch.sh inkling inkling-dspark   Inkling 2 Mini UD-Q4_K_XL (Unsloth, one card) and its DSpark drafter
#   ./local/fetch.sh --list     the list only
#   ./local/fetch.sh --tsv      item, state, description and files, tab-separated (./almond models reads it)
#
# Every file goes to models/ with aria2c (CONN=4 connections, resumable); a file counts as present when its size is
# the Hugging Face API's.  DeepSeek's pack and its FP8 Engram rows keep their own scripts (fetch-rco-1017.sh,
# fetch-model.sh), which this one calls.  Env: CONN, HF_TOKEN, DRY_RUN=1 (print the plan, change nothing).
set -euo pipefail
export LC_ALL=C LANG=C
R=$(cd "$(dirname "$0")/.." && pwd)
M=$R/models
PY=${ALMOND_PY:-$R/.venv/bin/python}
CONN=${CONN:-4}
DRY_RUN=${DRY_RUN:-0}
TOKEN=${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token" 2>/dev/null || true)}
AUTH=(); [ -n "$TOKEN" ] && AUTH=(-H "Authorization: Bearer $TOKEN")

GLM_REPO=pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF
GLM_SRC_REPO=peasantsmith/GLM-5.3-Flash-Maya-GGUF
QWEN_REPO=ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF
QWEN_Q4_REPO=unsloth/Qwen3.8-Flash-Next-GGUF
QWEN_Q4_SHARDS=$(for i in 1 2 3 4; do echo "$M/qwen38-q4/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000$i-of-00004.gguf"; done)
Q4_REPO=unsloth/Qwen4-35B-A3B-GGUF
Q4D=$M/qwen4-35b
Q4_SHARDS=$(for i in 1 2; do echo "$Q4D/Qwen4-35B-A3B-UD-Q4_K_XL-0000$i-of-00002.gguf"; done)
Q4_Q8_SHARDS=$(for i in 1 2; do echo "$Q4D/Qwen4-35B-A3B-Q8_0-0000$i-of-00002.gguf"; done)
Q27_REPO=ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF
Q27_Q8_REPO=unsloth/Qwen3.8-27B-GGUF
Q27=$M/qwen38-27b
SN_REPO=sensenova/SenseNova-Loop-9B-GGUF
SN=$M/sensenova-loop-9b
SN_DF_REPO=sensenova/SenseNova-Loop-9B-DFlash2
DS_SHARDS=$(for i in 1 2 3 4; do echo "$M/rco-iq2xxs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-0000$i-of-00004.gguf"; done)
HY4_REPO=AngelSlim/Hy4-flash-GGUF
INK_REPO=ggml-org/Inkling-2-Mini-GGUF
INK_UD_REPO=unsloth/Inkling-2-Mini-GGUF
INK=$M/inkling2-mini
HY4_SHARDS=$(for i in 1 2; do echo "$M/hy4-iq2ah/Hy4-flash-IQ2_AH-0000$i-of-00002.gguf"; done)
HY4X_REPO=Xylolabs/Hy4-flash-GGUF
HY4X_SHARDS=$(for i in 1 2; do echo "$M/hy4-q4m-e4/Hy4-flash-Q4M-E4-0000$i-of-00002.gguf"; done)
HY4M_REPO=peasantsmith/Hy4-Flash-Maya-GGUF
HY4X3_SHARDS=$(for i in 1 2; do echo "$M/hy4-iq3m-e4/Hy4-flash-IQ3_M-E4-0000$i-of-00002.gguf"; done)
HY4E_REPO=0xBakeer/TandemLLM-Hy4-flash-EXL3-3.0
HY4E=$M/hy4-exl3-3.0

ITEMS=(deepseek deepseek-vision deepseek-engram-fp8 glm glm-mtp glm-vision qwen qwen-mtp qwen-vision
       qwen4 qwen4-mtp qwen4-vision qwen4-ngram-q8 qwen4-q8 qwen27 qwen27-q8 qwen27-vision sensenova sensenova-vision hy4 hy4-vision hy4-q4m-e4 hy4-iq3m-e4
       inkling inkling-q8 inkling-dspark inkling-vision whisper tts)
desc() {
    case $1 in
        deepseek)            echo "DeepSeek-V4.1-Flash-1017, GSQ-RCO IQ2_XXS pack + Engram IQ4_NL (ISTA-DASLab)   ~249 GB";;
        deepseek-vision)     echo "DeepSeek image encoder (built from the 1017 checkpoint's vision tower)          0.9 GB";;
        deepseek-engram-fp8) echo "DeepSeek Engram, the checkpoint's FP8 rows (optional; ~570 GB while extracting) 203 GB";;
        glm)                 echo "GLM-5.3-Flash GSQ-RCO 3.5bit (pfeifferj) + its pack                           137 GB";;
        glm-mtp)             echo "GLM MTP draft block (from an IQ2_S quant's shard 3, 20.5 GB download, kept 3.6 GB)";;
        glm-vision)          echo "GLM image encoder (mmproj F16 + vocab)                                               1.1 GB";;
        qwen)                echo "Qwen3.8-Flash-Next UD-Q4_K_XL (Unsloth Dynamic 3.1) + its pack: two cards      111 GB";;
        qwen-mtp)            echo "Qwen MTP draft block (the BF16 checkpoint's mtp.* tensors, 5.2 GB read, kept 0.8 GB)";;
        qwen-vision)         echo "Qwen image encoder (mmproj BF16)                                                     0.9 GB";;
        qwen4)               echo "Qwen4-35B-A3B UD-Q4_K_XL (Unsloth Dynamic), n-gram table IQ4_NL in shard 2       36.2 GB";;
        qwen4-mtp)           echo "Qwen4-35B-A3B MTP draft block (the BF16 checkpoint's mtp.* tensors, 1.7 GB read, kept 0.3 GB)";;
        qwen4-vision)        echo "Qwen4-35B-A3B image encoder (mmproj BF16)                                         0.9 GB";;
        qwen4-ngram-q8)      echo "Qwen4-35B-A3B n-gram table Q8_0 (Unsloth engram/), in place of the IQ4_NL one   21.8 GB";;
        qwen4-q8)            echo "Qwen4-35B-A3B Q8_0 (Unsloth): the KL reference for measurements, no configuration 60.0 GB";;
        qwen27)              echo "Qwen3.8-27B dense, GSQ-RCO IQ3_S + MTP block (ISTA-DASLab), one card           12.1 GB";;
        qwen27-q8)           echo "Qwen3.8-27B dense, Q8_0 + MTP block (unsloth), two cards                       29.0 GB";;
        qwen27-vision)       echo "Qwen3.8-27B image encoder (mmproj BF16)                                          0.9 GB";;
        sensenova)           echo "SenseNova-Loop-9B dense looped (32 layers, 56 runs), Q8_0 + MTP + DFlash2 drafter, one card  10.8 GB";;
        sensenova-vision)    echo "SenseNova-Loop-9B image encoder (mmproj F16) + a vocabulary-only GGUF for it        0.9 GB";;
        hy4-vision)          echo "Hy4-flash image encoder (mmproj BF16, AngelSlim)                                 1.0 GB";;
        hy4-iq3m-e4)         echo "Hy4-flash IQ3_M-E4 (Xylolabs): experts IQ3_M, Engram IQ4_NL; + MTP 7.5 GB         116 GB";;
        hy4-q4m-e4)          echo "Hy4-flash Q4M-E4 (Xylolabs): experts Q4_K/Q6_K, Engram IQ4_NL; + MTP 7.5 GB     142 GB";;
        hy4)                 echo "Hy4-flash EXL3 3.0 bpw, the whole model (0xBakeer) + MTP + DFly2 drafter         ~105 GB";;
        inkling)             echo "Inkling 2 Mini UD-Q4_K_XL (Unsloth Dynamic): one card                         17.6 GB";;
        inkling-q8)          echo "Inkling 2 Mini Q8_0 (ggml-org): the KL reference for measurements, no configuration 27.8 GB";;
        inkling-dspark)      echo "Inkling 2 Mini DSpark drafter Q8_0 (Unsloth): needed by inkling-1m               0.5 GB";;
        inkling-vision)      echo "Inkling 2 Mini image encoder (mmproj F32, Unsloth)                               1.3 GB";;
        whisper)             echo "Speech to text: whisper.cpp v1.9.6 (built for the CPU) + large-v3-turbo F16       1.6 GB";;
        tts)                 echo "Text to speech: Piper (piper-tts 1.8.0, own venv) + Italian voice paola medium   0.3 GB";;
    esac
}
files() {   # the files that make the item present
    case $1 in
        deepseek)            echo "$DS_SHARDS"; echo "$M/rco-iq2xxs/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf";;
        deepseek-vision)     echo "$M/vision-1017/DeepSeek-V4.1-Flash-1017-Vision.gguf";;
        deepseek-engram-fp8) echo "$M/engram-1017/layers1/engram-L1.safetensors"; echo "$M/engram-1017/layers14/engram-L14.safetensors";;
        glm)                 echo "$M/glm53-gsq-rco/GLM-5.3-Flash-GSQ-RCO-3.5bit.gguf"; echo "$M/glm53-gsq-rco/pack";;
        glm-mtp)             echo "$M/glm53-gsq-rco/GLM-5.3-Flash-NextN.gguf";;
        glm-vision)          echo "$M/glm53-vision/mmproj-GLM-5.3-Flash-F16.gguf"; echo "$M/glm53-vision/GLM-5.3-Flash-vocab.gguf";;
        qwen)                echo "$QWEN_Q4_SHARDS"; echo "$M/qwen38-q4-pack/native_experts.txt";;
        qwen-mtp)            echo "$M/qwen38-mtp/experts.bin"; echo "$M/qwen38-mtp/draft_vocab.bin";;
        qwen-vision)         echo "$M/qwen38-q4/mmproj-Qwen3.8-Flash-Next-BF16.gguf";;
        qwen4)               echo "$Q4_SHARDS"; echo "$M/qwen4-35b-pack/native_experts.txt";;
        qwen4-mtp)           echo "$M/qwen4-mtp/experts.bin"; echo "$M/qwen4-mtp/draft_vocab.bin";;
        qwen4-vision)        echo "$Q4D/mmproj-BF16.gguf"; echo "$Q4D/Qwen4-35B-A3B-vocab.gguf";;
        qwen4-ngram-q8)      echo "$Q4D/Qwen4-35B-A3B-engram-Q8_0.gguf";;
        qwen4-q8)            echo "$Q4_Q8_SHARDS";;
        qwen27)              echo "$Q27/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"; echo "$Q27/tokenizer";;
        qwen27-q8)           echo "$Q27/Qwen3.8-27B-Q8_0.gguf"; echo "$Q27/tokenizer";;
        qwen27-vision)       echo "$Q27/mmproj-Qwen3.8-27B-BF16.gguf";;
        sensenova)           echo "$SN/SenseNova-Loop-9B-Q8_0.gguf"; echo "$SN/tokenizer"; echo "$SN/SenseNova-Loop-9B-DFlash2-Q8_0.gguf";;
        sensenova-vision)    echo "$SN/mmproj-SenseNova-Loop-9B-F16.gguf"; echo "$SN/SenseNova-Loop-9B-vocab.gguf";;
        hy4-vision)          echo "$M/hy4-iq2ah/mmproj-Hy4-flash-bf16.gguf";;
        hy4-iq3m-e4)         echo "$HY4X3_SHARDS";;
        hy4-q4m-e4)          echo "$HY4X_SHARDS";;
        hy4)                 echo "$HY4E/model.safetensors.index.json"; echo "$HY4E/tokenizer/vocab.json"; echo "$M/hy4-mtp/Hy4-Flash-mtp-BF16.gguf"; echo "$M/hy4-dfly2/hy4-dfly2-bf16.gguf";;
        inkling)             echo "$INK/Inkling-2-Mini-UD-Q4_K_XL.gguf"; echo "$INK/tokenizer";;
        inkling-q8)          echo "$INK/Inkling-2-Mini-Q8_0.gguf";;
        inkling-dspark)      echo "$INK/unsloth/dspark-Inkling-2-Mini-Q8_0.gguf";;
        inkling-vision)      echo "$INK/mmproj-F32.gguf";;
        whisper)             echo "$M/whisper/ggml-large-v3-turbo.bin"; echo "$R/third_party/whisper.cpp/build/bin/whisper-cli";;
        tts)                 echo "$M/piper/it_IT-paola-medium.onnx"; echo "$R/third_party/piper-venv/bin/python";;
    esac
}
state() {   # present / partial / missing (by the files being there; sizes are checked at download)
    local n=0 have=0 f
    while read -r f; do n=$((n+1)); [ -e "$f" ] && [ -n "$(ls -A "$f" 2>/dev/null)" ] && have=$((have+1)); done < <(files "$1")
    if [ $have = $n ]; then echo present; elif [ $have = 0 ]; then echo missing; else echo partial; fi
}
size_of() {   # the API's size of REPO's PATH
    local d; d=$(dirname "$2"); [ "$d" = . ] && d=
    curl -sf "${AUTH[@]}" "https://huggingface.co/api/models/$1/tree/main${d:+/$d}" |
        python3 -c "import json,sys
for x in json.load(sys.stdin):
    if x['path']=='$2': print(x['size']); break"
}
get() {   # get REPO PATH DEST: aria2c, resumable, size-checked
    local want cur
    [ -L "$3" ] && [ -s "$3" ] && { echo "have   $(basename "$3") (a link)"; return; }
    want=$(size_of "$1" "$2"); [ -n "$want" ] || { echo "fetch: the API has no $1/$2" >&2; exit 1; }
    cur=$(stat -c%s "$3" 2>/dev/null || echo 0)
    if [ "$cur" = "$want" ]; then echo "have   $(basename "$3")"; return; fi
    echo "get    $1/$2 ($((want / 1000000)) MB, $CONN connections)"
    [ "$DRY_RUN" = 1 ] && return
    mkdir -p "$(dirname "$3")"
    aria2c -c -x"$CONN" -s"$CONN" -k4M --file-allocation=none --console-log-level=warn --summary-interval=60 \
           --retry-wait=5 -m8 ${TOKEN:+--header="Authorization: Bearer $TOKEN"} \
           -d "$(dirname "$3")" -o "$(basename "$3")" "https://huggingface.co/$1/resolve/main/$2?download=true"
    [ "$(stat -c%s "$3")" = "$want" ] || { echo "fetch: $3 is short - run it again to resume" >&2; exit 1; }
}
fetch() {
    echo "== $1"
    case $1 in
        deepseek)            DRY_RUN=$DRY_RUN VISION=0 CONN=$CONN "$R/local/fetch-rco-1017.sh";;
        deepseek-vision)     [ "$DRY_RUN" = 1 ] || { mkdir -p "$M/vision-1017"
                             "$PY" "$R/tools/v41/vision/make_vision_gguf.py" --out "$M/vision-1017/DeepSeek-V4.1-Flash-1017-Vision.gguf"; };;
        deepseek-engram-fp8) DRY_RUN=$DRY_RUN VISION=0 CONN=$CONN "$R/local/fetch-model.sh";;
        glm)                 get $GLM_REPO GLM-5.3-Flash-GSQ-RCO-3.5bit.gguf "$M/glm53-gsq-rco/GLM-5.3-Flash-GSQ-RCO-3.5bit.gguf"
                             [ "$DRY_RUN" = 1 ] || [ -n "$(ls -A "$M/glm53-gsq-rco/pack" 2>/dev/null)" ] ||
                                 sh "$R/local/glm-pack.sh";;
        glm-mtp)             [ -s "$M/glm53-gsq-rco/GLM-5.3-Flash-NextN.gguf" ] && { echo "have   GLM-5.3-Flash-NextN.gguf"; return; }
                             local src=$M/glm53-gsq-rco/src/GLM-5.3-Flash-Maya-M-IQ2_S-00003-of-00003.gguf
                             get $GLM_SRC_REPO Maya-M/$(basename "$src") "$src"
                             [ "$DRY_RUN" = 1 ] && return
                             GGUF_ARCH=glm5-next ALMOND_GGUF_PY="$R/third_party/llama.cpp/gguf-py" "$PY" "$R/local/glm-mtp-extract.py" \
                                 "$src" "$M/glm53-gsq-rco/GLM-5.3-Flash-NextN.gguf"
                             gio trash "$M/glm53-gsq-rco/src" && echo "the 20.5 GB source went to the trash";;
        glm-vision)          get $GLM_SRC_REPO vision/mmproj-GLM-5.3-Flash-F16.gguf "$M/glm53-vision/mmproj-GLM-5.3-Flash-F16.gguf"
                             get $GLM_SRC_REPO vision/GLM-5.3-Flash-vocab.gguf "$M/glm53-vision/GLM-5.3-Flash-vocab.gguf";;
        qwen)                for f in $QWEN_Q4_SHARDS; do get $QWEN_Q4_REPO UD-Q4_K_XL/$(basename "$f") "$f"; done
                             [ "$DRY_RUN" = 1 ] || [ -s "$M/qwen38-q4-pack/native_experts.txt" ] ||
                                 "$PY" "$R/tools/qwen/iq_pack.py" --gguf "$(echo "$QWEN_Q4_SHARDS" | head -1)" --out "$M/qwen38-q4-pack" --compat-bf16;;
        qwen4)               for f in $Q4_SHARDS; do get $Q4_REPO UD-Q4_K_XL/$(basename "$f") "$f"; done
                             [ "$DRY_RUN" = 1 ] || [ -s "$M/qwen4-35b-pack/native_experts.txt" ] ||
                                 "$PY" "$R/tools/qwen/iq_pack.py" --gguf "$(echo "$Q4_SHARDS" | head -1)" --out "$M/qwen4-35b-pack" --compat-bf16
                             # the expert profile local/qwen4-local.json starts from (STRP v1: every (layer, expert), expert-major, the
                             # engine's write_expert_profile format); the server refines it as it runs (--expert-profile-save)
                             [ "$DRY_RUN" = 1 ] || [ -s "$R/local/qwen4-expert-profile.bin" ] || "$PY" -c '
import struct, sys
L, E = 40, 256
pairs = [(l, e) for e in range(E) for l in range(L)]
rank = [0] * (L * E)
for r, (l, e) in enumerate(pairs): rank[l * E + e] = r
with open(sys.argv[1], "wb") as f:
    f.write(b"STRP" + struct.pack("<5I", 1, L, E, len(pairs), len(pairs)))
    for l, e in pairs: f.write(struct.pack("<2H", l, e))
    f.write(struct.pack("<%di" % len(rank), *rank))' "$R/local/qwen4-expert-profile.bin";;
        qwen4-mtp)           [ -s "$M/qwen4-mtp/experts.bin" ] && { echo "have   qwen4-mtp"; return; }
                             [ "$DRY_RUN" = 1 ] && { echo "get    Qwen/Qwen4-35B-A3B mtp.* tensors (1.7 GB of range reads)"; return; }
                             # as qwen-mtp: the checkpoint's 31 mtp.* tensors (SHA256-checked), Q2_0 experts, the engine's layout
                             "$PY" "$R/tools/qwen/mtp_fetch.py" fetch --model qwen4 --out "$M/qwen4-mtp-bf16"
                             "$PY" "$R/tools/qwen/mtp_pack.py" --src "$M/qwen4-mtp-bf16" --experts q2_0 --out "$M/qwen4-mtp-bf16/mtp-q2_0.gguf"
                             "$PY" "$R/tools/qwen/mtp_rt.py" --gguf "$M/qwen4-mtp-bf16/mtp-q2_0.gguf" --out "$M/qwen4-mtp"
                             cp "$R/tools/qwen/data/draft_vocab.bin" "$M/qwen4-mtp/draft_vocab.bin"
                             gio trash "$M/qwen4-mtp-bf16" && echo "the 1.7 GB of BF16 tensors went to the trash";;
        qwen4-vision)        get $Q4_REPO mmproj-BF16.gguf "$Q4D/mmproj-BF16.gguf"
                             # almond-vision's text side: shard 1's metadata without tensors, pre-tokenizer qwen35 (its llama.cpp
                             # predates "qwen4"); needs the model's shard 1 (the qwen4 item)
                             [ "$DRY_RUN" = 1 ] || [ -s "$Q4D/Qwen4-35B-A3B-vocab.gguf" ] ||
                                 "$PY" "$R/tools/qwen/vocab_gguf.py" "$(echo "$Q4_SHARDS" | head -1)" "$Q4D/Qwen4-35B-A3B-vocab.gguf";;
        qwen4-ngram-q8)      get $Q4_REPO engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file "$Q4D/Qwen4-35B-A3B-engram-Q8_0.gguf";;
        qwen4-q8)            for f in $Q4_Q8_SHARDS; do get $Q4_REPO Q8_0/$(basename "$f") "$f"; done;;
        qwen-mtp)            [ -s "$M/qwen38-mtp/experts.bin" ] && { echo "have   qwen38-mtp"; return; }
                             [ "$DRY_RUN" = 1 ] && { echo "get    Qwen/Qwen3.8-Flash-Next mtp.* tensors (5.2 GB of range reads)"; return; }
                             # the checkpoint's 31 mtp.* tensors (HTTP ranges of 28 shards, SHA256-checked), packed with
                             # Q2_0 experts, laid out for the engine, and the draft head's token subset beside them
                             "$PY" "$R/tools/qwen/mtp_fetch.py" fetch --out "$M/qwen38-mtp-bf16"
                             "$PY" "$R/tools/qwen/mtp_pack.py" --src "$M/qwen38-mtp-bf16" --experts q2_0 --out "$M/qwen38-mtp-bf16/mtp-q2_0.gguf"
                             "$PY" "$R/tools/qwen/mtp_rt.py" --gguf "$M/qwen38-mtp-bf16/mtp-q2_0.gguf" --out "$M/qwen38-mtp"
                             cp "$R/tools/qwen/data/draft_vocab.bin" "$M/qwen38-mtp/draft_vocab.bin"
                             gio trash "$M/qwen38-mtp-bf16" && echo "the 5.2 GB of BF16 tensors went to the trash";;
        qwen-vision)         get $QWEN_REPO mmproj-Qwen3.8-Flash-Next-BF16.gguf "$M/qwen38-q4/mmproj-Qwen3.8-Flash-Next-BF16.gguf";;
        qwen27)              get $Q27_REPO Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf "$Q27/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
                             tok27 "$Q27/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf";;
        qwen27-q8)           get $Q27_Q8_REPO Qwen3.8-27B-Q8_0.gguf "$Q27/Qwen3.8-27B-Q8_0.gguf"
                             tok27 "$Q27/Qwen3.8-27B-Q8_0.gguf";;
        qwen27-vision)       get $Q27_REPO mmproj-Qwen3.8-27B-BF16.gguf "$Q27/mmproj-Qwen3.8-27B-BF16.gguf";;
        sensenova)           get $SN_REPO SenseNova-Loop-9B-Q8_0.gguf "$SN/SenseNova-Loop-9B-Q8_0.gguf"
                             # the tokenizer and chat template, exported from the GGUF (the template is the official one)
                             [ "$DRY_RUN" = 1 ] || [ -s "$SN/tokenizer/vocab.json" ] ||
                                 PYTHONPATH="$R/tools/qwen" "$PY" "$R/tools/almond_tokenizer.py" --gguf "$SN/SenseNova-Loop-9B-Q8_0.gguf" --out "$SN"
                             [ -s "$SN/SenseNova-Loop-9B-DFlash2-Q8_0.gguf" ] && return   # the DFlash2 drafter, converted from sensenova's BF16
                             get $SN_DF_REPO config.json "$M/sensenova-loop-9b-dflash2-hf/config.json"
                             get $SN_DF_REPO model.safetensors "$M/sensenova-loop-9b-dflash2-hf/model.safetensors"
                             [ "$DRY_RUN" = 1 ] && return
                             # the same tensors and keys as llama.cpp's DFlash converter writes (checked byte for byte)
                             "$PY" "$R/tools/sensenova/dflash2_gguf.py" "$M/sensenova-loop-9b-dflash2-hf" "$SN/SenseNova-Loop-9B-DFlash2-Q8_0.gguf"
                             gio trash "$M/sensenova-loop-9b-dflash2-hf" && echo "the 1.9 GB of BF16 weights went to the trash";;
        sensenova-vision)    get $SN_REPO mmproj-SenseNova-Loop-9B-F16.gguf "$SN/mmproj-SenseNova-Loop-9B-F16.gguf"
                             # almond-vision reads the text model's vocabulary only, and llama.cpp does not know
                             # sensenova_loop: the same keys under qwen35, no tensors (needs the sensenova item first)
                             [ "$DRY_RUN" = 1 ] || [ -s "$SN/SenseNova-Loop-9B-vocab.gguf" ] ||
                                 "$PY" "$R/tools/qwen/vocab_gguf.py" "$SN/SenseNova-Loop-9B-Q8_0.gguf" "$SN/SenseNova-Loop-9B-vocab.gguf" qwen35;;
        hy4-vision)          get $HY4_REPO mmproj-Hy4-flash-bf16.gguf "$M/hy4-iq2ah/mmproj-Hy4-flash-bf16.gguf";;
        hy4-iq3m-e4)         for f in $HY4X3_SHARDS; do get $HY4X_REPO "$(basename "$f")" "$f"; done; hy4side "$(echo "$HY4X3_SHARDS" | head -1)";;   # + the MTP block, the tokenizer
        hy4-q4m-e4)          for f in $HY4X_SHARDS; do get $HY4X_REPO "$(basename "$f")" "$f"; done; hy4side "$(echo "$HY4X_SHARDS" | head -1)";;   # + the MTP block, the tokenizer
        hy4)                 # the whole model from the EXL3 pack (Almond builds the trunk from it, linears made Q8_0 at load,
                             # Engram from its rings), the tokenizer from the pack's own files (tools/hy4/pack_tokenizer.py),
                             # Tencent's MTP block (as peasantsmith publishes it); the DFly2 drafter from Tencent's last shard, converted
                             # (tools/hy4/dfly_convert.py), the shard then trashed
                             for f in config.json quantization_config.json model.safetensors.index.json tokenizer.json \
                                      tokenizer_config.json chat_template.jinja; do get $HY4E_REPO $f "$HY4E/$f"; done
                             for i in 1 2 3 4 5 6 7 8 9; do get $HY4E_REPO model-0000$i-of-00009.safetensors "$HY4E/model-0000$i-of-00009.safetensors"; done
                             get $HY4M_REPO mtp/Hy4-Flash-mtp-BF16.gguf_file "$M/hy4-mtp/Hy4-Flash-mtp-BF16.gguf"
                             [ "$DRY_RUN" = 1 ] || [ -s "$HY4E/tokenizer/vocab.json" ] ||
                                 "$PY" "$R/tools/hy4/pack_tokenizer.py" "$HY4E" "$HY4E"
                             [ "$DRY_RUN" = 1 ] || [ -s "$HY4E/hy4-vocab.gguf" ] ||   # the image encoder's text side (vocab only)
                                 "$PY" "$R/tools/hy4/vocab_gguf.py" "$M/hy4-mtp/Hy4-Flash-mtp-BF16.gguf" "$HY4E/tokenizer" "$HY4E/hy4-vocab.gguf"
                             [ -s "$M/hy4-dfly2/hy4-dfly2-bf16.gguf" ] || {
                                 get tencent/Hy4-flash model-00148-of-00148.safetensors "$M/hy4-dfly2/model-00148-of-00148.safetensors"
                                 [ "$DRY_RUN" = 1 ] && return
                                 PYTHONPATH="$R/third_party/llama.cpp/gguf-py" "$PY" "$R/tools/hy4/dfly_convert.py" \
                                     "$M/hy4-dfly2/model-00148-of-00148.safetensors" "$M/hy4-dfly2/hy4-dfly2-bf16.gguf" &&
                                     gio trash "$M/hy4-dfly2/model-00148-of-00148.safetensors"; };;
        inkling)             get $INK_UD_REPO Inkling-2-Mini-UD-Q4_K_XL.gguf "$INK/Inkling-2-Mini-UD-Q4_K_XL.gguf"
                             [ "$DRY_RUN" = 1 ] || [ -s "$INK/tokenizer/tokenizer.json" ] ||
                                 PYTHONPATH="$R/tools/qwen" "$PY" "$R/tools/almond_tokenizer.py" --gguf "$INK/Inkling-2-Mini-UD-Q4_K_XL.gguf" --out "$INK";;
        inkling-q8)          get $INK_REPO Inkling-2-Mini-Q8_0.gguf "$INK/Inkling-2-Mini-Q8_0.gguf";;
        inkling-dspark)      get $INK_UD_REPO dspark-Inkling-2-Mini-Q8_0.gguf "$INK/unsloth/dspark-Inkling-2-Mini-Q8_0.gguf";;
        inkling-vision)      get $INK_UD_REPO mmproj-F32.gguf "$INK/mmproj-F32.gguf";;
        whisper)             get ggerganov/whisper.cpp ggml-large-v3-turbo.bin "$M/whisper/ggml-large-v3-turbo.bin"
                             W=$R/third_party/whisper.cpp
                             [ "$DRY_RUN" = 1 ] || [ -x "$W/build/bin/whisper-cli" ] || {
                                 [ -d "$W" ] || git clone -q --depth 1 --branch v1.9.6 https://github.com/ggml-org/whisper.cpp "$W"
                                 cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
                                       -DWHISPER_BUILD_TESTS=OFF >/dev/null
                                 cmake --build "$W/build" -j"$(nproc)" --target whisper-cli; };;
        tts)                 for f in it_IT-paola-medium.onnx it_IT-paola-medium.onnx.json MODEL_CARD; do
                                 get rhasspy/piper-voices "it/it_IT/paola/medium/$f" "$M/piper/$f"; done
                             # piper-tts is GPL-3.0: its own environment, run as a program (serve/speech.py)
                             [ "$DRY_RUN" = 1 ] || [ -x "$R/third_party/piper-venv/bin/python" ] || {
                                 python3 -m venv "$R/third_party/piper-venv" &&
                                 "$R/third_party/piper-venv/bin/pip" install -q piper-tts==1.8.0; };;
        *) echo "fetch: no item '$1' (${ITEMS[*]})" >&2; exit 2;;
    esac
}
hy4side() {   # the quantizations without an MTP block: Tencent's block (layer 42, the 36 tensors of AngelSlim's IQ2_AH
              # byte for byte) as peasantsmith publishes it in the Maya repository, 7.5 GB; the tokenizer from $1
    get $HY4M_REPO mtp/Hy4-Flash-mtp-BF16.gguf_file "$M/hy4-mtp/Hy4-Flash-mtp-BF16.gguf"
    [ "$DRY_RUN" = 1 ] && return
    [ -s "$M/hy4-iq2ah/tokenizer/vocab.json" ] ||
        PYTHONPATH="$R/tools/qwen" "$PY" "$R/tools/almond_tokenizer.py" --gguf "$1" --out "$M/hy4-iq2ah"
}
tok27() {   # the 27B's tokenizer, exported from the GGUF; the chat template is the official one (unsloth's Q8_0
            # carries a copy that lacks a `| safe`), so the folder is the same whichever quantization it came from
    [ "$DRY_RUN" = 1 ] && return
    [ -s "$Q27/tokenizer/vocab.json" ] && return
    PYTHONPATH="$R/tools/qwen" "$PY" "$R/tools/almond_tokenizer.py" --gguf "$1" --out "$Q27"
    cp "$R/tools/qwen/data/qwen27_chat_template.jinja" "$Q27/tokenizer/chat_template.jinja"
}
# this machine: the cards with 16 GiB or more (an integrated GPU does not count), the RAM, the free disk
CARDS=$(rocm-smi --showmeminfo vram --json 2>/dev/null | python3 -c "import json,sys
try: d=json.load(sys.stdin)
except Exception: d={}
print(sum(1 for v in d.values() if int(v.get('VRAM Total Memory (B)',0)) >= 16*2**30))" 2>/dev/null || echo 0)
RAM_GB=$(awk '/MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo)
fit() {   # why an item does not fit this machine, or nothing
    local cards=1 ram=0
    case $1 in
        glm)                 cards=2; ram=100;;   # the layers over both cards, the experts in pinned RAM
        deepseek)            ram=100;;            # the 80 GiB pinned arena (README, Requirements: 128 GB class)
        qwen27-q8)           cards=2;;            # 29 GB of weights
        qwen)                cards=2; ram=100;;   # 63.5 GiB of experts, up to 56 GiB of them in RAM
        hy4-vision)          cards=2; ram=120;;
        hy4-iq3m-e4)         cards=2; ram=120;;
        hy4-q4m-e4)          cards=2; ram=120;;   # 98 GB of weights besides the 33 GiB IQ4_NL Engram table
        hy4)                 cards=2; ram=120;;   # the 52.3 GiB pinned expert arena
        inkling-q8)          cards=2;;
        qwen4-q8)            cards=2;;            # 60 GB of weights            # 27.8 GB of weights
    esac
    [ "$CARDS" -lt $cards ] && { echo "needs $cards cards of 24 GB"; return; }
    [ "$RAM_GB" -lt $ram ] && { echo "needs ~128 GB of RAM"; return; }
    return 0
}
show() {
    echo "This machine: $CARDS card(s) of 16 GB or more, $RAM_GB GB of RAM; free in $M: $(df -h --output=avail "$M/" | tail -1 | tr -d ' ')"
    echo "Models (the quantizations of a model are separate items: choose here; each has its own configuration):"
    local i=1 it st why
    for it in "${ITEMS[@]}"; do
        st=$(state "$it"); why=$(fit "$it")
        printf "  %2d) %-20s %-8s %s%s\n" $i "$it" "$st" "$(desc "$it")" "${why:+   [$why]}"
        i=$((i+1))
    done
    echo
    echo "Suggested for this machine:"
    if [ "$CARDS" -ge 2 ]; then
        echo "  Qwen3.8-27B: qwen27 (IQ3_S, one card, the fastest, 192K context) or qwen27-q8 (Q8_0, the closest to the"
        echo "               original weights, both cards, 256K)"
    elif [ "$CARDS" = 1 ]; then
        echo "  Qwen3.8-27B: qwen27 (IQ3_S, fits one card with its MTP block); qwen27-q8 needs two cards"
        echo "  GLM-5.3-Flash, Qwen3.8-Flash-Next, Hy4-flash and inkling-1m need two cards; DeepSeek and inkling run on one"
    else
        echo "  no 24 GB card found (rocm-smi): Almond needs at least one RX 7900 XT / XTX"
    fi
    [ "$RAM_GB" -lt 100 ] && echo "  with $RAM_GB GB of RAM: the dense Qwen3.8-27B; the MoE models want ~128 GB"
    return 0
}

[ "${1:-}" = --list ] && { show; exit 0; }
# --tsv: one line per item (item, state, description, its files separated by |) for ./almond models
[ "${1:-}" = --tsv ] && { for it in "${ITEMS[@]}"; do
    printf "%s\t%s\t%s\t%s\n" "$it" "$(state "$it")" "$(desc "$it" | sed 's/  */ /g')" "$(files "$it" | paste -sd'|')"; done; exit 0; }
if [ $# = 0 ]; then
    show
    echo
    read -r -p "Which to download? (numbers or names, separated by spaces; empty = none): " -a pick
    set -- "${pick[@]}"
    [ $# = 0 ] && { echo "nothing to do"; exit 0; }
fi
for p in "$@"; do
    [[ $p =~ ^[0-9]+$ ]] && { [ "$p" -ge 1 ] && [ "$p" -le ${#ITEMS[@]} ] || { echo "fetch: no item $p" >&2; exit 2; }; p=${ITEMS[$((p-1))]}; }
    fetch "$p"
done
echo; show
