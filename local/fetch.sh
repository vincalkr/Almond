#!/usr/bin/env bash
# fetch.sh [ITEM ...] - what Almond can download, what is already in models/, and the download of the items chosen.
#
#   ./local/fetch.sh            the list with each item's state, then asks which to download (numbers or names)
#   ./local/fetch.sh glm glm-mtp   those items, no question
#   ./local/fetch.sh qwen qwen-mtp  Qwen3.8-Flash-Next and its draft block
#   ./local/fetch.sh qwen27-q8   the dense Qwen3.8-27B at Q8_0 (the quantization is chosen here: qwen27 or qwen27-q8)
#   ./local/fetch.sh qwen4-abliterated  Qwen4-35B-A3B abliterated (SC117) at UD-Q4_K_XL + its pack
#   ./local/fetch.sh hy4        Hy4.1-flash: EXL3 3.0 bpw (Xylolabs), DFly2.1 drafter, metadata GGUF, tokenizer
#   ./local/fetch.sh hy4-vision Hy4.1-flash's image encoder (mmproj BF16, Xylolabs)
#   ./local/fetch.sh glimmer    Muse Glimmer 1.5 UD-Q4_K_XL + DFlash2 drafter + tokenizer (one card)
#   ./local/fetch.sh mistral    Mistral 5 Nano UD-Q4_K_XL + tokenizer (two cards; add mistral-mtp mistral-vision)
#   ./local/fetch.sh --list     the list only
#   ./local/fetch.sh --tsv      item, state, description and files, tab-separated (./almond models reads it)
#
# Every file goes to models/ with aria2c (CONN=4 connections, resumable); a file counts as present when its size is
# the Hugging Face API's.  DeepSeek's pack keeps its own script (fetch-unsloth-1214.sh), which this
# one calls.  Env: CONN, HF_TOKEN, DRY_RUN=1 (print the plan, change nothing).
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
# Qwen4: Unsloth's Q8_0 alone (the UD-Q4_K_XL configuration was removed on 2026-12-14)
Q4_Q8_SHARDS=$(for i in 1 2; do echo "$Q4D/Qwen4-35B-A3B-Q8_0-0000$i-of-00002.gguf"; done)
# Qwen4 abliterated: SC117's UD-Q4_K_XL, a tensor transplant over Unsloth's UD (78 L8-L33 write projections
# changed, the rest byte-identical); its shard 1 carries the official 2026-12-07 MTP blk.40.* tensors (the same
# weights models/qwen4-mtp holds), and mmproj/tokenizer are upstream's, so qwen4-mtp and qwen4-vision serve it too
Q4AB_REPO=SC117/Qwen4-35B-A3B-abliterated-UD-GGUF
Q4AB_D=$M/qwen4-35b-abl
Q4AB_SHARDS=$(for i in 1 2; do echo "$Q4AB_D/UD-Q4_K_XL/Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-0000$i-of-00002.gguf"; done)
Q27_REPO=ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF
Q27_Q8_REPO=unsloth/Qwen3.8-27B-GGUF
Q27=$M/qwen38-27b
DS_SHARDS=$(for i in 1 2 3 4 5 6; do echo "$M/unsloth-1214-ud-iq2xxs/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-0000$i-of-00006.gguf"; done; echo "$M/unsloth-1214-ud-iq2xxs/tokenizer")
HY4_VIS_REPO=Xylolabs/Hy4.1-flash-GGUF
HY4M_REPO=peasantsmith/Hy4-Flash-Maya-GGUF
HY4E_REPO=Xylolabs/Hy4.1-flash-EXL3-3.0bpw
HY4E=$M/hy41-exl3-3.0
GLIMMER_REPO=unsloth/Muse-Glimmer-1.5-30B-GGUF
GLIMMER_D=$M/muse-glimmer-1.5
MISTRAL_REPO=unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF
MISTRAL_D=$M/mistral-5-nano
MISTRAL_Q4_D=$M/mistral-5-nano-q4/UD-Q4_K_XL
MISTRAL_Q4_SHARDS=$(for i in 1 2; do echo "$MISTRAL_Q4_D/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-0000$i-of-00002.gguf"; done)
MISTRAL_FLASH_REPO=antirez/mistral-5-flash-gguf
MISTRAL_FLASH_D=$M/mistral-5-flash-iq2

ITEMS=(deepseek deepseek-vision glm glm-mtp glm-vision qwen qwen-mtp qwen-vision
       qwen4-q8 qwen4-abliterated qwen4-mtp qwen4-vision qwen27 qwen27-q8 qwen27-vision hy4 hy4-vision
       glimmer glimmer-q8 glimmer-vision mistral mistral-mtp mistral-vision mistral-flash
       gui-agent whisper tts voxtral embedding)
desc() {
    case $1 in
        deepseek)            echo "DeepSeek-V4.1-Flash-1214, UD-IQ2_XXS + Engram Q5_K (Unsloth)                    301 GB";;
        deepseek-vision)     echo "DeepSeek image encoder (built from the 1214 checkpoint's vision tower)          0.9 GB";;
        glm)                 echo "GLM-5.3-Flash GSQ-RCO 3.5bit (pfeifferj) + its pack                           137 GB";;
        glm-mtp)             echo "GLM MTP draft block (from an IQ2_S quant's shard 3, 20.5 GB download, kept 3.6 GB)";;
        glm-vision)          echo "GLM image encoder (mmproj F16 + vocab)                                               1.1 GB";;
        qwen)                echo "Qwen3.8-Flash-Next UD-Q4_K_XL (Unsloth Dynamic 3.1) + its pack: two cards      111 GB";;
        qwen-mtp)            echo "Qwen MTP draft block (the BF16 checkpoint's mtp.* tensors, 5.2 GB read, kept 0.8 GB)";;
        qwen-vision)         echo "Qwen image encoder (mmproj BF16)                                                     0.9 GB";;
        qwen4-mtp)           echo "Qwen4-35B-A3B MTP draft block (the BF16 checkpoint's mtp.* tensors, 1.7 GB read, kept 0.3 GB)";;
        qwen4-vision)        echo "Qwen4-35B-A3B image encoder (mmproj BF16)                                         0.9 GB";;
        qwen4-q8)            echo "Qwen4-35B-A3B Q8_0 (Unsloth) + its pack, card 0 and RAM                          60.0 GB";;
        qwen4-abliterated)   echo "Qwen4-35B-A3B abliterated UD-Q4_K_XL (SC117) + its pack, card 0 and RAM           36.2 GB";;
        qwen27)              echo "Qwen3.8-27B dense, GSQ-RCO IQ3_S + MTP block (ISTA-DASLab), one card           12.1 GB";;
        qwen27-q8)           echo "Qwen3.8-27B dense, Q8_0 + MTP block (unsloth), two cards                       29.0 GB";;
        qwen27-vision)       echo "Qwen3.8-27B image encoder (mmproj BF16)                                          0.9 GB";;
        hy4-vision)          echo "Hy4.1-flash image encoder (mmproj BF16, Xylolabs)                               1.0 GB";;
        hy4)                 echo "Hy4.1-flash EXL3 3.0 bpw (Xylolabs) + DFly2.1 drafter + metadata GGUF           ~105 GB";;
        glimmer)             echo "Muse Glimmer 1.5 30B UD-Q4_K_XL + DFlash2 Q4_K_M (Unsloth), one card            17.6 GB";;
        glimmer-q8)          echo "Muse Glimmer 1.5 30B Q8_0 + DFlash2 Q8_0 (Unsloth), two cards                   32.6 GB";;
        glimmer-vision)      echo "Muse Glimmer 1.5 image encoder (mmproj Q8_0, Unsloth)                            2.1 GB";;
        mistral)             echo "Mistral 5 Nano 95B-A7B UD-Q4_K_XL (Unsloth), two cards + RAM                    53.4 GB";;
        mistral-mtp)         echo "Mistral 5 Nano MTP draft block (Q8_0, Unsloth)                                   3.5 GB";;
        mistral-vision)      echo "Mistral 5 Nano image encoder (mmproj BF16, Unsloth; runs on CPU)                 3.4 GB";;
        mistral-flash)       echo "Mistral 5 Flash 422B-A24B IQ2_XXS + MTP + mmproj (antirez), two cards + RAM     126 GB";;
        gui-agent)           echo "GUI sub-agent: MAI-UI-8B Q4_K_M (GPU 1) + MAI-UI-2B Q4_K_M (CPU fallback)           7.3 GB";;
        whisper)             echo "Speech to text: whisper.cpp v1.9.6 (built for the CPU) + large-v3-turbo F16       1.6 GB";;
        embedding)           echo "Search by meaning: EmbeddingGemma 2 Q8_0 + its picture/sound encoder, on the CPU  0.9 GB";;
        tts)                 echo "Text to speech: Piper (piper-tts 1.8.0, own venv) + voices it paola, en alba       0.3 GB";;
        voxtral)             echo "Text to speech on the GPU: Voxtral 4B TTS Q8_0 (CC BY-NC) + CrispASR, Piper behind it   4.7 GB";;
    esac
}
files() {   # the files that make the item present
    case $1 in
        deepseek)            echo "$DS_SHARDS";;
        deepseek-vision)     echo "$M/vision-1214/DeepSeek-V4.1-Flash-1214-Vision.gguf";;
        glm)                 echo "$M/glm53-gsq-rco/GLM-5.3-Flash-GSQ-RCO-3.5bit.gguf"; echo "$M/glm53-gsq-rco/pack";;
        glm-mtp)             echo "$M/glm53-gsq-rco/GLM-5.3-Flash-NextN.gguf";;
        glm-vision)          echo "$M/glm53-vision/mmproj-GLM-5.3-Flash-F16.gguf"; echo "$M/glm53-vision/GLM-5.3-Flash-vocab.gguf";;
        qwen)                echo "$QWEN_Q4_SHARDS"; echo "$M/qwen38-q4-pack/native_experts.txt";;
        qwen-mtp)            echo "$M/qwen38-mtp/experts.bin"; echo "$M/qwen38-mtp/draft_vocab.bin";;
        qwen-vision)         echo "$M/qwen38-q4/mmproj-Qwen3.8-Flash-Next-BF16.gguf";;
        qwen4-mtp)           echo "$M/qwen4-mtp/experts.bin"; echo "$M/qwen4-mtp/draft_vocab.bin";;
        qwen4-vision)        echo "$Q4D/mmproj-BF16.gguf"; echo "$Q4D/Qwen4-35B-A3B-vocab.gguf";;
        qwen4-q8)            echo "$Q4_Q8_SHARDS"; echo "$M/qwen4-35b-q8-pack/index.txt";;
        qwen4-abliterated)   echo "$Q4AB_SHARDS"; echo "$M/qwen4-35b-abl-pack/native_experts.txt";;
        qwen27)              echo "$Q27/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"; echo "$Q27/tokenizer";;
        qwen27-q8)           echo "$Q27/Qwen3.8-27B-Q8_0.gguf"; echo "$Q27/tokenizer";;
        qwen27-vision)       echo "$Q27/mmproj-Qwen3.8-27B-BF16.gguf";;
        hy4-vision)          echo "$HY4E/mmproj-Hy4.1-flash-BF16.gguf";;
        hy4)                 for i in 1 2 3 4 5 6 7 8 9; do echo "$HY4E/model-0000$i-of-00009.safetensors"; done; echo "$HY4E/ngram_embedding.safetensors"; echo "$HY4E/model.safetensors.index.json"; echo "$HY4E/tokenizer/vocab.json"; echo "$HY4E/hy41-vocab.gguf"; echo "$M/hy41-dfly2/hy41-dfly2-bf16.gguf";;
        glimmer)             echo "$GLIMMER_D/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"; echo "$GLIMMER_D/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"; echo "$GLIMMER_D/tokenizer";;
        glimmer-q8)          echo "$GLIMMER_D/Muse-Glimmer-1.5-30B-Q8_0.gguf"; echo "$GLIMMER_D/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"; echo "$GLIMMER_D/tokenizer";;
        glimmer-vision)      echo "$GLIMMER_D/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf";;
        mistral)             echo "$MISTRAL_Q4_SHARDS"; echo "$MISTRAL_D/tokenizer";;
        mistral-mtp)         echo "$MISTRAL_D/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf";;
        mistral-vision)      echo "$MISTRAL_D/mmproj-BF16.gguf";;
        mistral-flash)       echo "$MISTRAL_FLASH_D/NemoChonk-Flash-422B-A24B-Preview-IQ2_XXS.gguf"; echo "$MISTRAL_FLASH_D/mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf"; echo "$MISTRAL_FLASH_D/tokenizer";;
        gui-agent)           echo "$M/gui-agent/MAI-UI-8B.Q4_K_M.gguf"; echo "$M/gui-agent/MAI-UI-8B.mmproj-Q8_0.gguf"; echo "$M/gui-agent/MAI-UI-2B.Q4_K_M.gguf"; echo "$M/gui-agent/MAI-UI-2B.mmproj-Q8_0.gguf";;
        whisper)             echo "$M/whisper/ggml-large-v3-turbo.bin"; echo "$R/third_party/whisper.cpp/build/bin/whisper-cli";;
        embedding)           echo "$M/embedding/embeddinggemma-2-Q8_0.gguf"; echo "$M/embedding/mmproj-embeddinggemma-2-Q8_0.gguf";;
        tts)                 echo "$M/piper/it_IT-paola-medium.onnx"; echo "$M/piper/en_GB-alba-medium.onnx"; echo "$R/third_party/piper-venv/bin/python";;
        voxtral)             echo "$M/voxtral/voxtral-4b-tts-q8_0.gguf"; echo "$R/third_party/crispasr/build-hip/bin/crispasr";;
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
voice_conf() {   # local/voice.json: Voxtral's Italian and English voices, read by ./almond (tools/cli/launch.py)
    local it=it_male en=neutral_male v
    if [ -t 0 ]; then
        echo "Voxtral's voices: it_male it_female neutral_male neutral_female casual_male casual_female cheerful_female"
        echo "  (and fr_ es_ de_ pt_ nl_ hi_ male/female, ar_male)"
        read -r -p "  Italian voice (empty = $it): " v; [ -n "$v" ] && it=$v
        read -r -p "  English voice (empty = $en): " v; [ -n "$v" ] && en=$v
    fi
    printf '{"engine": "voxtral", "voices": {"it": "%s", "en": "%s"}}\n' "$it" "$en" > "$R/local/voice.json"
    echo "local/voice.json: Italian $it, English $en (edit it or run local/fetch.sh voxtral again to change them)"
}
fetch() {
    echo "== $1"
    case $1 in
        deepseek)            DRY_RUN=$DRY_RUN CONN=$CONN "$R/local/fetch-unsloth-1214.sh";;
        deepseek-vision)     [ "$DRY_RUN" = 1 ] || { mkdir -p "$M/vision-1214"
                             "$PY" "$R/tools/models/ds41/vision/make_vision_gguf.py" --checkpoint 1214 --out "$M/vision-1214/DeepSeek-V4.1-Flash-1214-Vision.gguf"; };;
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
                                 "$PY" "$R/tools/models/qwen/iq_pack.py" --gguf "$(echo "$QWEN_Q4_SHARDS" | head -1)" --out "$M/qwen38-q4-pack" --compat-bf16;;
        qwen4-mtp)           [ -s "$M/qwen4-mtp/experts.bin" ] && { echo "have   qwen4-mtp"; return; }
                             [ "$DRY_RUN" = 1 ] && { echo "get    Qwen/Qwen4-35B-A3B mtp.* tensors (1.7 GB of range reads)"; return; }
                             # as qwen-mtp: the checkpoint's 31 mtp.* tensors (SHA256-checked), Q2_0 experts, the engine's layout
                             "$PY" "$R/tools/models/qwen/mtp_fetch.py" fetch --model qwen4 --out "$M/qwen4-mtp-bf16"
                             "$PY" "$R/tools/models/qwen/mtp_pack.py" --src "$M/qwen4-mtp-bf16" --experts q2_0 --out "$M/qwen4-mtp-bf16/mtp-q2_0.gguf"
                             "$PY" "$R/tools/models/qwen/mtp_rt.py" --gguf "$M/qwen4-mtp-bf16/mtp-q2_0.gguf" --out "$M/qwen4-mtp"
                             cp "$R/tools/models/qwen/data/draft_vocab.bin" "$M/qwen4-mtp/draft_vocab.bin"
                             gio trash "$M/qwen4-mtp-bf16" && echo "the 1.7 GB of BF16 tensors went to the trash";;
        qwen4-vision)        get $Q4_REPO mmproj-BF16.gguf "$Q4D/mmproj-BF16.gguf"
                             # almond-vision's text side: shard 1's metadata without tensors, pre-tokenizer qwen35 (its llama.cpp
                             # predates "qwen4"); uses shard 1 of qwen4-q8, or qwen4-abliterated when qwen4-q8 is absent
                             local vsrc=$(echo "$Q4_Q8_SHARDS" | head -1)
                             [ -s "$vsrc" ] || vsrc=$(echo "$Q4AB_SHARDS" | head -1)
                             [ "$DRY_RUN" = 1 ] || [ -s "$Q4D/Qwen4-35B-A3B-vocab.gguf" ] ||
                                 "$PY" "$R/tools/common/vocab_gguf.py" "$vsrc" "$Q4D/Qwen4-35B-A3B-vocab.gguf";;
        qwen4-q8)            for f in $Q4_Q8_SHARDS; do get $Q4_REPO Q8_0/$(basename "$f") "$f"; done
                             # local/qwen4-q8-local.json reads the pack made from it; the n-gram table stays in shard 2
                             [ "$DRY_RUN" = 1 ] || [ -s "$M/qwen4-35b-q8-pack/index.txt" ] ||
                                 "$PY" "$R/tools/models/qwen/iq_pack.py" --gguf "$Q4D/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" \
                                     --out "$M/qwen4-35b-q8-pack" --compat-bf16
                             # the expert profile local/qwen4-q8-local.json starts from (STRP v1: every (layer, expert), expert-major, the
                             # engine's write_expert_profile format); the server refines it as it runs (--expert-profile-save)
                             [ "$DRY_RUN" = 1 ] || [ -s "$R/local/qwen4-q8-expert-profile.bin" ] || "$PY" -c '
import struct, sys
L, E = 40, 256
pairs = [(l, e) for e in range(E) for l in range(L)]
rank = [0] * (L * E)
for r, (l, e) in enumerate(pairs): rank[l * E + e] = r
with open(sys.argv[1], "wb") as f:
    f.write(b"STRP" + struct.pack("<5I", 1, L, E, len(pairs), len(pairs)))
    for l, e in pairs: f.write(struct.pack("<2H", l, e))
    f.write(struct.pack("<%di" % len(rank), *rank))' "$R/local/qwen4-q8-expert-profile.bin";;
        qwen4-abliterated)   for f in $Q4AB_SHARDS; do get $Q4AB_REPO UD-Q4_K_XL/$(basename "$f") "$f"; done
                             # local/qwen4-abliterated-local.json reads the pack made from it, as qwen4-q8 does; the
                             # MTP block stays the engine's own (models/qwen4-mtp: the official 2026-12-07 weights
                             # SC117 grafts into shard 1) and the vision encoder is upstream's (qwen4-vision)
                             # native_experts.txt is iq_pack's completion marker (written last): a pack stopped
                             # part-way is rebuilt, never taken as done by its index.txt alone
                             [ "$DRY_RUN" = 1 ] || [ -s "$M/qwen4-35b-abl-pack/native_experts.txt" ] ||
                                 "$PY" "$R/tools/models/qwen/iq_pack.py" --gguf "$(echo "$Q4AB_SHARDS" | head -1)" \
                                     --out "$M/qwen4-35b-abl-pack" --compat-bf16
                             # the expert profile local/qwen4-abliterated-local.json starts from (same layout as
                             # qwen4-q8's: STRP v1, every (layer, expert), expert-major); the server refines it as it runs
                             [ "$DRY_RUN" = 1 ] || [ -s "$R/local/qwen4-abl-expert-profile.bin" ] || "$PY" -c '
import struct, sys
L, E = 40, 256
pairs = [(l, e) for e in range(E) for l in range(L)]
rank = [0] * (L * E)
for r, (l, e) in enumerate(pairs): rank[l * E + e] = r
with open(sys.argv[1], "wb") as f:
    f.write(b"STRP" + struct.pack("<5I", 1, L, E, len(pairs), len(pairs)))
    for l, e in pairs: f.write(struct.pack("<2H", l, e))
    f.write(struct.pack("<%di" % len(rank), *rank))' "$R/local/qwen4-abl-expert-profile.bin"
                             # local/qwen4-abliterated-local.json requires both qwen4-mtp and qwen4-vision
                             fetch qwen4-mtp
                             fetch qwen4-vision;;
        qwen-mtp)            [ -s "$M/qwen38-mtp/experts.bin" ] && { echo "have   qwen38-mtp"; return; }
                             [ "$DRY_RUN" = 1 ] && { echo "get    Qwen/Qwen3.8-Flash-Next mtp.* tensors (5.2 GB of range reads)"; return; }
                             # the checkpoint's 31 mtp.* tensors (HTTP ranges of 28 shards, SHA256-checked), packed with
                             # Q2_0 experts, laid out for the engine, and the draft head's token subset beside them
                             "$PY" "$R/tools/models/qwen/mtp_fetch.py" fetch --out "$M/qwen38-mtp-bf16"
                             "$PY" "$R/tools/models/qwen/mtp_pack.py" --src "$M/qwen38-mtp-bf16" --experts q2_0 --out "$M/qwen38-mtp-bf16/mtp-q2_0.gguf"
                             "$PY" "$R/tools/models/qwen/mtp_rt.py" --gguf "$M/qwen38-mtp-bf16/mtp-q2_0.gguf" --out "$M/qwen38-mtp"
                             cp "$R/tools/models/qwen/data/draft_vocab.bin" "$M/qwen38-mtp/draft_vocab.bin"
                             gio trash "$M/qwen38-mtp-bf16" && echo "the 5.2 GB of BF16 tensors went to the trash";;
        qwen-vision)         get $QWEN_REPO mmproj-Qwen3.8-Flash-Next-BF16.gguf "$M/qwen38-q4/mmproj-Qwen3.8-Flash-Next-BF16.gguf";;
        qwen27)              get $Q27_REPO Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf "$Q27/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
                             tok27 "$Q27/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf";;
        qwen27-q8)           get $Q27_Q8_REPO Qwen3.8-27B-Q8_0.gguf "$Q27/Qwen3.8-27B-Q8_0.gguf"
                             tok27 "$Q27/Qwen3.8-27B-Q8_0.gguf";;
        qwen27-vision)       get $Q27_REPO mmproj-Qwen3.8-27B-BF16.gguf "$Q27/mmproj-Qwen3.8-27B-BF16.gguf";;
        hy4-vision)          get $HY4_VIS_REPO mmproj-Hy4.1-flash-BF16.gguf "$HY4E/mmproj-Hy4.1-flash-BF16.gguf";;
        glimmer)             get $GLIMMER_REPO Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf "$GLIMMER_D/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
                             get $GLIMMER_REPO dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf "$GLIMMER_D/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
                             tok_extract "$GLIMMER_D/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf" "$GLIMMER_D";;
        glimmer-q8)          get $GLIMMER_REPO Muse-Glimmer-1.5-30B-Q8_0.gguf "$GLIMMER_D/Muse-Glimmer-1.5-30B-Q8_0.gguf"
                             get $GLIMMER_REPO dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf "$GLIMMER_D/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"
                             tok_extract "$GLIMMER_D/Muse-Glimmer-1.5-30B-Q8_0.gguf" "$GLIMMER_D";;
        glimmer-vision)      get $GLIMMER_REPO mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf "$GLIMMER_D/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf";;
        mistral)             for f in $MISTRAL_Q4_SHARDS; do get $MISTRAL_REPO UD-Q4_K_XL/$(basename "$f") "$f"; done
                             tok_extract "$MISTRAL_Q4_D/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf" "$MISTRAL_D";;
        mistral-mtp)         get $MISTRAL_REPO mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf "$MISTRAL_D/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf";;
        mistral-vision)      get $MISTRAL_REPO mmproj-BF16.gguf "$MISTRAL_D/mmproj-BF16.gguf";;
        mistral-flash)       get $MISTRAL_FLASH_REPO NemoChonk-Flash-422B-A24B-Preview-IQ2_XXS.gguf "$MISTRAL_FLASH_D/NemoChonk-Flash-422B-A24B-Preview-IQ2_XXS.gguf"
                             get $MISTRAL_FLASH_REPO mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf "$MISTRAL_FLASH_D/mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf"
                             tok_extract "$MISTRAL_FLASH_D/NemoChonk-Flash-422B-A24B-Preview-IQ2_XXS.gguf" "$MISTRAL_FLASH_D";;
        hy4)                 # Hy4.1-flash EXL3 3.0 bpw (Xylolabs: 9 shards + combined K=4 ngram_embedding.safetensors),
                             # tokenizer from the pack (tools/models/hy4/pack_tokenizer.py), metadata GGUF for --mtp-from,
                             # and official DFly2.1 drafter from tencent/Hy4.1-flash last shard (converted, shard trashed)
                             for f in config.json generation_config.json processor_config.json quantization_config.json \
                                      model.safetensors.index.json tokenizer.json tokenizer_config.json chat_template.jinja; do
                                 get $HY4E_REPO $f "$HY4E/$f"
                             done
                             for i in 1 2 3 4 5 6 7 8 9; do get $HY4E_REPO model-0000$i-of-00009.safetensors "$HY4E/model-0000$i-of-00009.safetensors"; done
                             get $HY4E_REPO ngram_embedding.safetensors "$HY4E/ngram_embedding.safetensors"
                             [ "$DRY_RUN" = 1 ] || [ -s "$HY4E/tokenizer/vocab.json" ] ||
                                 "$PY" "$R/tools/models/hy4/pack_tokenizer.py" "$HY4E" "$HY4E"
                             [ -s "$HY4E/hy41-vocab.gguf" ] || {
                                 get $HY4M_REPO mtp/Hy4-Flash-mtp-BF16.gguf_file "$M/hy4-mtp/Hy4-Flash-mtp-BF16.gguf"
                                 [ "$DRY_RUN" = 1 ] && return
                                 "$PY" "$R/tools/common/vocab_gguf.py" "$M/hy4-mtp/Hy4-Flash-mtp-BF16.gguf" "$HY4E/tokenizer" "$HY4E/hy41-vocab.gguf" &&
                                     gio trash "$M/hy4-mtp/Hy4-Flash-mtp-BF16.gguf"; }
                             [ -s "$M/hy41-dfly2/hy41-dfly2-bf16.gguf" ] || {
                                 get tencent/Hy4.1-flash model-00132-of-00132.safetensors "$M/hy41-dfly2/model-00132-of-00132.safetensors"
                                 [ "$DRY_RUN" = 1 ] && return
                                 PYTHONPATH="$R/third_party/llama.cpp/gguf-py" "$PY" "$R/tools/models/hy4/dfly_convert.py" \
                                     "$M/hy41-dfly2/model-00132-of-00132.safetensors" "$M/hy41-dfly2/hy41-dfly2-bf16.gguf" &&
                                     gio trash "$M/hy41-dfly2/model-00132-of-00132.safetensors"; };;
        gui-agent)           get mradermacher/MAI-UI-8B-GGUF MAI-UI-8B.Q4_K_M.gguf "$M/gui-agent/MAI-UI-8B.Q4_K_M.gguf"
                             get mradermacher/MAI-UI-8B-GGUF MAI-UI-8B.mmproj-Q8_0.gguf "$M/gui-agent/MAI-UI-8B.mmproj-Q8_0.gguf"
                             get mradermacher/MAI-UI-2B-GGUF MAI-UI-2B.Q4_K_M.gguf "$M/gui-agent/MAI-UI-2B.Q4_K_M.gguf"
                             get mradermacher/MAI-UI-2B-GGUF MAI-UI-2B.mmproj-Q8_0.gguf "$M/gui-agent/MAI-UI-2B.mmproj-Q8_0.gguf"
                             if [ "$DRY_RUN" != 1 ] && [ ! -f "$R/local/gui-agent.json" ]; then
                                 cat > "$R/local/gui-agent.json" <<'EOF'
{
  "model": "models/gui-agent/MAI-UI-8B.Q4_K_M.gguf",
  "mmproj": "models/gui-agent/MAI-UI-8B.mmproj-Q8_0.gguf",
  "cpu_model": "models/gui-agent/MAI-UI-2B.Q4_K_M.gguf",
  "cpu_mmproj": "models/gui-agent/MAI-UI-2B.mmproj-Q8_0.gguf",
  "device": "auto",
  "gpu_index": 1,
  "min_vram_mb": 7168,
  "max_px": 1280,
  "cpu_max_px": 1280,
  "threads": 0,
  "port": 8155,
  "idle_s": 300,
  "max_steps": 15,
  "zoom_on_retry": true,
  "think": false
}
EOF
                                 echo "wrote local/gui-agent.json (device: auto -> MAI-UI-8B on GPU 1, else MAI-UI-2B on CPU)"
                             fi
                             # served by upstream llama.cpp's llama-server (build-llama-latest, ./build.sh)
                             [ -x "$R/build-llama-latest/build/bin/llama-server" ] ||
                                 echo "gui-agent: build-llama-latest/build/bin/llama-server is missing: LLAMA_TOOLS=1 ./build.sh";;
        whisper)             get ggerganov/whisper.cpp ggml-large-v3-turbo.bin "$M/whisper/ggml-large-v3-turbo.bin"
                             W=$R/third_party/whisper.cpp
                             [ "$DRY_RUN" = 1 ] || [ -x "$W/build/bin/whisper-cli" ] || {
                                 [ -d "$W" ] || git clone -q --depth 1 --branch v1.9.6 https://github.com/ggml-org/whisper.cpp "$W"
                                 cmake -S "$W" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
                                       -DWHISPER_BUILD_TESTS=OFF >/dev/null
                                 cmake --build "$W/build" -j"$(nproc)" --target whisper-cli; };;
        embedding)           get ggml-org/embeddinggemma-2-GGUF embeddinggemma-2-Q8_0.gguf "$M/embedding/embeddinggemma-2-Q8_0.gguf"
                             # its encoder for pictures and sound: /index finds photos and recordings by meaning too
                             get ggml-org/embeddinggemma-2-GGUF mmproj-embeddinggemma-2-Q8_0.gguf "$M/embedding/mmproj-embeddinggemma-2-Q8_0.gguf"
                             # served by upstream llama.cpp's llama-server (build-llama-latest, ./build.sh)
                             [ -x "$R/build-llama-latest/build/bin/llama-server" ] ||
                                 echo "embedding: build-llama-latest/build/bin/llama-server is missing: ./build.sh";;
        tts)                 for f in it_IT-paola-medium.onnx it_IT-paola-medium.onnx.json MODEL_CARD; do
                                 get rhasspy/piper-voices "it/it_IT/paola/medium/$f" "$M/piper/$f"; done
                             # English (CC BY 4.0): an English text is spoken by it (serve/speech.py, guess_language)
                             for f in en_GB-alba-medium.onnx en_GB-alba-medium.onnx.json; do
                                 get rhasspy/piper-voices "en/en_GB/alba/medium/$f" "$M/piper/$f"; done
                             get rhasspy/piper-voices en/en_GB/alba/medium/MODEL_CARD "$M/piper/MODEL_CARD.en_GB-alba-medium"
                             # piper-tts is GPL-3.0: its own environment, run as a program (serve/speech.py)
                             [ "$DRY_RUN" = 1 ] || [ -x "$R/third_party/piper-venv/bin/python" ] || {
                                 python3 -m venv "$R/third_party/piper-venv" &&
                                 "$R/third_party/piper-venv/bin/pip" install -q piper-tts==1.8.0; };;
        voxtral)             fetch tts      # Piper speaks when the engine cannot lend the card's memory
                             echo "== voxtral"
                             # Mistral's Voxtral 4B TTS (CC BY-NC 4.0: non-commercial), cstr's GGUF conversion
                             get cstr/voxtral-4b-tts-GGUF voxtral-4b-tts-q8_0.gguf "$M/voxtral/voxtral-4b-tts-q8_0.gguf"
                             # run by CrispASR (MIT, C++/ggml), built for the cards; the commit measured on 2026-12-12
                             C=$R/third_party/crispasr
                             [ "$DRY_RUN" = 1 ] || [ -x "$C/build-hip/bin/crispasr" ] || {
                                 [ -d "$C/.git" ] || { git init -q "$C" &&
                                     git -C "$C" fetch -q --depth 1 https://github.com/CrispStrobe/CrispASR \
                                         a3dafab7cebd51a34309610ace538211f6b825c3 &&
                                     git -C "$C" checkout -q FETCH_HEAD &&
                                     git -C "$C" submodule update -q --init --depth 1 --recursive; }
                                 cmake -S "$C" -B "$C/build-hip" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_HIP=ON \
                                       -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DGPU_TARGETS=gfx1100 \
                                       -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ >/dev/null
                                 cmake --build "$C/build-hip" -j"$(nproc)" --target crispasr-cli; }
                             [ "$DRY_RUN" = 1 ] || voice_conf;;
        *) echo "fetch: no item '$1' (${ITEMS[*]})" >&2; exit 2;;
    esac
}
tok27() {   # the 27B's tokenizer, exported from the GGUF; the chat template is the official one (unsloth's Q8_0
            # carries a copy that lacks a `| safe`), so the folder is the same whichever quantization it came from
    [ "$DRY_RUN" = 1 ] && return
    [ -s "$Q27/tokenizer/vocab.json" ] && return
    PYTHONPATH="$R/tools/common:$R" "$PY" "$R/tools/common/almond_tokenizer.py" --gguf "$1" --out "$Q27"
    cp "$R/tools/models/qwen/data/qwen27_chat_template.jinja" "$Q27/tokenizer/chat_template.jinja"
}
tok_extract() {   # export tokenizer/ + chat_template.jinja from a GGUF into OUT_DIR/tokenizer/
    [ "$DRY_RUN" = 1 ] && return
    [ -s "$2/tokenizer/vocab.json" ] && return
    PYTHONPATH="$R/tools/common:$R" "$PY" "$R/tools/common/almond_tokenizer.py" --gguf "$1" --out "$2"
}
# this machine: the cards with 16 GiB or more (an integrated GPU does not count), the RAM, the free disk
CARDS=$( { rocm-smi --showmeminfo vram --json 2>/dev/null || true; } | python3 -c "import json,sys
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
        hy4)                 cards=2; ram=120;;   # the 52.3 GiB pinned expert arena
        glimmer-q8)          cards=2;;            # 27.6 GiB weights + DFlash2 + ViT
        mistral)             cards=2; ram=100;;   # 49.7 GiB GGUF, ~13% of experts on CPU + GDP checkpoints
        mistral-flash)       cards=2; ram=120;;   # 116.2 GiB GGUF, ~68% of experts in RAM + 32% hot in VRAM
        qwen4-q8)            ram=100;;            # 60 GB of weights: what card 0 does not hold stays in RAM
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
        echo "  GLM-5.3-Flash, Qwen3.8-Flash-Next, Hy4-flash and Mistral 5 Nano need two cards; DeepSeek and Glimmer Q4 run on one"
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
