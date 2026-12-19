#!/usr/bin/env bash
# build.sh - builds ggml (third_party/llama.cpp/build-hip) and the engine (build-hip-fused/almond-engine: DeepSeek, src/ds41,
# and GLM, src/glm), HIP only.
# The same commands as the README's "2. Build".  ggml is built once (tens of minutes: many HIP kernels); a second run
# only rebuilds what changed.  Environment:
#   ROCM=/opt/rocm      the ROCm install
#   GFX=gfx1100         the GPU architecture (RX 7900 XT / XTX); others are not tested
#   JOBS=$(nproc)       parallel compile jobs
#   REBUILD_GGML=1      configure and build ggml again even if build-hip exists
set -euo pipefail
cd "$(dirname "$0")"
ROCM=${ROCM:-/opt/rocm}
GFX=${GFX:-gfx1100}
JOBS=${JOBS:-$(nproc)}
CXX_HIP="$ROCM/lib/llvm/bin/clang++"
for need in cmake gcc "$CXX_HIP" "$ROCM/bin/hipcc"; do
    command -v "$need" >/dev/null 2>&1 || [ -x "$need" ] || { echo "build.sh: $need not found (ROCm with hipcc and clang++, cmake >= 3.24, gcc)" >&2; exit 1; }
done
COMMON=(-DCMAKE_PREFIX_PATH="$ROCM" -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES="$GFX" -DCMAKE_HIP_COMPILER="$CXX_HIP")

# a build-hip configured from another source tree (llama.cpp's own CMakeLists, before third_party/ggml-build) cannot
# regenerate here: it is moved aside and built again
B=third_party/llama.cpp/build-hip
if [ -f "$B/CMakeCache.txt" ] && ! grep -q "^CMAKE_HOME_DIRECTORY:INTERNAL=$PWD/third_party/ggml-build$" "$B/CMakeCache.txt"; then
    echo "build.sh: $B was configured from another source tree; moving it to $B.old and building ggml again"
    [ -e "$B.old" ] && gio trash "$B.old"; mv "$B" "$B.old"
fi
if [ ! -f "$B/ggml/src/libggml-base.a" ] || [ -n "${REBUILD_GGML:-}" ]; then
    echo "=== ggml (third_party/llama.cpp/ggml -> third_party/llama.cpp/build-hip)"
    cmake -S third_party/ggml-build -B third_party/llama.cpp/build-hip "${COMMON[@]}" \
        -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_CUDA_FA=ON -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DBUILD_SHARED_LIBS=OFF \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON   # static archives linked into PIE executables (Ubuntu's default, issue #4)
fi
cmake --build third_party/llama.cpp/build-hip -j "$JOBS"

echo "=== engine (build-hip-fused)"
cmake -S . -B build-hip-fused "${COMMON[@]}" \
    -DALMOND_GGML_DIR="$PWD/third_party/llama.cpp" -DALMOND_GGML_PREBUILT="$PWD/third_party/llama.cpp/build-hip" \
    -DALMOND_DSV41_HC_MIX=ON -DALMOND_DSV41_FQ_OP=ON
cmake --build build-hip-fused -j "$JOBS"
echo "=== engine for Qwen4-35B-A3B (build-qwen4: src/qwen compiled for its shape, ALMOND_QWEN_GEOMETRY=qwen4_35b)"
cmake -S . -B build-qwen4 "${COMMON[@]}" \
    -DALMOND_GGML_DIR="$PWD/third_party/llama.cpp" -DALMOND_GGML_PREBUILT="$PWD/third_party/llama.cpp/build-hip" \
    -DALMOND_DSV41_HC_MIX=ON -DALMOND_DSV41_FQ_OP=ON -DALMOND_QWEN_GEOMETRY=qwen4_35b
cmake --build build-qwen4 --target ds41_generate -j "$JOBS"
echo "=== image encoder for GLM and Qwen (tools/glm/vision: llama.cpp's mtmd at the engine's pinned commit + GLM-5.3's tower)"
# the pinned llama.cpp the GLM engine's build fetched, copied and patched (tools/vision/glm5next_patch.py, idempotent)
VL=build-vision/llama.cpp
# (llama.cpp's mtmd at the commit GLM's encoder was written against: a shallow fetch, once)
if [ ! -d "$VL" ]; then
    mkdir -p "$VL" && git -C "$VL" init -q && git -C "$VL" remote add origin https://github.com/ggml-org/llama.cpp &&
        git -C "$VL" fetch -q --depth 1 origin 3cf03257f219afbe7334045ff7c6a06ac68c627d && git -C "$VL" checkout -q FETCH_HEAD
fi
python3 tools/glm/vision/glm5next_patch.py "$VL"
cmake -S tools/glm/vision -B build-vision/build "${COMMON[@]}" -DLLAMA_DIR="$PWD/$VL" \
    -DALMOND_VISION_HIP=ON -DGGML_HIP_NO_VMM=ON
cmake --build build-vision/build --target almond-vision -j "$JOBS"
echo "=== image encoder for Hy4-flash (the same tools/glm/vision against llama.cpp PR #32517's mtmd: its hy_v4_flash projector)"
# llama.cpp PR #32517 at the commit the engine was checked against (a shallow fetch of the PR's ref, once)
VH=build-vision-hy4/llama.cpp
HY4_PR_COMMIT=0a054d0b02454c998e068381d15f3f6615bdd987
if [ ! -d "$VH" ]; then
    mkdir -p "$VH" && git -C "$VH" init -q && git -C "$VH" remote add origin https://github.com/ggml-org/llama.cpp &&
        { git -C "$VH" fetch -q --depth 1 origin "$HY4_PR_COMMIT" || git -C "$VH" fetch -q origin pull/32517/head; } &&
        git -C "$VH" checkout -q "$HY4_PR_COMMIT"
fi
cmake -S tools/glm/vision -B build-vision-hy4 -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$PWD/$VH"
cmake --build build-vision-hy4 --target almond-vision -j "$JOBS"
echo "=== done: build-hip-fused/almond-engine, build-vision/build/bin/almond-vision, build-vision-hy4/bin/almond-vision"
# gpu_stress: VRAM / ALU / matrix-core stability test for overclocked or undervolted cards (docs/GPU_STRESS.md)
mkdir -p build-gpu
"$CXX_HIP" -O2 -std=c++17 -ffp-contract=off --offload-arch="$GFX" tools/gpu/gpu_stress.hip -o build-gpu/gpu_stress
echo "=== done: build-gpu/gpu_stress"
# Muse Glimmer 1.5 (docs/glimmer/NOTES.md): almond-llama (src/llama_bridge, Almond's serve protocol over llama.cpp)
# linked to two llama.cpp trees at pinned commits, each with its own ggml. Built when its model is downloaded or GLIMMER=1:
#   build-llama-latest  upstream llama.cpp b13501: the Q8_0 on two cards (layer split), and almond-vision (the encoder)
#   build-llama-rdna    stew675/llama.cpp rdna-boosts: the UD-Q4_K_XL on one card (RDNA3 kernels, +7.5% decode)
llama_tree() {   # DIR URL COMMIT
    if [ ! -d "$1/llama.cpp" ]; then
        mkdir -p "$1/llama.cpp" && git -C "$1/llama.cpp" init -q && git -C "$1/llama.cpp" remote add origin "$2" &&
            git -C "$1/llama.cpp" fetch -q --depth 1 origin "$3" && git -C "$1/llama.cpp" checkout -q FETCH_HEAD
    fi
    cmake -S "$1/llama.cpp" -B "$1/build" "${COMMON[@]}" -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON \
        -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_QUANTS="f16-f16;q8_0-q8_0;bf16-bf16" -DGGML_NATIVE=ON -DGGML_OPENMP=ON \
        -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
    cmake --build "$1/build" -j "$JOBS" --target llama llama-common mtmd llama-bench llama-perplexity llama-server
    g++ -O2 -std=c++20 -DALMOND_VERSION="\"${1#build-}\"" -I"$1/llama.cpp/include" -I"$1/llama.cpp/common" \
        -I"$1/llama.cpp/ggml/include" src/llama_bridge/almond_llama.cpp -L"$1/build/bin" \
        -lllama -lllama-common -lggml -lggml-base -Wl,-rpath,"$PWD/$1/build/bin" -pthread -o "$1/almond-llama"
    echo "=== done: $1/almond-llama"
}
if [ -d models/muse-glimmer-1.5 ] || [ -n "${GLIMMER:-}" ]; then
    llama_tree build-llama-latest https://github.com/ggml-org/llama.cpp 76559a2ae2a098a09386e04b0a36d6bce6d0f2d7
    L=build-llama-latest
    g++ -O2 -std=c++17 -I"$L/llama.cpp/include" -I"$L/llama.cpp/ggml/include" -I"$L/llama.cpp/tools/mtmd" \
        -I"$L/llama.cpp/common" tools/glm/vision/vision.cpp -L"$L/build/bin" -lmtmd -lllama -lggml -lggml-base \
        -Wl,-rpath,"$PWD/$L/build/bin" -pthread -o "$L/almond-vision"
    echo "=== done: $L/almond-vision"
    llama_tree build-llama-rdna https://github.com/stew675/llama.cpp a4a57ac917a73be6b8d2a23ff45a9e7ff715aac6
fi
# Inkling 2 Mini (docs/inkling/): llama.cpp's inkling2_loop graph at a pinned master commit with its own ggml, and
# almond-inkling (src/inkling) linked to it. Built when its model is downloaded (local/fetch.sh inkling) or INKLING=1,
# and for the embeddings (local/fetch.sh embedding: serve/embed.py runs EmbeddingGemma 2 in this llama-server).
if [ -d models/inkling2-mini ] || [ -f models/embedding/embeddinggemma-2-Q8_0.gguf ] || [ -n "${INKLING:-}" ]; then
    VI=build-inkling/llama.cpp
    INKLING_COMMIT=30ec35ae2e27f1eca486af02b9d3d53fa7a26950
    echo "=== Inkling 2 Mini (build-inkling: llama.cpp $INKLING_COMMIT + almond-inkling)"
    if [ ! -d "$VI" ]; then
        mkdir -p "$VI" && git -C "$VI" init -q && git -C "$VI" remote add origin https://github.com/ggml-org/llama.cpp &&
            git -C "$VI" fetch -q --depth 1 origin "$INKLING_COMMIT" && git -C "$VI" checkout -q FETCH_HEAD
    fi
    cmake -S "$VI" -B "$VI/build" "${COMMON[@]}" -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DLLAMA_CURL=OFF
    cmake --build "$VI/build" -j "$JOBS" --target llama llama-perplexity llama-bench llama-mtmd-cli llama-quantize llama-imatrix \
        llama-server
    g++ -O2 -std=c++17 -DALMOND_VERSION="\"inkling-$(git rev-parse --short HEAD)\"" -I"$VI/include" -I"$VI/ggml/include" \
        src/inkling/inkling_serve.cpp -L"$VI/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$PWD/$VI/build/bin" \
        -pthread -o build-inkling/almond-inkling
    echo "=== done: build-inkling/almond-inkling"
    # almond-inkling-native: Almond's own Inkling engine (src/inkling/native, docs/inkling/ENGINE.md), HIP only
    # (with src/h2d_count.cpp: ALMOND_H2D_COUNTER, the host -> card bytes it copies, for the monitor)
    "$CXX_HIP" -O2 -std=c++17 --offload-arch="$GFX" src/inkling/native/ink_native.hip -x hip src/h2d_count.cpp -ldl \
        -o build-inkling/almond-inkling-native
    echo "=== done: build-inkling/almond-inkling-native"
    # almond-vision against this llama.cpp's mtmd (its inkling2v projector), on the GPU in memory the engine lends it:
    # images for local/inkling-local-vision.json
    if [ -f build-inkling/llama.cpp/tools/mtmd/models/inkling2v.cpp ]; then
        cmake -S tools/glm/vision -B build-vision-inkling "${COMMON[@]}" -DLLAMA_DIR="$PWD/build-inkling/llama.cpp" \
            -DALMOND_VISION_HIP=ON -DGGML_HIP_NO_VMM=ON
        cmake --build build-vision-inkling --target almond-vision -j "$JOBS"
        echo "=== done: build-vision-inkling/bin/almond-vision"
    fi
fi
