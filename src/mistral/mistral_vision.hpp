#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cstdint>
#include <string>
#include <vector>

namespace almond::mistral {

struct Mmi1Picture {
    int64_t start = 0;  // prompt token index where [IMG] run starts (may be unused when matched sequentially)
    int32_t width = 0;
    int32_t height = 0;
    std::vector<uint8_t> rgb;
};

struct VisionEncoded {
    int nx = 0;
    int ny = 0;
    int n_embd = 3072;
    std::vector<float> embd;  // [ny * nx, n_embd]
};

// Existing Card 0 scratch buffers reused for zero-VRAM-cost GPU Pixtral ViT (ALMOND_MISTRAL_VISION_GPU=1).
struct VisionGpuCtx {
    int hip_id = 0;
    hipStream_t stream = nullptr;
    hipblasHandle_t blas = nullptr;
    void* scratch_a = nullptr;
    size_t bytes_a = 0;
    void* scratch_b = nullptr;
    size_t bytes_b = 0;
};

// Native Pixtral ViT vision encoder for Mistral 5 Nano (mmproj-BF16.gguf).
// Runs on Almond's vendored ggml-cpu (12 AVX-512 threads, zero VRAM cost).
// Supports exact OpenCV INTER_AREA float32 resize, 2D interleaved RoPE, SwiGLU ViT blocks,
// pre-projector RMSNorm, 2x2 patch merger, and 2-layer GELU adapter.
class VisionEncoder {
public:
    VisionEncoder() = default;
    ~VisionEncoder();

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    std::string load(const std::string& path, int n_threads = 12);
    bool loaded() const { return loaded_; }
    int proj_dim() const { return n_out_; }

    // Parse MMI1 file ("MMI1" + int32 count + [int64 start, int32 w, int32 h, rgb]...).
    static bool parse_mmi1(const std::string& path, std::vector<Mmi1Picture>& out, std::string& err);

    // Resize (INTER_AREA float32) and encode RGB image -> [ny * nx, n_out_] float embeddings.
    bool encode(const Mmi1Picture& pic, VisionEncoded& out, std::string& err);

    // Opt-in (ALMOND_MISTRAL_VISION_GPU=1) layer-streamed GPU encoder reusing existing Card 0 scratch
    // (0 extra VRAM, 0 experts evicted); automatically falls back to CPU encode() if unsupported or tight.
    bool encode_gpu(const Mmi1Picture& pic, const VisionGpuCtx& g, VisionEncoded& out, std::string& err);

private:
    struct Layer {
        ggml_tensor *ln1 = nullptr, *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
        ggml_tensor *ln2 = nullptr, *w1 = nullptr, *w2 = nullptr, *w3 = nullptr;
    };

    bool loaded_ = false;
    int n_threads_ = 12;
    gguf_context* gguf_ = nullptr;
    ggml_context* meta_ = nullptr;
    ggml_context* wctx_ = nullptr;
    ggml_backend_t cpu_ = nullptr;
    ggml_backend_buffer_t wbuf_ = nullptr;

    int n_layer_ = 24;
    int n_embd_ = 1024;
    int n_ff_ = 4096;
    int n_head_ = 16;
    int head_dim_ = 64;
    int patch_size_ = 14;
    int merge_size_ = 2;
    int max_image_size_ = 1540;
    int n_out_ = 3072;
    float eps_ = 1e-5f;
    float rope_theta_ = 10000.0f;
    bool gelu_tanh_ = false;
    float mean_[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float std_[3] = {0.26862954f, 0.26130258f, 0.27577711f};

    ggml_tensor *patch_w_ = nullptr, *pre_ln_ = nullptr;
    ggml_tensor *pre_proj_norm_ = nullptr, *patch_merger_ = nullptr;
    ggml_tensor *mm1_w_ = nullptr, *mm1_b_ = nullptr;
    ggml_tensor *mm2_w_ = nullptr, *mm2_b_ = nullptr;
    std::vector<Layer> layers_;
};

}  // namespace almond::mistral
