#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cstdint>
#include <string>
#include <vector>

namespace almond::glimmer {

// Native Muse Glimmer 1.5 vision encoder (50-layer ViT, 2D RoPE, sparse block-diagonal window attention
// with global layers every 4th + last, 2x2 pixel-shuffle downsample, 3-layer GELU-erf MLP projector).
// Runs directly on Almond's vendored ggml-hip (GPU or CPU) with zero external encoder binaries.
class VisionEncoder {
public:
    VisionEncoder() = default;
    ~VisionEncoder();

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Load mmproj GGUF onto `gpu` (or CPU if `gpu == nullptr`). Returns empty string on success, else error message.
    std::string load(const std::string& path, ggml_backend_t gpu, ggml_backend_t cpu);

    bool loaded() const { return loaded_; }
    int proj_dim() const { return proj_dim_; }
    int patch_size() const { return patch_size_; }
    int merge_size() const { return merge_size_; }

    // Encode a single RGB image (w x h, uint8 RGB row-major; w and h must be multiples of patch_size * merge_size).
    // Appends n_out = (w / (patch_size*merge_size)) * (h / (patch_size*merge_size)) rows of proj_dim floats to `out`.
    // Returns number of output tokens (>= 1) on success, or <= 0 on failure (filling `err`).
    int encode_rgb(const uint8_t* rgb, int w, int h, std::vector<float>& out, std::string& err);

private:
    struct Layer {
        ggml_tensor *ln1_w = nullptr, *ln1_b = nullptr;
        ggml_tensor *wq_w = nullptr, *wq_b = nullptr;
        ggml_tensor *wk_w = nullptr, *wk_b = nullptr;
        ggml_tensor *wv_w = nullptr, *wv_b = nullptr;
        ggml_tensor *wo_w = nullptr, *wo_b = nullptr;
        ggml_tensor *ln2_w = nullptr, *ln2_b = nullptr;
        ggml_tensor *up_w = nullptr, *up_b = nullptr;
        ggml_tensor *down_w = nullptr, *down_b = nullptr;
    };

    bool loaded_ = false;
    gguf_context* gguf_ = nullptr;
    ggml_context* meta_ = nullptr;
    ggml_context* wctx_ = nullptr;
    ggml_backend_buffer_t wbuf_ = nullptr;
    ggml_backend_t dev_ = nullptr;
    ggml_backend_t cpu_ = nullptr;

    int n_layer_ = 50;
    int n_embd_ = 1536;
    int n_ff_ = 8960;
    int n_head_ = 16;
    int head_dim_ = 96;
    int patch_size_ = 14;
    int merge_size_ = 2;
    int sparse_factor_ = 4;
    int proj_dim_ = 6656;
    float eps_ = 1e-5f;
    float rope_theta_ = 10000.0f;
    float img_mean_[3] = {0.5f, 0.5f, 0.5f};
    float img_std_[3] = {0.5f, 0.5f, 0.5f};

    ggml_tensor *patch_w0_ = nullptr, *patch_w1_ = nullptr;
    ggml_tensor *pos_embd_ = nullptr;
    ggml_tensor *pre_ln_w_ = nullptr, *pre_ln_b_ = nullptr;
    ggml_tensor *post_ln_w_ = nullptr, *post_ln_b_ = nullptr;
    ggml_tensor *mm0_w_ = nullptr, *mm1_w_ = nullptr, *mm2_w_ = nullptr;
    std::vector<Layer> layers_;
};

}  // namespace almond::glimmer
