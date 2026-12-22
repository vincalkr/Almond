#pragma once

#include "ggml.h"
#include "gguf.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace almond::mistral {

enum class MixerKind : uint8_t { GDP = 0, SparseMQA = 1 };
enum class FfnKind : uint8_t { None = 0, Dense = 1, MoE = 2 };

struct HParams {
    int n_layer = 40;
    int n_embd = 3072;
    int n_stream = 3;
    int n_vocab = 262144;
    int n_ctx_train = 1048576;
    float rms_eps = 1e-5f;
    float ln_eps = 1e-6f;
    float clamp_scale = 16.0f;

    // Sparse MQA + Lightning Indexer
    int n_head = 16;
    int n_head_kv = 1;
    int head_dim = 256;
    int idx_heads = 4;
    int idx_dim = 128;
    int idx_topk = 2048;

    // GDP (Gated Delta Product, P=3 Householder)
    int gdp_heads = 24;
    int gdp_k_dim = 128;
    int gdp_v_dim = 64;
    int gdp_p = 3;
    int gdp_conv_k = 4;
    int gdp_inner = 1536;  // gdp_heads * gdp_v_dim
    int gdp_q_dim() const { return gdp_heads * gdp_k_dim; }
    int gdp_k_total() const { return gdp_heads * gdp_p * gdp_k_dim; }
    int gdp_v_total() const { return gdp_heads * gdp_p * gdp_v_dim; }
    int gdp_channels() const { return gdp_q_dim() + gdp_k_total() + gdp_v_total(); }
    int max_dense_ff() const {
        int m = 0;
        for (int f : dense_ff) if (f > m) m = f;
        return m;
    }

    // MoE
    int n_experts = 512;
    int top_k = 10;
    int n_shared = 1;
    int moe_latent = 768;
    int exp_ff = 4096;
    float routed_scale = 3.16f;
    bool norm_topk = true;
    bool bias_score_space = true;  // true: sigmoid(logits) + bias

    std::vector<MixerKind> mixer;
    std::vector<FfnKind> ffn;
    std::vector<int> dense_ff;
};

// Descriptor for a tensor mapped from a GGUF shard on host RAM (mmap).
struct HostTensor {
    std::string name;
    ggml_type type = GGML_TYPE_F32;
    int64_t ne[4] = {1, 1, 1, 1};
    int n_dims = 0;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;

    bool valid() const { return data != nullptr; }
    int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

// Device matrix descriptor (weight stored on a GPU in native GGUF row-major format [n_out, n_in]).
struct DevMat {
    void* ptr = nullptr;
    void* q8_d = nullptr;   // optional SoA __half scales [n_out, n_in/32] when Q8_0 or IQ4_NL is repacked to 16B-aligned SoA
    void* q6_qh = nullptr;  // optional SoA [n_blocks, 64] high 2-bit planes when Q6_K is repacked to 16B-aligned SoA
    void* q6_sc = nullptr;  // optional SoA [n_blocks, 16] int8 scales when Q6_K is repacked
    void* q6_d = nullptr;   // optional SoA [n_blocks] __half scales when Q6_K is repacked
    ggml_type type = GGML_TYPE_BF16;
    int n_in = 0;
    int n_out = 0;
    size_t row_bytes = 0;
    size_t nbytes = 0;
    bool valid() const { return ptr != nullptr; }
};

struct LayerHost {
    MixerKind mixer = MixerKind::GDP;
    FfnKind ffn = FfnKind::None;
    bool is_mtp = false;

    HostTensor attn_norm;
    HostTensor hc_attn_read, hc_attn_mix, hc_attn_write;

    // GDP
    HostTensor wq, wk, wv, wgate, wo;
    HostTensor ssm_alpha, ssm_beta, ssm_conv1d, ssm_a, ssm_dt, ssm_norm;

    // Sparse MQA + Indexer
    HostTensor idx_q_b, idx_k, idx_proj;
    HostTensor idx_q_norm_w, idx_q_norm_b, idx_k_norm_w, idx_k_norm_b;

    // FFN
    HostTensor ffn_norm;
    HostTensor hc_ffn_read, hc_ffn_mix, hc_ffn_write;
    HostTensor ffn_up, ffn_down;  // Dense

    // MoE
    HostTensor hc_moe_read, ffn_pre_exp_norm, ffn_gate_inp, exp_probs_b;
    HostTensor ffn_latent_down, ffn_routed_norm, ffn_latent_up;
    HostTensor ffn_up_exps, ffn_down_exps;
    HostTensor ffn_up_shexp, ffn_down_shexp;

    // MTP (blk.40)
    HostTensor nextn_eh_proj, nextn_enorm, nextn_hnorm, nextn_head_norm;
};

struct ShardMmap {
    std::string path;
    int fd = -1;
    void* map = nullptr;
    size_t size = 0;
    gguf_context* gguf = nullptr;
    ggml_context* meta = nullptr;
    ~ShardMmap();
};

struct ModelHost {
    HParams hp;
    std::vector<std::unique_ptr<ShardMmap>> shards;
    HostTensor tok_embd, output_norm, output, hc_head_read;
    std::vector<LayerHost> layers;  // 0..n_layer-1, plus index n_layer if MTP loaded
    bool has_mtp = false;

    // Load model (auto-detecting all GGUF shards if -00001-of-0000N) and optional MTP GGUF.
    // Returns empty string on success, else error message.
    std::string load(const std::string& model_path, const std::string& mtp_path);

    const HostTensor* find(const std::string& name) const;

private:
    std::vector<HostTensor> all_tensors_;
    std::string map_shard(const std::string& path);
};

}  // namespace almond::mistral
