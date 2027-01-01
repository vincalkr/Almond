#pragma once

#include "mistral_model.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cstdint>

namespace almond::mistral {

// Scratch workspace per GPU to avoid per-step allocations and support HIP graph capture.
struct GpuScratch {
    void* bf16_a = nullptr;    // up to [max_T, 16896] bf16
    void* bf16_b = nullptr;    // up to [max_T, 16896] bf16
    void* q8_deq = nullptr;    // temporary bf16 dequant buffer for Q8_0 prefill
    size_t bf16_a_bytes = 0;
    size_t bf16_b_bytes = 0;
    size_t q8_deq_bytes = 0;

    float* idx_scores = nullptr;     // [max_idx_T, max_ctx] f32
    int32_t* idx_topk = nullptr;     // [max_idx_T, 2048] i32
    uint32_t* idx_hist = nullptr;    // [max_idx_T, 256] u32
    uint32_t* idx_meta = nullptr;    // [max_idx_T, 8] u32

    float* attn_partial = nullptr;   // [max_T * 16 * 8, 258] f32 (split-K partial out + m + l)
    float* moe_hid = nullptr;        // [max_pairs, exp_ff] f32
    int8_t* moe_q8 = nullptr;        // [max_pairs, exp_ff] int8 (for sdot4 IQ2_XXS)
    float* moe_d8 = nullptr;         // [max_pairs, exp_ff/32] f32 scales
    int32_t* moe_pairs = nullptr;    // [max_pairs * 2] i32 (tok, exp)
    float* moe_pair_w = nullptr;     // [max_pairs] f32
    float* topk_vals = nullptr;      // [max_spec, 256] f32 (fast exact top-k sampling)
    int32_t* topk_ids_out = nullptr; // [max_spec, 256] i32
    int32_t* topk_cnt = nullptr;     // [max_spec] i32 (<= 256, or -1 on overflow)
};

// Linear projection: Y [T, W.n_out] (f32) = X [T, W.n_in] (f32) @ W^T
// Uses fast wave32 GEMV for T <= 8 and hipblasGemmEx (BF16 in/out, FP32 compute -> RDNA3 WMMA) for T > 8.
void launch_linear(hipStream_t s, hipblasHandle_t blas, GpuScratch& sc, const DevMat& W, const float* X, int T,
                   float* Y);

// HyperConnections:
// wide_read_norm: out[t, i] = RMSNorm_i(sum_{s=0..2} factors[s] * streams[t, s, i]) * norm_w[i]
void launch_hc_wide_read_norm(hipStream_t s, const float* streams, const float* factors, const float* norm_w, int T,
                              int E, float eps, float* out);

// wide_write: streams[t, st, i] = streams[t, st, i] * ret[st] + update[t, i] * wfac[st]
void launch_hc_wide_write(hipStream_t s, float* streams, const float* ret, const float* wfac, const float* update,
                          int T, int E);

// wide_write_add: streams[t, st, i] += update[t, i] * wfac[st] (for split shared+routed MoE writeback)
void launch_hc_wide_write_add(hipStream_t s, float* streams, const float* wfac, const float* update, int T, int E);

// Broadcast embedding [T, E] -> streams [T, 3, E]
void launch_embed_to_streams(hipStream_t s, const float* emb, int T, int E, float* streams);

// Vector add: dst[i] += src[i]
void launch_add_inplace(hipStream_t s, float* dst, const float* src, int n);

// Vector add BF16 -> FP32: dst[i] += bf16_to_f32(src_bf16[i]) (opt-in ALMOND_MISTRAL_BF16_XFER=1)
void launch_add_bf16_to_f32_inplace(hipStream_t s, float* dst, const uint16_t* src_bf16, int n);

// RMSNorm: out[t, i] = x[t, i] / sqrt(mean(x^2) + eps) * w[i]
void launch_rms_norm(hipStream_t s, const float* x, const float* w, int T, int D, float eps, float* out);

// LayerNorm: out[t, i] = (x[t, i] - mean) / sqrt(var + eps) * w[i] + b[i]
void launch_layer_norm(hipStream_t s, const float* x, const float* w, const float* b, int T, int D, float eps,
                       float* out);

// Clamped ReLU^2 in-place: x = max(scale * tanh(x / scale), 0)^2
void launch_clamped_relu2_inplace(hipStream_t s, float* x, int n, float scale);

// GDP causal depthwise conv1d (kernel 4) + SiLU + history update (+ optional per-token snapshot when hist_snap != null).
// hist: [3, C] (oldest..newest), qkv: [T, C], w: [C, 4], out: [T, C].
void launch_gdp_conv1d_silu(hipStream_t s, float* hist, const float* qkv, const float* w, int T, int C, float* out,
                            float* hist_snap = nullptr);

// GDP P=3 Householder recurrence (exact for both T=1 decode and T>1 prefill; optional per-token snapshot).
// Nano: n_heads=24, C=16896, D_Q=3072, D_V=1536; Flash: n_heads=40, C=28160, D_Q=5120, D_V=2560.
void launch_gdp_recurrence(hipStream_t s, const float* conv_out, const float* decay_log, const float* beta_log,
                           const float* ssm_a, const float* ssm_dt, float* state, int T, int n_heads, float* out,
                           float* state_snap = nullptr);

// GDP gated group RMSNorm (group_size = 64, norm_before_gate = false):
// o_norm = group_rms(o * silu(gate)) * ssm_norm
void launch_rms_norm_gated_g64(hipStream_t s, const float* o, const float* gate, const float* w, int T, int n_heads,
                               float eps, float* out);
// Fused BF16-gate-in / BF16-out variant (eliminates 2 full-tensor BF16<->F32 passes in GDP prefill).
void launch_rms_norm_gated_g64_bf16(hipStream_t s, const float* o, const uint16_t* gate_bf16, const float* w,
                                    int T, int n_heads, float eps, uint16_t* out_bf16);

// Append K [T, 256], V [T, 256], K_idx [T, 128] as Q8_0 rows into resident KV cache at pos0..pos0+T-1.
// Q8_0 row size: (dim / 32) * 34 bytes (2-byte f16 scale + 32 int8 quants per block).
void launch_kv_append_q8_0(hipStream_t s, const float* k, const float* v, const float* k_idx, int T, int64_t pos0,
                           uint8_t* k_cache, uint8_t* v_cache, uint8_t* k_idx_cache, int D, int Id);

// Lightning indexer + exact top-2048 selection for T queries at positions pos0..pos0+T-1.
// Writes topk indices [T, 2048] (padded with -1 when pos+1 < 2048) into sc.idx_topk.
void launch_indexer_topk(hipStream_t s, GpuScratch& sc, const float* q_idx, const float* w_idx,
                         const uint8_t* k_idx_cache, int T, int64_t pos0, int idx_heads, int idx_dim, int top_k);

// Sparse MQA attention (16 Q heads, 1 KV head, D=256) over Q8_0 KV cache using sc.idx_topk [T, top_k].
void launch_sparse_mqa_attn(hipStream_t s, GpuScratch& sc, const float* q, const uint8_t* k_cache,
                            const uint8_t* v_cache, const int32_t* topk, int T, int64_t pos0, int n_head, int D,
                            int top_k, float* out);

// MoE router: sigmoid(logits) + score bias -> top-K (lower-id tie-break) -> normalize * routed_scale.
void launch_moe_router_topk(hipStream_t s, const float* logits, const float* bias, int T, int n_experts, int top_k,
                            float routed_scale, bool bias_score_space, int32_t* topk_ids, float* topk_w);

// Aligned SoA MXFP4 VRAM experts (qs: 16-byte aligned uint4 per block, e: 1-byte E8M0 per block).
void launch_mxfp4_moe_vram_soa(hipStream_t s, GpuScratch& sc,
                               const uint4* gpu_up_qs, const uint8_t* gpu_up_e,
                               const uint4* gpu_down_qs, const uint8_t* gpu_down_e,
                               const int32_t* exp_vram_idx, const float* x_latent, const int32_t* topk_ids,
                               const float* topk_w, int T, int top_k, int latent, int exp_ff, float clamp_scale,
                               float* out_sum, bool col_down = false);

void launch_mxfp4_moe_vram_soa_grouped(hipStream_t s, GpuScratch& sc,
                                       const uint4* gpu_up_qs, const uint8_t* gpu_up_e,
                                       const uint4* gpu_down_qs, const uint8_t* gpu_down_e,
                                       const int32_t* d_grp_slot, const int32_t* d_grp_toks, const int32_t* d_grp_pairs,
                                       const float* d_grp_w, const int32_t* d_grp_cnt, int n_groups,
                                       const float* x_latent, int T, int latent, int exp_ff, float clamp_scale,
                                       float* out_sum, bool zero_out = true, bool col_down = false);

// Aligned SoA IQ2_XXS VRAM experts (qs: 8x uint2 per 256-val block, d: 1x __half per 256-val block).
void launch_iq2xxs_moe_vram_soa(hipStream_t s, GpuScratch& sc,
                                const uint2* gpu_up_qs, const uint16_t* gpu_up_d,
                                const uint2* gpu_down_qs, const uint16_t* gpu_down_d,
                                const int32_t* exp_vram_idx, const float* x_latent, const int32_t* topk_ids,
                                const float* topk_w, int T, int top_k, int latent, int exp_ff, float clamp_scale,
                                float* out_sum);

void launch_iq2xxs_moe_vram_soa_grouped(hipStream_t s, GpuScratch& sc,
                                        const uint2* gpu_up_qs, const uint16_t* gpu_up_d,
                                        const uint2* gpu_down_qs, const uint16_t* gpu_down_d,
                                        const int32_t* d_grp_slot, const int32_t* d_grp_toks,
                                        const int32_t* d_grp_pairs, const float* d_grp_w, const int32_t* d_grp_cnt,
                                        int n_groups, int n_vram_pairs, int max_c,
                                        const float* x_latent, int T, int latent, int exp_ff,
                                        float clamp_scale, float* out_sum, bool zero_out = true);

// Prefill BF16 WMMA path for IQ2_XXS VRAM experts (reuses sc.q8_deq, 0 extra VRAM!):
// Host supplies flat arrays of active VRAM experts (`h_slot[ne]`, `h_off[ne]`, `h_cnt[ne]`) and device
// flat pair indices `d_tok_flat[np]` + weights `d_w_flat[np]`.
void launch_iq2xxs_moe_vram_soa_wmma(hipStream_t s, hipblasHandle_t blas, GpuScratch& sc,
                                     const uint2* gpu_up_qs, const uint16_t* gpu_up_d,
                                     const uint2* gpu_down_qs, const uint16_t* gpu_down_d,
                                     const int32_t* h_slot, const int32_t* h_off, const int32_t* h_cnt, int n_exps,
                                     const int32_t* d_slot_flat,
                                     const int32_t* d_tok_flat, const float* d_w_flat,
                                     const float* x_latent, int T, int latent, int exp_ff, float clamp_scale,
                                     float* out_sum,
                                     const int32_t* d_off_flat = nullptr, const int32_t* d_cnt_flat = nullptr,
                                     bool strided_batched = false);

// Opt-in (ALMOND_MISTRAL_PCIE_STREAM=1): stream heavy CPU-resident IQ2_XXS experts (AoS 66B blocks)
// over PCIe using double-buffered pinned staging + dedicated copy stream into sc.q8_deq (0 extra VRAM!),
// dequant directly from AoS to BF16 on GPU, run WMMA GEMM, and scatter-add into existing out_sum.
void launch_iq2xxs_moe_streamed_wmma(hipStream_t s, hipStream_t copy_s, hipblasHandle_t blas, GpuScratch& sc,
                                     const uint8_t* host_up_exps, const uint8_t* host_down_exps,
                                     uint8_t* h_pin[2], hipEvent_t ev_start,
                                     hipEvent_t ev_h2d[2], hipEvent_t ev_deq[2], bool h2d_used[2],
                                     const int32_t* h_exp, const int32_t* h_off, const int32_t* h_cnt, int n_exps,
                                     const int32_t* d_tok_flat, const float* d_w_flat,
                                     const float* x_latent, int T, int latent, int exp_ff, float clamp_scale,
                                     float* out_sum);

// Prefill BF16 WMMA batched path for MXFP4 VRAM experts (reuses sc.q8_deq, 0 extra VRAM, E2M1 exact in BF16!).
void launch_mxfp4_moe_vram_soa_wmma(hipStream_t s, hipblasHandle_t blas, GpuScratch& sc,
                                    const uint4* gpu_up_qs, const uint8_t* gpu_up_e,
                                    const uint4* gpu_down_qs, const uint8_t* gpu_down_e,
                                    const int32_t* h_slot, const int32_t* h_off, const int32_t* h_cnt, int n_exps,
                                    const int32_t* d_slot_flat,
                                    const int32_t* d_tok_flat, const float* d_w_flat,
                                    const float* x_latent, int T, int latent, int exp_ff, float clamp_scale,
                                    float* out_sum, bool col_down = false,
                                    const int32_t* d_off_flat = nullptr, const int32_t* d_cnt_flat = nullptr,
                                    bool strided_batched = false);

// Dequantize a quantized DevMat (Q8_0, IQ4_NL, Q6_K) once into dst_bf16 and return a BF16 DevMat view.
// Returns `W` unchanged if already BF16 or if `dst_bytes < N * K * 2`.
DevMat launch_dequant_to_bf16(hipStream_t s, const DevMat& W, void* dst_bf16, size_t dst_bytes);

void launch_f32_to_bf16(hipStream_t s, const float* src, uint16_t* dst, int n);
void launch_bf16_to_f32(hipStream_t s, const uint16_t* src, float* dst, int n);

// Direct BF16 input/output wrappers around hipblasGemmEx (opt-in ALMOND_MISTRAL_VEC_PREFILL=1)
// to eliminate redundant BF16 <-> F32 round-trip passes in GDP prefill (100% bit-exact).
bool launch_linear_f32_to_bf16_out(hipStream_t s, hipblasHandle_t blas, GpuScratch& sc, const DevMat& W_bf16,
                                   const float* X, int T, uint16_t* Y_bf16);
bool launch_linear_bf16_in_f32_out(hipStream_t s, hipblasHandle_t blas, GpuScratch& sc, const DevMat& W_bf16,
                                   const uint16_t* X_bf16, int T, float* Y);

// Concatenate two [T, E] tensors -> [T, 2*E] (for MTP eh_proj input).
void launch_concat_2e(hipStream_t s, const float* a, const float* b, int T, int E, float* out);

// Argmax per row over [T, V] f32 logits -> [T] i32.
void launch_argmax_rows(hipStream_t s, const float* logits, int T, int V, int32_t* out);

// Fast exact top-K or min_p candidate collector per row (cap 256).
// When want_k > 0, guarantees all exact top-`want_k` logits are included.
// When want_k <= 0, collects every logit >= row_max - max_delta (exact min_p support).
// Writes candidate count in `out_cnt[t]` or -1 on overflow (caller falls back to full vocab).
void launch_topk_cand_rows(hipStream_t s, const float* logits, int T, int V, int want_k, float max_delta,
                           float* out_vals, int32_t* out_ids, int32_t* out_cnt);

// Opt-in (ALMOND_MISTRAL_FUSE=1) zero-loss launch fusions for decode/verify (T=1..4, exact FP32 X).
// Returns true if the fused kernel ran; caller falls back to separate calls otherwise.
bool launch_gdp_proj_fused(hipStream_t s, GpuScratch& sc, const DevMat& wqkv, const DevMat& wgate,
                           const DevMat& walpha, const DevMat& wbeta,
                           const float* X, int T,
                           float* y_qkv, float* y_gate, float* y_alpha, float* y_beta);
bool launch_qkv_fused(hipStream_t s, const DevMat& wq, const DevMat& wk, const DevMat& wv,
                      const float* X, int T, float* y_q, float* y_k, float* y_v);
bool launch_linear_relu2_fused(hipStream_t s, GpuScratch& sc, const DevMat& W, const float* X, int T,
                               float clamp_scale, float* Y);

// Opt-in (ALMOND_MISTRAL_VISION_GPU=1) Pixtral ViT GPU kernels (zero extra VRAM, runs inside existing scratch).
void launch_rms_norm_f32_to_bf16(hipStream_t s, const float* x, const float* w, int T, int D, float eps,
                                 uint16_t* out_bf16);
void launch_pixtral_rope_2d_bf16(hipStream_t s, uint16_t* x, const int32_t* pos_h, const int32_t* pos_w,
                                 int N, int H, int D, float theta);
bool launch_vit_flash_attn_bf16(hipStream_t s, const uint16_t* Q, const uint16_t* K, const uint16_t* V,
                                uint16_t* O, int N, int H, int D, float scale);
void launch_swiglu_bf16_inplace(hipStream_t s, uint16_t* h1, const uint16_t* h3, int n);
void launch_vit_patch_merge_bf16(hipStream_t s, const float* x_f32, const int32_t* merge_idx,
                                 uint16_t* out_bf16, int N_m, int m2, int D);
void launch_add_bias_gelu_bf16_inplace(hipStream_t s, uint16_t* x, const float* bias, int T, int D, bool gelu_tanh);
void launch_add_bias_f32_inplace(hipStream_t s, float* x, const float* bias, int T, int D);

}  // namespace almond::mistral
