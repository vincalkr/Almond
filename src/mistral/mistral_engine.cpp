// src/mistral/mistral_engine.cpp - native Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) path of almond-engine:
// 40 blocks (32 GDP P=3 Householder recurrent + 8 Sparse MQA DSA top-2048), 3-stream HyperConnections,
// 28 Latent-Shortcut MXFP4 MoE layers + 4 dense clamped-ReLU^2 FFN layers + 8 no-FFN layers,
// 256K resident Q8_0 KV cache, asymmetric 2-GPU layer split (Card 1 100% static VRAM, Card 0 VRAM experts +
// 12-thread AVX-512 VNNI CPU expert pool overlapped with GPU), native MTP (blk.40) speculative decoding with
// lossless GDP state rollback, and native Pixtral ViT vision encoder on CPU (MMI1).
//
// Dispatched via --mistral in src/engine_main.cpp.
#include "mistral_cpu_moe.hpp"
#include "mistral_kernels.cuh"
#include "mistral_model.hpp"
#include "mistral_vision.hpp"

#include "../grammar/gmask.h"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "mistral: %s\n", m.c_str());
    std::printf("ERR %s\n", m.c_str());
    std::fflush(stdout);
    std::exit(1);
}

#define HIP_CHECK(expr)                                                                                 \
    do {                                                                                                \
        hipError_t _e = (expr);                                                                         \
        if (_e != hipSuccess)                                                                           \
            die(std::string(#expr) + " failed: " + hipGetErrorString(_e));                              \
    } while (0)

using namespace almond::mistral;

constexpr int WORK_UBATCH = 256;  // inner non-MoE / VRAM-flush tile size (keeps GPU scratch tiny)
constexpr int MAX_UBATCH = 8192;  // max MoE prefill batch (reads each CPU expert ONCE per up to 8192 tokens!)
constexpr int IDX_CHUNK = 16;     // slice indexer scoring into <=16 rows to keep idx_scores <= 16 MiB at 256K
constexpr int MAX_SPEC = 6;     // max speculative verify window (1 + up to 5 drafts)
constexpr int32_t kImgToken = 10;

struct Opts {
    std::string model;
    std::string mtp;
    std::string mmproj;
    std::vector<int> gpus = {0, 1};
    int split_l0 = 24;   // layers 0..split_l0-1 on gpu[0], split_l0..39 + output + MTP on gpu[1]
    double reserve_gb = 0.5;
    int64_t max_ctx = 262144;
    int ubatch = 128;
    int cpu_threads = 12;
    int spec_steps = 3;
    std::string expert_profile;
    std::string expert_profile_save;
    double expert_profile_save_every = 10.0;
    bool serve = false;
    int bench = 0;
    std::string ppl_file;
    int ppl_ctx = 1024;
    std::string dump_logits;
    std::string prompt_ids;
    std::vector<int32_t> eos = {2};
};

struct LayerGpu {
    int dev_idx = 0;
    MixerKind mixer = MixerKind::GDP;
    FfnKind ffn = FfnKind::None;
    bool is_mtp = false;

    float *attn_norm = nullptr, *ffn_norm = nullptr;
    float *hc_attn_read = nullptr, *hc_attn_ret = nullptr, *hc_attn_write = nullptr;
    float *hc_ffn_read = nullptr, *hc_ffn_ret = nullptr, *hc_ffn_write = nullptr;
    float *hc_moe_read = nullptr;

    // Attention / GDP weights
    DevMat wqkv;        // GDP: fused [16896, 3072] BF16
    DevMat wq, wk, wv;  // SparseMQA
    DevMat wgate, wo;
    DevMat ssm_alpha, ssm_beta;
    float *ssm_conv1d = nullptr, *ssm_a = nullptr, *ssm_dt = nullptr, *ssm_norm = nullptr;

    // Indexer
    DevMat idx_q_b, idx_k, idx_proj;
    float *idx_q_norm_w = nullptr, *idx_q_norm_b = nullptr;
    float *idx_k_norm_w = nullptr, *idx_k_norm_b = nullptr;

    // Dense FFN
    DevMat ffn_up, ffn_down;

    // MoE
    float *ffn_pre_exp_norm = nullptr, *exp_probs_b = nullptr, *ffn_routed_norm = nullptr;
    DevMat ffn_gate_inp, ffn_latent_down, ffn_latent_up;
    DevMat ffn_up_shexp, ffn_down_shexp;

    // Routed experts (MXFP4 or IQ2_XXS) split between VRAM (16-byte aligned SoA) and CPU RAM
    ggml_type exp_type = GGML_TYPE_MXFP4;
    bool col_down = false;
    int n_vram_exps = 0;
    uint4* gpu_up_qs = nullptr;        // MXFP4: [n_vram_exps, exp_ff, latent/32]
    uint8_t* gpu_up_e = nullptr;       // MXFP4: [n_vram_exps, exp_ff, latent/32]
    uint4* gpu_down_qs = nullptr;      // MXFP4: [n_vram_exps, latent, exp_ff/32]
    uint8_t* gpu_down_e = nullptr;     // MXFP4: [n_vram_exps, latent, exp_ff/32]
    uint2* gpu_up_iq_qs = nullptr;     // IQ2_XXS: [n_vram_exps, exp_ff, latent/256, 8]
    uint16_t* gpu_up_iq_d = nullptr;   // IQ2_XXS: [n_vram_exps, exp_ff, latent/256]
    uint2* gpu_down_iq_qs = nullptr;   // IQ2_XXS: [n_vram_exps, latent, exp_ff/256, 8]
    uint16_t* gpu_down_iq_d = nullptr; // IQ2_XXS: [n_vram_exps, latent, exp_ff/256]
    int32_t* d_exp_vram_idx = nullptr; // [n_experts] -> slot in gpu_* arrays, or -1 if CPU
    std::vector<int32_t> h_vram_idx;   // [n_experts] -> slot in gpu_* arrays, or -1 if CPU
    std::vector<uint8_t> h_on_gpu;     // [n_experts] 1=VRAM, 0=CPU
    std::vector<uint64_t> exp_hits;    // [n_experts] usage count for --expert-profile-save
    std::vector<uint32_t> ema_hits;    // [n_experts] decayed hit score for ALMOND_MISTRAL_ADAPT=1
    const uint8_t* host_up_exps = nullptr;
    const uint8_t* host_down_exps = nullptr;

    // MTP
    DevMat nextn_eh_proj;
    float *nextn_enorm = nullptr, *nextn_hnorm = nullptr, *nextn_head_norm = nullptr;

    // Per-layer persistent state on GPU
    float* gdp_conv_hist = nullptr;  // [3, 16896]
    float* gdp_state = nullptr;      // [24, 64, 128]
    // Speculative verify snapshots (MAX_SPEC slots)
    float* gdp_conv_snap = nullptr;  // [MAX_SPEC, 3, 16896]
    float* gdp_state_snap = nullptr; // [MAX_SPEC, 24, 64, 128]

    // Sparse MQA resident Q8_0 KV cache
    uint8_t* k_cache = nullptr;      // [max_ctx, 256/32 * 34]
    uint8_t* v_cache = nullptr;      // [max_ctx, 256/32 * 34]
    uint8_t* k_idx_cache = nullptr;  // [max_ctx, 128/32 * 34]
};

struct DevCtx {
    int hip_id = 0;
    hipStream_t stream = nullptr;
    hipblasHandle_t blas = nullptr;
    GpuScratch sc;
    std::vector<void*> allocs;

    // Reusable activation buffers [MAX_UBATCH, ...]
    float* streams = nullptr;        // [MAX_UBATCH, 3, E]
    size_t streams_bytes = 0;
    float* x_norm = nullptr;         // [MAX_UBATCH, E]
    float* shortcut = nullptr;       // [MAX_UBATCH, E]
    float* mixer_out = nullptr;      // [MAX_UBATCH, E]
    float* qkv = nullptr;            // [MAX_UBATCH, 16896]
    float* conv_out = nullptr;       // [MAX_UBATCH, 16896]
    float* gate = nullptr;           // [MAX_UBATCH, 1536]
    float* decay = nullptr;          // [MAX_UBATCH, 24]
    float* beta = nullptr;           // [MAX_UBATCH, 72]
    float* gdp_o = nullptr;          // [WORK_UBATCH, gdp_inner]
    float* gdp_onorm = nullptr;      // [WORK_UBATCH, gdp_inner]
    uint16_t* gdp_gate_all = nullptr;  // [MAX_UBATCH, gdp_inner] BF16 (enables dequant-once wqkv/wgate/wo!)
    uint16_t* gdp_onorm_all = nullptr; // [MAX_UBATCH, gdp_inner] BF16

    float* sp_q = nullptr;           // [MAX_UBATCH, 4096]
    float* sp_k = nullptr;           // [MAX_UBATCH, 256]
    float* sp_v = nullptr;           // [MAX_UBATCH, 256]
    float* sp_attn = nullptr;        // [MAX_UBATCH, 4096]
    float* idx_qin = nullptr;        // [MAX_UBATCH, 3072]
    float* idx_q = nullptr;          // [MAX_UBATCH, 512]
    float* idx_k = nullptr;          // [MAX_UBATCH, 128]
    float* idx_w = nullptr;          // [MAX_UBATCH, 4]

    float* ffn_mid = nullptr;        // [MAX_UBATCH, 12288]
    float* ffn_out = nullptr;        // [MAX_UBATCH, E]
    float* router_logits = nullptr;  // [MAX_UBATCH, 512]
    int32_t* topk_ids = nullptr;     // [MAX_UBATCH, 10]
    float* topk_w = nullptr;         // [MAX_UBATCH, 10]
    float* latent_in = nullptr;      // [MAX_UBATCH, 768]
    float* latent_sum = nullptr;     // [MAX_UBATCH, 768]
    float* latent_cpu = nullptr;     // [MAX_UBATCH, 768]
    float* latent_norm = nullptr;    // [MAX_UBATCH, 768]
    float* routed_out = nullptr;     // [MAX_UBATCH, E]
    float* shared_hid = nullptr;     // [MAX_UBATCH, 4096]
    float* shared_out = nullptr;     // [MAX_UBATCH, E]

    // Head / MTP scratch (on last GPU)
    float* final_h = nullptr;        // [MAX_UBATCH, E]
    float* logits = nullptr;         // [MAX_UBATCH, V] (allocated lazily for up to 16 rows or 1 row)
    int32_t* argmax = nullptr;       // [MAX_UBATCH]
    float* mtp_e = nullptr;          // [MAX_UBATCH, E]
    float* mtp_h = nullptr;          // [MAX_UBATCH, E]
    float* mtp_eh = nullptr;         // [MAX_UBATCH, 2*E]
    float* mtp_x = nullptr;          // [MAX_UBATCH, E]
    float* mtp_res = nullptr;        // [MAX_UBATCH, E]
    float* mtp_last_h = nullptr;     // [E]
    float* mtp_draft_h = nullptr;    // [E]
    int logits_cap_rows = 0;

    // Grouped MoE device & pinned host staging buffers (up to 8 tokens per expert group)
    int32_t *d_grp_slot = nullptr, *d_grp_toks = nullptr, *d_grp_pairs = nullptr, *d_grp_cnt = nullptr;
    float* d_grp_w = nullptr;
    int32_t *h_pin_grp_slot = nullptr, *h_pin_grp_toks = nullptr, *h_pin_grp_pairs = nullptr, *h_pin_grp_cnt = nullptr;
    float* h_pin_grp_w = nullptr;
    void* h_pin_grp_raw = nullptr;
    hipEvent_t ev_d2h = nullptr;

    // Pinned host staging for overlapped CPU MoE + fast D2H/H2D
    float* h_pin_latent = nullptr;
    int32_t* h_pin_ids = nullptr;
    float* h_pin_w = nullptr;
    float* h_pin_cpu_out = nullptr;
    float* h_pin_streams = nullptr;

    // Double-buffered pinned staging for parallel adapt_vram_cache()
    uint8_t* h_pin_adapt[2] = {nullptr, nullptr};
    hipEvent_t ev_adapt[2] = {nullptr, nullptr};
    size_t adapt_pin_cap = 0;

    // Dedicated copy stream + double-buffered pinned staging for ALMOND_MISTRAL_PCIE_STREAM=1
    hipStream_t copy_stream = nullptr;
    uint8_t* h_pin_stream[2] = {nullptr, nullptr};
    hipEvent_t ev_stream_start = nullptr;
    hipEvent_t ev_stream_h2d[2] = {nullptr, nullptr};
    hipEvent_t ev_stream_deq[2] = {nullptr, nullptr};
    bool stream_h2d_used[2] = {false, false};
    size_t stream_pin_cap = 0;

    void* dalloc(size_t bytes) {
        if (bytes == 0) return nullptr;
        void* p = nullptr;
        HIP_CHECK(hipSetDevice(hip_id));
        HIP_CHECK(hipMalloc(&p, bytes));
        allocs.push_back(p);
        return p;
    }

    ~DevCtx() {
        (void) hipSetDevice(hip_id);
        if (copy_stream) (void) hipStreamSynchronize(copy_stream);
        if (stream) (void) hipStreamSynchronize(stream);
        for (void* p : allocs) (void) hipFree(p);
        if (h_pin_latent) (void) hipHostFree(h_pin_latent);
        if (h_pin_ids) (void) hipHostFree(h_pin_ids);
        if (h_pin_w) (void) hipHostFree(h_pin_w);
        if (h_pin_cpu_out) (void) hipHostFree(h_pin_cpu_out);
        if (h_pin_streams) (void) hipHostFree(h_pin_streams);
        if (h_pin_grp_raw) (void) hipHostFree(h_pin_grp_raw);
        for (int p = 0; p < 2; ++p) {
            if (h_pin_adapt[p]) (void) hipHostFree(h_pin_adapt[p]);
            if (ev_adapt[p]) (void) hipEventDestroy(ev_adapt[p]);
            if (h_pin_stream[p]) (void) hipHostFree(h_pin_stream[p]);
            if (ev_stream_h2d[p]) (void) hipEventDestroy(ev_stream_h2d[p]);
            if (ev_stream_deq[p]) (void) hipEventDestroy(ev_stream_deq[p]);
        }
        if (ev_stream_start) (void) hipEventDestroy(ev_stream_start);
        if (copy_stream) (void) hipStreamDestroy(copy_stream);
        if (ev_d2h) (void) hipEventDestroy(ev_d2h);
        if (blas) (void) hipblasDestroy(blas);
        if (stream) (void) hipStreamDestroy(stream);
    }
};

struct Sampling {
    float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 0;  // <= 0 disables top_k cap (matches official Mistral sampling)
    float rep = 1.0f, freq = 0.0f, pres = 0.0f;
    int last_n = 64;
    uint64_t seed = 0;
    int grammar_feed = -1, grammar_after = -1;
    std::string grammar;
};

struct Sampler {
    std::mt19937_64 rng{12345};
    std::vector<std::pair<float, int>> cand;
    int sample(float* lg, int V, const Sampling& s, const std::vector<int32_t>& hist) {
        if (s.rep != 1.0f || s.freq != 0.0f || s.pres != 0.0f) {
            std::map<int, int> cnt;
            const size_t from = hist.size() > (size_t) s.last_n ? hist.size() - s.last_n : 0;
            for (size_t i = from; i < hist.size(); ++i) cnt[hist[i]]++;
            for (auto [t, k] : cnt) {
                if (t < 0 || t >= V) continue;
                float& x = lg[t];
                if (s.rep != 1.0f) x = x > 0 ? x / s.rep : x * s.rep;
                x -= s.freq * k + s.pres;
            }
        }
        if (s.temp <= 0.0f) return (int) (std::max_element(lg, lg + V) - lg);
        cand.clear();
        if (s.top_k > 0 && s.top_k < V) {
            const int k = s.top_k;
            const size_t prune_at = (size_t) 4 * (size_t) k;
            float thr = -INFINITY;
            for (int i = 0; i < V; ++i) {
                if (lg[i] <= thr) continue;
                cand.emplace_back(lg[i], i);
                if (cand.size() >= prune_at) {
                    std::nth_element(cand.begin(), cand.begin() + (k - 1), cand.end(),
                                     [](auto& a, auto& b) { return a.first > b.first; });
                    cand.resize(k);
                    thr = std::min_element(cand.begin(), cand.end())->first;
                }
            }
            std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
            if ((int) cand.size() > k) cand.resize(k);
        } else if (s.min_p > 0.0f && s.top_p >= 1.0f) {
            const float mx0 = *std::max_element(lg, lg + V);
            const float thr = mx0 + (float) ((double) s.temp * std::log((double) s.min_p) - 1e-2);
            for (int i = 0; i < V; ++i)
                if (lg[i] >= thr) cand.emplace_back(lg[i], i);
            std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        } else {
            cand.reserve((size_t) V);
            for (int i = 0; i < V; ++i) cand.emplace_back(lg[i], i);
            std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        }
        const float mx = cand[0].first;
        double sum = 0;
        std::vector<double> p(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) sum += p[i] = std::exp((cand[i].first - mx) / s.temp);
        for (auto& x : p) x /= sum;
        size_t keep = cand.size();
        if (s.top_p < 1.0f) {
            double acc = 0;
            for (size_t i = 0; i < cand.size(); ++i) {
                acc += p[i];
                if (acc >= s.top_p) { keep = i + 1; break; }
            }
        }
        if (s.min_p > 0.0f)
            for (size_t i = 1; i < keep; ++i)
                if (p[i] < s.min_p * p[0]) { keep = i; break; }
        double tot = 0;
        for (size_t i = 0; i < keep; ++i) tot += p[i];
        double u = std::uniform_real_distribution<double>(0.0, tot)(rng);
        for (size_t i = 0; i < keep; ++i) {
            u -= p[i];
            if (u <= 0) return cand[i].second;
        }
        return cand[keep - 1].second;
    }

    int sample_cands(const float* vals, const int32_t* ids, int cnt, const Sampling& s) {
        if (cnt <= 0) return 0;
        cand.clear();
        cand.reserve(cnt);
        for (int i = 0; i < cnt; ++i) cand.emplace_back(vals[i], ids[i]);
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) {
            return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
        });
        if (s.temp <= 0.0f) return cand[0].second;
        if (s.top_k > 0 && (int) cand.size() > s.top_k) cand.resize(s.top_k);
        const float mx = cand[0].first;
        double sum = 0;
        std::vector<double> p(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) sum += p[i] = std::exp((cand[i].first - mx) / s.temp);
        for (auto& x : p) x /= sum;
        size_t keep = cand.size();
        if (s.top_p < 1.0f) {
            double acc = 0;
            for (size_t i = 0; i < cand.size(); ++i) {
                acc += p[i];
                if (acc >= s.top_p) { keep = i + 1; break; }
            }
        }
        if (s.min_p > 0.0f)
            for (size_t i = 1; i < keep; ++i)
                if (p[i] < s.min_p * p[0]) { keep = i; break; }
        double tot = 0;
        for (size_t i = 0; i < keep; ++i) tot += p[i];
        double u = std::uniform_real_distribution<double>(0.0, tot)(rng);
        for (size_t i = 0; i < keep; ++i) {
            u -= p[i];
            if (u <= 0) return cand[i].second;
        }
        return cand[keep - 1].second;
    }
};

// Host BF16 -> F32 embedding lookup
inline float host_bf16_to_f32(uint16_t u) {
    uint32_t bits = (uint32_t) u << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

class MistralEngine {
public:
    Opts o;
    ModelHost host;
    std::vector<std::unique_ptr<DevCtx>> devs;
    std::vector<LayerGpu> lgpu;  // 0..39, plus 40 if MTP
    float* d_output_norm = nullptr;
    float* d_hc_head_read = nullptr;
    DevMat d_output;

    std::unique_ptr<CpuMoePool> cpu_pool;
    VisionEncoder vision;
    struct VisCacheEntry {
        uint64_t hash = 0;
        std::string key;
        int32_t width = 0, height = 0;
        size_t rgb_bytes = 0;
        VisionEncoded enc;
    };
    std::vector<VisCacheEntry> vis_cache;
    size_t vis_cache_max = []() -> size_t {
        if (const char* s = std::getenv("ALMOND_VISION_CACHE")) {
            const int v = std::atoi(s);
            return v > 0 ? (size_t) v : 0;
        }
        return 256;
    }();

    Sampler smp;
    GrammarVocab gvoc;
    GrammarMask gm;
    std::vector<float> gbuf;
    bool gcut = false;
    std::atomic<bool>* stop = nullptr;

    // Live sequence state
    std::vector<int32_t> cache;
    std::vector<int64_t> ckey;
    int64_t mtp_len = 0;
    bool mtp_ready = false;
    std::vector<float> last_h_host;    // [E] trunk h at cache.size()-1
    std::vector<float> prev_h_buf;     // [MAX_SPEC, E] trunk h of last verify window

    // Periodic & prompt-end GDP recurrent state checkpoints in host RAM (~31.65 MB each, up to 32 = ~1.0 GiB)
    // Allows lossless prefix reuse even when an agent turn edits/strips assistant <think> or tool call tokens!
    struct GdpSnapshot {
        size_t pos = 0;
        int64_t mtp_len = 0;
        bool is_prompt_end = false;
        std::vector<float> last_h;
        std::vector<float> conv_all;   // 32 GDP layers * 3 * C floats
        std::vector<float> state_all;  // 32 GDP layers * H * V * K floats
    };
    static constexpr size_t MAX_GDP_SNAPS = 32;
    static constexpr size_t GDP_SNAP_STRIDE = 2048;
    std::vector<GdpSnapshot> snaps;

    // Fast exact GPU top-k / min_p sampling candidate buffers (populated when use_fast_topk=true)
    bool use_fast_topk = false;
    int fast_topk_k = 64;
    float fast_topk_delta = 0.0f;
    std::vector<float> h_topk_vals;    // [n_out * 256]
    std::vector<int32_t> h_topk_ids;   // [n_out * 256]
    std::vector<int32_t> h_topk_cnt;   // [n_out], -1 on overflow -> full fallback

    bool configure_fast_topk(const Sampling& s, bool greedy) {
        if (greedy || gm.active() || s.rep != 1.0f || s.freq != 0.0f || s.pres != 0.0f) {
            use_fast_topk = false;
            return false;
        }
        if (s.top_k > 0 && s.top_k <= 64) {
            use_fast_topk = true;
            fast_topk_k = s.top_k;
            fast_topk_delta = 0.0f;
            return true;
        }
        if (s.top_k <= 0 && s.min_p > 0.0f && s.top_p >= 1.0f && s.temp > 0.0f) {
            const double d = -(double) s.temp * std::log((double) s.min_p) + 1e-2;
            if (std::isfinite(d) && d > 0.0 && d < 64.0) {
                use_fast_topk = true;
                fast_topk_k = 0;
                fast_topk_delta = (float) d;
                return true;
            }
        }
        use_fast_topk = false;
        return false;
    }

    // Request image overrides
    std::vector<float> img_buf;
    const int64_t* rq_key = nullptr;
    const int32_t* rq_img = nullptr;

    int64_t drafts_offered = 0, drafts_accepted = 0;
    int64_t stat_vram_exps = 0, stat_cpu_exps = 0, stat_pcie_exps = 0;
    bool prof = std::getenv("ALMOND_MISTRAL_PROF") != nullptr;
    bool mtp_tail = (std::getenv("ALMOND_MISTRAL_MTP_TAIL") && std::getenv("ALMOND_MISTRAL_MTP_TAIL")[0] == '1');
    bool use_fuse = (std::getenv("ALMOND_MISTRAL_FUSE") && std::getenv("ALMOND_MISTRAL_FUSE")[0] == '1');
    bool use_vec_prefill = (std::getenv("ALMOND_MISTRAL_VEC_PREFILL") &&
                            std::getenv("ALMOND_MISTRAL_VEC_PREFILL")[0] == '1');
    bool use_bf16_xfer = (std::getenv("ALMOND_MISTRAL_BF16_XFER") &&
                          std::getenv("ALMOND_MISTRAL_BF16_XFER")[0] == '1');
    bool use_pcie_stream = (std::getenv("ALMOND_MISTRAL_PCIE_STREAM") &&
                            std::getenv("ALMOND_MISTRAL_PCIE_STREAM")[0] == '1');
    int pcie_min_c = [] {
        const char* e = std::getenv("ALMOND_MISTRAL_PCIE_MIN_C");
        return e ? std::max(1, std::atoi(e)) : 48;
    }();
    double pcie_frac = [] {
        const char* e = std::getenv("ALMOND_MISTRAL_PCIE_FRAC");
        return e ? std::clamp(std::atof(e), 0.0, 0.95) : 0.45;
    }();
    double pcie_dev1_frac = [] {
        const char* e = std::getenv("ALMOND_MISTRAL_PCIE_DEV1_FRAC");
        return e ? std::clamp(std::atof(e), 0.0, 0.95) : 0.0;
    }();
    bool adapt_vram = (std::getenv("ALMOND_MISTRAL_ADAPT") && std::getenv("ALMOND_MISTRAL_ADAPT")[0] == '1');
    int adapt_max = [] {
        const char* e = std::getenv("ALMOND_MISTRAL_ADAPT_MAX");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    int adapt_decode = [] {
        const char* e = std::getenv("ALMOND_MISTRAL_ADAPT_DECODE");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    bool lazy_mtp = (std::getenv("ALMOND_MISTRAL_LAZY_MTP") && std::getenv("ALMOND_MISTRAL_LAZY_MTP")[0] == '1');
    bool use_vision_gpu = (std::getenv("ALMOND_MISTRAL_VISION_GPU") &&
                           std::getenv("ALMOND_MISTRAL_VISION_GPU")[0] == '1');
    int64_t stat_adapt_swaps = 0;
    double t_gdp_lin = 0, t_gdp_rec = 0, t_sparse = 0, t_dense = 0, t_moe_gpu = 0, t_moe_cpu = 0, t_head = 0, t_mtp = 0;
    double t_moe_pre = 0, t_moe_mxfp4 = 0, t_moe_pcie = 0, t_moe_shexp = 0, t_moe_post = 0;
    void prof_reset() {
        t_gdp_lin = t_gdp_rec = t_sparse = t_dense = t_moe_gpu = t_moe_cpu = t_head = t_mtp = 0;
        t_moe_pre = t_moe_mxfp4 = t_moe_pcie = t_moe_shexp = t_moe_post = 0;
        stat_pcie_exps = 0;
    }
    void prof_dump(const char* tag) const {
        if (!prof) return;
        if (stat_pcie_exps > 0 || t_moe_pcie > 0.0) {
            std::fprintf(stderr, "prof %-6s: gdp_lin=%.1f gdp_rec=%.1f sparse=%.1f dense=%.1f moe=%.1f (pre=%.1f mxfp4=%.1f pcie=%.1f[%lld] shexp=%.1f cpu_w=%.1f post=%.1f) head=%.1f mtp=%.1f ms\n",
                         tag, t_gdp_lin, t_gdp_rec, t_sparse, t_dense, t_moe_gpu,
                         t_moe_pre, t_moe_mxfp4, t_moe_pcie, (long long) stat_pcie_exps, t_moe_shexp, t_moe_cpu, t_moe_post, t_head, t_mtp);
        } else {
            std::fprintf(stderr, "prof %-6s: gdp_lin=%.1f gdp_rec=%.1f sparse=%.1f dense=%.1f moe=%.1f (pre=%.1f mxfp4=%.1f shexp=%.1f cpu_w=%.1f post=%.1f) head=%.1f mtp=%.1f ms\n",
                         tag, t_gdp_lin, t_gdp_rec, t_sparse, t_dense, t_moe_gpu,
                         t_moe_pre, t_moe_mxfp4, t_moe_shexp, t_moe_cpu, t_moe_post, t_head, t_mtp);
        }
    }

    Clock::time_point last_prof_save = Clock::now();
    bool save_expert_profile() {
        if (o.expert_profile_save.empty()) return false;
        const std::string tmp = o.expert_profile_save + ".tmp";
        FILE* pf = std::fopen(tmp.c_str(), "wb");
        if (!pf) return false;
        const uint32_t hdr[3] = {1u, (uint32_t) lgpu.size(), (uint32_t) host.hp.n_experts};
        bool ok = std::fwrite("MEXP", 1, 4, pf) == 4 && std::fwrite(hdr, 4, 3, pf) == 3;
        for (const auto& lg : lgpu) {
            if (!ok) break;
            std::vector<uint64_t> cnt(host.hp.n_experts, 0);
            if (lg.exp_hits.size() == cnt.size()) cnt = lg.exp_hits;
            ok = std::fwrite(cnt.data(), 8, cnt.size(), pf) == cnt.size();
        }
        if (std::fclose(pf) != 0) ok = false;
        if (ok && std::rename(tmp.c_str(), o.expert_profile_save.c_str()) == 0) {
            last_prof_save = Clock::now();
            std::fprintf(stderr, "mistral: saved expert profile to %s\n", o.expert_profile_save.c_str());
            return true;
        }
        std::remove(tmp.c_str());
        return false;
    }

    int last_dev() const { return (int) devs.size() - 1; }

    void embed_tokens_host(const int32_t* tok, int T, const int32_t* img_rows, std::vector<float>& out) const {
        const int E = host.hp.n_embd;
        out.resize((size_t) T * E);
        for (int t = 0; t < T; ++t) {
            float* dst = out.data() + (size_t) t * E;
            if (img_rows && img_rows[t] >= 0) {
                std::memcpy(dst, img_buf.data() + (size_t) img_rows[t] * E, (size_t) E * sizeof(float));
            } else {
                const int32_t id = std::clamp(tok[t], 0, host.hp.n_vocab - 1);
                if (host.tok_embd.type == GGML_TYPE_BF16) {
                    const uint16_t* src = reinterpret_cast<const uint16_t*>(host.tok_embd.data) + (size_t) id * E;
                    for (int i = 0; i < E; ++i) dst[i] = host_bf16_to_f32(src[i]);
                } else if (host.tok_embd.type == GGML_TYPE_Q8_0) {
                    const int nb = E / 32;
                    const uint8_t* row = host.tok_embd.data + (size_t) id * nb * 34;
                    for (int b = 0; b < nb; ++b) {
                        const uint8_t* blk = row + b * 34;
                        uint16_t dh;
                        std::memcpy(&dh, blk, 2);
                        const float d = ggml_fp16_to_fp32(dh);
                        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
                        for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * (float) q[j];
                    }
                } else if (host.tok_embd.type == GGML_TYPE_F16) {
                    const uint16_t* src = reinterpret_cast<const uint16_t*>(host.tok_embd.data) + (size_t) id * E;
                    for (int i = 0; i < E; ++i) dst[i] = ggml_fp16_to_fp32(src[i]);
                } else {
                    const float* src = reinterpret_cast<const float*>(host.tok_embd.data) + (size_t) id * E;
                    std::memcpy(dst, src, (size_t) E * sizeof(float));
                }
            }
        }
    }

    static void repack_q8_0_soa(const uint8_t* src, size_t n_blocks, std::vector<int8_t>& qs, std::vector<uint16_t>& d) {
        qs.resize(n_blocks * 32);
        d.resize(n_blocks);
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = src + b * 34;
            std::memcpy(&d[b], blk, 2);
            std::memcpy(qs.data() + b * 32, blk + 2, 32);
        }
    }

    static void repack_iq4_nl_soa(const uint8_t* src, size_t n_blocks, int n_threads,
                                  std::vector<uint8_t>& qs, std::vector<uint16_t>& d) {
        qs.resize(n_blocks * 16);
        d.resize(n_blocks);
        const int nt = (n_blocks >= 8192) ? std::max(1, std::min(n_threads, 12)) : 1;
        auto work = [&](int tid) {
            const size_t b0 = (n_blocks * (size_t) tid) / (size_t) nt;
            const size_t b1 = (n_blocks * (size_t) (tid + 1)) / (size_t) nt;
            for (size_t b = b0; b < b1; ++b) {
                const uint8_t* blk = src + b * 18;
                std::memcpy(&d[b], blk, 2);
                std::memcpy(qs.data() + b * 16, blk + 2, 16);
            }
        };
        if (nt == 1) {
            work(0);
        } else {
            std::vector<std::thread> ths;
            ths.reserve(nt);
            for (int t = 0; t < nt; ++t) ths.emplace_back(work, t);
            for (auto& th : ths) th.join();
        }
    }

    static void repack_q6_K_soa(const uint8_t* src, size_t n_blocks, int n_threads,
                                std::vector<uint8_t>& ql, std::vector<uint8_t>& qh,
                                std::vector<uint8_t>& sc, std::vector<uint16_t>& d) {
        ql.resize(n_blocks * 128);
        qh.resize(n_blocks * 64);
        sc.resize(n_blocks * 16);
        d.resize(n_blocks);
        const int nt = (n_blocks >= 4096) ? std::max(1, std::min(n_threads, 12)) : 1;
        auto work = [&](int tid) {
            const size_t b0 = (n_blocks * (size_t) tid) / (size_t) nt;
            const size_t b1 = (n_blocks * (size_t) (tid + 1)) / (size_t) nt;
            for (size_t b = b0; b < b1; ++b) {
                const uint8_t* blk = src + b * 210;
                std::memcpy(ql.data() + b * 128, blk, 128);
                std::memcpy(qh.data() + b * 64, blk + 128, 64);
                std::memcpy(sc.data() + b * 16, blk + 192, 16);
                std::memcpy(&d[b], blk + 208, 2);
            }
        };
        if (nt == 1) {
            work(0);
        } else {
            std::vector<std::thread> ths;
            ths.reserve(nt);
            for (int t = 0; t < nt; ++t) ths.emplace_back(work, t);
            for (auto& th : ths) th.join();
        }
    }

    DevMat upload_mat(DevCtx& dc, const HostTensor& ht) {
        DevMat m;
        m.type = ht.type;
        m.n_in = (int) ht.ne[0];
        m.n_out = (int) ht.ne[1];
        m.nbytes = ht.nbytes;
        m.row_bytes = m.n_out > 0 ? m.nbytes / m.n_out : 0;
        if (ht.type == GGML_TYPE_Q8_0 && (m.n_in & 31) == 0) {
            const size_t n_blocks = (size_t) m.n_out * (size_t) (m.n_in / 32);
            std::vector<int8_t> hqs;
            std::vector<uint16_t> hd;
            repack_q8_0_soa(ht.data, n_blocks, hqs, hd);
            m.ptr = dc.dalloc(hqs.size());
            m.q8_d = dc.dalloc(hd.size() * sizeof(uint16_t));
            HIP_CHECK(hipMemcpy(m.ptr, hqs.data(), hqs.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(m.q8_d, hd.data(), hd.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
            return m;
        }
        if (ht.type == GGML_TYPE_IQ4_NL && (m.n_in & 31) == 0) {
            const size_t n_blocks = (size_t) m.n_out * (size_t) (m.n_in / 32);
            std::vector<uint8_t> hqs;
            std::vector<uint16_t> hd;
            repack_iq4_nl_soa(ht.data, n_blocks, o.cpu_threads, hqs, hd);
            const size_t off_d = (hqs.size() + 15u) & ~size_t(15u);
            uint8_t* base = (uint8_t*) dc.dalloc(off_d + hd.size() * sizeof(uint16_t));
            m.ptr = base;
            m.q8_d = base + off_d;
            HIP_CHECK(hipMemcpy(m.ptr, hqs.data(), hqs.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(m.q8_d, hd.data(), hd.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
            return m;
        }
        if (ht.type == GGML_TYPE_Q6_K && (m.n_in & 255) == 0) {
            const size_t n_blocks = (size_t) m.n_out * (size_t) (m.n_in / 256);
            std::vector<uint8_t> hql, hqh, hsc;
            std::vector<uint16_t> hd;
            repack_q6_K_soa(ht.data, n_blocks, o.cpu_threads, hql, hqh, hsc, hd);
            // Single allocation with 16-byte aligned sub-offsets avoids hipMalloc page-granule waste (~70 experts saved).
            auto a16 = [](size_t v) { return (v + 15u) & ~size_t(15u); };
            const size_t off_qh = a16(hql.size());
            const size_t off_sc = off_qh + a16(hqh.size());
            const size_t off_d  = off_sc + a16(hsc.size());
            const size_t tot = off_d + hd.size() * sizeof(uint16_t);
            uint8_t* base = (uint8_t*) dc.dalloc(tot);
            m.ptr = base;
            m.q6_qh = base + off_qh;
            m.q6_sc = base + off_sc;
            m.q6_d  = base + off_d;
            HIP_CHECK(hipMemcpy(m.ptr, hql.data(), hql.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(m.q6_qh, hqh.data(), hqh.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(m.q6_sc, hsc.data(), hsc.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(m.q6_d, hd.data(), hd.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
            return m;
        }
        m.ptr = dc.dalloc(m.nbytes);
        HIP_CHECK(hipMemcpy(m.ptr, ht.data, m.nbytes, hipMemcpyHostToDevice));
        return m;
    }

    float* upload_f32(DevCtx& dc, const HostTensor& ht) {
        if (!ht.valid()) return nullptr;
        const size_t n = (size_t) ht.nelements();
        if (ht.type == GGML_TYPE_F32) {
            float* p = (float*) dc.dalloc(ht.nbytes);
            HIP_CHECK(hipMemcpy(p, ht.data, ht.nbytes, hipMemcpyHostToDevice));
            return p;
        }
        std::vector<float> tmp(n);
        if (ht.type == GGML_TYPE_BF16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(ht.data);
            for (size_t i = 0; i < n; ++i) tmp[i] = host_bf16_to_f32(src[i]);
        } else if (ht.type == GGML_TYPE_F16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(ht.data);
            for (size_t i = 0; i < n; ++i) tmp[i] = ggml_fp16_to_fp32(src[i]);
        } else {
            die("upload_f32: unsupported type " + std::string(ggml_type_name(ht.type)) + " for " + ht.name);
        }
        float* p = (float*) dc.dalloc(n * sizeof(float));
        HIP_CHECK(hipMemcpy(p, tmp.data(), n * sizeof(float), hipMemcpyHostToDevice));
        return p;
    }

    float* upload_hc_diag(DevCtx& dc, const HostTensor& ht) {
        const float* src = reinterpret_cast<const float*>(ht.data);
        float diag[3] = {src[0], src[4], src[8]};
        float* p = (float*) dc.dalloc(3 * sizeof(float));
        HIP_CHECK(hipMemcpy(p, diag, 3 * sizeof(float), hipMemcpyHostToDevice));
        return p;
    }

    void init_dev_workspace(DevCtx& dc, bool is_last) {
        HIP_CHECK(hipSetDevice(dc.hip_id));
        const HParams& hp = host.hp;
        const int E = hp.n_embd;
        const int C = hp.gdp_channels();
        const int max_ff = std::max(12288, hp.max_dense_ff());
        const int max_proj = std::max(C, max_ff);

        // Scratch for hipblas BF16 prefill & quantized-to-BF16 dequant (sized strictly to largest quantized matrix on this GPU)
        size_t max_deq_elems = 0;
        auto track_deq = [&](const HostTensor& ht) {
            if (ht.valid() && (ht.type == GGML_TYPE_Q8_0 || ht.type == GGML_TYPE_IQ4_NL || ht.type == GGML_TYPE_Q6_K)) {
                const size_t el = (size_t) ht.ne[0] * (size_t) ht.ne[1];
                if (el > max_deq_elems) max_deq_elems = el;
            }
        };
        for (int il = 0; il < (int) host.layers.size(); ++il) {
            const LayerHost& lh = host.layers[il];
            track_deq(lh.wq); track_deq(lh.wk); track_deq(lh.wv); track_deq(lh.wgate); track_deq(lh.wo);
            track_deq(lh.ffn_up); track_deq(lh.ffn_down);
            track_deq(lh.ffn_latent_down); track_deq(lh.ffn_latent_up);
            track_deq(lh.ffn_up_shexp); track_deq(lh.ffn_down_shexp);
        }
        // For fused wqkv on GDP layers, account for full [C, E] when any layer is quantized
        for (const LayerHost& lh : host.layers) {
            if (lh.wq.valid() && (lh.wq.type == GGML_TYPE_Q8_0 || lh.wq.type == GGML_TYPE_IQ4_NL)) {
                const size_t el = (size_t) C * (size_t) E;
                if (el > max_deq_elems) max_deq_elems = el;
                break;
            }
        }
        // Note: output.weight [V, E] is NOT dequanted into bf16 (only called for <= MAX_SPEC rows via GEMV)
        // Non-MoE scratch stays sized to WORK_UBATCH (256) so MAX_UBATCH=2048 adds only ~142 MiB/GPU!
        dc.sc.bf16_a_bytes = (size_t) WORK_UBATCH * max_proj * 2;
        dc.sc.bf16_b_bytes = (size_t) WORK_UBATCH * max_proj * 2;
        dc.sc.q8_deq_bytes = max_deq_elems * 2;
        dc.sc.bf16_a = dc.dalloc(dc.sc.bf16_a_bytes);
        dc.sc.bf16_b = dc.dalloc(dc.sc.bf16_b_bytes);
        if (dc.sc.q8_deq_bytes > 0) dc.sc.q8_deq = dc.dalloc(dc.sc.q8_deq_bytes);

        dc.sc.idx_scores = (float*) dc.dalloc((size_t) IDX_CHUNK * o.max_ctx * sizeof(float));
        dc.sc.idx_topk = (int32_t*) dc.dalloc((size_t) WORK_UBATCH * hp.idx_topk * sizeof(int32_t));
        dc.sc.idx_hist = (uint32_t*) dc.dalloc((size_t) IDX_CHUNK * 256 * sizeof(uint32_t));
        dc.sc.idx_meta = (uint32_t*) dc.dalloc((size_t) IDX_CHUNK * 8 * sizeof(uint32_t));
        dc.sc.attn_partial = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.n_head * 8 * (hp.head_dim + 2) * sizeof(float));
        dc.sc.moe_hid = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.top_k * hp.exp_ff * sizeof(float));
        dc.sc.moe_q8 = (int8_t*) dc.dalloc((size_t) WORK_UBATCH * hp.top_k * hp.exp_ff);
        dc.sc.moe_d8 = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.top_k * (hp.exp_ff / 32) * sizeof(float));

        const int buf_ubatch = std::clamp(o.ubatch, WORK_UBATCH, MAX_UBATCH);
        // Full buf_ubatch buffers (sized strictly to --ubatch so smaller configs pay zero extra VRAM!)
        dc.streams_bytes = (size_t) buf_ubatch * 3 * E * sizeof(float);
        dc.streams = (float*) dc.dalloc(dc.streams_bytes);
        dc.topk_ids = (int32_t*) dc.dalloc((size_t) buf_ubatch * hp.top_k * sizeof(int32_t));
        dc.topk_w = (float*) dc.dalloc((size_t) buf_ubatch * hp.top_k * sizeof(float));
        dc.latent_in = (float*) dc.dalloc((size_t) buf_ubatch * hp.moe_latent * sizeof(float));
        dc.latent_sum = (float*) dc.dalloc((size_t) buf_ubatch * hp.moe_latent * sizeof(float));
        dc.latent_cpu = (float*) dc.dalloc((size_t) buf_ubatch * hp.moe_latent * sizeof(float));

        // Inner WORK_UBATCH buffers (sliced in chunks of <= 256 tokens)
        dc.x_norm = (float*) dc.dalloc((size_t) WORK_UBATCH * E * sizeof(float));
        dc.shortcut = (float*) dc.dalloc((size_t) WORK_UBATCH * E * sizeof(float));
        dc.mixer_out = (float*) dc.dalloc((size_t) WORK_UBATCH * E * sizeof(float));
        dc.qkv = (float*) dc.dalloc((size_t) WORK_UBATCH * C * sizeof(float));
        dc.conv_out = (float*) dc.dalloc((size_t) WORK_UBATCH * C * sizeof(float));
        dc.gate = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.gdp_inner * sizeof(float));
        dc.decay = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.gdp_heads * sizeof(float));
        dc.beta = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.gdp_heads * hp.gdp_p * sizeof(float));
        dc.gdp_o = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.gdp_inner * sizeof(float));
        dc.gdp_onorm = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.gdp_inner * sizeof(float));
        dc.gdp_gate_all = (uint16_t*) dc.dalloc((size_t) buf_ubatch * hp.gdp_inner * sizeof(uint16_t));
        dc.gdp_onorm_all = (uint16_t*) dc.dalloc((size_t) buf_ubatch * hp.gdp_inner * sizeof(uint16_t));

        dc.sp_q = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.n_head * hp.head_dim * sizeof(float));
        dc.sp_k = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.head_dim * sizeof(float));
        dc.sp_v = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.head_dim * sizeof(float));
        dc.sp_attn = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.n_head * hp.head_dim * sizeof(float));
        dc.idx_qin = (float*) dc.dalloc((size_t) WORK_UBATCH * E * sizeof(float));
        dc.idx_q = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.idx_heads * hp.idx_dim * sizeof(float));
        dc.idx_k = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.idx_dim * sizeof(float));
        dc.idx_w = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.idx_heads * sizeof(float));

        dc.ffn_mid = (float*) dc.dalloc((size_t) WORK_UBATCH * max_ff * sizeof(float));
        dc.ffn_out = (float*) dc.dalloc((size_t) WORK_UBATCH * E * sizeof(float));
        dc.router_logits = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.n_experts * sizeof(float));
        dc.latent_norm = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.moe_latent * sizeof(float));
        dc.routed_out = (float*) dc.dalloc((size_t) WORK_UBATCH * E * sizeof(float));
        dc.shared_hid = (float*) dc.dalloc((size_t) WORK_UBATCH * hp.exp_ff * sizeof(float));
        dc.shared_out = (float*) dc.dalloc((size_t) WORK_UBATCH * E * sizeof(float));

        if (is_last) {
            dc.final_h = (float*) dc.dalloc((size_t) WORK_UBATCH * E * sizeof(float));
            dc.argmax = (int32_t*) dc.dalloc((size_t) WORK_UBATCH * sizeof(int32_t));
            dc.sc.topk_vals = (float*) dc.dalloc((size_t) MAX_SPEC * 256 * sizeof(float));
            dc.sc.topk_ids_out = (int32_t*) dc.dalloc((size_t) MAX_SPEC * 256 * sizeof(int32_t));
            dc.sc.topk_cnt = (int32_t*) dc.dalloc((size_t) MAX_SPEC * sizeof(int32_t));
            dc.logits_cap_rows = MAX_SPEC;
            dc.logits = (float*) dc.dalloc((size_t) dc.logits_cap_rows * hp.n_vocab * sizeof(float));
            if (host.has_mtp) {
                dc.mtp_e = (float*) dc.dalloc((size_t) WORK_UBATCH * E * sizeof(float));
                dc.mtp_h = (float*) dc.dalloc((size_t) WORK_UBATCH * E * sizeof(float));
                dc.mtp_eh = (float*) dc.dalloc((size_t) WORK_UBATCH * 2 * E * sizeof(float));
                dc.mtp_x = (float*) dc.dalloc((size_t) WORK_UBATCH * E * sizeof(float));
                dc.mtp_res = (float*) dc.dalloc((size_t) WORK_UBATCH * E * sizeof(float));
                dc.mtp_last_h = (float*) dc.dalloc((size_t) E * sizeof(float));
                dc.mtp_draft_h = (float*) dc.dalloc((size_t) E * sizeof(float));
            }
        }

        const size_t max_grp = (size_t) WORK_UBATCH * hp.top_k;
        const size_t max_flat = std::max(max_grp * 8, (size_t) buf_ubatch * hp.top_k);
        dc.d_grp_slot = (int32_t*) dc.dalloc(max_grp * sizeof(int32_t));
        dc.d_grp_toks = (int32_t*) dc.dalloc(max_flat * sizeof(int32_t));
        dc.d_grp_pairs = (int32_t*) dc.dalloc(max_grp * 8 * sizeof(int32_t));
        dc.d_grp_cnt = (int32_t*) dc.dalloc(max_grp * sizeof(int32_t));
        dc.d_grp_w = (float*) dc.dalloc(max_flat * sizeof(float));
        HIP_CHECK(hipHostMalloc(&dc.h_pin_grp_raw,
                                max_grp * (2 * sizeof(int32_t) + 8 * sizeof(int32_t)) +
                                max_flat * (sizeof(int32_t) + sizeof(float))));
        {
            uint8_t* p = reinterpret_cast<uint8_t*>(dc.h_pin_grp_raw);
            dc.h_pin_grp_slot = reinterpret_cast<int32_t*>(p); p += max_grp * sizeof(int32_t);
            dc.h_pin_grp_cnt = reinterpret_cast<int32_t*>(p);  p += max_grp * sizeof(int32_t);
            dc.h_pin_grp_pairs = reinterpret_cast<int32_t*>(p); p += max_grp * 8 * sizeof(int32_t);
            dc.h_pin_grp_toks = reinterpret_cast<int32_t*>(p); p += max_flat * sizeof(int32_t);
            dc.h_pin_grp_w = reinterpret_cast<float*>(p);
        }
        HIP_CHECK(hipEventCreateWithFlags(&dc.ev_d2h, hipEventDisableTiming));

        HIP_CHECK(hipHostMalloc(&dc.h_pin_latent, (size_t) buf_ubatch * hp.moe_latent * sizeof(float)));
        HIP_CHECK(hipHostMalloc(&dc.h_pin_ids, (size_t) buf_ubatch * hp.top_k * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&dc.h_pin_w, (size_t) buf_ubatch * hp.top_k * sizeof(float)));
        HIP_CHECK(hipHostMalloc(&dc.h_pin_cpu_out, (size_t) buf_ubatch * hp.moe_latent * sizeof(float)));
        HIP_CHECK(hipHostMalloc(&dc.h_pin_streams, (size_t) buf_ubatch * 3 * E * sizeof(float)));
    }

    void ensure_logits_rows(int rows) {
        DevCtx& dc = *devs[last_dev()];
        if (rows <= dc.logits_cap_rows) return;
        HIP_CHECK(hipSetDevice(dc.hip_id));
        dc.logits = (float*) dc.dalloc((size_t) rows * host.hp.n_vocab * sizeof(float));
        dc.logits_cap_rows = rows;
    }

    void load_and_init() {
        const auto t0 = Clock::now();
        if (std::string err = host.load(o.model, o.mtp); !err.empty()) die(err);
        const HParams& hp = host.hp;

        int dev_count = 0;
        HIP_CHECK(hipGetDeviceCount(&dev_count));
        if (dev_count <= 0) die("no HIP devices found");
        if (o.gpus.empty()) o.gpus = {0};
        if ((int) o.gpus.size() > dev_count) o.gpus.resize(dev_count);
        const int ng = (int) o.gpus.size();

        for (int g : o.gpus) {
            auto dc = std::make_unique<DevCtx>();
            dc->hip_id = g;
            HIP_CHECK(hipSetDevice(g));
            HIP_CHECK(hipStreamCreate(&dc->stream));
            if (hipblasCreate(&dc->blas) != HIPBLAS_STATUS_SUCCESS) die("hipblasCreate failed");
            devs.push_back(std::move(dc));
        }

        // Layer-to-GPU assignment: asymmetric 24,16 keeps Card 1 100% static VRAM
        const int total_layers = (int) host.layers.size();
        const int split = (ng == 2) ? std::clamp(o.split_l0, 1, hp.n_layer - 1) : hp.n_layer;
        lgpu.resize(total_layers);

        // Pass 1: upload ALL dense weights, norms, KV caches, GDP states, and head/MTP weights first
        for (int il = 0; il < total_layers; ++il) {
            const LayerHost& lh = host.layers[il];
            LayerGpu& lg = lgpu[il];
            lg.is_mtp = lh.is_mtp;
            lg.mixer = lh.mixer;
            lg.ffn = lh.ffn;
            lg.dev_idx = (ng == 2 && (il >= split || lh.is_mtp)) ? 1 : 0;
            DevCtx& dc = *devs[lg.dev_idx];
            HIP_CHECK(hipSetDevice(dc.hip_id));

            lg.attn_norm = upload_f32(dc, lh.attn_norm);
            if (!lh.is_mtp) {
                lg.hc_attn_read = upload_f32(dc, lh.hc_attn_read);
                lg.hc_attn_ret = upload_hc_diag(dc, lh.hc_attn_mix);
                lg.hc_attn_write = upload_f32(dc, lh.hc_attn_write);
            } else {
                lg.nextn_eh_proj = upload_mat(dc, lh.nextn_eh_proj);
                lg.nextn_enorm = upload_f32(dc, lh.nextn_enorm);
                lg.nextn_hnorm = upload_f32(dc, lh.nextn_hnorm);
                lg.nextn_head_norm = upload_f32(dc, lh.nextn_head_norm);
            }

            lg.wo = upload_mat(dc, lh.wo);
            if (lh.mixer == MixerKind::GDP) {
                // Fuse wq [3072, E] + wk [9216, E] + wv [4608, E] -> wqkv [16896, E] (BF16 or 16B-aligned Q8_0 SoA)
                lg.wqkv.type = lh.wq.type;
                lg.wqkv.n_in = hp.n_embd;
                lg.wqkv.n_out = hp.gdp_channels();
                lg.wqkv.nbytes = lh.wq.nbytes + lh.wk.nbytes + lh.wv.nbytes;
                lg.wqkv.row_bytes = lg.wqkv.nbytes / lg.wqkv.n_out;
                if (lh.wq.type == GGML_TYPE_Q8_0 && lh.wk.type == GGML_TYPE_Q8_0 && lh.wv.type == GGML_TYPE_Q8_0) {
                    const size_t n_q = (size_t) lh.wq.ne[1] * (size_t) (hp.n_embd / 32);
                    const size_t n_k = (size_t) lh.wk.ne[1] * (size_t) (hp.n_embd / 32);
                    const size_t n_v = (size_t) lh.wv.ne[1] * (size_t) (hp.n_embd / 32);
                    std::vector<int8_t> hq, hk, hv;
                    std::vector<uint16_t> dq, dk, dv;
                    repack_q8_0_soa(lh.wq.data, n_q, hq, dq);
                    repack_q8_0_soa(lh.wk.data, n_k, hk, dk);
                    repack_q8_0_soa(lh.wv.data, n_v, hv, dv);
                    lg.wqkv.ptr = dc.dalloc(hq.size() + hk.size() + hv.size());
                    lg.wqkv.q8_d = dc.dalloc((dq.size() + dk.size() + dv.size()) * sizeof(uint16_t));
                    uint8_t* qp = (uint8_t*) lg.wqkv.ptr;
                    uint16_t* dp = (uint16_t*) lg.wqkv.q8_d;
                    HIP_CHECK(hipMemcpy(qp, hq.data(), hq.size(), hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(qp + hq.size(), hk.data(), hk.size(), hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(qp + hq.size() + hk.size(), hv.data(), hv.size(), hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(dp, dq.data(), dq.size() * 2, hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(dp + dq.size(), dk.data(), dk.size() * 2, hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(dp + dq.size() + dk.size(), dv.data(), dv.size() * 2, hipMemcpyHostToDevice));
                } else if (lh.wq.type == GGML_TYPE_IQ4_NL && lh.wk.type == GGML_TYPE_IQ4_NL && lh.wv.type == GGML_TYPE_IQ4_NL) {
                    const size_t n_q = (size_t) lh.wq.ne[1] * (size_t) (hp.n_embd / 32);
                    const size_t n_k = (size_t) lh.wk.ne[1] * (size_t) (hp.n_embd / 32);
                    const size_t n_v = (size_t) lh.wv.ne[1] * (size_t) (hp.n_embd / 32);
                    std::vector<uint8_t> hq, hk, hv;
                    std::vector<uint16_t> dq, dk, dv;
                    repack_iq4_nl_soa(lh.wq.data, n_q, o.cpu_threads, hq, dq);
                    repack_iq4_nl_soa(lh.wk.data, n_k, o.cpu_threads, hk, dk);
                    repack_iq4_nl_soa(lh.wv.data, n_v, o.cpu_threads, hv, dv);
                    const size_t qs_tot = hq.size() + hk.size() + hv.size();
                    const size_t off_d = (qs_tot + 15u) & ~size_t(15u);
                    const size_t d_tot = (dq.size() + dk.size() + dv.size()) * sizeof(uint16_t);
                    uint8_t* base = (uint8_t*) dc.dalloc(off_d + d_tot);
                    lg.wqkv.ptr = base;
                    lg.wqkv.q8_d = base + off_d;
                    uint8_t* qp = base;
                    uint16_t* dp = reinterpret_cast<uint16_t*>(base + off_d);
                    HIP_CHECK(hipMemcpy(qp, hq.data(), hq.size(), hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(qp + hq.size(), hk.data(), hk.size(), hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(qp + hq.size() + hk.size(), hv.data(), hv.size(), hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(dp, dq.data(), dq.size() * 2, hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(dp + dq.size(), dk.data(), dk.size() * 2, hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(dp + dq.size() + dk.size(), dv.data(), dv.size() * 2, hipMemcpyHostToDevice));
                } else {
                    lg.wqkv.ptr = dc.dalloc(lg.wqkv.nbytes);
                    uint8_t* dst = (uint8_t*) lg.wqkv.ptr;
                    HIP_CHECK(hipMemcpy(dst, lh.wq.data, lh.wq.nbytes, hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(dst + lh.wq.nbytes, lh.wk.data, lh.wk.nbytes, hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(dst + lh.wq.nbytes + lh.wk.nbytes, lh.wv.data, lh.wv.nbytes, hipMemcpyHostToDevice));
                }

                lg.wgate = upload_mat(dc, lh.wgate);
                lg.ssm_alpha = upload_mat(dc, lh.ssm_alpha);
                lg.ssm_beta = upload_mat(dc, lh.ssm_beta);
                lg.ssm_conv1d = upload_f32(dc, lh.ssm_conv1d);
                lg.ssm_a = upload_f32(dc, lh.ssm_a);
                lg.ssm_dt = upload_f32(dc, lh.ssm_dt);
                lg.ssm_norm = upload_f32(dc, lh.ssm_norm);

                const size_t ch_bytes = (size_t) 3 * hp.gdp_channels() * sizeof(float);
                const size_t st_bytes = (size_t) hp.gdp_heads * hp.gdp_v_dim * hp.gdp_k_dim * sizeof(float);
                lg.gdp_conv_hist = (float*) dc.dalloc(ch_bytes);
                lg.gdp_state = (float*) dc.dalloc(st_bytes);
                lg.gdp_conv_snap = (float*) dc.dalloc(ch_bytes * MAX_SPEC);
                lg.gdp_state_snap = (float*) dc.dalloc(st_bytes * MAX_SPEC);
                HIP_CHECK(hipMemset(lg.gdp_conv_hist, 0, ch_bytes));
                HIP_CHECK(hipMemset(lg.gdp_state, 0, st_bytes));
            } else {
                lg.wq = upload_mat(dc, lh.wq);
                lg.wk = upload_mat(dc, lh.wk);
                lg.wv = upload_mat(dc, lh.wv);
                lg.idx_q_b = upload_mat(dc, lh.idx_q_b);
                lg.idx_k = upload_mat(dc, lh.idx_k);
                lg.idx_proj = upload_mat(dc, lh.idx_proj);
                lg.idx_q_norm_w = upload_f32(dc, lh.idx_q_norm_w);
                lg.idx_q_norm_b = upload_f32(dc, lh.idx_q_norm_b);
                lg.idx_k_norm_w = upload_f32(dc, lh.idx_k_norm_w);
                lg.idx_k_norm_b = upload_f32(dc, lh.idx_k_norm_b);

                // Resident Q8_0 KV caches for full max_ctx
                const size_t kv_row = (size_t) (hp.head_dim / 32) * 34;
                const size_t idx_row = (size_t) (hp.idx_dim / 32) * 34;
                lg.k_cache = (uint8_t*) dc.dalloc((size_t) o.max_ctx * kv_row);
                lg.v_cache = (uint8_t*) dc.dalloc((size_t) o.max_ctx * kv_row);
                lg.k_idx_cache = (uint8_t*) dc.dalloc((size_t) o.max_ctx * idx_row);
            }

            if (lh.ffn != FfnKind::None) {
                lg.ffn_norm = upload_f32(dc, lh.ffn_norm);
                if (!lh.is_mtp) {
                    lg.hc_ffn_read = upload_f32(dc, lh.hc_ffn_read);
                    lg.hc_ffn_ret = upload_hc_diag(dc, lh.hc_ffn_mix);
                    lg.hc_ffn_write = upload_f32(dc, lh.hc_ffn_write);
                }
                if (lh.ffn == FfnKind::Dense) {
                    lg.ffn_up = upload_mat(dc, lh.ffn_up);
                    lg.ffn_down = upload_mat(dc, lh.ffn_down);
                } else {
                    if (!lh.is_mtp) lg.hc_moe_read = upload_f32(dc, lh.hc_moe_read);
                    lg.ffn_pre_exp_norm = upload_f32(dc, lh.ffn_pre_exp_norm);
                    lg.exp_probs_b = upload_f32(dc, lh.exp_probs_b);
                    lg.ffn_routed_norm = upload_f32(dc, lh.ffn_routed_norm);
                    lg.ffn_gate_inp = upload_mat(dc, lh.ffn_gate_inp);
                    lg.ffn_latent_down = upload_mat(dc, lh.ffn_latent_down);
                    lg.ffn_latent_up = upload_mat(dc, lh.ffn_latent_up);
                    lg.ffn_up_shexp = upload_mat(dc, lh.ffn_up_shexp);
                    lg.ffn_down_shexp = upload_mat(dc, lh.ffn_down_shexp);
                    lg.exp_type = lh.ffn_up_exps.type;
                    lg.host_up_exps = lh.ffn_up_exps.data;
                    lg.host_down_exps = lh.ffn_down_exps.data;
                    lg.exp_hits.assign(hp.n_experts, 0);
                    lg.ema_hits.assign(hp.n_experts, 0);
                }
            }
        }

        // Head weights on last GPU
        {
            DevCtx& last = *devs[last_dev()];
            HIP_CHECK(hipSetDevice(last.hip_id));
            d_output_norm = upload_f32(last, host.output_norm);
            d_hc_head_read = upload_f32(last, host.hc_head_read);
            d_output = upload_mat(last, host.output);
        }

        // Allocate activation workspaces BEFORE expert placement so free VRAM measurement is exact
        for (int d = 0; d < ng; ++d) init_dev_workspace(*devs[d], d == last_dev());

        // Pass 2: Place routed experts (MXFP4 or IQ2_XXS) into remaining free VRAM per card (keeping reserve_gb free).
        // Each expert is repacked into 16-byte aligned SoA for coalesced GPU bursts.
        // Optional --expert-profile places the hottest experts in VRAM first!
        const size_t reserve_bytes = (size_t) (o.reserve_gb * 1073741824.0);
        auto exp_pair_bytes = [&](ggml_type ty) -> size_t {
            if (ty == GGML_TYPE_IQ2_XXS) {
                return ((size_t) hp.exp_ff * (hp.moe_latent / 256) + (size_t) hp.moe_latent * (hp.exp_ff / 256)) * 66;
            }
            return ((size_t) hp.exp_ff * (hp.moe_latent / 32) + (size_t) hp.moe_latent * (hp.exp_ff / 32)) * 17;
        };

        // Load optional expert profile (simple binary: "MEXP" + u32 version=1 + u32 n_layer + u32 n_exp + u64[n_layer][n_exp])
        std::vector<std::vector<int>> layer_order(total_layers);
        std::vector<std::vector<uint64_t>> layer_hits(total_layers);
        bool have_profile = false;
        for (int il = 0; il < total_layers; ++il) {
            layer_order[il].resize(hp.n_experts);
            layer_hits[il].assign(hp.n_experts, 0);
            for (int e = 0; e < hp.n_experts; ++e) layer_order[il][e] = e;
        }
        if (!o.expert_profile.empty()) {
            if (FILE* pf = std::fopen(o.expert_profile.c_str(), "rb")) {
                char magic[4] = {};
                uint32_t hdr[3] = {};
                if (std::fread(magic, 1, 4, pf) == 4 && std::memcmp(magic, "MEXP", 4) == 0 &&
                    std::fread(hdr, 4, 3, pf) == 3 && hdr[0] == 1 && (int) hdr[2] == hp.n_experts) {
                    const int nl = std::min<int>((int) hdr[1], total_layers);
                    for (int il = 0; il < nl; ++il) {
                        std::vector<uint64_t> cnt(hp.n_experts, 0);
                        if (std::fread(cnt.data(), 8, hp.n_experts, pf) == (size_t) hp.n_experts) {
                            layer_hits[il] = cnt;
                            std::stable_sort(layer_order[il].begin(), layer_order[il].end(),
                                             [&](int a, int b) { return cnt[a] > cnt[b]; });
                        }
                    }
                    have_profile = true;
                    // Seed live hit counters from loaded profile so --expert-profile-save merges instead of wiping it.
                    if (!o.expert_profile_save.empty()) {
                        for (int il = 0; il < nl; ++il) {
                            if (lgpu[il].ffn == FfnKind::MoE && lgpu[il].exp_hits.size() == layer_hits[il].size())
                                lgpu[il].exp_hits = layer_hits[il];
                        }
                    }
                    std::fprintf(stderr, "mistral: loaded expert profile %s (%d layers)\n", o.expert_profile.c_str(), nl);
                }
                std::fclose(pf);
            }
        }

        // Parallel AoS (17-byte blocks) -> SoA (uint4 qs + uint8 e) repacker for MXFP4
        auto repack_mxfp4_one = [&](const uint8_t* src, size_t n_blocks, uint8_t* dst_qs, uint8_t* dst_e) {
            for (size_t b = 0; b < n_blocks; ++b) {
                const uint8_t* blk = src + b * 17;
                dst_e[b] = blk[0];
                std::memcpy(dst_qs + b * 16, blk + 1, 16);
            }
        };
        // Bit-exact column-major MXFP4 repacker for zero-skipping ReLU^2 down projection (0 extra bytes!)
        auto repack_mxfp4_down_col = [&](const uint8_t* src, uint8_t* dst_qs_col, uint8_t* dst_e_col) {
            const int L = hp.moe_latent;
            const int F = hp.exp_ff;
            const int nb = F >> 5;
            const int half_L = L >> 1;
            for (int c = 0; c < F; ++c) {
                const int b = c >> 5;
                const int j = c & 31;
                const int boff = 1 + (j & 15);
                const bool hi = (j >= 16);
                uint8_t* out_c = dst_qs_col + (size_t) c * half_L;
                for (int p = 0; p < half_L; ++p) {
                    const uint8_t byte0 = src[((size_t) (2 * p) * nb + b) * 17 + boff];
                    const uint8_t byte1 = src[((size_t) (2 * p + 1) * nb + b) * 17 + boff];
                    const uint8_t n0 = hi ? (byte0 >> 4) : (byte0 & 0x0Fu);
                    const uint8_t n1 = hi ? (byte1 >> 4) : (byte1 & 0x0Fu);
                    out_c[p] = (uint8_t) (n0 | (n1 << 4));
                }
            }
            for (int b = 0; b < nb; ++b) {
                uint8_t* out_e = dst_e_col + (size_t) b * L;
                for (int r = 0; r < L; ++r) {
                    out_e[r] = src[((size_t) r * nb + b) * 17];
                }
            }
        };
        const char* col_env = std::getenv("ALMOND_MISTRAL_COL_DOWN");
        const bool want_col_down = (col_env && col_env[0] == '1') &&
                                   (hp.moe_latent % 256 == 0) && (hp.exp_ff % 512 == 0);
        // AoS (66-byte blocks) -> SoA (8x uint2 qs + uint16 d) repacker for IQ2_XXS
        auto repack_iq2xxs_one = [&](const uint8_t* src, size_t n_blocks, uint2* dst_qs, uint16_t* dst_d) {
            for (size_t b = 0; b < n_blocks; ++b) {
                const uint8_t* blk = src + b * 66;
                std::memcpy(&dst_d[b], blk, 2);
                std::memcpy(dst_qs + b * 8, blk + 2, 64);
            }
        };

        const bool mtp_to_cpu = std::getenv("ALMOND_MISTRAL_MTP_CPU") != nullptr;
        const char* mw_env = std::getenv("ALMOND_MISTRAL_MTP_WEIGHT");
        const double mtp_weight = (mw_env && mw_env[0]) ? std::atof(mw_env) : -1.0;
        int total_vram_exps = 0, total_cpu_exps = 0;
        for (int d = 0; d < ng; ++d) {
            DevCtx& dc = *devs[d];
            HIP_CHECK(hipSetDevice(dc.hip_id));
            size_t fr = 0, tot = 0;
            HIP_CHECK(hipMemGetInfo(&fr, &tot));
            size_t avail = fr > reserve_bytes ? (fr - reserve_bytes) : 0;

            std::vector<int> moe_layers;
            if (!mtp_to_cpu && mtp_weight <= 0.0) {
                for (int il = 0; il < total_layers; ++il)
                    if (lgpu[il].dev_idx == d && lgpu[il].ffn == FfnKind::MoE && lgpu[il].is_mtp) moe_layers.push_back(il);
            }
            for (int il = 0; il < total_layers; ++il)
                if (lgpu[il].dev_idx == d && lgpu[il].ffn == FfnKind::MoE && !lgpu[il].is_mtp) moe_layers.push_back(il);
            if (mtp_to_cpu || mtp_weight > 0.0) {
                for (int il = 0; il < total_layers; ++il)
                    if (lgpu[il].dev_idx == d && lgpu[il].ffn == FfnKind::MoE && lgpu[il].is_mtp) moe_layers.push_back(il);
            }

            const bool balanced = std::getenv("ALMOND_MISTRAL_PACK_FULL") == nullptr;
            const bool global_prof = have_profile && std::getenv("ALMOND_MISTRAL_GLOBAL_PROF") != nullptr;
            std::vector<int> layer_take(moe_layers.size(), 0);
            if (global_prof) {
                // Global greedy VRAM placement by hit count (optionally including MTP experts weighted by ALMOND_MISTRAL_MTP_WEIGHT).
                size_t g_rem = avail;
                std::vector<std::tuple<double, size_t, int>> cands;
                for (size_t idx = 0; idx < moe_layers.size(); ++idx) {
                    const int il = moe_layers[idx];
                    const size_t pb = exp_pair_bytes(lgpu[il].exp_type);
                    if (lgpu[il].is_mtp) {
                        if (mtp_weight > 0.0) {
                            for (int s = 0; s < hp.n_experts; ++s) {
                                const int e = layer_order[il][s];
                                cands.emplace_back((double) layer_hits[il][e] * mtp_weight, idx, e);
                            }
                        } else if (!mtp_to_cpu) {
                            layer_take[idx] = std::min(hp.n_experts, (int) (g_rem / pb));
                            g_rem -= (size_t) layer_take[idx] * pb;
                        }
                    } else {
                        for (int s = 0; s < hp.n_experts; ++s) {
                            const int e = layer_order[il][s];
                            cands.emplace_back((double) layer_hits[il][e], idx, e);
                        }
                    }
                }
                std::stable_sort(cands.begin(), cands.end(),
                                 [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
                for (const auto& [h, idx, e] : cands) {
                    (void) h; (void) e;
                    const size_t pb = exp_pair_bytes(lgpu[moe_layers[idx]].exp_type);
                    if (g_rem < pb) continue;
                    g_rem -= pb;
                    layer_take[idx]++;
                }
            }
            size_t rem_bytes = avail;
            int card_vram = 0, card_cpu = 0;

            for (size_t idx = 0; idx < moe_layers.size(); ++idx) {
                const int il = moe_layers[idx];
                LayerGpu& lg = lgpu[il];
                const bool is_iq = (lg.exp_type == GGML_TYPE_IQ2_XXS);
                const size_t pb = exp_pair_bytes(lg.exp_type);
                int take = 0;
                if (global_prof) {
                    take = layer_take[idx];
                } else if (lg.is_mtp && mtp_to_cpu) {
                    take = 0;
                } else if (lg.is_mtp || !balanced) {
                    take = std::min(hp.n_experts, (int) (rem_bytes / pb));
                } else {
                    int rem_trunk = 0;
                    for (size_t j = idx; j < moe_layers.size(); ++j)
                        if (!lgpu[moe_layers[j]].is_mtp) ++rem_trunk;
                    const size_t budget = rem_bytes / (size_t) std::max(1, rem_trunk);
                    take = std::min(hp.n_experts, (int) (budget / pb));
                }
                rem_bytes -= (size_t) take * pb;
                lg.n_vram_exps = take;
                lg.h_on_gpu.assign(hp.n_experts, 0);
                lg.h_vram_idx.assign(hp.n_experts, -1);

                if (take > 0) {
                    const size_t up_blks = is_iq ? ((size_t) hp.exp_ff * (hp.moe_latent / 256))
                                                 : ((size_t) hp.exp_ff * (hp.moe_latent / 32));
                    const size_t dn_blks = is_iq ? ((size_t) hp.moe_latent * (hp.exp_ff / 256))
                                                 : ((size_t) hp.moe_latent * (hp.exp_ff / 32));
                    const size_t blk_sz = is_iq ? 66 : 17;
                    const size_t n_up = (size_t) take * up_blks;
                    const size_t n_dn = (size_t) take * dn_blks;
                    const int nt = std::max(1, std::min(o.cpu_threads, 12));

                    if (is_iq) {
                        std::vector<uint2> uqs(n_up * 8), dqs(n_dn * 8);
                        std::vector<uint16_t> ud(n_up), dd(n_dn);
                        std::vector<std::thread> ths;
                        for (int t = 0; t < nt; ++t) {
                            ths.emplace_back([&, t]() {
                                for (int s = t; s < take; s += nt) {
                                    const int e = layer_order[il][s];
                                    repack_iq2xxs_one(lg.host_up_exps + (size_t) e * up_blks * blk_sz, up_blks,
                                                      uqs.data() + (size_t) s * up_blks * 8, ud.data() + (size_t) s * up_blks);
                                    repack_iq2xxs_one(lg.host_down_exps + (size_t) e * dn_blks * blk_sz, dn_blks,
                                                      dqs.data() + (size_t) s * dn_blks * 8, dd.data() + (size_t) s * dn_blks);
                                }
                            });
                        }
                        for (auto& th : ths) th.join();
                        lg.gpu_up_iq_qs = (uint2*) dc.dalloc(uqs.size() * sizeof(uint2));
                        lg.gpu_up_iq_d = (uint16_t*) dc.dalloc(ud.size() * sizeof(uint16_t));
                        lg.gpu_down_iq_qs = (uint2*) dc.dalloc(dqs.size() * sizeof(uint2));
                        lg.gpu_down_iq_d = (uint16_t*) dc.dalloc(dd.size() * sizeof(uint16_t));
                        HIP_CHECK(hipMemcpy(lg.gpu_up_iq_qs, uqs.data(), uqs.size() * sizeof(uint2), hipMemcpyHostToDevice));
                        HIP_CHECK(hipMemcpy(lg.gpu_up_iq_d, ud.data(), ud.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
                        HIP_CHECK(hipMemcpy(lg.gpu_down_iq_qs, dqs.data(), dqs.size() * sizeof(uint2), hipMemcpyHostToDevice));
                        HIP_CHECK(hipMemcpy(lg.gpu_down_iq_d, dd.data(), dd.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
                    } else {
                        std::vector<uint4> uqs(n_up), dqs(n_dn);
                        std::vector<uint8_t> ue(n_up), de(n_dn);
                        std::vector<std::thread> ths;
                        for (int t = 0; t < nt; ++t) {
                            ths.emplace_back([&, t]() {
                                for (int s = t; s < take; s += nt) {
                                    const int e = layer_order[il][s];
                                    repack_mxfp4_one(lg.host_up_exps + (size_t) e * up_blks * blk_sz, up_blks,
                                                     reinterpret_cast<uint8_t*>(uqs.data()) + (size_t) s * up_blks * 16,
                                                     ue.data() + (size_t) s * up_blks);
                                    if (want_col_down) {
                                        repack_mxfp4_down_col(lg.host_down_exps + (size_t) e * dn_blks * blk_sz,
                                                              reinterpret_cast<uint8_t*>(dqs.data()) + (size_t) s * dn_blks * 16,
                                                              de.data() + (size_t) s * dn_blks);
                                    } else {
                                        repack_mxfp4_one(lg.host_down_exps + (size_t) e * dn_blks * blk_sz, dn_blks,
                                                         reinterpret_cast<uint8_t*>(dqs.data()) + (size_t) s * dn_blks * 16,
                                                         de.data() + (size_t) s * dn_blks);
                                    }
                                }
                            });
                        }
                        for (auto& th : ths) th.join();
                        lg.col_down = want_col_down;
                        lg.gpu_up_qs = (uint4*) dc.dalloc(uqs.size() * sizeof(uint4));
                        lg.gpu_up_e = (uint8_t*) dc.dalloc(ue.size());
                        lg.gpu_down_qs = (uint4*) dc.dalloc(dqs.size() * sizeof(uint4));
                        lg.gpu_down_e = (uint8_t*) dc.dalloc(de.size());
                        HIP_CHECK(hipMemcpy(lg.gpu_up_qs, uqs.data(), uqs.size() * sizeof(uint4), hipMemcpyHostToDevice));
                        HIP_CHECK(hipMemcpy(lg.gpu_up_e, ue.data(), ue.size(), hipMemcpyHostToDevice));
                        HIP_CHECK(hipMemcpy(lg.gpu_down_qs, dqs.data(), dqs.size() * sizeof(uint4), hipMemcpyHostToDevice));
                        HIP_CHECK(hipMemcpy(lg.gpu_down_e, de.data(), de.size(), hipMemcpyHostToDevice));
                    }

                    for (int s = 0; s < take; ++s) {
                        const int e = layer_order[il][s];
                        lg.h_on_gpu[e] = 1;
                        lg.h_vram_idx[e] = s;
                    }
                }
                lg.d_exp_vram_idx = (int32_t*) dc.dalloc((size_t) hp.n_experts * sizeof(int32_t));
                HIP_CHECK(hipMemcpy(lg.d_exp_vram_idx, lg.h_vram_idx.data(), (size_t) hp.n_experts * sizeof(int32_t),
                                    hipMemcpyHostToDevice));
                total_vram_exps += take;
                total_cpu_exps += (hp.n_experts - take);
                card_vram += take;
                card_cpu += (hp.n_experts - take);
            }
            const std::string mtp_note =
                (host.has_mtp && lgpu[hp.n_layer].dev_idx == d && lgpu[hp.n_layer].n_vram_exps > 0)
                    ? (" [mtp_vram=" + std::to_string(lgpu[hp.n_layer].n_vram_exps) + "]")
                    : "";
            std::fprintf(stderr, "mistral: gpu%d (%zu MoE layers): %d VRAM + %d CPU experts (avail %.2f GiB)%s\n",
                         dc.hip_id, moe_layers.size(), card_vram, card_cpu, avail / 1073741824.0, mtp_note.c_str());
        }

        // For large mmap-backed models (>= 80 GiB, e.g. Mistral 5 Flash 116.2 GiB on 122 GiB RAM):
        // 1) Drop page cache strictly inside VRAM-resident expert ranges (frees ~32 GiB so remaining ~84 GiB
        //    fits comfortably in RAM with zero eviction thrashing).
        // 2) Warm CPU-resident expert ranges sequentially in parallel via madvise(MADV_WILLNEED) so the first
        //    prompt runs at full DDR5 speed instead of stalling on random 4 KB NVMe page faults (~20 tok/s).
        size_t model_bytes = 0;
        for (const auto& sh : host.shards) model_bytes += sh->size;
        const bool do_pc_tune = o.ppl_file.empty() && model_bytes >= (80ull << 30) &&
                                std::getenv("ALMOND_MISTRAL_NO_PREFETCH") == nullptr;
        if (do_pc_tune) {
            const auto tpf0 = Clock::now();
            const size_t ps = (size_t) std::max<long>(4096, ::sysconf(_SC_PAGESIZE));
            size_t dropped_bytes = 0;
            struct Range { const uint8_t* ptr; size_t len; };
            std::vector<Range> cpu_ranges;
            cpu_ranges.reserve(total_cpu_exps * 2);
            for (const LayerGpu& lg : lgpu) {
                if (lg.ffn != FfnKind::MoE || !lg.host_up_exps || !lg.host_down_exps) continue;
                const bool is_iq = (lg.exp_type == GGML_TYPE_IQ2_XXS);
                const size_t up_sz = is_iq ? ((size_t) hp.exp_ff * (hp.moe_latent / 256) * 66)
                                           : ((size_t) hp.exp_ff * (hp.moe_latent / 32) * 17);
                const size_t dn_sz = is_iq ? ((size_t) hp.moe_latent * (hp.exp_ff / 256) * 66)
                                           : ((size_t) hp.moe_latent * (hp.exp_ff / 32) * 17);
                for (int e = 0; e < hp.n_experts; ++e) {
                    const uint8_t* up_p = lg.host_up_exps + (size_t) e * up_sz;
                    const uint8_t* dn_p = lg.host_down_exps + (size_t) e * dn_sz;
                    if (lg.h_on_gpu[e]) {
                        auto drop_inner = [&](const uint8_t* p, size_t sz) {
                            const uintptr_t a0 = ((uintptr_t) p + ps - 1) & ~(uintptr_t) (ps - 1);
                            const uintptr_t a1 = ((uintptr_t) p + sz) & ~(uintptr_t) (ps - 1);
                            if (a1 > a0) {
                                ::madvise((void*) a0, a1 - a0, MADV_DONTNEED);
                                dropped_bytes += (a1 - a0);
                            }
                        };
                        drop_inner(up_p, up_sz);
                        drop_inner(dn_p, dn_sz);
                    } else {
                        cpu_ranges.push_back({up_p, up_sz});
                        cpu_ranges.push_back({dn_p, dn_sz});
                    }
                }
            }
            // Sort by virtual address so NVMe reads run strictly sequentially in large requests.
            std::sort(cpu_ranges.begin(), cpu_ranges.end(),
                      [](const Range& a, const Range& b) { return a.ptr < b.ptr; });
            // Coalesce contiguous CPU expert ranges to minimize madvise syscall count.
            std::vector<Range> merged;
            merged.reserve(cpu_ranges.size());
            size_t pref_bytes = 0;
            for (const Range& r : cpu_ranges) {
                pref_bytes += r.len;
                if (!merged.empty() && merged.back().ptr + merged.back().len == r.ptr) {
                    merged.back().len += r.len;
                } else {
                    merged.push_back(r);
                }
            }
            const bool async_pf = (std::getenv("ALMOND_MISTRAL_ASYNC_PREFETCH") != nullptr);
            const int pnt = async_pf ? 4 : 8;
            std::atomic<size_t> next_r{0};
            std::atomic<size_t> read_bytes{0};
            std::vector<std::thread> pths;
            pths.reserve(pnt);
            for (int t = 0; t < pnt; ++t) {
                pths.emplace_back([&]() {
                    // 4 MiB per-thread bounce buffer for synchronous buffered pread() into OS page cache
                    // (saturates NVMe sequential bandwidth ~11.4 GB/s -> ~6.3 s cold, ~1.5 s warm; zero cold stall!).
                    std::vector<uint8_t> bounce;
                    if (!async_pf) bounce.resize(4ull << 20);
                    for (;;) {
                        const size_t i = next_r.fetch_add(1, std::memory_order_relaxed);
                        if (i >= merged.size()) break;
                        const Range& r = merged[i];
                        const uintptr_t a0 = (uintptr_t) r.ptr & ~(uintptr_t) (ps - 1);
                        const uintptr_t a1 = ((uintptr_t) r.ptr + r.len + ps - 1) & ~(uintptr_t) (ps - 1);
                        if (async_pf) {
                            for (uintptr_t p = a0; p < a1; p += (64ull << 20)) {
                                const size_t len = std::min<size_t>(64ull << 20, a1 - p);
                                ::madvise((void*) p, len, MADV_WILLNEED);
                            }
                            continue;
                        }
                        int fd = -1;
                        size_t sh_off = 0, sh_sz = 0;
                        const uint8_t* sh_base = nullptr;
                        for (const auto& sh : host.shards) {
                            const auto* base = static_cast<const uint8_t*>(sh->map);
                            if (base && r.ptr >= base && r.ptr < base + sh->size) {
                                fd = sh->fd;
                                sh_base = base;
                                sh_sz = sh->size;
                                sh_off = (size_t) (r.ptr - base);
                                break;
                            }
                        }
                        if (fd >= 0) {
                            const size_t off0 = sh_off & ~(ps - 1);
                            const size_t off1 = std::min(sh_sz, (sh_off + r.len + ps - 1) & ~(ps - 1));
                            size_t got_tot = 0;
                            for (size_t off = off0; off < off1;) {
                                const size_t want = std::min(bounce.size(), off1 - off);
                                const ssize_t k = ::pread(fd, bounce.data(), want, (off_t) off);
                                if (k <= 0) break;
                                off += (size_t) k;
                                got_tot += (size_t) k;
                            }
                            read_bytes.fetch_add(got_tot, std::memory_order_relaxed);
                            (void) sh_base;
                        } else {
                            for (uintptr_t p = a0; p < a1; p += (64ull << 20)) {
                                const size_t len = std::min<size_t>(64ull << 20, a1 - p);
                                ::madvise((void*) p, len, MADV_WILLNEED);
                            }
                        }
                    }
                });
            }
            for (auto& th : pths) th.join();
            const double pf_s = ms_since(tpf0) / 1000.0;
            if (async_pf) {
                std::fprintf(stderr, "mistral: page cache freed %.2f GiB (VRAM experts), prefetched %.2f GiB (CPU experts, %zu runs, async) in %.1f s\n",
                             dropped_bytes / 1073741824.0, pref_bytes / 1073741824.0, merged.size(), pf_s);
            } else {
                const double rd_gib = read_bytes.load() / 1073741824.0;
                std::fprintf(stderr, "mistral: page cache freed %.2f GiB (VRAM experts), warmed %.2f GiB (CPU experts, %zu runs, sync pread) in %.1f s (%.1f GB/s)\n",
                             dropped_bytes / 1073741824.0, rd_gib, merged.size(), pf_s,
                             pf_s > 1e-3 ? (read_bytes.load() / 1e9 / pf_s) : 0.0);
            }
        }

        cpu_pool = std::make_unique<CpuMoePool>(o.cpu_threads);
        last_h_host.assign(hp.n_embd, 0.0f);
        prev_h_buf.assign((size_t) MAX_SPEC * hp.n_embd, 0.0f);

        if (!o.mmproj.empty() && o.ppl_file.empty()) {
            if (std::string err = vision.load(o.mmproj, o.cpu_threads); !err.empty()) die("mmproj: " + err);
        }

        std::fprintf(stderr,
                     "mistral: %d layers (split %d,%d), ctx %lld q8_0 KV, %d VRAM experts + %d CPU experts (%dT AVX-512), "
                     "mtp=%d, vision=%d; loaded in %.1f s\n",
                     hp.n_layer, split, hp.n_layer - split, (long long) o.max_ctx, total_vram_exps, total_cpu_exps,
                     o.cpu_threads, host.has_mtp ? 1 : 0, vision.loaded() ? 1 : 0, ms_since(t0) / 1000.0);
    }

    void clear() {
        cache.clear();
        ckey.clear();
        snaps.clear();
        mtp_len = 0;
        mtp_ready = false;
        const HParams& hp = host.hp;
        const size_t ch_bytes = (size_t) 3 * hp.gdp_channels() * sizeof(float);
        const size_t st_bytes = (size_t) hp.gdp_heads * hp.gdp_v_dim * hp.gdp_k_dim * sizeof(float);
        for (int il = 0; il < hp.n_layer; ++il) {
            LayerGpu& lg = lgpu[il];
            if (lg.mixer != MixerKind::GDP) continue;
            DevCtx& dc = *devs[lg.dev_idx];
            HIP_CHECK(hipSetDevice(dc.hip_id));
            HIP_CHECK(hipMemsetAsync(lg.gdp_conv_hist, 0, ch_bytes, dc.stream));
            HIP_CHECK(hipMemsetAsync(lg.gdp_state, 0, st_bytes, dc.stream));
        }
        for (auto& dc : devs) {
            HIP_CHECK(hipSetDevice(dc->hip_id));
            HIP_CHECK(hipStreamSynchronize(dc->stream));
        }
    }

    void save_snapshot(bool is_prompt_end) {
        if (cache.empty()) return;
        const HParams& hp = host.hp;
        const size_t ch_floats = (size_t) 3 * hp.gdp_channels();
        const size_t st_floats = (size_t) hp.gdp_heads * hp.gdp_v_dim * hp.gdp_k_dim;
        int n_gdp = 0;
        for (int il = 0; il < hp.n_layer; ++il)
            if (lgpu[il].mixer == MixerKind::GDP) ++n_gdp;

        // Avoid duplicate pos
        if (!snaps.empty() && snaps.back().pos == cache.size()) {
            snaps.back().mtp_len = mtp_len;
            snaps.back().last_h = last_h_host;
            snaps.back().is_prompt_end = snaps.back().is_prompt_end || is_prompt_end;
            return;
        }
        // Evict oldest periodic snapshot first if at capacity (preserving latest ones)
        if (snaps.size() >= MAX_GDP_SNAPS) {
            size_t victim = 0;
            for (size_t i = 0; i + 2 < snaps.size(); ++i) {
                if (!snaps[i].is_prompt_end) { victim = i; break; }
            }
            snaps.erase(snaps.begin() + (ptrdiff_t) victim);
        }

        GdpSnapshot sn;
        sn.pos = cache.size();
        sn.mtp_len = mtp_len;
        sn.is_prompt_end = is_prompt_end;
        sn.last_h = last_h_host;
        sn.conv_all.resize((size_t) n_gdp * ch_floats);
        sn.state_all.resize((size_t) n_gdp * st_floats);

        int gi = 0;
        for (int il = 0; il < hp.n_layer; ++il) {
            LayerGpu& lg = lgpu[il];
            if (lg.mixer != MixerKind::GDP) continue;
            DevCtx& dc = *devs[lg.dev_idx];
            HIP_CHECK(hipSetDevice(dc.hip_id));
            HIP_CHECK(hipMemcpyAsync(sn.conv_all.data() + (size_t) gi * ch_floats, lg.gdp_conv_hist,
                                     ch_floats * sizeof(float), hipMemcpyDeviceToHost, dc.stream));
            HIP_CHECK(hipMemcpyAsync(sn.state_all.data() + (size_t) gi * st_floats, lg.gdp_state,
                                     st_floats * sizeof(float), hipMemcpyDeviceToHost, dc.stream));
            ++gi;
        }
        for (auto& dc : devs) {
            HIP_CHECK(hipSetDevice(dc->hip_id));
            HIP_CHECK(hipStreamSynchronize(dc->stream));
        }
        snaps.push_back(std::move(sn));
    }

    void restore_snapshot(size_t idx, bool do_mtp) {
        const GdpSnapshot& sn = snaps[idx];
        const HParams& hp = host.hp;
        const size_t ch_floats = (size_t) 3 * hp.gdp_channels();
        const size_t st_floats = (size_t) hp.gdp_heads * hp.gdp_v_dim * hp.gdp_k_dim;
        int gi = 0;
        for (int il = 0; il < hp.n_layer; ++il) {
            LayerGpu& lg = lgpu[il];
            if (lg.mixer != MixerKind::GDP) continue;
            DevCtx& dc = *devs[lg.dev_idx];
            HIP_CHECK(hipSetDevice(dc.hip_id));
            HIP_CHECK(hipMemcpyAsync(lg.gdp_conv_hist, sn.conv_all.data() + (size_t) gi * ch_floats,
                                     ch_floats * sizeof(float), hipMemcpyHostToDevice, dc.stream));
            HIP_CHECK(hipMemcpyAsync(lg.gdp_state, sn.state_all.data() + (size_t) gi * st_floats,
                                     st_floats * sizeof(float), hipMemcpyHostToDevice, dc.stream));
            ++gi;
        }
        for (auto& dc : devs) {
            HIP_CHECK(hipSetDevice(dc->hip_id));
            HIP_CHECK(hipStreamSynchronize(dc->stream));
        }
        cache.resize(sn.pos);
        ckey.resize(sn.pos);
        mtp_len = sn.mtp_len;
        last_h_host = sn.last_h;
        mtp_ready = do_mtp && (sn.mtp_len > 0 || sn.is_prompt_end);
        // Drop any snapshots strictly past the restored position
        while (!snaps.empty() && snaps.back().pos > sn.pos) snaps.pop_back();
    }

    struct MoeCtx {
        bool need_cpu = false;
        bool is_iq = false;
        bool use_grouped = false;
        bool bf16_xfer = false;
        std::vector<uint8_t> on_gpu_eff;
        CpuMoePool::Job cjob;
        Clock::time_point tp0;
    };

    // Phase A of MoE (PRE-attention): router + topk + latent_down + async D2H + ev_d2h.
    // Because Nemochonk's routed MoE reads pre-attention `shortcut_in`, calling this BEFORE GDP / SparseMQA
    // lets the 12-thread CPU MoE pool execute completely in parallel with the entire attention + shared expert!
    // When `use_hc_shortcut` is true (trunk layers), reads pre-attention `dc.streams` in WORK_UBATCH slices.
    void moe_prepare_gpu(DevCtx& dc, LayerGpu& lg, const float* shortcut_in, int T, MoeCtx& m,
                         bool use_hc_shortcut = false) {
        const HParams& hp = host.hp;
        const int E = hp.n_embd, L = hp.moe_latent, F = hp.exp_ff, K = hp.top_k;
        hipStream_t s = dc.stream;
        m.tp0 = Clock::now();

        for (int off = 0; off < T; off += WORK_UBATCH) {
            const int ct = std::min(WORK_UBATCH, T - off);
            const float* sc_in = shortcut_in;
            if (use_hc_shortcut) {
                launch_hc_wide_read_norm(s, dc.streams + (size_t) off * 3 * E, lg.hc_moe_read, lg.ffn_pre_exp_norm,
                                         ct, E, hp.rms_eps, dc.shortcut);
                sc_in = dc.shortcut;
            }
            launch_linear(s, dc.blas, dc.sc, lg.ffn_gate_inp, sc_in, ct, dc.router_logits);
            launch_moe_router_topk(s, dc.router_logits, lg.exp_probs_b, ct, hp.n_experts, K, hp.routed_scale,
                                   hp.bias_score_space,
                                   dc.topk_ids + (size_t) off * K,
                                   dc.topk_w + (size_t) off * K);
            launch_linear(s, dc.blas, dc.sc, lg.ffn_latent_down, sc_in, ct, dc.latent_in + (size_t) off * L);
        }

        m.need_cpu = (lg.n_vram_exps < hp.n_experts);
        m.is_iq = (lg.exp_type == GGML_TYPE_IQ2_XXS);
        // For IQ2_XXS, use grouped VRAM kernels for any T >= 2: ev_d2h fires before GDP/SparseMQA,
        // so host bucketing is free during attention and eliminates duplicate VRAM expert reads on T=2..6 verify!
        m.use_grouped = ((m.is_iq && T >= 2) || T >= 8) && lg.n_vram_exps > 0;
        m.bf16_xfer = use_bf16_xfer && m.need_cpu && T >= 128;
        if (m.need_cpu) {
            m.cjob.up_exps = lg.host_up_exps;
            m.cjob.down_exps = lg.host_down_exps;
            m.cjob.is_iq2xxs = m.is_iq;
            m.cjob.n_experts = hp.n_experts;
            m.cjob.latent = L;
            m.cjob.exp_ff = F;
            m.cjob.clamp_scale = hp.clamp_scale;
            m.cjob.n_tokens = T;
            m.cjob.top_k = K;
            if (m.bf16_xfer) {
                m.cjob.x_latent = nullptr;
                m.cjob.x_latent_bf16 = reinterpret_cast<const uint16_t*>(dc.h_pin_latent);
                m.cjob.out_sum = nullptr;
                m.cjob.out_sum_bf16 = reinterpret_cast<uint16_t*>(dc.h_pin_cpu_out);
            } else {
                m.cjob.x_latent = dc.h_pin_latent;
                m.cjob.x_latent_bf16 = nullptr;
                m.cjob.out_sum = dc.h_pin_cpu_out;
                m.cjob.out_sum_bf16 = nullptr;
            }
            m.cjob.topk_ids = dc.h_pin_ids;
            m.cjob.topk_w = dc.h_pin_w;
            m.cjob.on_gpu = lg.h_on_gpu.data();
        }
        if (m.need_cpu || m.use_grouped) {
            HIP_CHECK(hipMemcpyAsync(dc.h_pin_ids, dc.topk_ids, (size_t) T * K * sizeof(int32_t), hipMemcpyDeviceToHost, s));
            HIP_CHECK(hipMemcpyAsync(dc.h_pin_w, dc.topk_w, (size_t) T * K * sizeof(float), hipMemcpyDeviceToHost, s));
            if (m.need_cpu) {
                if (m.bf16_xfer) {
                    // Reuse dc.latent_cpu (untouched until cpu_pool->wait()) to cut latent_in D2H in half (0 extra VRAM!)
                    launch_f32_to_bf16(s, dc.latent_in, reinterpret_cast<uint16_t*>(dc.latent_cpu), T * L);
                    HIP_CHECK(hipMemcpyAsync(dc.h_pin_latent, dc.latent_cpu, (size_t) T * L * sizeof(uint16_t),
                                             hipMemcpyDeviceToHost, s));
                } else {
                    HIP_CHECK(hipMemcpyAsync(dc.h_pin_latent, dc.latent_in, (size_t) T * L * sizeof(float),
                                             hipMemcpyDeviceToHost, s));
                }
            }
            HIP_CHECK(hipEventRecord(dc.ev_d2h, s));
        }
        if (prof) { HIP_CHECK(hipStreamSynchronize(s)); t_moe_pre += ms_since(m.tp0); }
    }

    // Phase B of MoE (POST-attention): enqueue shared expert (+ ungrouped VRAM experts), wait ev_d2h
    // (already completed while GPU ran GDP/SparseMQA!), launch async CPU MoE pool, bucket/enqueue grouped VRAM experts
    // (flushed in <= WORK_UBATCH*K pair chunks so GPU scratch stays fixed), wait CPU merge, and project latent_up.
    // When `apply_hc` is true (trunk layers), slices shared_expert and latent_up in WORK_UBATCH chunks and writes
    // directly into `dc.streams` (zero extra VRAM for shared_out / ffn_out / x_norm / latent_norm!).
    void moe_finish(DevCtx& dc, LayerGpu& lg, const float* normed_ffn, int T, float* out_ffn, MoeCtx& m,
                    bool apply_hc = false) {
        const HParams& hp = host.hp;
        const int E = hp.n_embd, L = hp.moe_latent, F = hp.exp_ff, K = hp.top_k;
        hipStream_t s = dc.stream;
        auto psync = [&]() { if (prof) HIP_CHECK(hipStreamSynchronize(s)); };

        auto run_shexp = [&]() {
            const auto tp2 = Clock::now();
            if (apply_hc) {
                for (int off = 0; off < T; off += WORK_UBATCH) {
                    const int ct = std::min(WORK_UBATCH, T - off);
                    float* st = dc.streams + (size_t) off * 3 * E;
                    launch_hc_wide_read_norm(s, st, lg.hc_ffn_read, lg.ffn_norm, ct, E, hp.rms_eps, dc.x_norm);
                    if (!use_fuse || !launch_linear_relu2_fused(s, dc.sc, lg.ffn_up_shexp, dc.x_norm, ct, hp.clamp_scale, dc.shared_hid)) {
                        launch_linear(s, dc.blas, dc.sc, lg.ffn_up_shexp, dc.x_norm, ct, dc.shared_hid);
                        launch_clamped_relu2_inplace(s, dc.shared_hid, ct * F, hp.clamp_scale);
                    }
                    launch_linear(s, dc.blas, dc.sc, lg.ffn_down_shexp, dc.shared_hid, ct, dc.shared_out);
                    launch_hc_wide_write(s, st, lg.hc_ffn_ret, lg.hc_ffn_write, dc.shared_out, ct, E);
                }
            } else {
                launch_linear(s, dc.blas, dc.sc, lg.ffn_up_shexp, normed_ffn, T, dc.shared_hid);
                launch_clamped_relu2_inplace(s, dc.shared_hid, T * F, hp.clamp_scale);
                launch_linear(s, dc.blas, dc.sc, lg.ffn_down_shexp, dc.shared_hid, T, dc.shared_out);
            }
            psync();
            if (prof) t_moe_shexp += ms_since(tp2);
        };

        if (m.use_grouped) {
            // Enqueue shared expert BEFORE syncing ev_d2h so GPU stays busy during host bucketing (zero GPU bubble)
            run_shexp();

            HIP_CHECK(hipEventSynchronize(dc.ev_d2h));
            if (!o.expert_profile_save.empty() || adapt_vram) {
                for (int p = 0; p < T * K; ++p) {
                    const int e = dc.h_pin_ids[p];
                    if (e >= 0 && e < hp.n_experts) {
                        if (!o.expert_profile_save.empty()) lg.exp_hits[e]++;
                        if (adapt_vram) lg.ema_hits[e]++;
                    }
                }
            }
            const bool use_wmma = (T >= 512 && dc.sc.q8_deq_bytes >= (size_t) 64 * 1024 * 1024 &&
                                   std::getenv("ALMOND_MISTRAL_NO_WMMA_MOE") == nullptr);
            const double dev_pcie_frac = (lg.dev_idx == 0) ? pcie_frac : pcie_dev1_frac;
            const size_t pcie_need_q8_deq =
                2 * (((size_t) F * (L / 256) + (size_t) L * (F / 256)) * 66u + 256u) +
                ((size_t) F * L * sizeof(uint16_t) + 256u) +
                ((size_t) T * L * sizeof(uint16_t) + 256u) +
                ((size_t) (L * 2 + F) * sizeof(uint16_t) * 64 + 4096u);
            const bool do_pcie_stream = use_wmma && use_pcie_stream && m.is_iq && m.need_cpu &&
                                        dev_pcie_frac > 0.0 && dc.sc.q8_deq_bytes > pcie_need_q8_deq;

            static thread_local std::vector<int32_t> head, nxt;
            static thread_local std::vector<int32_t> st_exp, st_off, st_cnt;
            st_exp.clear(); st_off.clear(); st_cnt.clear();
            const int np = T * K;

            if (do_pcie_stream) {
                static thread_local std::vector<int32_t> cpu_cnt;
                static thread_local std::vector<std::pair<int32_t, int32_t>> cpu_cands;
                cpu_cnt.assign(hp.n_experts, 0);
                int total_cpu_pairs = 0;
                for (int p = 0; p < np; ++p) {
                    const int e = dc.h_pin_ids[p];
                    if (e >= 0 && e < hp.n_experts && !lg.h_on_gpu[e]) {
                        cpu_cnt[e]++;
                        ++total_cpu_pairs;
                    }
                }
                cpu_cands.clear();
                for (int e = 0; e < hp.n_experts; ++e) {
                    if (cpu_cnt[e] >= pcie_min_c) cpu_cands.emplace_back(cpu_cnt[e], e);
                }
                if (!cpu_cands.empty()) {
                    std::sort(cpu_cands.begin(), cpu_cands.end(),
                              [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
                    m.on_gpu_eff = lg.h_on_gpu;
                    const int target_pairs = std::max(1, (int) (total_cpu_pairs * dev_pcie_frac));
                    int acc_pairs = 0;
                    for (const auto& [cnt, e] : cpu_cands) {
                        m.on_gpu_eff[e] = 1;
                        st_exp.push_back(e);
                        acc_pairs += cnt;
                        if (acc_pairs >= target_pairs) break;
                    }
                    m.cjob.on_gpu = m.on_gpu_eff.data();
                }
            }
            if (m.need_cpu) cpu_pool->launch(m.cjob);

            // Bucket (tok, pair, weight) by expert id for all VRAM (+ optional PCIe-streamed) experts.
            head.assign(hp.n_experts, -1);
            nxt.assign(np, -1);
            const uint8_t* gpu_mask = (!st_exp.empty()) ? m.on_gpu_eff.data() : lg.h_on_gpu.data();
            for (int p = 0; p < np; ++p) {
                const int e = dc.h_pin_ids[p];
                if (e >= 0 && gpu_mask[e]) {
                    nxt[p] = head[e];
                    head[e] = p;
                }
            }
            if (use_wmma) {
                static const bool use_strided_wmma = (std::getenv("ALMOND_MISTRAL_STRIDED_WMMA") &&
                                                      std::getenv("ALMOND_MISTRAL_STRIDED_WMMA")[0] == '1');
                static thread_local std::vector<int32_t> h_slot, h_off, h_cnt;
                static thread_local std::vector<std::pair<int32_t, int32_t>> h_order;
                h_slot.clear(); h_off.clear(); h_cnt.clear();
                h_order.clear();
                for (int e = 0; e < hp.n_experts; ++e) {
                    if (!lg.h_on_gpu[e]) continue;
                    int p = head[e];
                    if (p < 0) continue;
                    int c = 0;
                    for (int q = p; q >= 0; q = nxt[q]) ++c;
                    h_order.emplace_back(c, e);
                }
                if (use_strided_wmma) {
                    std::sort(h_order.begin(), h_order.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
                }
                int flat_n = 0;
                for (const auto& [exp_c, e] : h_order) {
                    (void) exp_c;
                    int p = head[e];
                    const int off0 = flat_n;
                    while (p >= 0) {
                        dc.h_pin_grp_toks[flat_n] = p / K;
                        dc.h_pin_grp_w[flat_n] = dc.h_pin_w[p];
                        p = nxt[p];
                        ++flat_n;
                    }
                    h_slot.push_back(lg.h_vram_idx[e]);
                    h_off.push_back(off0);
                    h_cnt.push_back(flat_n - off0);
                }
                // Append PCIe-streamed CPU expert pairs directly after VRAM pairs inside d_grp_toks/d_grp_w
                for (int e : st_exp) {
                    int p = head[e];
                    const int off0 = flat_n;
                    while (p >= 0) {
                        dc.h_pin_grp_toks[flat_n] = p / K;
                        dc.h_pin_grp_w[flat_n] = dc.h_pin_w[p];
                        p = nxt[p];
                        ++flat_n;
                    }
                    st_off.push_back(off0);
                    st_cnt.push_back(flat_n - off0);
                }
                if (flat_n > 0) {
                    const int n_sl = (int) h_slot.size();
                    if (n_sl > 0) {
                        std::memcpy(dc.h_pin_grp_slot, h_slot.data(), (size_t) n_sl * sizeof(int32_t));
                        HIP_CHECK(hipMemcpyAsync(dc.d_grp_slot, dc.h_pin_grp_slot, (size_t) n_sl * sizeof(int32_t),
                                                 hipMemcpyHostToDevice, s));
                    }
                    HIP_CHECK(hipMemcpyAsync(dc.d_grp_toks, dc.h_pin_grp_toks, (size_t) flat_n * sizeof(int32_t),
                                             hipMemcpyHostToDevice, s));
                    HIP_CHECK(hipMemcpyAsync(dc.d_grp_w, dc.h_pin_grp_w, (size_t) flat_n * sizeof(float),
                                             hipMemcpyHostToDevice, s));
                    if (use_strided_wmma && n_sl > 0) {
                        std::memcpy(dc.h_pin_grp_pairs, h_off.data(), (size_t) n_sl * sizeof(int32_t));
                        std::memcpy(dc.h_pin_grp_cnt, h_cnt.data(), (size_t) n_sl * sizeof(int32_t));
                        HIP_CHECK(hipMemcpyAsync(dc.d_grp_pairs, dc.h_pin_grp_pairs, (size_t) n_sl * sizeof(int32_t),
                                                 hipMemcpyHostToDevice, s));
                        HIP_CHECK(hipMemcpyAsync(dc.d_grp_cnt, dc.h_pin_grp_cnt, (size_t) n_sl * sizeof(int32_t),
                                                 hipMemcpyHostToDevice, s));
                    }
                }
                const auto tp1 = Clock::now();
                if (m.is_iq) {
                    launch_iq2xxs_moe_vram_soa_wmma(s, dc.blas, dc.sc, lg.gpu_up_iq_qs, lg.gpu_up_iq_d,
                                                    lg.gpu_down_iq_qs, lg.gpu_down_iq_d,
                                                    h_slot.data(), h_off.data(), h_cnt.data(), (int) h_slot.size(),
                                                    dc.d_grp_slot,
                                                    dc.d_grp_toks, dc.d_grp_w,
                                                    dc.latent_in, T, L, F, hp.clamp_scale, dc.latent_sum,
                                                    dc.d_grp_pairs, dc.d_grp_cnt, use_strided_wmma);
                } else {
                    launch_mxfp4_moe_vram_soa_wmma(s, dc.blas, dc.sc, lg.gpu_up_qs, lg.gpu_up_e,
                                                   lg.gpu_down_qs, lg.gpu_down_e,
                                                   h_slot.data(), h_off.data(), h_cnt.data(), (int) h_slot.size(),
                                                   dc.d_grp_slot,
                                                   dc.d_grp_toks, dc.d_grp_w,
                                                   dc.latent_in, T, L, F, hp.clamp_scale, dc.latent_sum, lg.col_down,
                                                   dc.d_grp_pairs, dc.d_grp_cnt, use_strided_wmma);
                }
                psync();
                if (prof) t_moe_mxfp4 += ms_since(tp1);
                if (!st_exp.empty()) {
                    const size_t one_aos_bytes = ((size_t) F * (L / 256) + (size_t) L * (F / 256)) * 66u;
                    if (!dc.copy_stream) {
                        HIP_CHECK(hipStreamCreateWithFlags(&dc.copy_stream, hipStreamNonBlocking));
                        HIP_CHECK(hipEventCreateWithFlags(&dc.ev_stream_start, hipEventDisableTiming));
                        for (int p = 0; p < 2; ++p) {
                            HIP_CHECK(hipEventCreateWithFlags(&dc.ev_stream_h2d[p], hipEventDisableTiming));
                            HIP_CHECK(hipEventCreateWithFlags(&dc.ev_stream_deq[p], hipEventDisableTiming));
                        }
                    }
                    if (dc.stream_pin_cap < one_aos_bytes) {
                        for (int p = 0; p < 2; ++p) {
                            if (dc.h_pin_stream[p]) (void) hipHostFree(dc.h_pin_stream[p]);
                            HIP_CHECK(hipHostMalloc(&dc.h_pin_stream[p], one_aos_bytes));
                        }
                        dc.stream_pin_cap = one_aos_bytes;
                    }
                    const auto tps = Clock::now();
                    launch_iq2xxs_moe_streamed_wmma(s, dc.copy_stream, dc.blas, dc.sc,
                                                    lg.host_up_exps, lg.host_down_exps,
                                                    dc.h_pin_stream, dc.ev_stream_start,
                                                    dc.ev_stream_h2d, dc.ev_stream_deq, dc.stream_h2d_used,
                                                    st_exp.data(), st_off.data(), st_cnt.data(), (int) st_exp.size(),
                                                    dc.d_grp_toks, dc.d_grp_w,
                                                    dc.latent_in, T, L, F, hp.clamp_scale, dc.latent_sum);
                    psync();
                    if (prof) t_moe_pcie += ms_since(tps);
                    stat_pcie_exps += (int64_t) st_exp.size();
                }
            } else {
                const int max_pairs = WORK_UBATCH * K;
                int ng = 0;
                int n_vram_pairs = 0;
                int max_c = 1;
                int flush_idx = 0;
                bool h2d_pending = false;

                auto flush_vram = [&]() {
                    if (ng <= 0 && flush_idx > 0) return;
                    if (ng > 0) {
                        HIP_CHECK(hipMemcpyAsync(dc.d_grp_slot, dc.h_pin_grp_slot, (size_t) ng * 4, hipMemcpyHostToDevice, s));
                        HIP_CHECK(hipMemcpyAsync(dc.d_grp_cnt, dc.h_pin_grp_cnt, (size_t) ng * 4, hipMemcpyHostToDevice, s));
                        HIP_CHECK(hipMemcpyAsync(dc.d_grp_toks, dc.h_pin_grp_toks, (size_t) ng * 32, hipMemcpyHostToDevice, s));
                        HIP_CHECK(hipMemcpyAsync(dc.d_grp_pairs, dc.h_pin_grp_pairs, (size_t) ng * 32, hipMemcpyHostToDevice, s));
                        HIP_CHECK(hipMemcpyAsync(dc.d_grp_w, dc.h_pin_grp_w, (size_t) ng * 32, hipMemcpyHostToDevice, s));
                        HIP_CHECK(hipEventRecord(dc.ev_d2h, s));
                        h2d_pending = true;
                    }
                    const auto tp1 = Clock::now();
                    const bool zero_out = (flush_idx == 0);
                    if (m.is_iq) {
                        launch_iq2xxs_moe_vram_soa_grouped(s, dc.sc, lg.gpu_up_iq_qs, lg.gpu_up_iq_d,
                                                           lg.gpu_down_iq_qs, lg.gpu_down_iq_d,
                                                           dc.d_grp_slot, dc.d_grp_toks, dc.d_grp_pairs, dc.d_grp_w,
                                                           dc.d_grp_cnt, ng, n_vram_pairs, max_c,
                                                           dc.latent_in, T, L, F, hp.clamp_scale, dc.latent_sum, zero_out);
                    } else {
                        launch_mxfp4_moe_vram_soa_grouped(s, dc.sc, lg.gpu_up_qs, lg.gpu_up_e, lg.gpu_down_qs, lg.gpu_down_e,
                                                          dc.d_grp_slot, dc.d_grp_toks, dc.d_grp_pairs, dc.d_grp_w,
                                                          dc.d_grp_cnt, ng, dc.latent_in, T, L, F, hp.clamp_scale,
                                                          dc.latent_sum, zero_out, lg.col_down);
                    }
                    psync();
                    if (prof) t_moe_mxfp4 += ms_since(tp1);
                    ng = 0;
                    n_vram_pairs = 0;
                    max_c = 1;
                    ++flush_idx;
                };

                for (int e = 0; e < hp.n_experts; ++e) {
                    int p = head[e];
                    if (p < 0) continue;
                    int e_pairs = 0;
                    for (int q = p; q >= 0; q = nxt[q]) ++e_pairs;
                    const int e_grps = (e_pairs + 7) / 8;
                    if (ng > 0 && (n_vram_pairs + e_pairs > max_pairs || ng + e_grps > max_pairs)) {
                        flush_vram();
                    }
                    if (h2d_pending) {
                        HIP_CHECK(hipEventSynchronize(dc.ev_d2h));
                        h2d_pending = false;
                    }
                    while (p >= 0) {
                        if (n_vram_pairs + 8 > max_pairs || ng + 1 > max_pairs) {
                            flush_vram();
                            HIP_CHECK(hipEventSynchronize(dc.ev_d2h));
                            h2d_pending = false;
                        }
                        int c = 0;
                        int32_t* tk = dc.h_pin_grp_toks + (size_t) ng * 8;
                        int32_t* pr = dc.h_pin_grp_pairs + (size_t) ng * 8;
                        float* wt = dc.h_pin_grp_w + (size_t) ng * 8;
                        while (p >= 0 && c < 8) {
                            tk[c] = p / K;
                            pr[c] = n_vram_pairs++;
                            wt[c] = dc.h_pin_w[p];
                            p = nxt[p];
                            ++c;
                        }
                        for (int i = c; i < 8; ++i) { tk[i] = 0; pr[i] = 0; wt[i] = 0.0f; }
                        dc.h_pin_grp_slot[ng] = lg.h_vram_idx[e];
                        dc.h_pin_grp_cnt[ng] = c;
                        if (c > max_c) max_c = c;
                        ++ng;
                    }
                }
                flush_vram();
            }
        } else {
            // Decode / verify: enqueue GPU experts + shared expert BEFORE waiting on ev_d2h -> ZERO GPU bubble!
            // Because moe_prepare_gpu ran BEFORE GDP/SparseMQA, ev_d2h fires while GPU is executing attention,
            // so CPU MoE overlaps with GDP/SparseMQA + VRAM experts + shared expert!
            const auto tp1 = Clock::now();
            if (m.is_iq) {
                launch_iq2xxs_moe_vram_soa(s, dc.sc, lg.gpu_up_iq_qs, lg.gpu_up_iq_d,
                                           lg.gpu_down_iq_qs, lg.gpu_down_iq_d,
                                           lg.d_exp_vram_idx, dc.latent_in, dc.topk_ids, dc.topk_w, T, K, L, F,
                                           hp.clamp_scale, dc.latent_sum);
            } else {
                launch_mxfp4_moe_vram_soa(s, dc.sc, lg.gpu_up_qs, lg.gpu_up_e, lg.gpu_down_qs, lg.gpu_down_e,
                                          lg.d_exp_vram_idx, dc.latent_in, dc.topk_ids, dc.topk_w, T, K, L, F,
                                          hp.clamp_scale, dc.latent_sum, lg.col_down);
            }
            psync();
            if (prof) t_moe_mxfp4 += ms_since(tp1);
            run_shexp();
            if (m.need_cpu) {
                HIP_CHECK(hipEventSynchronize(dc.ev_d2h));
                if (!o.expert_profile_save.empty() || adapt_vram) {
                    for (int p = 0; p < T * K; ++p) {
                        const int e = dc.h_pin_ids[p];
                        if (e >= 0 && e < hp.n_experts) {
                            if (!o.expert_profile_save.empty()) lg.exp_hits[e]++;
                            if (adapt_vram) lg.ema_hits[e]++;
                        }
                    }
                }
                cpu_pool->launch(m.cjob);
            }
        }

        // 3. Merge CPU expert partial sums if any
        if (m.need_cpu) {
            const auto tcw = Clock::now();
            cpu_pool->wait();
            if (prof) t_moe_cpu += ms_since(tcw);
            stat_cpu_exps += m.cjob.cpu_hits;
            stat_vram_exps += (int64_t) T * K - m.cjob.cpu_hits;
            if (m.cjob.cpu_hits > 0) {
                if (m.bf16_xfer) {
                    HIP_CHECK(hipMemcpyAsync(dc.latent_cpu, dc.h_pin_cpu_out, (size_t) T * L * sizeof(uint16_t),
                                             hipMemcpyHostToDevice, s));
                    launch_add_bf16_to_f32_inplace(s, dc.latent_sum, reinterpret_cast<const uint16_t*>(dc.latent_cpu),
                                                   T * L);
                } else {
                    HIP_CHECK(hipMemcpyAsync(dc.latent_cpu, dc.h_pin_cpu_out, (size_t) T * L * sizeof(float),
                                             hipMemcpyHostToDevice, s));
                    launch_add_inplace(s, dc.latent_sum, dc.latent_cpu, T * L);
                }
            }
        } else {
            stat_vram_exps += (int64_t) T * K;
        }
        const auto tp4 = Clock::now();

        // 4. Latent norm + up projection + shared expert sum (directly into streams or out_ffn)
        if (apply_hc) {
            for (int off = 0; off < T; off += WORK_UBATCH) {
                const int ct = std::min(WORK_UBATCH, T - off);
                launch_rms_norm(s, dc.latent_sum + (size_t) off * L, lg.ffn_routed_norm, ct, L, hp.rms_eps,
                                dc.latent_norm);
                launch_linear(s, dc.blas, dc.sc, lg.ffn_latent_up, dc.latent_norm, ct, dc.ffn_out);
                launch_hc_wide_write_add(s, dc.streams + (size_t) off * 3 * E, lg.hc_ffn_write, dc.ffn_out, ct, E);
            }
        } else {
            launch_rms_norm(s, dc.latent_sum, lg.ffn_routed_norm, T, L, hp.rms_eps, dc.latent_norm);
            launch_linear(s, dc.blas, dc.sc, lg.ffn_latent_up, dc.latent_norm, T, out_ffn);
            launch_add_inplace(s, out_ffn, dc.shared_out, T * E);
        }
        psync();
        if (prof) {
            t_moe_post += ms_since(tp4);
            t_moe_gpu += ms_since(m.tp0);
        }
    }

    // Run one Sparse MQA attention layer (used by both trunk sparse layers and MTP blk.40)
    void run_sparse_mqa(DevCtx& dc, LayerGpu& lg, const float* normed, int T, int64_t pos0, float* out_attn) {
        const HParams& hp = host.hp;
        hipStream_t s = dc.stream;

        if (!use_fuse || !launch_qkv_fused(s, lg.wq, lg.wk, lg.wv, normed, T, dc.sp_q, dc.sp_k, dc.sp_v)) {
            launch_linear(s, dc.blas, dc.sc, lg.wq, normed, T, dc.sp_q);
            launch_linear(s, dc.blas, dc.sc, lg.wk, normed, T, dc.sp_k);
            launch_linear(s, dc.blas, dc.sc, lg.wv, normed, T, dc.sp_v);
        }

        // Indexer projections (q_in = LayerNorm(normed), k = LayerNorm(idx_k @ normed), w = idx_proj @ normed)
        launch_layer_norm(s, normed, lg.idx_q_norm_w, lg.idx_q_norm_b, T, hp.n_embd, hp.ln_eps, dc.idx_qin);
        launch_linear(s, dc.blas, dc.sc, lg.idx_q_b, dc.idx_qin, T, dc.idx_q);
        launch_linear(s, dc.blas, dc.sc, lg.idx_k, normed, T, dc.idx_k);
        launch_layer_norm(s, dc.idx_k, lg.idx_k_norm_w, lg.idx_k_norm_b, T, hp.idx_dim, hp.ln_eps, dc.idx_k);
        launch_linear(s, dc.blas, dc.sc, lg.idx_proj, normed, T, dc.idx_w);

        launch_kv_append_q8_0(s, dc.sp_k, dc.sp_v, dc.idx_k, T, pos0, lg.k_cache, lg.v_cache, lg.k_idx_cache,
                              hp.head_dim, hp.idx_dim);

        // Slice indexer top-K into <= IDX_CHUNK tokens so idx_scores stays <= 16 MiB
        for (int off = 0; off < T; off += IDX_CHUNK) {
            const int ct = std::min(IDX_CHUNK, T - off);
            GpuScratch sub = dc.sc;
            sub.idx_topk = dc.sc.idx_topk + (size_t) off * hp.idx_topk;
            launch_indexer_topk(s, sub,
                                dc.idx_q + (size_t) off * hp.idx_heads * hp.idx_dim,
                                dc.idx_w + (size_t) off * hp.idx_heads,
                                lg.k_idx_cache, ct, pos0 + off, hp.idx_heads, hp.idx_dim, hp.idx_topk);
        }

        launch_sparse_mqa_attn(s, dc.sc, dc.sp_q, lg.k_cache, lg.v_cache, dc.sc.idx_topk, T, pos0, hp.n_head,
                               hp.head_dim, hp.idx_topk, dc.sp_attn);
        launch_linear(s, dc.blas, dc.sc, lg.wo, dc.sp_attn, T, out_attn);
    }

    // Forward pass of trunk over T tokens at pos0..pos0+T-1.
    // record_snap: if true (speculative verify with T <= MAX_SPEC), save per-token GDP states for lossless rollback.
    // out_rows: 0 (none, prefill intermediate), 1 (last token), or T (all tokens).
    void trunk_forward(const int32_t* tok, int T, int out_rows, bool record_snap, std::vector<int32_t>* am_out,
                       std::vector<float>* lg_out) {
        const HParams& hp = host.hp;
        const int E = hp.n_embd;
        const int64_t pos0 = (int64_t) cache.size();
        if (pos0 + T > o.max_ctx - 1) die("context is full (" + std::to_string(o.max_ctx) + ")");

        // 1. Host BF16 embedding lookup + image row injection -> upload to gpu[0] streams in WORK_UBATCH slices
        std::vector<float> emb_host;
        embed_tokens_host(tok, T, rq_img, emb_host);

        int cur_dev = 0;
        DevCtx* dc = devs[0].get();
        HIP_CHECK(hipSetDevice(dc->hip_id));
        for (int off = 0; off < T; off += WORK_UBATCH) {
            const int ct = std::min(WORK_UBATCH, T - off);
            HIP_CHECK(hipMemcpyAsync(dc->x_norm, emb_host.data() + (size_t) off * E, (size_t) ct * E * sizeof(float),
                                     hipMemcpyHostToDevice, dc->stream));
            launch_embed_to_streams(dc->stream, dc->x_norm, ct, E, dc->streams + (size_t) off * 3 * E);
        }

        const size_t ch_bytes = (size_t) 3 * hp.gdp_channels() * sizeof(float);
        const size_t st_bytes = (size_t) hp.gdp_heads * hp.gdp_v_dim * hp.gdp_k_dim * sizeof(float);

        // 2. Run trunk layers
        for (int il = 0; il < hp.n_layer; ++il) {
            LayerGpu& lg = lgpu[il];
            if (lg.dev_idx != cur_dev) {
                // Transfer streams [T, 3, E] across GPUs via pinned host staging
                const size_t sb = (size_t) T * 3 * E * sizeof(float);
                DevCtx* prev_dc = dc;
                HIP_CHECK(hipMemcpyAsync(prev_dc->h_pin_streams, prev_dc->streams, sb, hipMemcpyDeviceToHost,
                                         prev_dc->stream));
                HIP_CHECK(hipStreamSynchronize(prev_dc->stream));
                cur_dev = lg.dev_idx;
                dc = devs[cur_dev].get();
                HIP_CHECK(hipSetDevice(dc->hip_id));
                HIP_CHECK(hipMemcpyAsync(dc->streams, prev_dc->h_pin_streams, sb, hipMemcpyHostToDevice, dc->stream));
            }
            hipStream_t s = dc->stream;

            // MoE shortcut reads PRE-attention streams: pre-dispatch router + latent_down + D2H BEFORE attention
            // so CPU MoE runs completely in parallel with GDP / SparseMQA + shared expert across the FULL batch T!
            MoeCtx mctx;
            if (lg.ffn == FfnKind::MoE) {
                moe_prepare_gpu(*dc, lg, nullptr, T, mctx, true);
            }

            // Attention (GDP or SparseMQA): for large GDP batches (T > WORK_UBATCH), dequant wgate / wqkv / wo
            // ONCE per ubatch instead of T/256 times (cuts 317 MB wqkv dequant DRAM traffic by 4x-8x!).
            if (lg.mixer == MixerKind::GDP && T > WORK_UBATCH) {
                const int GI = hp.gdp_inner;
                // Pass 1: dequant wgate ONCE -> gdp_gate_all [T, GI] BF16
                const auto tg0 = Clock::now();
                DevMat wg_bf = launch_dequant_to_bf16(s, lg.wgate, dc->sc.q8_deq, dc->sc.q8_deq_bytes);
                for (int off = 0; off < T; off += WORK_UBATCH) {
                    const int ct = std::min(WORK_UBATCH, T - off);
                    launch_hc_wide_read_norm(s, dc->streams + (size_t) off * 3 * E, lg.hc_attn_read, lg.attn_norm,
                                             ct, E, hp.rms_eps, dc->x_norm);
                    if (!use_vec_prefill ||
                        !launch_linear_f32_to_bf16_out(s, dc->blas, dc->sc, wg_bf, dc->x_norm, ct,
                                                       dc->gdp_gate_all + (size_t) off * GI)) {
                        launch_linear(s, dc->blas, dc->sc, wg_bf, dc->x_norm, ct, dc->gate);
                        launch_f32_to_bf16(s, dc->gate, dc->gdp_gate_all + (size_t) off * GI, ct * GI);
                    }
                }
                if (prof) { HIP_CHECK(hipStreamSynchronize(s)); t_gdp_lin += ms_since(tg0); }

                // Pass 2: dequant wqkv (317 MB!) ONCE -> conv1d + recurrence + norm_gated -> gdp_onorm_all [T, GI] BF16
                DevMat wqkv_bf = launch_dequant_to_bf16(s, lg.wqkv, dc->sc.q8_deq, dc->sc.q8_deq_bytes);
                for (int off = 0; off < T; off += WORK_UBATCH) {
                    const int ct = std::min(WORK_UBATCH, T - off);
                    const auto tga = Clock::now();
                    launch_hc_wide_read_norm(s, dc->streams + (size_t) off * 3 * E, lg.hc_attn_read, lg.attn_norm,
                                             ct, E, hp.rms_eps, dc->x_norm);
                    launch_linear(s, dc->blas, dc->sc, wqkv_bf, dc->x_norm, ct, dc->qkv);
                    launch_linear(s, dc->blas, dc->sc, lg.ssm_alpha, dc->x_norm, ct, dc->decay);
                    launch_linear(s, dc->blas, dc->sc, lg.ssm_beta, dc->x_norm, ct, dc->beta);
                    if (prof) { HIP_CHECK(hipStreamSynchronize(s)); t_gdp_lin += ms_since(tga); }
                    const auto tgb = Clock::now();
                    launch_gdp_conv1d_silu(s, lg.gdp_conv_hist, dc->qkv, lg.ssm_conv1d, ct, hp.gdp_channels(),
                                           dc->conv_out, nullptr);
                    launch_gdp_recurrence(s, dc->conv_out, dc->decay, dc->beta, lg.ssm_a, lg.ssm_dt, lg.gdp_state, ct,
                                          hp.gdp_heads, dc->gdp_o, nullptr);
                    if (prof) { HIP_CHECK(hipStreamSynchronize(s)); t_gdp_rec += ms_since(tgb); }
                    const auto tgc = Clock::now();
                    if (use_vec_prefill) {
                        launch_rms_norm_gated_g64_bf16(s, dc->gdp_o, dc->gdp_gate_all + (size_t) off * GI,
                                                       lg.ssm_norm, ct, hp.gdp_heads, hp.rms_eps,
                                                       dc->gdp_onorm_all + (size_t) off * GI);
                    } else {
                        launch_bf16_to_f32(s, dc->gdp_gate_all + (size_t) off * GI, dc->gate, ct * GI);
                        launch_rms_norm_gated_g64(s, dc->gdp_o, dc->gate, lg.ssm_norm, ct, hp.gdp_heads, hp.rms_eps,
                                                  dc->gdp_onorm);
                        launch_f32_to_bf16(s, dc->gdp_onorm, dc->gdp_onorm_all + (size_t) off * GI, ct * GI);
                    }
                    if (prof) { HIP_CHECK(hipStreamSynchronize(s)); t_gdp_lin += ms_since(tgc); }
                }

                // Pass 3: dequant wo ONCE -> mixer_out -> hc_wide_write
                const auto tg2 = Clock::now();
                DevMat wo_bf = launch_dequant_to_bf16(s, lg.wo, dc->sc.q8_deq, dc->sc.q8_deq_bytes);
                for (int off = 0; off < T; off += WORK_UBATCH) {
                    const int ct = std::min(WORK_UBATCH, T - off);
                    if (!use_vec_prefill ||
                        !launch_linear_bf16_in_f32_out(s, dc->blas, dc->sc, wo_bf,
                                                       dc->gdp_onorm_all + (size_t) off * GI, ct, dc->mixer_out)) {
                        launch_bf16_to_f32(s, dc->gdp_onorm_all + (size_t) off * GI, dc->gdp_onorm, ct * GI);
                        launch_linear(s, dc->blas, dc->sc, wo_bf, dc->gdp_onorm, ct, dc->mixer_out);
                    }
                    launch_hc_wide_write(s, dc->streams + (size_t) off * 3 * E, lg.hc_attn_ret, lg.hc_attn_write,
                                         dc->mixer_out, ct, E);
                }
                if (prof) { HIP_CHECK(hipStreamSynchronize(s)); t_gdp_lin += ms_since(tg2); }
            } else {
                for (int off = 0; off < T; off += WORK_UBATCH) {
                    const int ct = std::min(WORK_UBATCH, T - off);
                    float* st = dc->streams + (size_t) off * 3 * E;
                    launch_hc_wide_read_norm(s, st, lg.hc_attn_read, lg.attn_norm, ct, E, hp.rms_eps, dc->x_norm);
                    if (lg.mixer == MixerKind::GDP) {
                        const auto tg0 = Clock::now();
                        if (!use_fuse || !launch_gdp_proj_fused(s, dc->sc, lg.wqkv, lg.wgate, lg.ssm_alpha, lg.ssm_beta,
                                                                dc->x_norm, ct, dc->qkv, dc->gate, dc->decay, dc->beta)) {
                            launch_linear(s, dc->blas, dc->sc, lg.wqkv, dc->x_norm, ct, dc->qkv);
                            launch_linear(s, dc->blas, dc->sc, lg.wgate, dc->x_norm, ct, dc->gate);
                            launch_linear(s, dc->blas, dc->sc, lg.ssm_alpha, dc->x_norm, ct, dc->decay);
                            launch_linear(s, dc->blas, dc->sc, lg.ssm_beta, dc->x_norm, ct, dc->beta);
                        }
                        if (prof) { HIP_CHECK(hipStreamSynchronize(s)); t_gdp_lin += ms_since(tg0); }
                        const auto tg1 = Clock::now();

                        float* conv_snap = (record_snap && T > 1 && T <= MAX_SPEC) ? lg.gdp_conv_snap : nullptr;
                        float* state_snap = (record_snap && T > 1 && T <= MAX_SPEC) ? lg.gdp_state_snap : nullptr;
                        launch_gdp_conv1d_silu(s, lg.gdp_conv_hist, dc->qkv, lg.ssm_conv1d, ct, hp.gdp_channels(),
                                               dc->conv_out, conv_snap);
                        launch_gdp_recurrence(s, dc->conv_out, dc->decay, dc->beta, lg.ssm_a, lg.ssm_dt, lg.gdp_state,
                                              ct, hp.gdp_heads, dc->gdp_o, state_snap);
                        if (prof) { HIP_CHECK(hipStreamSynchronize(s)); t_gdp_rec += ms_since(tg1); }
                        const auto tg2 = Clock::now();
                        launch_rms_norm_gated_g64(s, dc->gdp_o, dc->gate, lg.ssm_norm, ct, hp.gdp_heads, hp.rms_eps,
                                                  dc->gdp_onorm);
                        launch_linear(s, dc->blas, dc->sc, lg.wo, dc->gdp_onorm, ct, dc->mixer_out);
                        if (prof) { HIP_CHECK(hipStreamSynchronize(s)); t_gdp_lin += ms_since(tg2); }
                    } else {
                        const auto ts0 = Clock::now();
                        run_sparse_mqa(*dc, lg, dc->x_norm, ct, pos0 + off, dc->mixer_out);
                        if (prof) { HIP_CHECK(hipStreamSynchronize(s)); t_sparse += ms_since(ts0); }
                    }
                    launch_hc_wide_write(s, st, lg.hc_attn_ret, lg.hc_attn_write, dc->mixer_out, ct, E);
                }
            }

            if (lg.ffn != FfnKind::None) {
                if (lg.ffn == FfnKind::Dense) {
                    const auto td0 = Clock::now();
                    const int ff = hp.dense_ff[il];
                    for (int off = 0; off < T; off += WORK_UBATCH) {
                        const int ct = std::min(WORK_UBATCH, T - off);
                        float* st = dc->streams + (size_t) off * 3 * E;
                        launch_hc_wide_read_norm(s, st, lg.hc_ffn_read, lg.ffn_norm, ct, E, hp.rms_eps, dc->x_norm);
                        if (!use_fuse || !launch_linear_relu2_fused(s, dc->sc, lg.ffn_up, dc->x_norm, ct, hp.clamp_scale, dc->ffn_mid)) {
                            launch_linear(s, dc->blas, dc->sc, lg.ffn_up, dc->x_norm, ct, dc->ffn_mid);
                            launch_clamped_relu2_inplace(s, dc->ffn_mid, ct * ff, hp.clamp_scale);
                        }
                        launch_linear(s, dc->blas, dc->sc, lg.ffn_down, dc->ffn_mid, ct, dc->ffn_out);
                        launch_hc_wide_write(s, st, lg.hc_ffn_ret, lg.hc_ffn_write, dc->ffn_out, ct, E);
                    }
                    if (prof) { HIP_CHECK(hipStreamSynchronize(s)); t_dense += ms_since(td0); }
                } else {
                    moe_finish(*dc, lg, nullptr, T, nullptr, mctx, true);
                }
            }
        }

        // 3. Final readout + norm (on last GPU), sliced to WORK_UBATCH
        hipStream_t s = dc->stream;
        int last_cn = T;
        if (host.has_mtp) prev_h_buf.resize((size_t) T * E);
        for (int off = 0; off < T; off += WORK_UBATCH) {
            const int ct = std::min(WORK_UBATCH, T - off);
            if (host.has_mtp || out_rows > 1 || off + ct == T) {
                launch_hc_wide_read_norm(s, dc->streams + (size_t) off * 3 * E, d_hc_head_read, d_output_norm,
                                         ct, E, hp.rms_eps, dc->final_h);
                if (host.has_mtp) {
                    HIP_CHECK(hipMemcpyAsync(prev_h_buf.data() + (size_t) off * E, dc->final_h,
                                             (size_t) ct * E * sizeof(float), hipMemcpyDeviceToHost, s));
                    if (off + ct == T) {
                        HIP_CHECK(hipMemcpyAsync(last_h_host.data(), dc->final_h + (size_t) (ct - 1) * E,
                                                 (size_t) E * sizeof(float), hipMemcpyDeviceToHost, s));
                    }
                }
                last_cn = ct;
            }
        }

        // 4. LM head on requested rows (chunked into <= dc->logits_cap_rows so VRAM stays bounded)
        if (out_rows > 0) {
            const auto th0 = Clock::now();
            const int n_out = (out_rows == 1) ? 1 : T;
            const float* h_base = (out_rows == 1) ? (dc->final_h + (size_t) (last_cn - 1) * E) : dc->final_h;
            if (am_out) am_out->resize(n_out);
            const bool want_fast = use_fast_topk && !lg_out && n_out <= MAX_SPEC;
            if (want_fast) {
                h_topk_vals.resize((size_t) n_out * 256);
                h_topk_ids.resize((size_t) n_out * 256);
                h_topk_cnt.assign(n_out, 0);
            }
            if (lg_out) lg_out->resize((size_t) n_out * hp.n_vocab);
            const int chunk = std::max(1, dc->logits_cap_rows);
            for (int off = 0; off < n_out; off += chunk) {
                const int cn = std::min(chunk, n_out - off);
                launch_linear(s, dc->blas, dc->sc, d_output, h_base + (size_t) off * E, cn, dc->logits);
                if (am_out) {
                    launch_argmax_rows(s, dc->logits, cn, hp.n_vocab, dc->argmax);
                    HIP_CHECK(hipMemcpyAsync(am_out->data() + off, dc->argmax, (size_t) cn * sizeof(int32_t),
                                             hipMemcpyDeviceToHost, s));
                }
                if (want_fast) {
                    launch_topk_cand_rows(s, dc->logits, cn, hp.n_vocab, fast_topk_k, fast_topk_delta,
                                          dc->sc.topk_vals, dc->sc.topk_ids_out, dc->sc.topk_cnt);
                    HIP_CHECK(hipMemcpyAsync(h_topk_cnt.data() + off, dc->sc.topk_cnt,
                                             (size_t) cn * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipMemcpyAsync(h_topk_vals.data() + (size_t) off * 256, dc->sc.topk_vals,
                                             (size_t) cn * 256 * sizeof(float), hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipMemcpyAsync(h_topk_ids.data() + (size_t) off * 256, dc->sc.topk_ids_out,
                                             (size_t) cn * 256 * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipStreamSynchronize(s));
                    // Lossless fallback if any row overflowed CAP=256
                    for (int r = 0; r < cn; ++r) {
                        if (h_topk_cnt[off + r] < 0) {
                            if (!lg_out) {
                                // Only allocate fallback on demand via caller's vector? Store in gbuf!
                                gbuf.resize((size_t) n_out * hp.n_vocab);
                                HIP_CHECK(hipMemcpy(gbuf.data() + (size_t) (off + r) * hp.n_vocab,
                                                    dc->logits + (size_t) r * hp.n_vocab,
                                                    (size_t) hp.n_vocab * sizeof(float), hipMemcpyDeviceToHost));
                            }
                        }
                    }
                } else {
                    if (lg_out) {
                        HIP_CHECK(hipMemcpyAsync(lg_out->data() + (size_t) off * hp.n_vocab, dc->logits,
                                                 (size_t) cn * hp.n_vocab * sizeof(float), hipMemcpyDeviceToHost, s));
                    }
                    HIP_CHECK(hipStreamSynchronize(s));
                }
            }
            if (prof) t_head += ms_since(th0);
        } else {
            HIP_CHECK(hipStreamSynchronize(s));
        }

        cache.insert(cache.end(), tok, tok + T);
        if (rq_key) ckey.insert(ckey.end(), rq_key, rq_key + T);
        else ckey.insert(ckey.end(), tok, tok + T);
    }

    // Roll back GDP states to snapshot index (keep - 1) after a speculative verify of n tokens
    void rollback_verify(int n, int keep) {
        if (keep < n) {
            const HParams& hp = host.hp;
            const size_t ch_bytes = (size_t) 3 * hp.gdp_channels() * sizeof(float);
            const size_t st_bytes = (size_t) hp.gdp_heads * hp.gdp_v_dim * hp.gdp_k_dim * sizeof(float);
            const int slot = keep - 1;
            for (int il = 0; il < hp.n_layer; ++il) {
                LayerGpu& lg = lgpu[il];
                if (lg.mixer != MixerKind::GDP) continue;
                DevCtx& dc = *devs[lg.dev_idx];
                HIP_CHECK(hipSetDevice(dc.hip_id));
                HIP_CHECK(hipMemcpyAsync(lg.gdp_conv_hist, lg.gdp_conv_snap + (size_t) slot * 3 * hp.gdp_channels(),
                                         ch_bytes, hipMemcpyDeviceToDevice, dc.stream));
                HIP_CHECK(hipMemcpyAsync(lg.gdp_state,
                                         lg.gdp_state_snap + (size_t) slot * hp.gdp_heads * hp.gdp_v_dim * hp.gdp_k_dim,
                                         st_bytes, hipMemcpyDeviceToDevice, dc.stream));
            }
            for (auto& dc : devs) {
                HIP_CHECK(hipSetDevice(dc->hip_id));
                HIP_CHECK(hipStreamSynchronize(dc->stream));
            }
            if (host.has_mtp) {
                std::memcpy(last_h_host.data(), prev_h_buf.data() + (size_t) slot * hp.n_embd,
                            (size_t) hp.n_embd * sizeof(float));
            }
            const size_t new_len = cache.size() - (size_t) (n - keep);
            cache.resize(new_len);
            ckey.resize(new_len);
        }
    }

    // Run MTP block (blk.40) on R pairs (h_in[r], tok_in[r]) at MTP positions pos0..pos0+R-1.
    // Returns argmax after the last row (when need_pred=true) and stores last row's post-head-norm hidden in dc.mtp_draft_h.
    int32_t run_mtp(const float* h_host, const int32_t* tok, int R, int64_t pos0, bool use_draft_h_dev,
                    bool need_pred = true) {
        const auto tm0 = Clock::now();
        const HParams& hp = host.hp;
        const int E = hp.n_embd;
        LayerGpu& lg = lgpu[hp.n_layer];
        DevCtx& dc = *devs[lg.dev_idx];
        HIP_CHECK(hipSetDevice(dc.hip_id));
        hipStream_t s = dc.stream;

        std::vector<float> emb_host;
        embed_tokens_host(tok, R, nullptr, emb_host);
        HIP_CHECK(hipMemcpyAsync(dc.mtp_e, emb_host.data(), (size_t) R * E * sizeof(float), hipMemcpyHostToDevice, s));
        if (use_draft_h_dev) {
            HIP_CHECK(hipMemcpyAsync(dc.mtp_h, dc.mtp_draft_h, (size_t) E * sizeof(float), hipMemcpyDeviceToDevice, s));
        } else {
            HIP_CHECK(hipMemcpyAsync(dc.mtp_h, h_host, (size_t) R * E * sizeof(float), hipMemcpyHostToDevice, s));
        }

        launch_rms_norm(s, dc.mtp_e, lg.nextn_enorm, R, E, hp.rms_eps, dc.mtp_e);
        launch_rms_norm(s, dc.mtp_h, lg.nextn_hnorm, R, E, hp.rms_eps, dc.mtp_h);
        launch_concat_2e(s, dc.mtp_e, dc.mtp_h, R, E, dc.mtp_eh);
        launch_linear(s, dc.blas, dc.sc, lg.nextn_eh_proj, dc.mtp_eh, R, dc.mtp_x);

        // Sparse MQA + pre-dispatched MoE (overlaps blk.52 CPU MXFP4 experts with SparseMQA + shared expert!)
        launch_rms_norm(s, dc.mtp_x, lg.attn_norm, R, E, hp.rms_eps, dc.x_norm);
        // Shortcut reads pre-attention residual (dc.mtp_x)
        launch_rms_norm(s, dc.mtp_x, lg.ffn_pre_exp_norm, R, E, hp.rms_eps, dc.shortcut);
        MoeCtx mctx;
        moe_prepare_gpu(dc, lg, dc.shortcut, R, mctx);
        run_sparse_mqa(dc, lg, dc.x_norm, R, pos0, dc.mixer_out);
        HIP_CHECK(hipMemcpyAsync(dc.mtp_res, dc.mtp_x, (size_t) R * E * sizeof(float), hipMemcpyDeviceToDevice, s));
        launch_add_inplace(s, dc.mtp_res, dc.mixer_out, R * E);

        // MoE
        launch_rms_norm(s, dc.mtp_res, lg.ffn_norm, R, E, hp.rms_eps, dc.x_norm);
        moe_finish(dc, lg, dc.x_norm, R, dc.ffn_out, mctx);
        launch_add_inplace(s, dc.mtp_res, dc.ffn_out, R * E);

        int32_t pred = 0;
        if (need_pred) {
            // Head norm + LM head on last row
            launch_rms_norm(s, dc.mtp_res + (size_t) (R - 1) * E, lg.nextn_head_norm, 1, E, hp.rms_eps, dc.mtp_draft_h);
            ensure_logits_rows(1);
            launch_linear(s, dc.blas, dc.sc, d_output, dc.mtp_draft_h, 1, dc.logits);
            launch_argmax_rows(s, dc.logits, 1, hp.n_vocab, dc.argmax);
            HIP_CHECK(hipMemcpyAsync(&pred, dc.argmax, sizeof(int32_t), hipMemcpyDeviceToHost, s));
        }
        HIP_CHECK(hipStreamSynchronize(s));
        if (prof) t_mtp += ms_since(tm0);
        return pred;
    }

    int32_t grammar_fix(int32_t y, const float* clean, int V, bool greedy, const Sampling& s,
                        const std::vector<int32_t>& hist) {
        gcut = false;
        if (gm.wait >= 0) {
            if (y == gm.wait) { gm.wait = -1; gcut = true; }
            return y;
        }
        if (!gm.allows(y)) {
            gbuf.assign(clean, clean + V);
            gm.mask(gbuf.data(), V);
            y = greedy ? (int32_t) (std::max_element(gbuf.begin(), gbuf.end()) - gbuf.begin())
                       : smp.sample(gbuf.data(), V, s, hist);
        }
        gm.accept(y);
        return y;
    }

    struct Req {
        std::vector<int32_t> ids, img_row;
        std::vector<int64_t> key;
        void text(const std::vector<int32_t>& t) {
            ids = t;
            key.assign(t.begin(), t.end());
            img_row.assign(t.size(), -1);
        }
    };

    struct PromptOut {
        int64_t reused = 0;
        double ms = 0;
    };

    PromptOut prompt(const std::vector<int32_t>& ids_in, bool greedy, std::vector<float>& last_logits, int32_t& last_am,
                     bool report, const Req* rq = nullptr) {
        Req text_rq;
        if (!rq) { text_rq.text(ids_in); rq = &text_rq; }
        const std::vector<int32_t>& ids = rq->ids;
        const std::vector<int64_t>& keys = rq->key;
        PromptOut po;
        const auto t0 = Clock::now();

        // Prefix reuse with lossless GDP checkpoint rollback:
        // 1) Find longest common prefix `lcp` between cached keys and new prompt keys (capped at ids.size()-1).
        // 2) If entire cache matches, reuse directly with zero copy.
        // 3) Otherwise restore the latest GDP snapshot with pos <= lcp instead of clearing to 0!
        const bool do_mtp = host.has_mtp && o.spec_steps > 0;
        size_t lcp = 0;
        const size_t max_lcp = ids.size() > 1 ? std::min(cache.size(), ids.size() - 1) : 0;
        while (lcp < max_lcp && ckey[lcp] == keys[lcp]) ++lcp;

        size_t common = 0;
        if (!cache.empty() && lcp == cache.size() && cache.size() < ids.size()) {
            common = cache.size();
        } else if (lcp > 0 && !snaps.empty()) {
            size_t best_idx = SIZE_MAX;
            size_t best_pos = 0;
            for (size_t i = 0; i < snaps.size(); ++i) {
                if (snaps[i].pos > 0 && snaps[i].pos <= lcp && snaps[i].pos > best_pos) {
                    best_pos = snaps[i].pos;
                    best_idx = i;
                }
            }
            if (best_idx != SIZE_MAX) {
                restore_snapshot(best_idx, do_mtp);
                common = cache.size();
            } else {
                clear();
            }
        } else if (!cache.empty()) {
            clear();
        }
        po.reused = (int64_t) common;

        size_t at = cache.size();
        const int64_t total = (int64_t) ids.size();
        const int win = std::clamp(o.ubatch, 16, MAX_UBATCH);
        const int E = host.hp.n_embd;
        std::vector<float> mtp_pending_h;
        if (do_mtp && at > 0 && mtp_ready) mtp_pending_h = last_h_host;
        if (at == 0) mtp_len = 0;
        size_t next_snap = ((at / GDP_SNAP_STRIDE) + 1) * GDP_SNAP_STRIDE;
        size_t last_adapt_at = at;

        while (at < ids.size()) {
            const int n = (int) std::min<size_t>(win, ids.size() - at);
            const bool lastw = (at + n == ids.size());
            std::vector<int32_t> am;
            rq_key = keys.data() + at;
            rq_img = rq->img_row.data() + at;
            trunk_forward(ids.data() + at, n, lastw ? 1 : 0, false, lastw ? &am : nullptr,
                          (lastw && !greedy && !use_fast_topk) ? &last_logits : nullptr);
            rq_key = nullptr;
            rq_img = nullptr;
            if (lastw) last_am = am[0];
            // Prompt MTP KV catch-up: pairs (h_{p-1}, tok_p) at MTP positions mtp_len..
            // With ALMOND_MISTRAL_MTP_TAIL=1, skip bulk chunks and warm only the last <= WORK_UBATCH tokens.
            if (do_mtp) {
                const bool run_here = !mtp_tail || lastw;
                if (run_here) {
                    const int i_start = (mtp_tail && n > WORK_UBATCH) ? (n - WORK_UBATCH) : 0;
                    for (int off = i_start; off < n; off += WORK_UBATCH) {
                        const int ct = std::min(WORK_UBATCH, n - off);
                        if ((at == 0 && off == 0) || (off == 0 && mtp_pending_h.empty())) {
                            if (ct > 1) {
                                run_mtp(prev_h_buf.data(), ids.data() + at + 1, ct - 1, mtp_len, false, false);
                                mtp_len += ct - 1;
                            }
                        } else if (off == 0) {
                            std::vector<float> hpairs((size_t) ct * E);
                            std::memcpy(hpairs.data(), mtp_pending_h.data(), (size_t) E * sizeof(float));
                            if (ct > 1)
                                std::memcpy(hpairs.data() + E, prev_h_buf.data(), (size_t) (ct - 1) * E * sizeof(float));
                            run_mtp(hpairs.data(), ids.data() + at, ct, mtp_len, false, false);
                            mtp_len += ct;
                        } else {
                            // off >= 1: prev_h_buf[off - 1 .. off + ct - 2] pairs with ids[at + off .. at + off + ct - 1]
                            run_mtp(prev_h_buf.data() + (size_t) (off - 1) * E, ids.data() + at + off, ct, mtp_len,
                                    false, false);
                            mtp_len += ct;
                        }
                    }
                }
                mtp_pending_h = last_h_host;
            }
            at += n;
            // Intra-prompt adaptation: promote hot unseen experts every 1,024 tokens during long prompts
            if (adapt_vram && !lastw && at - last_adapt_at >= 1024) {
                adapt_vram_cache();
                last_adapt_at = at;
            }
            // Save periodic checkpoint every 2048 tokens and always at prompt end
            if (lastw && at >= 32) {
                save_snapshot(true);
            } else if (!lastw && at >= next_snap) {
                save_snapshot(false);
                next_snap = ((at / GDP_SNAP_STRIDE) + 1) * GDP_SNAP_STRIDE;
            }
            if (report) {
                const double ms = ms_since(t0);
                std::printf("PP %lld %lld %.0f %.1f\n", (long long) at, (long long) total, ms,
                            (at - common) / std::max(1e-3, ms / 1000));
                std::fflush(stdout);
            }
            if (stop && stop->load()) break;
        }
        mtp_ready = do_mtp;
        if (adapt_vram && ids.size() >= 64 && !(stop && stop->load())) adapt_vram_cache();
        po.ms = ms_since(t0);
        return po;
    }

    // Opt-in (ALMOND_MISTRAL_ADAPT=1): promote hottest CPU IQ2_XXS experts into coldest VRAM slots
    // between prompt and decode (zero quality loss, identical weights, asymmetric cap for Card 0 x16 vs Card 1 x2).
    // Uses double-buffered pinned host staging + parallel per-GPU async H2D transfers so Card 0 and Card 1 copy simultaneously.
    void adapt_vram_cache() {
        const HParams& hp = host.hp;
        const auto ta0 = Clock::now();
        const size_t up_blks = (size_t) hp.exp_ff * (hp.moe_latent / 256);
        const size_t dn_blks = (size_t) hp.moe_latent * (hp.exp_ff / 256);
        const size_t uqs_bytes = up_blks * 8 * sizeof(uint2);
        const size_t ud_bytes = up_blks * sizeof(uint16_t);
        const size_t dqs_bytes = dn_blks * 8 * sizeof(uint2);
        const size_t dd_bytes = dn_blks * sizeof(uint16_t);
        const size_t one_bytes = uqs_bytes + ud_bytes + dqs_bytes + dd_bytes;

        struct SwapItem {
            size_t il;
            int slot;
            int ce;
            int ve;
        };
        std::vector<std::vector<SwapItem>> dev_swaps(devs.size());
        std::vector<std::pair<uint32_t, int>> cpu_cands, vram_cands;
        int swaps = 0;

        for (size_t il = 0; il < lgpu.size(); ++il) {
            LayerGpu& lg = lgpu[il];
            if (lg.ffn != FfnKind::MoE || lg.is_mtp) continue;
            if (lg.exp_type != GGML_TYPE_IQ2_XXS) continue;
            if (lg.n_vram_exps <= 0 || lg.n_vram_exps >= hp.n_experts) continue;
            const int cap = adapt_max > 0 ? adapt_max : (lg.dev_idx == 0 ? 12 : 4);
            cpu_cands.clear();
            vram_cands.clear();
            for (int e = 0; e < hp.n_experts; ++e) {
                const uint32_t h = lg.ema_hits[e];
                if (lg.h_on_gpu[e]) vram_cands.push_back({h, e});
                else if (h >= 2) cpu_cands.push_back({h, e});
            }
            if (!cpu_cands.empty() && !vram_cands.empty()) {
                std::sort(cpu_cands.begin(), cpu_cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                std::sort(vram_cands.begin(), vram_cands.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                const int lim = std::min({cap, (int) cpu_cands.size(), (int) vram_cands.size()});
                for (int k = 0; k < lim; ++k) {
                    const auto [ch, ce] = cpu_cands[k];
                    const auto [vh, ve] = vram_cands[k];
                    if (ch <= vh + 1) break;
                    dev_swaps[lg.dev_idx].push_back({il, lg.h_vram_idx[ve], ce, ve});
                    ++swaps;
                }
            }
            for (auto& h : lg.ema_hits) h >>= 1;
        }
        if (swaps == 0) return;

        // Lazily allocate 2-slot pinned ping-pong staging per GPU (~11.4 MiB/GPU), freed in ~DevCtx()
        for (size_t d = 0; d < devs.size(); ++d) {
            DevCtx& dc = *devs[d];
            if (dc.adapt_pin_cap < one_bytes) {
                HIP_CHECK(hipSetDevice(dc.hip_id));
                for (int p = 0; p < 2; ++p) {
                    if (dc.h_pin_adapt[p]) (void) hipHostFree(dc.h_pin_adapt[p]);
                    if (!dc.ev_adapt[p]) HIP_CHECK(hipEventCreateWithFlags(&dc.ev_adapt[p], hipEventDisableTiming));
                    HIP_CHECK(hipHostMalloc(&dc.h_pin_adapt[p], one_bytes));
                }
                dc.adapt_pin_cap = one_bytes;
            }
        }

        auto run_dev = [&](size_t d) {
            if (dev_swaps[d].empty()) return;
            DevCtx& dc = *devs[d];
            HIP_CHECK(hipSetDevice(dc.hip_id));
            HIP_CHECK(hipStreamSynchronize(dc.stream));
            std::vector<bool> layer_dirty(lgpu.size(), false);
            bool ev_used[2] = {false, false};
            for (size_t i = 0; i < dev_swaps[d].size(); ++i) {
                const SwapItem& sw = dev_swaps[d][i];
                const int p = (int) (i & 1u);
                if (ev_used[p]) HIP_CHECK(hipEventSynchronize(dc.ev_adapt[p]));
                uint8_t* base = dc.h_pin_adapt[p];
                uint2* uqs = reinterpret_cast<uint2*>(base);
                uint16_t* ud = reinterpret_cast<uint16_t*>(base + uqs_bytes);
                uint2* dqs = reinterpret_cast<uint2*>(base + uqs_bytes + ud_bytes);
                uint16_t* dd = reinterpret_cast<uint16_t*>(base + uqs_bytes + ud_bytes + dqs_bytes);
                LayerGpu& lg = lgpu[sw.il];
                const uint8_t* src_u = lg.host_up_exps + (size_t) sw.ce * up_blks * 66;
                const uint8_t* src_d = lg.host_down_exps + (size_t) sw.ce * dn_blks * 66;
                for (size_t b = 0; b < up_blks; ++b) {
                    std::memcpy(&ud[b], src_u + b * 66, 2);
                    std::memcpy(&uqs[b * 8], src_u + b * 66 + 2, 64);
                }
                for (size_t b = 0; b < dn_blks; ++b) {
                    std::memcpy(&dd[b], src_d + b * 66, 2);
                    std::memcpy(&dqs[b * 8], src_d + b * 66 + 2, 64);
                }
                HIP_CHECK(hipMemcpyAsync(lg.gpu_up_iq_qs + (size_t) sw.slot * up_blks * 8, uqs, uqs_bytes,
                                         hipMemcpyHostToDevice, dc.stream));
                HIP_CHECK(hipMemcpyAsync(lg.gpu_up_iq_d + (size_t) sw.slot * up_blks, ud, ud_bytes,
                                         hipMemcpyHostToDevice, dc.stream));
                HIP_CHECK(hipMemcpyAsync(lg.gpu_down_iq_qs + (size_t) sw.slot * dn_blks * 8, dqs, dqs_bytes,
                                         hipMemcpyHostToDevice, dc.stream));
                HIP_CHECK(hipMemcpyAsync(lg.gpu_down_iq_d + (size_t) sw.slot * dn_blks, dd, dd_bytes,
                                         hipMemcpyHostToDevice, dc.stream));
                HIP_CHECK(hipEventRecord(dc.ev_adapt[p], dc.stream));
                ev_used[p] = true;
                lg.h_on_gpu[sw.ve] = 0;
                lg.h_vram_idx[sw.ve] = -1;
                lg.h_on_gpu[sw.ce] = 1;
                lg.h_vram_idx[sw.ce] = sw.slot;
                layer_dirty[sw.il] = true;
            }
            for (size_t il = 0; il < lgpu.size(); ++il) {
                if (layer_dirty[il]) {
                    HIP_CHECK(hipMemcpyAsync(lgpu[il].d_exp_vram_idx, lgpu[il].h_vram_idx.data(),
                                             (size_t) hp.n_experts * sizeof(int32_t), hipMemcpyHostToDevice, dc.stream));
                }
            }
            HIP_CHECK(hipStreamSynchronize(dc.stream));
        };

        if (devs.size() > 1) {
            std::vector<std::thread> ths;
            ths.reserve(devs.size());
            for (size_t d = 0; d < devs.size(); ++d) ths.emplace_back(run_dev, d);
            for (auto& th : ths) th.join();
        } else {
            run_dev(0);
        }

        stat_adapt_swaps += swaps;
        if (prof) {
            std::fprintf(stderr, "adapt: swapped %d experts in %.1f ms (total %lld)\n",
                         swaps, ms_since(ta0), (long long) stat_adapt_swaps);
        }
    }

    // ---- Session SAVE / RESTORE (same wire protocol as glimmer / qwen35 / hy4)
    static constexpr uint32_t kSessMagic = 0x5352544D;  // "MTRS"
    struct SessHead {
        uint32_t magic, version;
        int32_t n_layer, n_embd, n_vocab, n_experts;
        int32_t gdp_channels, gdp_heads, gdp_v_dim, gdp_k_dim;
        int32_t head_dim, idx_dim;
        int32_t n_gdp, n_attn, has_mtp, mtp_ready;
        int32_t n_snaps, pad;
        int64_t len, mtp_len;
    };
    struct SnapHead {
        uint64_t pos;
        int64_t mtp_len;
        int32_t is_prompt_end;
        int32_t pad;
    };

    std::string session(bool save, const std::string& path) {
        const auto t0 = Clock::now();
        char buf[512];
        auto serr = [&](const char* kind, const std::string& why) {
            std::snprintf(buf, sizeof buf, "SERR %s 0 %s", kind, why.c_str());
            return std::string(buf);
        };
        if (path.empty()) return serr("invalid", "no path");

        const HParams& hp = host.hp;
        const size_t ch_floats = (size_t) 3 * hp.gdp_channels();
        const size_t st_floats = (size_t) hp.gdp_heads * hp.gdp_v_dim * hp.gdp_k_dim;
        const size_t ch_bytes = ch_floats * sizeof(float);
        const size_t st_bytes = st_floats * sizeof(float);
        const size_t kv_row = (size_t) (hp.head_dim / 32) * 34;
        const size_t idx_row = (size_t) (hp.idx_dim / 32) * 34;
        int32_t n_gdp = 0, n_attn = 0;
        for (int il = 0; il < hp.n_layer; ++il) {
            if (lgpu[il].mixer == MixerKind::GDP) ++n_gdp;
            else ++n_attn;
        }
        const bool has_mtp_kv = host.has_mtp && lgpu.size() > (size_t) hp.n_layer &&
                                lgpu[hp.n_layer].k_cache != nullptr;

        auto sess_bytes = [&](const SessHead& h) -> uint64_t {
            uint64_t tot = sizeof(SessHead);
            tot += (uint64_t) h.len * (sizeof(int32_t) + sizeof(int64_t));
            tot += (uint64_t) hp.n_embd * sizeof(float);
            tot += (uint64_t) h.n_gdp * (ch_bytes + st_bytes);
            tot += (uint64_t) h.n_attn * (uint64_t) h.len * (2 * kv_row + idx_row);
            if (h.has_mtp && h.mtp_ready && h.mtp_len > 0)
                tot += (uint64_t) h.mtp_len * (2 * kv_row + idx_row);
            tot += (uint64_t) h.n_snaps * (sizeof(SnapHead) + (uint64_t) hp.n_embd * sizeof(float) +
                                           (uint64_t) h.n_gdp * (ch_bytes + st_bytes));
            return tot;
        };

        auto dev_io = [&](FILE* f, DevCtx& dc, void* dptr, size_t bytes, bool sv,
                          uint64_t& done, uint64_t tot) -> bool {
            static std::vector<uint8_t> stage(16u << 20);
            HIP_CHECK(hipSetDevice(dc.hip_id));
            for (size_t at = 0; at < bytes;) {
                const size_t n = std::min(stage.size(), bytes - at);
                uint8_t* dp = (uint8_t*) dptr + at;
                if (sv) {
                    HIP_CHECK(hipMemcpyAsync(stage.data(), dp, n, hipMemcpyDeviceToHost, dc.stream));
                    HIP_CHECK(hipStreamSynchronize(dc.stream));
                    if (std::fwrite(stage.data(), 1, n, f) != n) return false;
                } else {
                    if (std::fread(stage.data(), 1, n, f) != n) return false;
                    HIP_CHECK(hipMemcpyAsync(dp, stage.data(), n, hipMemcpyHostToDevice, dc.stream));
                    HIP_CHECK(hipStreamSynchronize(dc.stream));
                }
                at += n;
                done += n;
                std::printf("SESSION %llu %llu\n", (unsigned long long) std::min(done, tot), (unsigned long long) tot);
                std::fflush(stdout);
            }
            return true;
        };

        SessHead me{};
        me.magic = kSessMagic;
        me.version = 1;
        me.n_layer = hp.n_layer;
        me.n_embd = hp.n_embd;
        me.n_vocab = hp.n_vocab;
        me.n_experts = hp.n_experts;
        me.gdp_channels = hp.gdp_channels();
        me.gdp_heads = hp.gdp_heads;
        me.gdp_v_dim = hp.gdp_v_dim;
        me.gdp_k_dim = hp.gdp_k_dim;
        me.head_dim = hp.head_dim;
        me.idx_dim = hp.idx_dim;
        me.n_gdp = n_gdp;
        me.n_attn = n_attn;
        me.has_mtp = has_mtp_kv ? 1 : 0;
        me.mtp_ready = (has_mtp_kv && mtp_ready) ? 1 : 0;
        me.len = (int64_t) cache.size();
        me.mtp_len = (has_mtp_kv && mtp_ready) ? mtp_len : 0;

        if (save) {
            if (cache.empty()) return serr("invalid", "empty conversation");
            // Keep up to the 4 most recent snapshots (<= len) so agent <think>-strip rollbacks survive restarts
            // without bloating the session file on disk.
            std::vector<const GdpSnapshot*> keep;
            for (const auto& sn : snaps) {
                if (sn.pos > 0 && sn.pos <= cache.size()) keep.push_back(&sn);
            }
            if (keep.size() > 4) keep.erase(keep.begin(), keep.end() - 4);
            me.n_snaps = (int32_t) keep.size();

            for (auto& dc : devs) {
                HIP_CHECK(hipSetDevice(dc->hip_id));
                HIP_CHECK(hipStreamSynchronize(dc->stream));
            }

            const uint64_t tot = sess_bytes(me);
            uint64_t done = sizeof(SessHead);
            const std::string tmp = path + ".tmp";
            FILE* f = std::fopen(tmp.c_str(), "wb");
            if (!f) return serr("storage", "cannot write " + tmp);
            auto host_w = [&](const void* p, size_t nb) -> bool {
                if (nb == 0) return true;
                if (std::fwrite(p, 1, nb, f) != nb) return false;
                done += nb;
                return true;
            };
            bool ok = std::fwrite(&me, sizeof me, 1, f) == 1 &&
                      host_w(cache.data(), (size_t) me.len * sizeof(int32_t)) &&
                      host_w(ckey.data(), (size_t) me.len * sizeof(int64_t)) &&
                      host_w(last_h_host.data(), (size_t) hp.n_embd * sizeof(float));
            for (int il = 0; ok && il < hp.n_layer; ++il) {
                LayerGpu& lg = lgpu[il];
                DevCtx& dc = *devs[lg.dev_idx];
                if (lg.mixer == MixerKind::GDP) {
                    ok = dev_io(f, dc, lg.gdp_conv_hist, ch_bytes, true, done, tot) &&
                         dev_io(f, dc, lg.gdp_state, st_bytes, true, done, tot);
                } else {
                    ok = dev_io(f, dc, lg.k_cache, (size_t) me.len * kv_row, true, done, tot) &&
                         dev_io(f, dc, lg.v_cache, (size_t) me.len * kv_row, true, done, tot) &&
                         dev_io(f, dc, lg.k_idx_cache, (size_t) me.len * idx_row, true, done, tot);
                }
            }
            if (ok && me.has_mtp && me.mtp_ready && me.mtp_len > 0) {
                LayerGpu& lg = lgpu[hp.n_layer];
                DevCtx& dc = *devs[lg.dev_idx];
                ok = dev_io(f, dc, lg.k_cache, (size_t) me.mtp_len * kv_row, true, done, tot) &&
                     dev_io(f, dc, lg.v_cache, (size_t) me.mtp_len * kv_row, true, done, tot) &&
                     dev_io(f, dc, lg.k_idx_cache, (size_t) me.mtp_len * idx_row, true, done, tot);
            }
            for (size_t si = 0; ok && si < keep.size(); ++si) {
                const GdpSnapshot& sn = *keep[si];
                SnapHead sh{sn.pos, sn.mtp_len, sn.is_prompt_end ? 1 : 0, 0};
                ok = host_w(&sh, sizeof sh) &&
                     host_w(sn.last_h.data(), (size_t) hp.n_embd * sizeof(float)) &&
                     host_w(sn.conv_all.data(), (size_t) n_gdp * ch_bytes) &&
                     host_w(sn.state_all.data(), (size_t) n_gdp * st_bytes);
                if (ok) {
                    std::printf("SESSION %llu %llu\n", (unsigned long long) std::min(done, tot),
                                (unsigned long long) tot);
                    std::fflush(stdout);
                }
            }
            ok = (std::fflush(f) == 0) && ok;
            ok = (std::fclose(f) == 0) && ok;
            if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
                std::remove(tmp.c_str());
                return serr("io", "writing " + path + " failed");
            }
            std::snprintf(buf, sizeof buf, "SAVED %lld %llu %.1f", (long long) me.len, (unsigned long long) tot,
                          ms_since(t0));
            return buf;
        }

        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return serr("invalid", "cannot open " + path);
        SessHead h{};
        if (std::fread(&h, sizeof h, 1, f) != 1 || h.magic != kSessMagic || h.version != 1 ||
            h.n_layer != me.n_layer || h.n_embd != me.n_embd || h.n_vocab != me.n_vocab ||
            h.n_experts != me.n_experts || h.gdp_channels != me.gdp_channels || h.gdp_heads != me.gdp_heads ||
            h.gdp_v_dim != me.gdp_v_dim || h.gdp_k_dim != me.gdp_k_dim || h.head_dim != me.head_dim ||
            h.idx_dim != me.idx_dim || h.n_gdp != me.n_gdp || h.n_attn != me.n_attn || h.has_mtp != me.has_mtp) {
            std::fclose(f);
            return serr("invalid", path + " was saved by another model or configuration");
        }
        if (h.len <= 0 || h.len + 16 >= o.max_ctx || h.mtp_len < 0 || h.mtp_len + 16 >= o.max_ctx ||
            h.n_snaps < 0 || h.n_snaps > (int32_t) MAX_GDP_SNAPS) {
            std::fclose(f);
            return serr("invalid", path + " exceeds current context or snapshot limits");
        }
        const uint64_t tot = sess_bytes(h);
        uint64_t done = sizeof(SessHead);
        auto host_r = [&](void* p, size_t nb) -> bool {
            if (nb == 0) return true;
            if (std::fread(p, 1, nb, f) != nb) return false;
            done += nb;
            return true;
        };
        cache.resize((size_t) h.len);
        ckey.resize((size_t) h.len);
        last_h_host.resize((size_t) hp.n_embd);
        snaps.clear();
        bool ok = host_r(cache.data(), (size_t) h.len * sizeof(int32_t)) &&
                  host_r(ckey.data(), (size_t) h.len * sizeof(int64_t)) &&
                  host_r(last_h_host.data(), (size_t) hp.n_embd * sizeof(float));
        for (int il = 0; ok && il < hp.n_layer; ++il) {
            LayerGpu& lg = lgpu[il];
            DevCtx& dc = *devs[lg.dev_idx];
            if (lg.mixer == MixerKind::GDP) {
                ok = dev_io(f, dc, lg.gdp_conv_hist, ch_bytes, false, done, tot) &&
                     dev_io(f, dc, lg.gdp_state, st_bytes, false, done, tot);
            } else {
                ok = dev_io(f, dc, lg.k_cache, (size_t) h.len * kv_row, false, done, tot) &&
                     dev_io(f, dc, lg.v_cache, (size_t) h.len * kv_row, false, done, tot) &&
                     dev_io(f, dc, lg.k_idx_cache, (size_t) h.len * idx_row, false, done, tot);
            }
        }
        if (ok && h.has_mtp && h.mtp_ready && h.mtp_len > 0) {
            LayerGpu& lg = lgpu[hp.n_layer];
            DevCtx& dc = *devs[lg.dev_idx];
            ok = dev_io(f, dc, lg.k_cache, (size_t) h.mtp_len * kv_row, false, done, tot) &&
                 dev_io(f, dc, lg.v_cache, (size_t) h.mtp_len * kv_row, false, done, tot) &&
                 dev_io(f, dc, lg.k_idx_cache, (size_t) h.mtp_len * idx_row, false, done, tot);
        }
        for (int32_t si = 0; ok && si < h.n_snaps; ++si) {
            SnapHead sh{};
            ok = host_r(&sh, sizeof sh) && sh.pos > 0 && sh.pos <= (uint64_t) h.len &&
                 sh.mtp_len >= 0 && sh.mtp_len + 16 < o.max_ctx;
            if (!ok) break;
            GdpSnapshot sn;
            sn.pos = (size_t) sh.pos;
            sn.mtp_len = sh.mtp_len;
            sn.is_prompt_end = sh.is_prompt_end != 0;
            sn.last_h.resize((size_t) hp.n_embd);
            sn.conv_all.resize((size_t) n_gdp * ch_floats);
            sn.state_all.resize((size_t) n_gdp * st_floats);
            ok = host_r(sn.last_h.data(), (size_t) hp.n_embd * sizeof(float)) &&
                 host_r(sn.conv_all.data(), (size_t) n_gdp * ch_bytes) &&
                 host_r(sn.state_all.data(), (size_t) n_gdp * st_bytes);
            if (ok) {
                snaps.push_back(std::move(sn));
                std::printf("SESSION %llu %llu\n", (unsigned long long) std::min(done, tot),
                            (unsigned long long) tot);
                std::fflush(stdout);
            }
        }
        std::fclose(f);
        if (!ok) {
            clear();
            return serr("io", "reading " + path + " failed");
        }
        mtp_len = h.mtp_len;
        mtp_ready = (h.has_mtp && h.mtp_ready);
        std::snprintf(buf, sizeof buf, "RESTORED %lld %llu %.1f", (long long) h.len, (unsigned long long) tot,
                      ms_since(t0));
        return buf;
    }
};

struct GenOut {
    int64_t produced = 0;
    double ms = 0;
    std::string finish = "length";
};

template <class Emit>
GenOut generate(MistralEngine& E, int32_t first, const Sampling& s, int max_new, Emit&& emit) {
    const HParams& hp = E.host.hp;
    const int V = hp.n_vocab;
    const bool greedy = s.temp <= 0.0f && s.rep == 1.0f && s.freq == 0.0f && s.pres == 0.0f;
    const bool fast_topk = E.configure_fast_topk(s, greedy);
    auto lg_now = [&] { return !greedy || E.gm.active(); };

    GenOut gr;
    std::vector<int32_t> hist = E.cache;
    auto is_eos = [&](int32_t y) { return std::find(E.o.eos.begin(), E.o.eos.end(), y) != E.o.eos.end(); };
    auto out = [&](int32_t y) -> bool {
        emit(y);
        hist.push_back(y);
        ++gr.produced;
        if (is_eos(y)) { gr.finish = "stop"; return false; }
        if (gr.produced >= max_new) { gr.finish = "length"; return false; }
        if (E.stop && E.stop->load()) { gr.finish = "cancel"; return false; }
        if ((int64_t) E.cache.size() + 16 >= E.o.max_ctx) { gr.finish = "length"; return false; }
        return true;
    };

    const auto t0 = Clock::now();
    if (!out(first)) { E.use_fast_topk = false; gr.ms = ms_since(t0); return gr; }

    int32_t t = first;
    std::vector<int32_t> am;
    std::vector<float> lg;
    auto pick = [&](int row) -> int32_t {
        if (fast_topk) {
            const int cnt = E.h_topk_cnt[row];
            if (cnt > 0) {
                return E.smp.sample_cands(E.h_topk_vals.data() + (size_t) row * 256,
                                          E.h_topk_ids.data() + (size_t) row * 256, cnt, s);
            }
            // Lossless overflow fallback
            std::vector<float> tmp(E.gbuf.data() + (size_t) row * V, E.gbuf.data() + (size_t) (row + 1) * V);
            return E.smp.sample(tmp.data(), V, s, hist);
        }
        const float* clean = lg_now() ? lg.data() + (size_t) row * V : nullptr;
        int32_t y;
        if (greedy) {
            y = am[row];
        } else {
            std::vector<float> tmp(clean, clean + V);
            y = E.smp.sample(tmp.data(), V, s, hist);
        }
        if (E.gm) y = E.grammar_fix(y, clean, V, greedy, s, hist);
        return y;
    };

    // Fast zero-cost n-gram lookup helper over prompt+generated history
    auto lookup_draft = [&](std::vector<int32_t>& out_draft, int max_d) -> bool {
        out_draft.clear();
        const size_t H = hist.size();
        if (H < 8) return false;
        const size_t scan_lo = H > 32768 ? (H - 32768) : 0;
        for (int n = 4; n >= 3; --n) {
            if (H <= (size_t) n + 1) continue;
            const int32_t last = hist[H - 1];
            for (size_t pos = H - 2; pos >= scan_lo + (size_t) n; --pos) {
                if (hist[pos] != last) continue;
                bool ok = true;
                for (int j = 1; j < n; ++j) {
                    if (hist[pos - j] != hist[H - 1 - j]) { ok = false; break; }
                }
                if (ok && pos + 1 < H) {
                    for (int k = 0; k < max_d && pos + 1 + (size_t) k < H; ++k)
                        out_draft.push_back(hist[pos + 1 + (size_t) k]);
                    return !out_draft.empty();
                }
            }
        }
        return false;
    };

    const int n_spec = (E.mtp_ready && E.o.spec_steps > 0) ? std::min(E.o.spec_steps, MAX_SPEC - 1) : 0;
    int64_t last_adapt_tok = 0;
    if (n_spec > 0) {
        const int Em = hp.n_embd;
        std::vector<int32_t> win, acc, mtp_toks, lkp;
        std::vector<float> mtp_hs;
        // Opt-in ALMOND_MISTRAL_LAZY_MTP=1: defer MTP catch-up during n-gram lookup streaks so lookup hits
        // pay ZERO blk.52 CPU/GPU cost, then catch up all deferred pairs in a single batched run_mtp() call.
        std::vector<int32_t> lazy_toks;
        std::vector<float> lazy_hs;
        auto lazy_push = [&](const float* h_ptr, int32_t tok_id) {
            lazy_toks.push_back(tok_id);
            lazy_hs.insert(lazy_hs.end(), h_ptr, h_ptr + Em);
        };
        auto lazy_flush = [&](bool need_pred) -> int32_t {
            int32_t pred = 0;
            const int total = (int) lazy_toks.size();
            for (int off = 0; off < total; off += WORK_UBATCH) {
                const int ct = std::min(WORK_UBATCH, total - off);
                const bool last_c = (off + ct == total);
                pred = E.run_mtp(lazy_hs.data() + (size_t) off * Em, lazy_toks.data() + off, ct, E.mtp_len,
                                 false, need_pred && last_c);
                E.mtp_len += ct;
            }
            lazy_toks.clear();
            lazy_hs.clear();
            return pred;
        };
        if (E.lazy_mtp) lazy_push(E.last_h_host.data(), t);
        int pend_keep = 1;  // number of pending MTP pairs (accepted drafts + current token t)
        for (;;) {
            win.assign(1, t);
            if (lookup_draft(lkp, MAX_SPEC - 1)) {
                if (E.lazy_mtp) {
                    // Truly zero-cost lookup step: only flush if pending queue grows large
                    if ((int) lazy_toks.size() >= WORK_UBATCH) (void) lazy_flush(false);
                } else if (pend_keep > 1) {
                    mtp_toks.resize(pend_keep);
                    mtp_hs.resize((size_t) pend_keep * Em);
                    for (int i = 0; i < pend_keep - 1; ++i) mtp_toks[i] = acc[i];
                    mtp_toks[pend_keep - 1] = t;
                    std::memcpy(mtp_hs.data(), E.prev_h_buf.data(), (size_t) (pend_keep - 1) * Em * sizeof(float));
                    std::memcpy(mtp_hs.data() + (size_t) (pend_keep - 1) * Em, E.last_h_host.data(), (size_t) Em * sizeof(float));
                    E.run_mtp(mtp_hs.data(), mtp_toks.data(), pend_keep, E.mtp_len, false, false);
                    E.mtp_len += pend_keep;
                } else {
                    E.run_mtp(E.last_h_host.data(), &t, 1, E.mtp_len, false, false);
                    ++E.mtp_len;
                }
                for (int32_t ld : lkp) win.push_back(ld);
            } else {
                // Fused MTP catch-up + first draft in ONE call (avoids extra LM-head read & extra MTP pass!)
                int32_t d;
                if (E.lazy_mtp) {
                    d = lazy_flush(true);
                } else if (pend_keep > 1) {
                    mtp_toks.resize(pend_keep);
                    mtp_hs.resize((size_t) pend_keep * Em);
                    for (int i = 0; i < pend_keep - 1; ++i) mtp_toks[i] = acc[i];
                    mtp_toks[pend_keep - 1] = t;
                    std::memcpy(mtp_hs.data(), E.prev_h_buf.data(), (size_t) (pend_keep - 1) * Em * sizeof(float));
                    std::memcpy(mtp_hs.data() + (size_t) (pend_keep - 1) * Em, E.last_h_host.data(), (size_t) Em * sizeof(float));
                    d = E.run_mtp(mtp_hs.data(), mtp_toks.data(), pend_keep, E.mtp_len, false, true);
                    E.mtp_len += pend_keep;
                } else {
                    d = E.run_mtp(E.last_h_host.data(), &t, 1, E.mtp_len, false, true);
                    ++E.mtp_len;
                }
                win.push_back(d);
                for (int k = 1; k < n_spec; ++k) {
                    d = E.run_mtp(nullptr, &d, 1, E.mtp_len + k - 1, true, true);
                    win.push_back(d);
                }
            }
            const int n = (int) win.size();
            E.trunk_forward(win.data(), n, n, true, &am, (lg_now() && !fast_topk) ? &lg : nullptr);

            acc.clear();
            for (int i = 0; i < n; ++i) {
                const int32_t y = pick(i);
                acc.push_back(y);
                if (E.gcut || !(i + 1 < n && y == win[i + 1])) break;
                hist.push_back(y);
            }
            hist.resize(hist.size() - (acc.size() - 1));
            const int keep = (int) acc.size();
            E.drafts_offered += n - 1;
            E.drafts_accepted += keep - 1;
            E.rollback_verify(n, keep);
            bool go = true;
            for (int i = 0; i < keep && go; ++i) go = out(acc[i]);
            if (!go) {
                // Keep MTP KV caught up for next turn's prefix reuse
                if (E.lazy_mtp) {
                    for (int i = 0; i < keep - 1; ++i) lazy_push(E.prev_h_buf.data() + (size_t) i * Em, win[i + 1]);
                    if (!lazy_toks.empty()) (void) lazy_flush(false);
                } else if (keep > 1) {
                    E.run_mtp(E.prev_h_buf.data(), win.data() + 1, keep - 1, E.mtp_len, false, false);
                    E.mtp_len += keep - 1;
                }
                break;
            }
            if (E.lazy_mtp) {
                for (int i = 0; i < keep - 1; ++i) lazy_push(E.prev_h_buf.data() + (size_t) i * Em, acc[i]);
                lazy_push(E.last_h_host.data(), acc.back());
            }
            if (E.adapt_vram && E.adapt_decode > 0 && gr.produced - last_adapt_tok >= E.adapt_decode) {
                E.adapt_vram_cache();
                last_adapt_tok = gr.produced;
            }
            pend_keep = keep;
            t = acc.back();
        }
    } else {
        for (;;) {
            E.trunk_forward(&t, 1, 1, false, &am, (lg_now() && !fast_topk) ? &lg : nullptr);
            t = pick(0);
            if (!out(t)) break;
            if (E.adapt_vram && E.adapt_decode > 0 && gr.produced - last_adapt_tok >= E.adapt_decode) {
                E.adapt_vram_cache();
                last_adapt_tok = gr.produced;
            }
        }
    }
    E.use_fast_topk = false;
    gr.ms = ms_since(t0);
    return gr;
}

// ---------------------------------------------------------------------------------------------------------------- serve
struct LineQueue {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> q;
    bool closed = false;
    std::atomic<bool> stop{false};
    void run() {
        char* line = nullptr;
        size_t cap = 0;
        ssize_t n;
        while ((n = getline(&line, &cap, stdin)) >= 0) {
            std::string s(line, n);
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
            if (s == "STOP") { stop = true; continue; }
            std::lock_guard<std::mutex> lk(mu);
            q.push_back(s);
            cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(mu);
        closed = true;
        cv.notify_one();
        std::free(line);
    }
    bool pop(std::string& s) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return closed || !q.empty(); });
        if (q.empty()) return false;
        s = q.front();
        q.pop_front();
        return true;
    }
};

bool parse_ids(const std::string& s, std::vector<int32_t>& out) {
    out.clear();
    const char* p = s.c_str();
    while (*p) {
        char* e = nullptr;
        const long v = std::strtol(p, &e, 10);
        if (e == p) return false;
        out.push_back((int32_t) v);
        p = e;
        if (*p == ',') ++p;
        else if (*p) return false;
    }
    return !out.empty();
}

bool image_request(MistralEngine& E, const std::string& file, const std::vector<std::string>& f,
                   MistralEngine::Req& rq, std::string& why) {
    if (!E.vision.loaded()) { why = "no --mmproj loaded"; return false; }
    std::vector<std::string> keys;
    for (const std::string& x : f)
        if (x.rfind("img_keys=", 0) == 0)
            for (size_t p = 9; p <= x.size();) {
                size_t q = x.find(',', p);
                if (q == std::string::npos) q = x.size();
                keys.push_back(x.substr(p, q - p));
                p = q + 1;
            }
    std::vector<Mmi1Picture> pics;
    if (!VisionEncoder::parse_mmi1(file, pics, why)) return false;

    const int E_ = E.host.hp.n_embd;
    if (E.vision.proj_dim() != E_) {
        why = "mmproj projection dim mismatch (" + std::to_string(E.vision.proj_dim()) + " vs " +
              std::to_string(E_) + ")";
        return false;
    }
    E.img_buf.clear();
    // Pre-compute image hashes and map keys so images already inside the reusable KV prefix skip ViT encoding.
    struct PicMeta { uint64_t hsh; std::string key; std::vector<size_t> pos; };
    std::vector<PicMeta> pmetas;
    pmetas.reserve(pics.size());
    for (size_t pi = 0; pi < pics.size(); ++pi) {
        if (pics[pi].start < 0 || (size_t) pics[pi].start >= rq.ids.size()) {
            why = "image " + std::to_string(pi) + " start offset out of bounds";
            return false;
        }
        const Mmi1Picture& pic = pics[pi];
        const std::string key = (pi < keys.size()) ? keys[pi] : std::string();
        uint64_t hsh = 1469598103934665603ull;
        auto mix_u64 = [&](uint64_t v) {
            for (int b = 0; b < 8; ++b) hsh = (hsh ^ ((v >> (b * 8)) & 0xffu)) * 1099511628211ull;
        };
        mix_u64((uint64_t) (uint32_t) pic.width);
        mix_u64((uint64_t) (uint32_t) pic.height);
        mix_u64((uint64_t) pic.rgb.size());
        if (!key.empty()) {
            for (char ch : key) hsh = (hsh ^ (uint8_t) ch) * 1099511628211ull;
        } else {
            const size_t nb = pic.rgb.size();
            size_t i = 0;
            for (; i + 8 <= nb; i += 8) {
                uint64_t w;
                std::memcpy(&w, pic.rgb.data() + i, 8);
                hsh = (hsh ^ w) * 1099511628211ull;
            }
            for (; i < nb; ++i) hsh = (hsh ^ pic.rgb[i]) * 1099511628211ull;
        }
        std::vector<size_t> pos;
        for (size_t i = (size_t) pic.start; i < rq.ids.size(); ++i) {
            if (rq.ids[i] == kImgToken) {
                rq.key[i] = (int64_t) (((hsh ^ ((uint64_t) pos.size() * 0x9E3779B97F4A7C15ull)) | (1ull << 62)) & ~(1ull << 63));
                pos.push_back(i);
                if (pi + 1 < pics.size() && i + 1 >= (size_t) pics[pi + 1].start) break;
            }
        }
        pmetas.push_back({hsh, key, std::move(pos)});
    }
    size_t lcp = 0;
    const size_t max_lcp = rq.ids.size() > 1 ? std::min(E.cache.size(), rq.ids.size() - 1) : 0;
    while (lcp < max_lcp && E.ckey[lcp] == rq.key[lcp]) ++lcp;
    size_t common = 0;
    if (!E.cache.empty() && lcp == E.cache.size() && E.cache.size() < rq.ids.size()) {
        common = E.cache.size();
    } else if (lcp > 0 && !E.snaps.empty()) {
        for (size_t i = 0; i < E.snaps.size(); ++i) {
            if (E.snaps[i].pos > 0 && E.snaps[i].pos <= lcp && E.snaps[i].pos > common) {
                common = E.snaps[i].pos;
            }
        }
    }

    size_t skipped = 0;
    for (size_t pi = 0; pi < pics.size(); ++pi) {
        const Mmi1Picture& pic = pics[pi];
        const PicMeta& pm = pmetas[pi];
        if (!pm.pos.empty() && pm.pos.back() < common) {
            ++skipped;
            continue;
        }
        const uint64_t hsh = pm.hsh;
        const std::string& key = pm.key;

        const VisionEncoded* enc_ptr = nullptr;
        VisionEncoded enc_new;
        if (E.vis_cache_max > 0) {
            for (size_t ci = 0; ci < E.vis_cache.size(); ++ci) {
                const auto& ce = E.vis_cache[ci];
                if (ce.hash == hsh && ce.width == pic.width && ce.height == pic.height &&
                    ce.rgb_bytes == pic.rgb.size() && ce.key == key) {
                    if (ci + 1 < E.vis_cache.size()) {
                        auto hit = std::move(E.vis_cache[ci]);
                        E.vis_cache.erase(E.vis_cache.begin() + (ptrdiff_t) ci);
                        E.vis_cache.push_back(std::move(hit));
                    }
                    enc_ptr = &E.vis_cache.back().enc;
                    std::fprintf(stderr, "mistral-vision: cache hit %dx%d (%d tokens)\n",
                                 pic.width, pic.height, enc_ptr->nx * enc_ptr->ny);
                    break;
                }
            }
        }
        if (enc_ptr == nullptr) {
            bool enc_ok = false;
            if (E.use_vision_gpu && !E.devs.empty()) {
                DevCtx& dc0 = *E.devs[0];
                VisionGpuCtx g{dc0.hip_id, dc0.stream, dc0.blas,
                               dc0.streams, dc0.streams_bytes, dc0.sc.q8_deq, dc0.sc.q8_deq_bytes};
                enc_ok = E.vision.encode_gpu(pic, g, enc_new, why);
            } else {
                enc_ok = E.vision.encode(pic, enc_new, why);
            }
            if (!enc_ok) return false;
            if (E.vis_cache_max > 0) {
                while (E.vis_cache.size() >= E.vis_cache_max) E.vis_cache.erase(E.vis_cache.begin());
                E.vis_cache.push_back({hsh, key, pic.width, pic.height, pic.rgb.size(), std::move(enc_new)});
                enc_ptr = &E.vis_cache.back().enc;
            } else {
                enc_ptr = &enc_new;
            }
        }

        const VisionEncoded& enc = *enc_ptr;
        const size_t row0 = E.img_buf.size() / E_;
        E.img_buf.insert(E.img_buf.end(), enc.embd.begin(), enc.embd.end());

        // Map encoded rows onto [IMG] (10) tokens starting at pic.start
        const int total_patches = enc.nx * enc.ny;
        int placed = 0;
        for (size_t i = (size_t) pic.start; i < rq.ids.size() && placed < total_patches; ++i) {
            if (rq.ids[i] == kImgToken) {
                rq.img_row[i] = (int32_t) (row0 + placed);
                rq.key[i] = (int64_t) (((hsh ^ ((uint64_t) placed * 0x9E3779B97F4A7C15ull)) | (1ull << 62)) & ~(1ull << 63));
                ++placed;
            }
        }
        if (placed != total_patches) {
            why = "image " + std::to_string(pi) + " patch count mismatch (" + std::to_string(placed) + " vs " +
                  std::to_string(total_patches) + ")";
            return false;
        }
    }
    if (skipped > 0) {
        std::fprintf(stderr, "mistral-vision: skipped %zu image(s) already in KV prefix (common=%zu)\n",
                     skipped, common);
    }
    return true;
}

int serve(MistralEngine& E) {
    auto lq = std::make_shared<LineQueue>();
    E.stop = &lq->stop;
    std::thread rd([lq] { lq->run(); });
    rd.detach();
    int64_t exp_slots = 0;
    size_t exp_bytes = 0;
    const HParams& hp = E.host.hp;
    for (const auto& lg : E.lgpu) {
        if (lg.ffn == FfnKind::MoE && lg.n_vram_exps > 0) {
            exp_slots += lg.n_vram_exps;
            const bool is_iq = (lg.exp_type == GGML_TYPE_IQ2_XXS);
            const size_t blks = is_iq ? ((size_t) hp.exp_ff * (hp.moe_latent / 256) * 2)
                                      : ((size_t) hp.exp_ff * (hp.moe_latent / 32) * 2);
            exp_bytes += (size_t) lg.n_vram_exps * blks * (is_iq ? 66u : 17u);
        }
    }
    std::printf("INFO engine=%s model=mistral context=%lld kv=q8_0 mtp=%d vision=%d expert_slots=%lld expert_cache_mib=%lld\n",
                ALMOND_VERSION, (long long) E.o.max_ctx,
                (E.host.has_mtp && E.o.spec_steps > 0) ? E.o.spec_steps : 0,
                E.vision.loaded() ? 1 : 0, (long long) exp_slots, (long long) (exp_bytes >> 20));
    std::printf("READY %lld stop grammar\n", (long long) E.o.max_ctx);
    std::fflush(stdout);

    std::string line;
    while (lq->pop(line)) {
        if (line.empty()) continue;
        if (line == "QUIT") break;
        if (line == "CONVCLEAR") { E.clear(); std::printf("CLEARED\n"); std::fflush(stdout); continue; }
        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            const bool sv = line.rfind("SAVE ", 0) == 0;
            const std::string spath = line.substr(sv ? 5 : 8);
            std::printf("%s\n", E.session(sv, spath).c_str());
            std::fflush(stdout);
            continue;
        }
        if (line == "VLEND") { std::printf("VLENT 0\n"); std::fflush(stdout); continue; }
        if (line == "VRECLAIM") { std::printf("VRECLAIMED\n"); std::fflush(stdout); continue; }

        const bool geni = (line.rfind("GENI ", 0) == 0);
        if (geni) line = "GEN " + line.substr(5);
        if (line.rfind("GEN ", 0) != 0) { std::printf("ERR unknown command\n"); std::fflush(stdout); continue; }

        std::vector<std::string> f;
        for (size_t i = 4; i < line.size();) {
            size_t j = line.find(' ', i);
            if (j == std::string::npos) j = line.size();
            if (j > i) f.push_back(line.substr(i, j - i));
            i = j + 1;
        }
        std::vector<int32_t> ids;
        if (f.size() < (geni ? 3u : 2u) || !parse_ids(f.back(), ids)) {
            std::printf("ERR bad GEN line\n");
            std::fflush(stdout);
            continue;
        }
        MistralEngine::Req rq;
        rq.text(ids);
        if (geni) {
            std::string why;
            if (!image_request(E, f[f.size() - 2], f, rq, why)) {
                std::printf("ERR %s\n", why.c_str());
                std::fflush(stdout);
                continue;
            }
            f.erase(f.end() - 2);
        }
        const int max_new = std::max(1, std::atoi(f[0].c_str()));
        Sampling s;
        for (size_t i = 1; i + 1 < f.size(); ++i) {
            const size_t eq = f[i].find('=');
            if (eq == std::string::npos) continue;
            const std::string k = f[i].substr(0, eq), v = f[i].substr(eq + 1);
            const double x = std::atof(v.c_str());
            if (k == "temperature") s.temp = (float) x;
            else if (k == "top_p") s.top_p = (float) x;
            else if (k == "top_k") s.top_k = (int) x;
            else if (k == "min_p") s.min_p = (float) x;
            else if (k == "penalty_repeat") s.rep = (float) x;
            else if (k == "penalty_freq") s.freq = (float) x;
            else if (k == "penalty_present") s.pres = (float) x;
            else if (k == "penalty_last_n") s.last_n = (int) x;
            else if (k == "seed") s.seed = (uint64_t) x;
            else if (k == "grammar") s.grammar = v;
            else if (k == "grammar_after") s.grammar_after = (int) x;
            else if (k == "grammar_feed") s.grammar_feed = (int) x;
        }
        E.gm.reset();
        E.gcut = false;
        if (!s.grammar.empty()) {
            std::string why;
            FILE* gf = std::fopen(s.grammar.c_str(), "rb");
            std::string text;
            if (gf) {
                char buf[65536];
                size_t r;
                while ((r = std::fread(buf, 1, sizeof buf, gf)) > 0) text.append(buf, r);
                std::fclose(gf);
            } else {
                why = "cannot read grammar file " + s.grammar;
            }
            if (why.empty()) {
                if (!E.gvoc.ok) E.gvoc.load(E.host.shards[0]->gguf);
                if (!E.gvoc.ok) why = "GGUF has no token list for grammar";
                else if (!E.gm.init(text, E.gvoc, E.o.eos)) why = "cannot parse GBNF grammar";
                else {
                    E.gm.wait = s.grammar_after;
                    if (s.grammar_feed >= 0 && E.gm.wait < 0)
                        for (size_t j = (size_t) s.grammar_feed; j < ids.size(); ++j) {
                            if (!E.gm.allows(ids[j])) break;
                            E.gm.accept(ids[j]);
                        }
                }
            }
            if (!why.empty()) { std::printf("ERR %s\n", why.c_str()); std::fflush(stdout); continue; }
        }
        if (s.seed) E.smp.rng.seed(s.seed);
        if ((int64_t) ids.size() + 16 > E.o.max_ctx) {
            std::printf("ERR prompt (%zu) exceeds context (%lld)\n", ids.size(), (long long) E.o.max_ctx);
            std::fflush(stdout);
            continue;
        }
        lq->stop = false;
        E.drafts_offered = E.drafts_accepted = 0;
        const bool greedy = s.temp <= 0.0f && s.rep == 1.0f && s.freq == 0.0f && s.pres == 0.0f;
        const bool fast_topk = E.configure_fast_topk(s, greedy);

        std::vector<float> lg;
        int32_t am = 0;
        auto po = E.prompt(ids, greedy && !E.gm.active(), lg, am, true, &rq);
        E.use_fast_topk = false;
        if (po.reused > 0) std::printf("RESUME %lld\n", (long long) po.reused);
        if (lq->stop) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %lld\n", ids.size(), po.ms, (long long) po.reused);
            std::fflush(stdout);
            continue;
        }
        std::vector<int32_t> hist = E.cache;
        std::vector<float> raw0;
        if (E.gm.active()) raw0 = lg;
        int32_t first;
        if (greedy) {
            first = am;
        } else if (fast_topk && E.h_topk_cnt[0] > 0) {
            first = E.smp.sample_cands(E.h_topk_vals.data(), E.h_topk_ids.data(), E.h_topk_cnt[0], s);
        } else if (fast_topk) {
            std::vector<float> tmp(E.gbuf.data(), E.gbuf.data() + E.host.hp.n_vocab);
            first = E.smp.sample(tmp.data(), E.host.hp.n_vocab, s, hist);
        } else {
            first = E.smp.sample(lg.data(), E.host.hp.n_vocab, s, hist);
        }
        if (E.gm) first = E.grammar_fix(first, raw0.data(), E.host.hp.n_vocab, greedy, s, hist);

        const int64_t ctx_left = E.o.max_ctx - (int64_t) E.cache.size() - 16;
        auto gr = generate(E, first, s, (int) std::min<int64_t>(max_new, std::max<int64_t>(1, ctx_left)),
                           [&](int32_t y) {
                               std::printf("T %d\n", y);
                               std::fflush(stdout);
                           });
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %lld\n", (long long) gr.produced, ids.size(), po.ms, gr.ms,
                    gr.finish.c_str(), (long long) E.drafts_accepted, (long long) E.drafts_offered,
                    (long long) po.reused);
        std::fflush(stdout);
        if (!E.o.expert_profile_save.empty() && E.o.expert_profile_save_every > 0.0 &&
            ms_since(E.last_prof_save) >= E.o.expert_profile_save_every * 60000.0) {
            E.save_expert_profile();
        }
    }
    E.stop = nullptr;
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------- ppl
int ppl(MistralEngine& E) {
    FILE* f = std::fopen(E.o.ppl_file.c_str(), "rb");
    if (!f) die("cannot open " + E.o.ppl_file);
    std::vector<int32_t> ids;
    int32_t v;
    while (std::fread(&v, 4, 1, f) == 1) ids.push_back(v);
    std::fclose(f);
    const int n_ctx = E.o.ppl_ctx, V = E.host.hp.n_vocab;
    const int n_chunks = (int) (ids.size() / n_ctx);
    if (n_chunks < 1) die("file has fewer tokens than --ppl-ctx");

    FILE* dump = E.o.dump_logits.empty() ? nullptr : std::fopen(E.o.dump_logits.c_str(), "wb");
    int ub = std::min(E.o.ubatch, 64);
    if (const char* ev = std::getenv("ALMOND_MISTRAL_PPL_UB")) {
        const int req = std::atoi(ev);
        if (req >= 16) ub = std::min(std::min(E.o.ubatch, WORK_UBATCH), req);
    }
    double nll = 0;
    int64_t count = 0;
    std::vector<float> lg;
    const auto t0 = Clock::now();
    for (int ch = 0; ch < n_chunks; ++ch) {
        E.clear();
        const int32_t* tok = ids.data() + (size_t) ch * n_ctx;
        for (int at = 0; at < n_ctx; at += ub) {
            const int n = std::min(ub, n_ctx - at);
            E.trunk_forward(tok + at, n, n, false, nullptr, &lg);
            if (dump) std::fwrite(lg.data(), 4, lg.size(), dump);
            for (int i = 0; i < n; ++i) {
                const int p = at + i;
                if (p < n_ctx / 2 || p + 1 >= n_ctx) continue;
                const float* row = lg.data() + (size_t) i * V;
                float mx = row[0];
                for (int j = 1; j < V; ++j) if (row[j] > mx) mx = row[j];
                double sum = 0.0;
                for (int j = 0; j < V; ++j) sum += std::exp((double) (row[j] - mx));
                const double logp = (double) (row[tok[p + 1]] - mx) - std::log(sum);
                nll -= logp;
                ++count;
            }
        }
        std::fprintf(stderr, "[%d] %.4f\n", ch + 1, std::exp(nll / count));
    }
    if (dump) std::fclose(dump);
    std::printf("PPL %.4f over %lld tokens (%d chunks of %d) in %.1f s\n", std::exp(nll / count), (long long) count,
                n_chunks, n_ctx, ms_since(t0) / 1000);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------- bench
int bench(MistralEngine& E) {
    std::vector<int32_t> ids;
    if (!E.o.prompt_ids.empty() && E.o.prompt_ids[0] == '@') {
        std::string fn = E.o.prompt_ids.substr(1);
        size_t want = SIZE_MAX, c = fn.rfind(':');
        if (c != std::string::npos) { want = std::stoull(fn.substr(c + 1)); fn = fn.substr(0, c); }
        FILE* f = std::fopen(fn.c_str(), "rb");
        if (!f) die("cannot open " + fn);
        std::vector<int32_t> all;
        int32_t v;
        while (std::fread(&v, 4, 1, f) == 1) all.push_back(v);
        std::fclose(f);
        if (want == SIZE_MAX) want = all.size();
        while (ids.size() < want && !all.empty())
            for (int32_t x : all) { if (ids.size() >= want) break; ids.push_back(x); }
    } else if (!E.o.prompt_ids.empty()) {
        if (!parse_ids(E.o.prompt_ids, ids)) die("bad --prompt-ids");
    } else {
        for (int i = 0; i < 512; ++i) ids.push_back(1000 + (i * 7919) % 50000);
    }
    const int reps = ids.size() > 8192 ? 1 : 2;
    for (int rep = 0; rep < reps; ++rep) {
        E.clear();
        E.drafts_offered = E.drafts_accepted = 0;
        E.stat_vram_exps = E.stat_cpu_exps = 0;
        std::vector<float> lg;
        int32_t am = 0;
        E.prof_reset();
        auto po = E.prompt(ids, true, lg, am, false);
        E.prof_dump("prompt");
        E.prof_reset();
        Sampling s;
        std::vector<int32_t> outv;
        auto gr = generate(E, am, s, E.o.bench, [&](int32_t y) { outv.push_back(y); });
        E.prof_dump("decode");
        std::printf("bench: prompt %zu tok in %.1f ms (%.1f tok/s), decode %lld tok in %.1f ms (%.2f tok/s), "
                    "drafts %lld/%lld, exps vram=%lld cpu=%lld\n",
                    ids.size(), po.ms, ids.size() / (po.ms / 1000), (long long) gr.produced, gr.ms,
                    std::max<int64_t>(1, gr.produced - 1) / std::max(1e-3, gr.ms / 1000),
                    (long long) E.drafts_accepted, (long long) E.drafts_offered,
                    (long long) E.stat_vram_exps, (long long) E.stat_cpu_exps);
        if (rep == 0) {
            std::printf("ids:");
            for (size_t i = 0; i < std::min<size_t>(outv.size(), 32); ++i) std::printf(" %d", outv[i]);
            std::printf("\n");
        }
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace

int mistral_main(int argc, char** argv) {
    MistralEngine E;
    Opts& o = E.o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die(a + " needs a value");
            return argv[++i];
        };
        if (a == "-m" || a == "--model") o.model = next();
        else if (a == "--mtp") o.mtp = next();
        else if (a == "--mmproj") o.mmproj = next();
        else if (a == "--gpus" || a == "--gpu") {
            o.gpus.clear();
            std::string s = next();
            for (size_t p = 0; p <= s.size();) {
                size_t q = s.find(',', p);
                if (q == std::string::npos) q = s.size();
                o.gpus.push_back(std::atoi(s.substr(p, q - p).c_str()));
                p = q + 1;
            }
        } else if (a == "--layer-split") {
            std::string s = next();
            const size_t c = s.find(',');
            o.split_l0 = std::atoi((c == std::string::npos ? s : s.substr(0, c)).c_str());
        } else if (a == "--reserve-gb") o.reserve_gb = std::atof(next().c_str());
        else if (a == "--ctx" || a == "--max-context") o.max_ctx = std::atoll(next().c_str());
        else if (a == "--ubatch") o.ubatch = std::atoi(next().c_str());
        else if (a == "--threads") o.cpu_threads = std::atoi(next().c_str());
        else if (a == "--spec-steps") o.spec_steps = std::atoi(next().c_str());
        else if (a == "--expert-profile") o.expert_profile = next();
        else if (a == "--expert-profile-save") o.expert_profile_save = next();
        else if (a == "--expert-profile-save-every") o.expert_profile_save_every = std::atof(next().c_str());
        else if (a == "--vision-cpu") { /* native Pixtral ViT runs on CPU by default */ }
        else if (a == "--serve") o.serve = true;
        else if (a == "--bench") o.bench = std::atoi(next().c_str());
        else if (a == "--prompt-ids") o.prompt_ids = next();
        else if (a == "--ppl") o.ppl_file = next();
        else if (a == "--ppl-ctx") o.ppl_ctx = std::atoi(next().c_str());
        else if (a == "--dump-logits") o.dump_logits = next();
        else if (a == "--eos-ids") {
            std::vector<int32_t> e;
            if (!parse_ids(next(), e)) die("bad --eos-ids");
            o.eos = e;
        } else {
            std::fprintf(stderr, "mistral: ignoring argument %s\n", a.c_str());
        }
    }
    if (o.model.empty()) die("-m <mistral GGUF> is required");
    o.max_ctx = (o.max_ctx + 255) / 256 * 256;
    if (!o.ppl_file.empty()) o.max_ctx = std::max<int64_t>(o.max_ctx, (o.ppl_ctx + 255) / 256 * 256);

    auto save_prof = [&]() { (void) E.save_expert_profile(); };

    E.load_and_init();
    int rc = 0;
    if (!o.ppl_file.empty()) rc = ppl(E);
    else if (o.bench > 0) rc = bench(E);
    else if (o.serve) rc = serve(E);
    else die("nothing to do: --serve, --bench N or --ppl FILE");
    save_prof();
    return rc;
}
