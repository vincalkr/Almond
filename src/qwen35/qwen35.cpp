// src/qwen35/qwen35.cpp - the dense Qwen3.8-27B path of almond-engine (GGUF architecture `qwen35`): 64 layers, three
// Gated DeltaNet layers to one gated full-attention layer, a dense SwiGLU FFN, and the GGUF's own nextn (MTP) block.
// It runs on ggml's graphs (the vendored third_party/llama.cpp/ggml, HIP backend), one card or a layer split over
// two, and speaks the serve protocol of the other paths (GEN / T / PP / DONE / STOP), so serve/server.py drives it
// unchanged.  almond-engine runs it when its arguments name --qwen35 (src/engine_main.cpp).
//
//   almond-engine --qwen35 -m <27B.gguf> [--gpus 0[,1]] [--max-context N] [--kv f16|q8_0] [--ubatch N]
//                 [--mtp N] [--spec-min-p P] [--dflash <DFlash2 GGUF> [--dflash-n N]] [--spec auto]
//                 [--serve [--batch N [--batch-ctx T] [--batch-reserve-mib M]] | --bench N | --ppl ids.i32 --ppl-ctx N]
//
// The recurrent state: each DeltaNet layer keeps its conv window (the last W columns of the conv input, W = KSNAP+2)
// and KSNAP snapshots of its SSM state (ggml_gated_delta_net with K = KSNAP: slot s = the state s tokens before the
// end of the window).  A verify window of n tokens of which a are kept leaves the state in slot n-a and the conv
// state at rows W-(n+3)+a.. (W = KSNAP+3); the next graph reads them through get_rows with those indices as inputs,
// so a rejected draft costs no copy and the graph stays the same (each graph shape keeps its own scheduler and runs
// again with new inputs).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "gguf.h"
#include "../grammar/gmask.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <deque>
#include <fcntl.h>
#include <sys/stat.h>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "qwen35: %s\n", m.c_str());
    std::printf("ERR %s\n", m.c_str());
    std::fflush(stdout);
    std::exit(1);
}

constexpr int KSNAP = 8;          // SSM snapshots per DeltaNet layer: a verify window of at most KSNAP tokens
constexpr int CONV_W = KSNAP + 3; // conv columns kept (3 of state + KSNAP of rollback)
constexpr int GRAPH_NODES = 16384;

struct Hp {
    int n_layer = 0, n_nextn = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
    int ssm_conv = 4, ssm_state = 128, ssm_groups = 16, ssm_vheads = 48, ssm_inner = 6144, full_every = 4;
    int sections[4] = {0, 0, 0, 0};
    float eps = 1e-6f, rope_base = 1e7f;
    int n_vocab = 0, n_ctx_train = 0;
    // SenseNova-Loop (GGUF architecture `sensenova_loop`, docs/sensenova/NOTES.md): physical layers [loop_start,
    // loop_end) run loop_count times in a row; n_layer counts executions, each with its own KV / DeltaNet state.
    // Inside physical [mhc_start, mhc_end) the residual is mhc_streams streams mixed by Sinkhorn routers.
    bool loop = false;
    int loop_start = 0, loop_end = 0, loop_count = 1, mhc_start = 0, mhc_end = 0, mhc_streams = 0, mhc_iter = 0;
    float yarn_factor = 0.0f;   // > 0: YaRN with this factor over n_ctx_orig
    int n_ctx_orig = 0;
    int phys(int e) const {     // execution -> physical layer
        if (!loop || e < loop_start) return e;
        const int span = loop_end - loop_start, rep = loop_start + span * loop_count;
        if (e < rep) return loop_start + (e - loop_start) % span;
        return e - span * (loop_count - 1);
    }
    int first_exec(int e) const {   // the execution whose tensors (and GGUF name blk.N) execution e uses
        const int p = phys(e);
        return (!loop || p < loop_end) ? p : p + (loop_end - loop_start) * (loop_count - 1);
    }
    bool mhc(int e) const { return mhc_streams > 0 && e < n_layer && phys(e) >= mhc_start && phys(e) < mhc_end; }
    bool recurrent(int il) const { return il < n_layer && (il + 1) % full_every != 0; }
    int conv_ch() const { return ssm_inner + 2 * ssm_groups * ssm_state; }
    int64_t ssm_d() const { return (int64_t) ssm_state * ssm_state * ssm_vheads; }
    int kv_dim() const { return head_dim * n_head_kv; }
};

struct Layer {
    ggml_tensor *attn_norm = nullptr, *post_norm = nullptr;
    ggml_tensor *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    ggml_tensor *wqkv = nullptr, *wgate = nullptr, *conv1d = nullptr, *dt = nullptr, *ssm_a = nullptr, *beta = nullptr,
                *alpha = nullptr, *ssm_norm = nullptr, *ssm_out = nullptr;
    ggml_tensor *ffn_gate = nullptr, *ffn_up = nullptr, *ffn_down = nullptr;
    ggml_tensor *wqkvz = nullptr, *wba = nullptr;   // sensenova_loop: qkv + z, beta + alpha in one matrix each
    ggml_tensor *hc_attn_w = nullptr, *hc_attn_b = nullptr, *hc_ffn_w = nullptr, *hc_ffn_b = nullptr;   // mHC routers
    // nextn
    ggml_tensor *eh_proj = nullptr, *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr;
    // state
    ggml_tensor *k_cache = nullptr, *v_cache = nullptr;   // attention: [kv_dim, n_ctx]
    ggml_tensor *conv = nullptr, *ssm = nullptr;          // DeltaNet: [C, CONV_W] (a row per time step), [D, KSNAP]
    // --batch N: each slot's own state.  Attention [kv_dim, batch_ctx, N]; DeltaNet conv [3, C, N] (time-inner) and
    // SSM [D, N] (one state, no snapshots: the slots decode one token a step, without drafts)
    ggml_tensor *k_slot = nullptr, *v_slot = nullptr, *sconv = nullptr, *sssm = nullptr;
    int dev = 0;
};

struct Opts {
    std::string model;
    std::vector<int> gpus = {0};
    int split = -1;                 // first layer of the second card (-1: by free VRAM)
    bool tp = false;                // --tp: tensor parallel over two cards (ggml's meta backend), not a layer split
    int64_t max_ctx = 32768;
    ggml_type kv_type = GGML_TYPE_Q8_0;   // q8_0 by default (f16 with --kv f16)
    int ubatch = 1024;
    int mtp = 3;                    // MTP drafts per round (0: off)
    float spec_min_p = 0.0f;        // stop drafting when the draft's top probability is below this
    std::string dflash;             // --dflash <DFlash2 GGUF>: block drafts in place of the MTP block
    int dflash_n = 5;               // drafts per block (block = 1 + this, at most the drafter's block size - 1):
                                    // 5 measured best over code / technical / free prose (7 only on code)
    bool spec_auto = false;         // --spec auto (with --dflash and --mtp): per round the drafter whose recent
                                    // tokens per millisecond are higher; the other one is tried every few rounds
    bool serve = false;
    int bench = 0;
    std::string ppl_file;
    int ppl_ctx = 2048;
    std::string dump_logits;        // --ppl with --dump-logits FILE: every position's logits as raw f32 rows
    std::string prompt_ids;         // --bench: the prompt's ids (comma list), default a fixed short one
    std::vector<int32_t> eos = {248044, 248046};
    int batch = 0;                  // --batch N (opt-in): N request slots decoded together, one token each per step
    int64_t batch_ctx = 32768;      // --batch-ctx: each slot's context (prompt + output)
    int64_t batch_reserve_mib = 2048;   // VRAM left free after the slots (the graphs' compute buffers)
    int shared_prefix = 0;          // --shared-prefix N (opt-in, 0 off): a checkpoint at the end of the prompt's first
                                    // turn (the system prompt) when it is N tokens or more, kept across requests
};

// The DFlash2 drafter (z-lab/Qwen3.8-27B-DFlash2): five non-causal layers over a block [last token, MASK x n]
// whose K/V context is the trunk's residual stream at five of its layers (fc + norm, injected at every position the
// trunk reads), two-tap dynamic convolutions around attention and FFN, the trunk's embeddings and head, and a
// selector that scores top-16 candidates per block position with pairwise transitions (walked on the CPU).
//
// DSpine (tencent/Qwen3.8-27B-DSpine-b16) is the same frame without the convolutions and the selector: causal inside
// the block, an 8192-token window, and after every layer a "code bridge" (each row reads a unit code from its hidden
// state, the block's first row takes its token's codebook row, and row t gets a gated message from row t-1's code);
// its candidates are scored by redoing the last layer's bridge once per exact predecessor candidate.
struct DfLayer {
    ggml_tensor *attn_norm, *wq, *wk, *wv, *wo, *q_norm, *k_norm;
    ggml_tensor *attn_conv_base = nullptr, *attn_conv_proj = nullptr;
    ggml_tensor *ffn_norm, *ffn_gate, *ffn_up, *ffn_down;
    ggml_tensor *ffn_conv_base = nullptr, *ffn_conv_proj = nullptr;
    ggml_tensor *sp_read = nullptr, *sp_write = nullptr;   // DSpine: [n_embd -> code], [rank -> n_embd]
    ggml_tensor *k_ring = nullptr, *v_ring = nullptr;      // [kv_dim, ring] f16
};
struct Drafter {
    gguf_context* gguf = nullptr;
    ggml_context* meta = nullptr;
    int n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0, block = 8, conv_k = 2, conv_g = 16,
        rank = 256, top_k = 16, swa = 2048;
    int ring = 4096;          // the KV ring's cells, by position: at least the window + a block + a verify window
    bool dspine = false;      // DSpine (code bridge, causal block) rather than DFlash2 (convolutions, selector)
    bool causal = false;
    bool final_norm = false;  // the fc also reads the trunk's final normed hidden (h_nextn) after the layers
    int sp_code = 0, sp_rank = 0;
    ggml_tensor *sp_codebook = nullptr, *sp_gate = nullptr, *sp_gate_b = nullptr, *sp_pred_gate = nullptr,
                *sp_prev = nullptr;
    float eps = 1e-6f, rope_base = 1e7f;
    int32_t mask_id = 248070;
    std::vector<int> target_layers;
    ggml_tensor *fc = nullptr, *enc_norm = nullptr, *out_norm = nullptr, *sel_hidden = nullptr, *sel_prev = nullptr,
                *sel_next = nullptr;
    std::vector<DfLayer> L;
    std::vector<int64_t> ring_pos;   // the position each ring cell holds (-1: none)
    int kv_dim() const { return head_dim * n_head_kv; }
};

struct Model {
    Hp hp;
    std::unique_ptr<Drafter> df;
    Opts o;
    gguf_context* gguf = nullptr;
    ggml_context* meta = nullptr;
    std::vector<ggml_backend_t> gpu;
    ggml_backend_t cpu = nullptr;
    std::vector<ggml_context*> wctx;         // per device (+ CPU last)
    std::vector<ggml_backend_buffer_t> bufs;
    // the FFN weights of each layer on card 0 in their own buffer (one card, no --tp), lendable to the on-demand image
    // encoder: VLEND frees the last layers' buffers, VRECLAIM allocates them again and reads them back from the GGUF
    struct Lend { int il; ggml_context* ctx; ggml_backend_buffer_t buf; };
    std::vector<Lend> lend;
    ggml_tensor *tok_embd = nullptr, *out_norm = nullptr, *output = nullptr;
    std::vector<Layer> L;                     // n_layer + n_nextn
    // persistent tensors on the last card
    ggml_tensor *hbuf = nullptr;              // [E, hb_cols+1]: the trunk's h_nextn rows of its last window in
                                              // columns 0.., and in the last column (pend_col()) the h of the last
                                              // token whose MTP pair is not made yet
    ggml_tensor *mtph = nullptr;              // [E, 1]: the MTP block's own h_nextn of its last row
    int hb_cols = 0;
    int pend_col() const { return hb_cols; }
    std::vector<ggml_backend_t> bk;           // the cards, then the CPU: each graph's scheduler runs on these
    // recurrent state position (same in every DeltaNet layer)
    int conv_off = CONV_W - 3, ssm_slot = 0;
};

// ---------------------------------------------------------------------------------------------------------------- load
uint32_t kv_u32(gguf_context* g, const std::string& k, bool req = true, uint32_t def = 0) {
    int64_t id = gguf_find_key(g, k.c_str());
    if (id < 0) {
        if (req) die("the GGUF has no " + k);
        return def;
    }
    return gguf_get_val_u32(g, id);
}
float kv_f32(gguf_context* g, const std::string& k) {
    int64_t id = gguf_find_key(g, k.c_str());
    if (id < 0) die("the GGUF has no " + k);
    return gguf_get_val_f32(g, id);
}

ggml_tensor* need(Model& m, const std::string& name, bool req = true) {
    ggml_tensor* t = ggml_get_tensor(m.meta, name.c_str());
    if (!t && req) die("the GGUF has no tensor " + name);
    return t;
}

// --tp: how each tensor is laid out over the two cards (the rules llama.cpp uses for this architecture).  Each card
// gets half of the heads: the full-attention layers' Q (with its gate), K, V, KV cache and output rows; the DeltaNet
// layers' q/k/v channels, gate, decay terms, conv window and recurrent state, split per key-head group (the value
// heads repeat the key heads Hv/Hk times, so v is split as Hv/Hk segments of the key width); the FFN by its inner
// width.  The meta backend adds the partial outputs of attn_output, ssm_out and ffn_down.  Norms, embeddings, the
// MTP block's own projections and the head are mirrored.
// --tp: tensors that stay whole on each card whatever their name (the drafter's: it reuses the trunk's names)
std::set<const ggml_tensor*>& tp_mirrored() {
    static std::set<const ggml_tensor*> s;
    return s;
}

ggml_backend_meta_split_state tp_split_state(const ggml_tensor* t, void* ud) {
    const Hp& h = *(const Hp*) ud;
    ggml_backend_meta_split_state s{};
    s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    s.nr[0] = 1;
    s.n_segments = 1;
    if (tp_mirrored().count(t)) return s;
    const std::string n = t->name;
    auto ends = [&](const char* suf) {
        const size_t k = std::strlen(suf);
        return n.size() >= k && n.compare(n.size() - k, k, suf) == 0;
    };
    const int64_t kd = (int64_t) h.ssm_state * h.ssm_groups;   // key width
    const uint32_t hr = (uint32_t) (h.ssm_vheads / h.ssm_groups);
    auto split = [&](int axis, std::initializer_list<std::pair<int64_t, uint32_t>> segs) {
        s.axis = (ggml_backend_meta_split_axis) axis;
        s.n_segments = 0;
        int64_t tot = 0;
        for (auto& sg : segs) {
            const uint32_t i = s.n_segments++;
            s.ne[i * 2 + 0] = sg.first / 2;
            s.ne[i * 2 + 1] = sg.first - sg.first / 2;
            s.nr[i] = sg.second;
            tot += sg.first * sg.second;
        }
        if (tot != t->ne[axis]) die("--tp: bad split of " + n);
        return s;
    };
    auto whole = [&](int axis) { return split(axis, {{t->ne[axis], 1}}); };
    if (n.rfind("blk.", 0) == 0) {
        if (ends(".ffn_gate.weight") || ends(".ffn_up.weight")) return whole(1);
        if (ends(".ffn_down.weight")) return whole(0);
        if (ends(".attn_q.weight") || ends(".attn_k.weight") || ends(".attn_v.weight")) return whole(1);
        if (ends(".attn_output.weight")) return whole(0);
        if (ends(".attn_qkv.weight") || ends(".ssm_conv1d.weight")) return split(1, {{kd, 2 + hr}});
        if (ends(".attn_gate.weight")) return split(1, {{kd, hr}});
        if (ends(".ssm_out.weight")) return split(0, {{kd, hr}});
        if (ends(".ssm_alpha.weight") || ends(".ssm_beta.weight")) return split(1, {{h.ssm_groups, hr}});
        if (ends(".ssm_dt.bias") || ends(".ssm_a")) return split(0, {{h.ssm_groups, hr}});
        return s;
    }
    if (n.rfind("cache_k_l", 0) == 0 || n.rfind("cache_v_l", 0) == 0) return whole(0);
    if (n.rfind("cache_conv_l", 0) == 0) return split(1, {{kd, 2 + hr}});   // [CONV_W, C]
    if (n.rfind("cache_ssm_l", 0) == 0) return split(0, {{kd * h.ssm_state, hr}});
    return s;
}

size_t free_vram(int dev) {
    size_t fr = 0, tot = 0;
    ggml_backend_cuda_get_device_memory(dev, &fr, &tot);
    return fr;
}

void load(Model& m) {
    const auto t0 = Clock::now();
    gguf_init_params gp = {true, &m.meta};
    m.gguf = gguf_init_from_file(m.o.model.c_str(), gp);
    if (!m.gguf) die("cannot read " + m.o.model);
    {
        int64_t id = gguf_find_key(m.gguf, "general.architecture");
        std::string arch = id >= 0 ? gguf_get_val_str(m.gguf, id) : "";
        if (arch == "sensenova_loop") m.hp.loop = true;
        else if (arch != "qwen35") die(m.o.model + " is '" + arch + "', not qwen35 (a dense Qwen3.5/3.8 model)");
    }
    Hp& h = m.hp;
    const std::string A = h.loop ? "sensenova_loop." : "qwen35.";
    auto K = [&](const char* k) { return A + k; };
    const int blocks = (int) kv_u32(m.gguf, K("block_count"));
    h.n_nextn = (int) kv_u32(m.gguf, K("nextn_predict_layers"), false, 0);
    h.n_layer = blocks - h.n_nextn;
    h.n_embd = (int) kv_u32(m.gguf, K("embedding_length"));
    h.n_ff = (int) kv_u32(m.gguf, K("feed_forward_length"));
    h.n_head = (int) kv_u32(m.gguf, K("attention.head_count"));
    h.n_head_kv = (int) kv_u32(m.gguf, K("attention.head_count_kv"));
    h.head_dim = (int) kv_u32(m.gguf, K("attention.key_length"));
    h.n_rot = (int) kv_u32(m.gguf, K("rope.dimension_count"));
    h.ssm_conv = (int) kv_u32(m.gguf, K("ssm.conv_kernel"));
    h.ssm_state = (int) kv_u32(m.gguf, K("ssm.state_size"));
    h.ssm_groups = (int) kv_u32(m.gguf, K("ssm.group_count"));
    h.ssm_vheads = (int) kv_u32(m.gguf, K("ssm.time_step_rank"));
    h.ssm_inner = (int) kv_u32(m.gguf, K("ssm.inner_size"));
    h.full_every = (int) kv_u32(m.gguf, K("full_attention_interval"), false, 4);
    h.n_ctx_train = (int) kv_u32(m.gguf, K("context_length"));
    h.eps = kv_f32(m.gguf, K("attention.layer_norm_rms_epsilon"));
    h.rope_base = kv_f32(m.gguf, K("rope.freq_base"));
    {
        int64_t id = gguf_find_key(m.gguf, K("rope.dimension_sections").c_str());
        if (id < 0) die("the GGUF has no " + K("rope.dimension_sections"));
        const int n = (int) gguf_get_arr_n(m.gguf, id);
        const int32_t* s = (const int32_t*) gguf_get_arr_data(m.gguf, id);
        for (int i = 0; i < 4 && i < n; ++i) h.sections[i] = s[i];
    }
    if (h.loop) {
        auto b = [&](const char* k) {
            int64_t id = gguf_find_key(m.gguf, K(k).c_str());
            if (id < 0) die("the GGUF has no " + K(k));
            return gguf_get_val_bool(m.gguf, id);
        };
        h.loop_start = (int) kv_u32(m.gguf, K("loop.start"));
        h.loop_end = (int) kv_u32(m.gguf, K("loop.end"));
        h.loop_count = (int) kv_u32(m.gguf, K("loop.count"));
        h.mhc_start = (int) kv_u32(m.gguf, K("mhc.start"));
        h.mhc_end = (int) kv_u32(m.gguf, K("mhc.end"));
        h.mhc_streams = (int) kv_u32(m.gguf, K("mhc.streams"));
        h.mhc_iter = (int) kv_u32(m.gguf, K("mhc.iterations"));
        if (b("mhc.fixed_identity")) die("mHC with fixed_identity is not supported here");
        if (kv_f32(m.gguf, K("mhc.pre_scale")) != 1.0f) die("mHC pre_scale other than 1 is not supported here");
        if (h.mhc_streams != 2) die("mHC with " + std::to_string(h.mhc_streams) + " streams (this path does 2)");
        if (!(h.loop_start < h.loop_end && h.loop_count >= 1 && h.mhc_start >= h.loop_start && h.mhc_end <= h.loop_end &&
              h.mhc_start < h.mhc_end && (h.loop_end - h.loop_start) % h.full_every == 0 && h.loop_start % h.full_every == 0))
            die("unexpected loop / mHC ranges");
        const int n_phys = h.n_layer - (h.loop_end - h.loop_start) * (h.loop_count - 1);
        if (h.loop_end > n_phys) die("loop.end past the physical layers");
        if (m.o.tp || m.o.gpus.size() != 1) die("SenseNova-Loop runs on one card (--gpu N)");
    }
    {
        int64_t id = gguf_find_key(m.gguf, K("rope.scaling.type").c_str());
        if (id >= 0 && std::string(gguf_get_val_str(m.gguf, id)) == "yarn") {
            h.yarn_factor = kv_f32(m.gguf, K("rope.scaling.factor"));
            h.n_ctx_orig = (int) kv_u32(m.gguf, K("rope.scaling.original_context_length"));
        } else if (id >= 0 && std::string(gguf_get_val_str(m.gguf, id)) != "none")
            die("rope scaling '" + std::string(gguf_get_val_str(m.gguf, id)) + "' is not supported here");
    }
    if (h.ssm_conv != 4) die("conv kernel " + std::to_string(h.ssm_conv) + " (this path is written for 4)");
    if (h.ssm_inner != h.ssm_state * h.ssm_vheads) die("ssm.inner_size is not state_size x time_step_rank");
    m.tok_embd = need(m, "token_embd.weight");
    h.n_vocab = (int) m.tok_embd->ne[1];
    if (m.o.mtp > 0 && h.n_nextn < 1) {
        std::fprintf(stderr, "qwen35: the GGUF has no nextn (MTP) block: MTP is off\n");
        m.o.mtp = 0;
    }
    m.o.mtp = std::min(m.o.mtp, KSNAP - 1);

    // ---- backends
    if (m.o.tp) {
        // --tp: one meta device over the cards; the FFN matrices are split across them (gate/up by rows, down by
        // columns, its partial sums reduced by the meta backend), everything else is mirrored
        if (m.o.gpus.size() != 2) die("--tp takes two cards (--gpus 0,1)");
        ggml_backend_dev_t devs[2];
        for (int i = 0; i < 2; ++i) devs[i] = ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), m.o.gpus[i]);
        ggml_backend_dev_t meta = ggml_backend_meta_device(devs, 2, tp_split_state, &m.hp);
        ggml_backend_t b = ggml_backend_dev_init(meta, nullptr);
        if (!b) die("cannot start the meta backend over the two cards");
        m.gpu.push_back(b);
        m.o.gpus.resize(1);
    } else
    for (int g : m.o.gpus) {
        ggml_backend_t b = ggml_backend_cuda_init(g);
        if (!b) die("cannot start the HIP backend on card " + std::to_string(g));
        m.gpu.push_back(b);
    }
    m.cpu = ggml_backend_cpu_init();
    const int ng = (int) m.gpu.size();

    // ---- which card each layer is on
    m.L.resize(h.n_layer + h.n_nextn);
    int split = h.n_layer;
    if (ng == 2) {
        if (m.o.split > 0) split = m.o.split;
        else {
            // weight bytes per layer from the file, KV and state per layer: split by free memory
            const double f0 = (double) free_vram(m.o.gpus[0]);
            double f1 = (double) free_vram(m.o.gpus[1]);
            // the drafter (weights, KV ring, its graph) goes on the last card after this split: leave it room
            if (!m.o.dflash.empty()) {
                struct stat st{};
                if (::stat(m.o.dflash.c_str(), &st) == 0) f1 -= (double) st.st_size + 768.0 * 1048576.0;
            }
            split = (int) std::lround(h.n_layer * f0 / (f0 + f1));
            split -= 2;   // card 0 also holds the compute buffers of the larger half
        }
        split = std::clamp(split, 1, h.n_layer - 1);
    }
    for (int il = 0; il < (int) m.L.size(); ++il) m.L[il].dev = (ng == 2 && il >= split) ? 1 : 0;
    const int last = ng - 1;

    // ---- weight contexts: one per card, one for the CPU (the token table: its get_rows runs there)
    m.wctx.resize(ng + 1);
    for (auto& c : m.wctx) {
        ggml_init_params ip = {ggml_tensor_overhead() * 2048, nullptr, true};
        c = ggml_init(ip);
    }
    const bool lendable = ng == 1 && !m.o.tp && !std::getenv("QWEN35_NO_LEND");
    ggml_context* lctx = nullptr;   // the layer being placed's FFN context (lendable)
    auto place = [&](const std::string& name, int dev, bool req = true) -> ggml_tensor* {
        ggml_tensor* t = need(m, name, req);
        if (!t) return nullptr;
        const bool ffn = lctx && dev == 0 && (name.find(".ffn_gate.weight") != std::string::npos ||
                                              name.find(".ffn_up.weight") != std::string::npos ||
                                              name.find(".ffn_down.weight") != std::string::npos);
        ggml_tensor* d = ggml_dup_tensor(ffn ? lctx : m.wctx[dev < 0 ? ng : dev], t);
        ggml_set_name(d, name.c_str());
        return d;
    };
    m.tok_embd = place("token_embd.weight", -1);
    m.out_norm = place("output_norm.weight", last);
    m.output = place("output.weight", last, false);
    if (!m.output) die("the GGUF has no output.weight (tied embeddings are not supported here)");
    for (int il = 0; il < (int) m.L.size(); ++il) {
        Layer& l = m.L[il];
        const int d = l.dev;
        if (il < h.n_layer && h.first_exec(il) != il) {   // a repeated loop execution: the same weights, own state
            const int f = h.first_exec(il);
            if (m.L[f].dev != d) die("a looped layer's executions on two cards");
            l = m.L[f];
            continue;
        }
        auto P = [&](const char* suf, bool req = true) {
            return place("blk." + std::to_string(il) + "." + suf, d, req);
        };
        l.attn_norm = P("attn_norm.weight");
        l.post_norm = P("post_attention_norm.weight");
        if (il >= h.n_layer || !h.recurrent(il)) {
            l.wq = P("attn_q.weight");
            l.wk = P("attn_k.weight");
            l.wv = P("attn_v.weight");
            l.wo = P("attn_output.weight");
            l.q_norm = P("attn_q_norm.weight");
            l.k_norm = P("attn_k_norm.weight");
        } else {
            if (h.loop) {
                l.wqkvz = P("attn_qkv_gate.weight");
                l.wba = P("ssm_beta_alpha.weight");
            } else {
            l.wqkv = P("attn_qkv.weight");
            l.wgate = P("attn_gate.weight");
            l.beta = P("ssm_beta.weight");
            l.alpha = P("ssm_alpha.weight");
            }
            l.conv1d = P("ssm_conv1d.weight");
            l.dt = P("ssm_dt.bias");
            l.ssm_a = P("ssm_a");
            l.ssm_norm = P("ssm_norm.weight");
            l.ssm_out = P("ssm_out.weight");
        }
        if (lendable && il < h.n_layer && d == 0) {
            ggml_init_params ip = {ggml_tensor_overhead() * 4, nullptr, true};
            lctx = ggml_init(ip);
            m.lend.push_back({il, lctx, nullptr});
        }
        l.ffn_gate = P("ffn_gate.weight");
        l.ffn_up = P("ffn_up.weight");
        l.ffn_down = P("ffn_down.weight");
        if (h.mhc(il)) {
            l.hc_attn_w = P("hc_attn_fn.weight");
            l.hc_attn_b = P("hc_attn_fn.bias");
            l.hc_ffn_w = P("hc_ffn_fn.weight");
            l.hc_ffn_b = P("hc_ffn_fn.bias");
        }
        lctx = nullptr;
        if (il >= h.n_layer) {
            l.eh_proj = P("nextn.eh_proj.weight");
            l.enorm = P("nextn.enorm.weight");
            l.hnorm = P("nextn.hnorm.weight");
            l.head_norm = P("nextn.shared_head_norm.weight", false);
            if (P("nextn.embed_tokens.weight", false) || P("nextn.shared_head_head.weight", false))
                die("this MTP block has its own embeddings or head, which this path does not read yet");
        }
    }
    // ---- allocate and read
    for (int d = 0; d <= ng; ++d) {
        ggml_backend_buffer_type_t bt = d < ng ? ggml_backend_get_default_buffer_type(m.gpu[d])
                                               : ggml_backend_cuda_host_buffer_type();
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(m.wctx[d], bt);
        if (!b) die("cannot allocate the weights of " + std::string(d < ng ? "card " + std::to_string(m.o.gpus[d]) : "the host"));
        ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        m.bufs.push_back(b);
    }
    for (Model::Lend& L : m.lend) {
        L.buf = ggml_backend_alloc_ctx_tensors_from_buft(L.ctx, ggml_backend_get_default_buffer_type(m.gpu[0]));
        if (!L.buf) die("cannot allocate the FFN weights of layer " + std::to_string(L.il));
        ggml_backend_buffer_set_usage(L.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    const int fd = ::open(m.o.model.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open " + m.o.model);
    const size_t data_off = gguf_get_data_offset(m.gguf);
    std::vector<uint8_t> stage(64u << 20);
    size_t total = 0;
    std::vector<ggml_context*> all(m.wctx.begin(), m.wctx.end());
    for (const Model::Lend& L : m.lend) all.push_back(L.ctx);
    for (ggml_context* wc : all)
        for (ggml_tensor* t = ggml_get_first_tensor(wc); t; t = ggml_get_next_tensor(wc, t)) {
            const int64_t id = gguf_find_tensor(m.gguf, ggml_get_name(t));
            const size_t off = data_off + gguf_get_tensor_offset(m.gguf, id), n = ggml_nbytes(t);
            if (m.o.tp && stage.size() < n) stage.resize(n);   // the meta backend sets a split tensor whole
            for (size_t done = 0; done < n;) {
                const size_t c = std::min(stage.size(), n - done);
                ssize_t r = ::pread(fd, stage.data(), c, (off_t) (off + done));
                if (r != (ssize_t) c) die("short read of " + std::string(ggml_get_name(t)));
                ggml_backend_tensor_set(t, stage.data(), done, c);
                done += c;
            }
            total += n;
        }
    ::close(fd);

    // ---- state: KV caches, DeltaNet windows, the MTP rows
    m.hb_cols = std::max(m.o.ubatch, KSNAP) + 1;
    std::vector<ggml_context*> sctx(ng);
    for (auto& c : sctx) {
        ggml_init_params ip = {ggml_tensor_overhead() * 1024, nullptr, true};
        c = ggml_init(ip);
    }
    const int64_t ctx_n = m.o.max_ctx;
    for (int il = 0; il < (int) m.L.size(); ++il) {
        Layer& l = m.L[il];
        ggml_context* c = sctx[l.dev];
        if (l.wq) {
            l.k_cache = ggml_new_tensor_2d(c, m.o.kv_type, h.kv_dim(), ctx_n);
            l.v_cache = ggml_new_tensor_2d(c, m.o.kv_type, h.kv_dim(), ctx_n);
            ggml_format_name(l.k_cache, "cache_k_l%d", il);   // the names --tp splits by
            ggml_format_name(l.v_cache, "cache_v_l%d", il);
        } else {
            // --tp keeps the window time-inner, [CONV_W, C] (read and written through views, as llama.cpp does,
            // which the meta backend splits by channel); otherwise channel-inner, [C, CONV_W] (rows by get_rows)
            l.conv = m.o.tp ? ggml_new_tensor_2d(c, GGML_TYPE_F32, CONV_W, h.conv_ch())
                            : ggml_new_tensor_2d(c, GGML_TYPE_F32, h.conv_ch(), CONV_W);
            l.ssm = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.ssm_d(), KSNAP);
            ggml_format_name(l.conv, "cache_conv_l%d", il);
            ggml_format_name(l.ssm, "cache_ssm_l%d", il);
        }
    }
    m.hbuf = ggml_new_tensor_2d(sctx[last], GGML_TYPE_F32, h.n_embd, m.hb_cols + 1);
    m.mtph = ggml_new_tensor_2d(sctx[last], GGML_TYPE_F32, h.n_embd, 1);
    size_t state_bytes = 0;
    for (int d = 0; d < ng; ++d) {
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(sctx[d], m.gpu[d]);
        if (!b) die("cannot allocate the KV cache and state on card " + std::to_string(m.o.gpus[d]) +
                    " (lower --max-context or use --kv q8_0)");
        ggml_backend_buffer_clear(b, 0);
        state_bytes += ggml_backend_buffer_get_size(b);
        m.bufs.push_back(b);
    }

    m.bk = m.gpu;
    m.bk.push_back(m.cpu);
    std::fprintf(stderr,
                 "qwen35: %d layers (+%d nextn), embd %d, ff %d, heads %d/%d, vocab %d; weights %.2f GiB read in %.1f s; "
                 "KV %s x %lld + state %.2f GiB; %s\n",
                 h.n_layer, h.n_nextn, h.n_embd, h.n_ff, h.n_head, h.n_head_kv, h.n_vocab, total / 1073741824.0,
                 ms_since(t0) / 1000, ggml_type_name(m.o.kv_type), (long long) ctx_n, state_bytes / 1073741824.0,
                 ng == 2 ? ("layers 0-" + std::to_string(split - 1) + " on card " + std::to_string(m.o.gpus[0]) +
                            ", the rest on card " + std::to_string(m.o.gpus[1])).c_str()
                         : ("card " + std::to_string(m.o.gpus[0])).c_str());
}

// --batch N: each slot's state (after the drafter: what is left free decides how many slots fit)
void alloc_slots(Model& m) {
    const Hp& h = m.hp;
    const int ng = (int) m.gpu.size();
    if (m.o.batch > 1 && m.o.tp) {
        std::fprintf(stderr, "qwen35: --batch is not available with --tp: one request at a time\n");
        m.o.batch = 0;
    }
    if (m.o.batch > 1) {   // each slot's state, on its layer's card; fewer slots when they do not fit
        m.o.batch_ctx = std::max<int64_t>(256, std::min(m.o.batch_ctx, m.o.max_ctx) / 256 * 256);
        std::vector<size_t> per(ng, 0);   // one slot's bytes per card
        for (int il = 0; il < h.n_layer; ++il) {
            const Layer& l = m.L[il];
            if (l.wq) per[l.dev] += 2 * ggml_row_size(m.o.kv_type, h.kv_dim()) * (size_t) m.o.batch_ctx;
            else per[l.dev] += ((size_t) 3 * h.conv_ch() + (size_t) h.ssm_d()) * 4;
        }
        int fit = m.o.batch;
        for (int d = 0; d < ng; ++d) {
            const size_t fr = free_vram(m.o.gpus[d]), res = (size_t) m.o.batch_reserve_mib << 20;
            const int k = per[d] ? (int) ((fr > res ? fr - res : 0) / per[d]) : fit;
            fit = std::min(fit, k);
        }
        if (fit < m.o.batch)
            std::fprintf(stderr, "qwen35: --batch %d: %d slot(s) of %lld tokens fit with %lld MiB left free (lower "
                                 "--batch-ctx or --max-context)\n", m.o.batch, fit, (long long) m.o.batch_ctx,
                         (long long) m.o.batch_reserve_mib);
        m.o.batch = fit >= 2 ? fit : 0;
    }
    if (m.o.batch > 1) {
        const int N = m.o.batch;
        std::vector<ggml_context*> bctx(ng);
        for (auto& c : bctx) {
            ggml_init_params ip = {ggml_tensor_overhead() * 1024, nullptr, true};
            c = ggml_init(ip);
        }
        for (int il = 0; il < h.n_layer; ++il) {
            Layer& l = m.L[il];
            ggml_context* c = bctx[l.dev];
            if (l.wq) {
                l.k_slot = ggml_new_tensor_3d(c, m.o.kv_type, h.kv_dim(), m.o.batch_ctx, N);
                l.v_slot = ggml_new_tensor_3d(c, m.o.kv_type, h.kv_dim(), m.o.batch_ctx, N);
            } else {
                l.sconv = ggml_new_tensor_3d(c, GGML_TYPE_F32, 3, h.conv_ch(), N);
                l.sssm = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.ssm_d(), N);
            }
        }
        size_t bb = 0;
        for (int d = 0; d < ng; ++d) {
            ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(bctx[d], m.gpu[d]);
            if (!b) die("cannot allocate the --batch slots' state on card " + std::to_string(m.o.gpus[d]));
            ggml_backend_buffer_clear(b, 0);
            bb += ggml_backend_buffer_get_size(b);
            m.bufs.push_back(b);
        }
        std::fprintf(stderr, "qwen35: --batch: %d slots of %lld tokens, %.2f GiB (no drafts in the slots)\n", N,
                     (long long) m.o.batch_ctx, bb / 1073741824.0);
    }
}

void load_drafter(Model& m) {
    auto d = std::make_unique<Drafter>();
    gguf_init_params gp = {true, &d->meta};
    d->gguf = gguf_init_from_file(m.o.dflash.c_str(), gp);
    if (!d->gguf) die("cannot read " + m.o.dflash);
    {
        int64_t id = gguf_find_key(d->gguf, "general.architecture");
        std::string arch = id >= 0 ? gguf_get_val_str(d->gguf, id) : "";
        if (arch != "dflash") die(m.o.dflash + " is '" + arch + "', not a DFlash drafter");
    }
    auto u = [&](const char* k, bool req = true, uint32_t def = 0) { return kv_u32(d->gguf, k, req, def); };
    d->n_layer = (int) u("dflash.block_count");
    d->n_embd = (int) u("dflash.embedding_length");
    d->n_head = (int) u("dflash.attention.head_count");
    d->n_head_kv = (int) u("dflash.attention.head_count_kv");
    d->head_dim = (int) u("dflash.attention.key_length");
    d->block = (int) u("dflash.block_size");
    d->conv_k = (int) u("dflash.conv_kernel_size", false, 2);
    d->conv_g = (int) u("dflash.conv_group_size", false, 16);
    d->rank = (int) u("dflash.selector_rank", false, 0);
    d->top_k = (int) u("dflash.selector_top_k");
    d->swa = (int) u("dflash.attention.sliding_window", false, 2048);
    d->eps = kv_f32(d->gguf, "dflash.attention.layer_norm_rms_epsilon");
    d->rope_base = kv_f32(d->gguf, "dflash.rope.freq_base");
    {
        int64_t id = gguf_find_key(d->gguf, "tokenizer.ggml.mask_token_id");
        if (id >= 0) d->mask_id = (int32_t) gguf_get_val_u32(d->gguf, id);
        id = gguf_find_key(d->gguf, "dflash.target_layers");
        if (id < 0) die("the drafter has no dflash.target_layers");
        const int n = (int) gguf_get_arr_n(d->gguf, id);
        const int32_t* v = (const int32_t*) gguf_get_arr_data(d->gguf, id);
        d->target_layers.assign(v, v + n);
    }
    d->dspine = ggml_get_tensor(d->meta, "dspine_codebook.weight") != nullptr;
    {
        const int64_t id = gguf_find_key(d->gguf, "dflash.attention.causal");
        d->causal = id >= 0 && gguf_get_val_bool(d->gguf, id);
    }
    if (d->n_embd != m.hp.n_embd) die("the drafter's width is not the model's");
    if (d->top_k < 2 || d->top_k > 64) die("the drafter's top-k is outside 2..64");
    if (!d->dspine && d->conv_k != 2) die("a DFlash2 drafter with conv kernel 2 is expected");
    d->ring = 4096;
    while (d->ring < d->swa + d->block + KSNAP) d->ring *= 2;
    for (int t : d->target_layers)
        if (t < 0 || t >= m.hp.n_layer) die("the drafter reads a layer the model does not have");
    m.o.dflash_n = std::clamp(m.o.dflash_n, 1, std::min(d->block - 1, KSNAP - 1));
    const int dev = (int) m.gpu.size() - 1;
    ggml_init_params ip = {ggml_tensor_overhead() * 256, nullptr, true};
    ggml_context* wc = ggml_init(ip);
    auto P = [&](const std::string& name) -> ggml_tensor* {
        ggml_tensor* t = ggml_get_tensor(d->meta, name.c_str());
        if (!t) die("the drafter has no tensor " + name);
        ggml_tensor* x = ggml_dup_tensor(wc, t);
        ggml_set_name(x, name.c_str());
        return x;
    };
    d->fc = P("fc.weight");
    {   // SenseNova-Loop's DFlash2 reads the target layers and then the final post-norm hidden ("final_postnorm")
        const int64_t nt = (int64_t) d->target_layers.size(), w = d->fc->ne[0];
        if (w == (nt + 1) * d->n_embd) d->final_norm = true;
        else if (w != nt * d->n_embd) die("the drafter's fc width matches neither its target layers nor them + the final norm");
    }
    d->enc_norm = P("enc.output_norm.weight");
    d->out_norm = P("output_norm.weight");
    if (d->dspine) {
        d->sp_codebook = P("dspine_codebook.weight");
        d->sp_gate = P("dspine_gate.weight");
        d->sp_gate_b = P("dspine_gate.bias");
        d->sp_pred_gate = P("dspine_pred_gate.weight");
        d->sp_prev = P("dspine_prev.weight");
        d->sp_code = (int) d->sp_codebook->ne[0];
        d->sp_rank = (int) d->sp_gate->ne[1];
    } else {
        d->sel_hidden = P("selector_hidden.weight");
        d->sel_prev = P("selector_predecessor.weight");
        d->sel_next = P("selector_successor.weight");
    }
    d->L.resize(d->n_layer);
    for (int il = 0; il < d->n_layer; ++il) {
        DfLayer& l = d->L[il];
        auto B = [&](const char* suf) { return P("blk." + std::to_string(il) + "." + suf); };
        l.attn_norm = B("attn_norm.weight");
        l.wq = B("attn_q.weight");
        l.wk = B("attn_k.weight");
        l.wv = B("attn_v.weight");
        l.wo = B("attn_output.weight");
        l.q_norm = B("attn_q_norm.weight");
        l.k_norm = B("attn_k_norm.weight");
        if (!d->dspine) {
            l.attn_conv_base = B("attn_conv_base");
            l.attn_conv_proj = B("attn_conv_proj.weight");
            l.ffn_conv_base = B("ffn_conv_base");
            l.ffn_conv_proj = B("ffn_conv_proj.weight");
        } else {
            l.sp_read = B("dspine_read.weight");
            l.sp_write = B("dspine_write.weight");
        }
        l.ffn_norm = B("ffn_norm.weight");
        l.ffn_gate = B("ffn_gate.weight");
        l.ffn_up = B("ffn_up.weight");
        l.ffn_down = B("ffn_down.weight");
    }
    for (ggml_tensor* t = ggml_get_first_tensor(wc); t; t = ggml_get_next_tensor(wc, t)) tp_mirrored().insert(t);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(wc, ggml_backend_get_default_buffer_type(m.gpu[dev]));
    if (!b) die("cannot allocate the drafter's weights");
    ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    m.bufs.push_back(b);
    const int fd = ::open(m.o.dflash.c_str(), O_RDONLY);
    const size_t off0 = gguf_get_data_offset(d->gguf);
    std::vector<uint8_t> stage;
    size_t total = 0;
    for (ggml_tensor* t = ggml_get_first_tensor(wc); t; t = ggml_get_next_tensor(wc, t)) {
        const size_t off = off0 + gguf_get_tensor_offset(d->gguf, gguf_find_tensor(d->gguf, ggml_get_name(t)));
        stage.resize(ggml_nbytes(t));
        if (::pread(fd, stage.data(), stage.size(), (off_t) off) != (ssize_t) stage.size())
            die("short read of the drafter's " + std::string(ggml_get_name(t)));
        ggml_backend_tensor_set(t, stage.data(), 0, stage.size());
        total += stage.size();
    }
    ::close(fd);
    ggml_init_params sp = {ggml_tensor_overhead() * 64, nullptr, true};
    ggml_context* sc = ggml_init(sp);
    for (DfLayer& l : d->L) {
        l.k_ring = ggml_new_tensor_2d(sc, GGML_TYPE_F16, d->kv_dim(), d->ring);
        l.v_ring = ggml_new_tensor_2d(sc, GGML_TYPE_F16, d->kv_dim(), d->ring);
    }
    for (ggml_tensor* t = ggml_get_first_tensor(sc); t; t = ggml_get_next_tensor(sc, t)) tp_mirrored().insert(t);
    ggml_backend_buffer_t rb = ggml_backend_alloc_ctx_tensors(sc, m.gpu[dev]);
    if (!rb) die("cannot allocate the drafter's KV ring");
    ggml_backend_buffer_clear(rb, 0);
    m.bufs.push_back(rb);
    d->ring_pos.assign(d->ring, -1);
    std::fprintf(stderr, "qwen35: %s drafter %d layers, block %d (%d drafts), top-%d %s, window %d (ring %d), reads "
                         "layers", d->dspine ? "DSpine" : "DFlash2", d->n_layer, d->block, m.o.dflash_n, d->top_k,
                 d->dspine ? "lattice" : "selector", d->swa, d->ring);
    for (int t : d->target_layers) std::fprintf(stderr, " %d", t);
    if (d->final_norm) std::fprintf(stderr, " + the final norm");
    std::fprintf(stderr, "; %.2f GiB\n", total / 1073741824.0);
    m.df = std::move(d);
    if (!m.o.spec_auto) m.o.mtp = 0;   // one drafter at a time, unless --spec auto keeps both
    else if (m.o.mtp <= 0) m.o.spec_auto = false;
}

// ---------------------------------------------------------------------------------------------------------------- graphs
ggml_tensor* rms(ggml_context* c, ggml_tensor* x, ggml_tensor* w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

struct Inputs {
    ggml_tensor *tok = nullptr, *pos = nullptr, *mask = nullptr, *kv_idx = nullptr, *out_ids = nullptr;
    ggml_tensor *slot = nullptr, *cidx = nullptr;   // DeltaNet: the SSM slot [1] and the conv rows [3] to start from
    ggml_tensor *hidx = nullptr, *pidx = nullptr;   // MTP: the hbuf columns of its h rows [r], the next pending [1]
    ggml_tensor *ring_idx = nullptr, *anchor = nullptr;   // DFlash2: ring cells of the rows [n], the anchor id x top_k
    ggml_tensor *img = nullptr, *img_idx = nullptr;        // images: the encoder's rows [E, ni] and the rows they replace
    int nseq = 0;   // --batch: the batch step's graph, one token per slot over the slots' own state (0: the trunk)
};

// One gated full-attention block (trunk or nextn).  x: [E, n] normed.  Writes K/V rows at kv_idx, attends over the
// first n_kv cells with the mask.
ggml_tensor* attn_block(Model& m, ggml_context* c, ggml_cgraph* gf, Layer& l, ggml_tensor* x, const Inputs& in, int n,
                        int n_kv) {
    const Hp& h = m.hp;
    const int D = h.head_dim;
    ggml_tensor* qf = ggml_mul_mat(c, l.wq, x);   // [2*D*H, n]: per head the query then its gate
    ggml_tensor* q = ggml_view_3d(c, qf, D, h.n_head, n, ggml_element_size(qf) * D * 2,
                                  ggml_element_size(qf) * D * 2 * h.n_head, 0);
    ggml_tensor* gate = ggml_view_3d(c, qf, D, h.n_head, n, ggml_element_size(qf) * D * 2,
                                     ggml_element_size(qf) * D * 2 * h.n_head, ggml_element_size(qf) * D);
    gate = ggml_cont_2d(c, gate, D * h.n_head, n);
    q = rms(c, q, l.q_norm, h.eps);
    ggml_tensor* k = ggml_reshape_3d(c, ggml_mul_mat(c, l.wk, x), D, h.n_head_kv, n);
    k = rms(c, k, l.k_norm, h.eps);
    ggml_tensor* v = ggml_reshape_3d(c, ggml_mul_mat(c, l.wv, x), D, h.n_head_kv, n);
    int sec[4] = {h.sections[0], h.sections[1], h.sections[2], h.sections[3]};
    // YaRN (sensenova_loop): freq_scale 1/factor, ext_factor 1 over n_ctx_orig; ggml scales the rotated dims by
    // 1 + 0.1 ln(factor) itself, as HF's attention_factor does
    const bool yarn = h.yarn_factor > 0.0f;
    const int n_orig = yarn ? h.n_ctx_orig : h.n_ctx_train;
    const float fs = yarn ? 1.0f / h.yarn_factor : 1.0f, ext = yarn ? 1.0f : 0.0f;
    q = ggml_rope_multi(c, q, in.pos, nullptr, h.n_rot, sec, GGML_ROPE_TYPE_IMROPE, n_orig, h.rope_base, fs,
                        ext, 1.0f, 32.0f, 1.0f);
    k = ggml_rope_multi(c, k, in.pos, nullptr, h.n_rot, sec, GGML_ROPE_TYPE_IMROPE, n_orig, h.rope_base, fs,
                        ext, 1.0f, 32.0f, 1.0f);
    const size_t row = ggml_row_size(m.o.kv_type, h.kv_dim()), hrow = ggml_row_size(m.o.kv_type, D);
    if (in.nseq > 0) {   // --batch: token i is slot i's; its K/V go to the slot's cells, it attends to them only
        const int N = in.nseq;
        const int64_t sc = l.k_slot->ne[1];
        // the attention reads the cache through the set_rows results, so the graph orders it after this step's rows
        // are written (a view of the cache tensor itself has no edge to them)
        ggml_tensor* ks = ggml_set_rows(c, ggml_reshape_2d(c, l.k_slot, h.kv_dim(), sc * N), ggml_reshape_2d(c, k, h.kv_dim(), n),
                                        in.kv_idx);
        ggml_tensor* vs = ggml_set_rows(c, ggml_reshape_2d(c, l.v_slot, h.kv_dim(), sc * N), ggml_reshape_2d(c, v, h.kv_dim(), n),
                                        in.kv_idx);
        ggml_tensor* kk = ggml_permute(c, ggml_view_4d(c, ks, D, h.n_head_kv, n_kv, N, hrow, row, row * sc, 0), 0, 2, 1, 3);
        ggml_tensor* vv = ggml_permute(c, ggml_view_4d(c, vs, D, h.n_head_kv, n_kv, N, hrow, row, row * sc, 0), 0, 2, 1, 3);
        ggml_tensor* qq = ggml_permute(c, ggml_reshape_4d(c, q, D, h.n_head, 1, N), 0, 2, 1, 3);   // [D, 1, H, N]
        ggml_tensor* o = ggml_flash_attn_ext(c, qq, kk, vv, in.mask, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
        o = ggml_reshape_2d(c, o, D * h.n_head, n);
        o = ggml_mul(c, o, ggml_sigmoid(c, gate));
        return ggml_mul_mat(c, l.wo, o);
    }
    ggml_build_forward_expand(gf, ggml_set_rows(c, l.k_cache, ggml_reshape_2d(c, k, h.kv_dim(), n), in.kv_idx));
    ggml_build_forward_expand(gf, ggml_set_rows(c, l.v_cache, ggml_reshape_2d(c, v, h.kv_dim(), n), in.kv_idx));
    ggml_tensor* kk = ggml_view_3d(c, l.k_cache, D, h.n_head_kv, n_kv, hrow, row, 0);
    ggml_tensor* vv = ggml_view_3d(c, l.v_cache, D, h.n_head_kv, n_kv, hrow, row, 0);
    kk = ggml_permute(c, kk, 0, 2, 1, 3);
    vv = ggml_permute(c, vv, 0, 2, 1, 3);
    q = ggml_permute(c, q, 0, 2, 1, 3);
    ggml_tensor* o = ggml_flash_attn_ext(c, q, kk, vv, in.mask, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
    o = ggml_reshape_2d(c, o, D * h.n_head, n);
    o = ggml_mul(c, o, ggml_sigmoid(c, gate));
    return ggml_mul_mat(c, l.wo, o);
}

ggml_tensor* ffn(ggml_context* c, Layer& l, ggml_tensor* x) {
    ggml_tensor* g = ggml_mul_mat(c, l.ffn_gate, x);
    ggml_tensor* u = ggml_mul_mat(c, l.ffn_up, x);
    return ggml_mul_mat(c, l.ffn_down, ggml_swiglu_split(c, g, u));
}

// One Gated DeltaNet block.  Reads the conv state at rows in.cidx and the SSM state in slot in.slot; writes the conv
// window's tail and min(n, ksnap) snapshots.
ggml_tensor* gdn_block(Model& m, ggml_context* c, ggml_cgraph* gf, Layer& l, ggml_tensor* x, const Inputs& in, int n,
                       int ksnap) {
    const Hp& h = m.hp;
    const int S = h.ssm_state, Hk = h.ssm_groups, Hv = h.ssm_vheads, C = h.conv_ch();
    const int64_t Dst = h.ssm_d();
    ggml_tensor *qkv, *z, *beta, *g;
    if (l.wqkvz) {   // sensenova_loop: [qkv; z] and [beta; alpha] in one matrix each
        ggml_tensor* qz = ggml_mul_mat(c, l.wqkvz, x);                          // [C + inner, n]
        qkv = ggml_view_2d(c, qz, C, n, qz->nb[1], 0);
        z = ggml_cont(c, ggml_view_2d(c, qz, h.ssm_inner, n, qz->nb[1], (size_t) C * ggml_element_size(qz)));
        ggml_tensor* ba = ggml_mul_mat(c, l.wba, x);                            // [2 Hv, n]
        beta = ggml_sigmoid(c, ggml_view_2d(c, ba, Hv, n, ba->nb[1], 0));
        g = ggml_cont(c, ggml_view_2d(c, ba, Hv, n, ba->nb[1], (size_t) Hv * ggml_element_size(ba)));
    } else {
    qkv = ggml_mul_mat(c, l.wqkv, x);                  // [C, n]
    z = ggml_mul_mat(c, l.wgate, x);                   // [inner, n]
    beta = ggml_sigmoid(c, ggml_mul_mat(c, l.beta, x));
    g = ggml_mul_mat(c, l.alpha, x);                   // [Hv, n]
    }
    beta = ggml_reshape_4d(c, beta, 1, Hv, n, 1);
    g = ggml_mul(c, ggml_softplus(c, ggml_add(c, g, l.dt)), l.ssm_a);
    g = ggml_reshape_4d(c, g, 1, Hv, n, 1);

    if (in.nseq > 0) {   // --batch: token i is slot i's; conv window [3, C] and SSM state per slot, one step
        const int N = in.nseq;
        ggml_tensor* x1 = ggml_reshape_3d(c, ggml_cont(c, qkv), 1, C, N);
        ggml_tensor* cin = ggml_concat(c, l.sconv, x1, 0);                            // [4, C, N]
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_view_3d(c, cin, 3, C, N, cin->nb[1], cin->nb[2], sizeof(float)),
                                               l.sconv));
        ggml_tensor* co = ggml_silu(c, ggml_ssm_conv(c, cin, l.conv1d));              // [C, 1, N]
        const size_t es = ggml_element_size(co);
        ggml_tensor* q = ggml_view_4d(c, co, S, Hk, 1, N, es * S, co->nb[1], co->nb[2], 0);
        ggml_tensor* k = ggml_view_4d(c, co, S, Hk, 1, N, es * S, co->nb[1], co->nb[2], es * S * Hk);
        ggml_tensor* v = ggml_view_4d(c, co, S, Hv, 1, N, es * S, co->nb[1], co->nb[2], es * 2 * S * Hk);
        auto l2 = [&](ggml_tensor* t) { return ggml_scale(c, ggml_rms_norm(c, t, h.eps / S), 1.0f / std::sqrt((float) S)); };
        q = l2(q);
        k = l2(k);
        ggml_tensor* r = ggml_gated_delta_net(c, q, k, v, ggml_reshape_4d(c, g, 1, Hv, 1, N),
                                              ggml_reshape_4d(c, beta, 1, Hv, 1, N),
                                              ggml_reshape_4d(c, l.sssm, S, S, Hv, N), 1);
        const int64_t attn_el = (int64_t) S * Hv * N;
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_view_2d(c, r, Dst, N, (size_t) Dst * 4, (size_t) attn_el * 4), l.sssm));
        ggml_tensor* o = ggml_view_4d(c, r, S, Hv, 1, N, (size_t) S * 4, (size_t) S * Hv * 4, (size_t) S * Hv * 4, 0);
        o = ggml_mul(c, rms(c, o, l.ssm_norm, h.eps), ggml_silu(c, ggml_reshape_4d(c, z, S, Hv, 1, N)));
        return ggml_mul_mat(c, l.ssm_out, ggml_reshape_2d(c, o, (int64_t) S * Hv, n));
    }
    const int mcols = std::min(3 + n, CONV_W);
    ggml_tensor* cin;
    if (m.o.tp) {   // [CONV_W, C]: the 3 columns at conv_off (the graph is rebuilt every run under --tp)
        ggml_tensor* cst = ggml_view_2d(c, l.conv, 3, C, l.conv->nb[1], (size_t) m.conv_off * sizeof(float));
        cin = ggml_concat(c, cst, ggml_transpose(c, qkv), 0);                     // [3+n, C]
        ggml_build_forward_expand(
            gf, ggml_cpy(c, ggml_view_2d(c, cin, mcols, C, cin->nb[1], (size_t) (3 + n - mcols) * sizeof(float)),
                         ggml_view_2d(c, l.conv, mcols, C, l.conv->nb[1], (size_t) (CONV_W - mcols) * sizeof(float))));
    } else {
    ggml_tensor* cst = ggml_transpose(c, ggml_get_rows(c, l.conv, in.cidx));   // [3, C]
    cin = ggml_concat(c, cst, ggml_transpose(c, qkv), 0);                       // [3+n, C]
    ggml_build_forward_expand(
        gf, ggml_cpy(c, ggml_transpose(c, ggml_view_2d(c, cin, mcols, C, cin->nb[1],
                                                       (size_t) (3 + n - mcols) * sizeof(float))),
                     ggml_view_2d(c, l.conv, C, mcols, l.conv->nb[1], (size_t) (CONV_W - mcols) * l.conv->nb[1])));
    }
    ggml_tensor* co = ggml_silu(c, ggml_ssm_conv(c, ggml_reshape_3d(c, cin, 3 + n, C, 1), l.conv1d));   // [C, n, 1]
    const size_t es = ggml_element_size(co), nb1 = es * C;
    ggml_tensor* q = ggml_view_4d(c, co, S, Hk, n, 1, es * S, nb1, nb1 * n, 0);
    ggml_tensor* k = ggml_view_4d(c, co, S, Hk, n, 1, es * S, nb1, nb1 * n, es * S * Hk);
    ggml_tensor* v = ggml_view_4d(c, co, S, Hv, n, 1, es * S, nb1, nb1 * n, es * 2 * S * Hk);
    auto l2 = [&](ggml_tensor* t) { return ggml_scale(c, ggml_rms_norm(c, t, h.eps / S), 1.0f / std::sqrt((float) S)); };
    q = l2(q);
    k = l2(k);
    ggml_tensor* st = ggml_reshape_4d(c, ggml_get_rows(c, l.ssm, in.slot), S, S, Hv, 1);
    ggml_tensor* r = ggml_gated_delta_net(c, q, k, v, g, beta, st, ksnap);
    const int64_t attn_el = (int64_t) S * Hv * n;
    const int nw = std::min(n, ksnap);
    ggml_build_forward_expand(gf, ggml_cpy(c, ggml_view_2d(c, r, Dst, nw, (size_t) Dst * 4, (size_t) attn_el * 4),
                                           ggml_view_2d(c, l.ssm, Dst, nw, l.ssm->nb[1], 0)));
    ggml_tensor* o = ggml_view_4d(c, r, S, Hv, n, 1, (size_t) S * 4, (size_t) S * Hv * 4, (size_t) attn_el * 4, 0);
    ggml_tensor* zz = ggml_reshape_4d(c, z, S, Hv, n, 1);
    o = ggml_mul(c, rms(c, o, l.ssm_norm, h.eps), ggml_silu(c, zz));
    return ggml_mul_mat(c, l.ssm_out, ggml_reshape_2d(c, o, (int64_t) S * Hv, n));
}

int pad_kv(int64_t n, int64_t cap) { return (int) std::min<int64_t>(cap, (n + 255) / 256 * 256); }

// A built graph that can run again with new inputs while its key is the same.
struct Built {
    std::string key;
    ggml_context* ctx = nullptr;
    ggml_cgraph* gf = nullptr;
    ggml_backend_sched_t sched = nullptr;   // its own: its compute buffers stay allocated for the next run
    Inputs in;
    ggml_tensor *logits = nullptr, *argmax = nullptr, *pmax = nullptr, *probs = nullptr;
    uint64_t used = 0;
    bool own_sched = true;
    bool tp = false;
    ~Built() {
        if (tp) ggml_backend_meta_release_views(this);
        if (ctx) ggml_free(ctx);
        if (sched && own_sched) ggml_backend_sched_free(sched);
    }
};

// One live graph per kind, each kind with its own scheduler: 0 the trunk (prompt windows, verify, decode), 1 the MTP
// block's catch-up windows, 2 its one-row draft steps.  A scheduler keeps one compute buffer, as large as the largest
// graph it ran (the prompt windows: with a q8_0 KV the attention also converts the cache it reads to f16 there, 0.8
// GiB at 200K), so the kinds do not each hold one per shape.  The graph a kind holds runs again with new inputs (no
// build, no allocation; ggml-hip replays its HIP graph); another shape is built anew - not re-allocated: splitting a
// graph points its nodes at input copies in the scheduler's own context, which the next split frees.
struct Graphs {
    ggml_backend_sched_t sched[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};   // 3: the DFlash2 block, 4: --batch
    std::unique_ptr<Built> live[5];
    // -> the graph, and whether it is the live one (built and allocated); else a fresh one to build, then alloc()
    std::pair<Built*, bool> get(Model& m, const std::string& key, int kind) {
        if (!sched[kind])
            sched[kind] = ggml_backend_sched_new(m.bk.data(), nullptr, (int) m.bk.size(), GRAPH_NODES, false, false);
        if (live[kind] && live[kind]->key == key && !std::getenv("ALMOND_Q35_NO_REUSE")) return {live[kind].get(), true};
        ggml_backend_sched_reset(sched[kind]);
        live[kind] = std::make_unique<Built>();
        live[kind]->tp = tp = m.o.tp;
        live[kind]->key = key;
        live[kind]->sched = sched[kind];
        live[kind]->own_sched = false;
        return {live[kind].get(), false};
    }
    void alloc(int kind, Built* b) {
        // --tp: the meta backend keeps this graph's views of the cards' tensors until the graph is freed (~Built)
        if (tp) ggml_backend_meta_set_view_owner(b);
        const bool ok = ggml_backend_sched_alloc_graph(sched[kind], b->gf);
        if (tp) ggml_backend_meta_set_view_owner(nullptr);
        if (!ok) die("cannot allocate a graph (" + b->key + ")");
    }
    bool tp = false;
    void clear() {
        for (auto& l : live) l.reset();
    }
    ~Graphs() {
        clear();
        for (auto s : sched)
            if (s) ggml_backend_sched_free(s);
    }
};

ggml_context* graph_ctx() {
    ggml_init_params ip = {ggml_tensor_overhead() * GRAPH_NODES + ggml_graph_overhead_custom(GRAPH_NODES, false),
                           nullptr, true};
    return ggml_init(ip);
}

// The head's outputs: logits rows, and on the device their argmax and its probability (the greedy path reads 8
// bytes a row instead of the whole vocabulary).
void head_outputs(ggml_context* c, ggml_cgraph* gf, Built& b, ggml_tensor* logits, int m_rows, bool want_logits,
                  bool want_ppl) {
    b.logits = logits;
    if (want_ppl) {
        b.probs = ggml_soft_max(c, logits);
        ggml_set_output(b.probs);
        ggml_build_forward_expand(gf, b.probs);
        return;
    }
    b.argmax = ggml_argmax(c, logits);                                   // [m] i32
    if (m_rows == 1) {   // the draft's probability: softmax, then the argmax's entry of the flat [1, V] view
        ggml_tensor* p = ggml_soft_max(c, logits);
        b.pmax = ggml_get_rows(c, ggml_reshape_2d(c, p, 1, p->ne[0]), b.argmax);
        ggml_set_output(b.pmax);
        ggml_build_forward_expand(gf, b.pmax);
    }
    ggml_set_output(b.argmax);
    ggml_build_forward_expand(gf, b.argmax);
    if (want_logits) {
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);
    }
}

// The trunk's layers over x [E, n] (the trunk's windows, or with in.nseq the --batch step).  feats: the residual
// stream entering each of the drafter's target layers (empty: none).
ggml_tensor* trunk_layers(Model& m, ggml_context* c, ggml_cgraph* gf, Inputs& in, ggml_tensor* x, int n, int n_kv,
                          int ksnap, std::vector<ggml_tensor*>& feats) {
    const Hp& h = m.hp;
    for (int il = 0; il < h.n_layer; ++il) {
        Layer& l = m.L[il];
        for (size_t k = 0; k < feats.size(); ++k)
            if (m.df->target_layers[k] == il) feats[k] = x;   // the residual stream entering layer il
        if (h.mhc(il)) {   // sensenova_loop: two residual streams R [E, 2, n] around attention and FFN
            const int E = h.n_embd, S = h.mhc_streams, pl = h.phys(il);
            ggml_tensor* R = pl == h.mhc_start ? ggml_concat(c, x, x, 0) : x;   // enter: both streams = h
            R = ggml_reshape_3d(c, R, E, S, n);
            auto mixer = [&](ggml_tensor* w, ggml_tensor* b, auto&& branch_fn) {
                ggml_tensor* lg = ggml_mul_mat(c, w, ggml_rms_norm(c, ggml_reshape_2d(c, R, (int64_t) E * S, n), 1e-6f));
                ggml_tensor* cf = ggml_loop_mhc_coef(c, ggml_add(c, lg, b), h.mhc_iter);   // [2S + S*S, n]
                const size_t f = sizeof(float);
                ggml_tensor* pre = ggml_view_2d(c, cf, S, n, cf->nb[1], 0);
                ggml_tensor* post = ggml_view_2d(c, cf, S, n, cf->nb[1], S * f);
                ggml_tensor* comb = ggml_view_3d(c, cf, S, S, n, S * f, cf->nb[1], 2 * S * f);
                ggml_tensor* br = branch_fn(ggml_dsv4_hc_pre(c, R, pre));            // [E, n]
                R = ggml_dsv4_hc_post(c, br, R, post, comb);                         // [E, S, n]
            };
            mixer(l.hc_attn_w, l.hc_attn_b, [&](ggml_tensor* t) {
                t = rms(c, t, l.attn_norm, h.eps);
                return h.recurrent(il) ? gdn_block(m, c, gf, l, t, in, n, ksnap) : attn_block(m, c, gf, l, t, in, n, n_kv);
            });
            mixer(l.hc_ffn_w, l.hc_ffn_b, [&](ggml_tensor* t) { return ffn(c, l, rms(c, t, l.post_norm, h.eps)); });
            if (pl == h.mhc_end - 1) {   // leave: the mean of the streams
                ggml_tensor* r0 = ggml_view_2d(c, R, E, n, R->nb[2], 0);
                ggml_tensor* r1 = ggml_view_2d(c, R, E, n, R->nb[2], R->nb[1]);
                x = ggml_scale(c, ggml_add(c, r0, r1), 0.5f);
            } else
                x = ggml_reshape_2d(c, R, (int64_t) E * S, n);
            continue;
        }
        ggml_tensor* cur = rms(c, x, l.attn_norm, h.eps);
        cur = h.recurrent(il) ? gdn_block(m, c, gf, l, cur, in, n, ksnap) : attn_block(m, c, gf, l, cur, in, n, n_kv);
        x = ggml_add(c, cur, x);
        x = ggml_add(c, ffn(c, l, rms(c, x, l.post_norm, h.eps)), x);
    }
    return x;
}

// The trunk over n tokens at positions pos0..pos0+n-1.  The h_nextn rows go to hbuf[0..n); the head runs on m_rows
// rows: the last one (m_rows == 1) or all n (m_rows == n).
Built& trunk_graph(Model& m, Graphs& G, int n, int64_t pos0, int m_rows, int ksnap, bool want_logits, bool want_ppl,
                   int n_img = 0) {
    const Hp& h = m.hp;
    const int n_kv = pad_kv(pos0 + n, m.o.max_ctx);
    char key[160];
    const bool inject = m.df && !want_ppl;
    std::snprintf(key, sizeof key, "t n%d kv%d m%d k%d L%d P%d D%d I%d C%d", n, n_kv, m_rows, ksnap, want_logits, want_ppl,
                  inject, n_img, m.o.tp ? m.conv_off : -1);   // --tp: the conv window's offset is in the graph
    auto [bp, hit] = G.get(m, key, 0);
    Built& b = *bp;
    if (hit) return b;
    b.ctx = graph_ctx();
    ggml_context* c = b.ctx;
    b.gf = ggml_new_graph_custom(c, GRAPH_NODES, false);
    ggml_cgraph* gf = b.gf;
    Inputs& in = b.in;
    in.tok = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    in.pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t) n * 4);
    in.mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv, n);
    in.kv_idx = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    in.out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, m_rows);
    in.slot = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    in.cidx = ggml_new_tensor_1d(c, GGML_TYPE_I32, 3);
    for (ggml_tensor* t : {in.tok, in.pos, in.mask, in.kv_idx, in.out_ids, in.slot, in.cidx}) ggml_set_input(t);
    if (inject) {
        in.ring_idx = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
        ggml_set_input(in.ring_idx);
    }
    std::vector<ggml_tensor*> feats(inject ? m.df->target_layers.size() : 0, nullptr);
    ggml_tensor* x = ggml_get_rows(c, m.tok_embd, in.tok);
    if (n_img > 0) {   // the picture's rows take the place of their <|image_pad|> tokens' embeddings
        in.img = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.n_embd, n_img);
        in.img_idx = ggml_new_tensor_1d(c, GGML_TYPE_I64, n_img);
        ggml_set_input(in.img);
        ggml_set_input(in.img_idx);
        x = ggml_set_rows(c, x, in.img, in.img_idx);
    }
    x = trunk_layers(m, c, gf, in, x, n, n_kv, ksnap, feats);
    ggml_tensor* hn = rms(c, x, m.out_norm, h.eps);   // h_nextn: what the MTP block reads
    if (inject) {
        // the drafter's context: fc(the target layers' inputs [, h_nextn]) -> norm -> each layer's K / V at the rows'
        // ring cells
        const Drafter& d = *m.df;
        ggml_tensor* f = feats[0];
        for (size_t k = 1; k < feats.size(); ++k) f = ggml_concat(c, f, feats[k], 0);
        if (d.final_norm) f = ggml_concat(c, f, hn, 0);
        ggml_tensor* g = rms(c, ggml_mul_mat(c, d.fc, f), d.enc_norm, d.eps);
        int sec[4] = {d.head_dim / 2, 0, 0, 0};
        for (const DfLayer& dl : d.L) {
            ggml_tensor* k = ggml_reshape_3d(c, ggml_mul_mat(c, dl.wk, g), d.head_dim, d.n_head_kv, n);
            k = rms(c, k, dl.k_norm, d.eps);
            k = ggml_rope_multi(c, k, in.pos, nullptr, d.head_dim, sec, GGML_ROPE_TYPE_MROPE, h.n_ctx_train,
                                d.rope_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_tensor* v = ggml_mul_mat(c, dl.wv, g);
            ggml_build_forward_expand(gf, ggml_set_rows(c, dl.k_ring, ggml_reshape_2d(c, k, d.kv_dim(), n), in.ring_idx));
            ggml_build_forward_expand(gf, ggml_set_rows(c, dl.v_ring, v, in.ring_idx));
        }
    }
    if (m.o.mtp > 0 && !want_ppl)
        ggml_build_forward_expand(gf, ggml_cpy(c, hn, ggml_view_2d(c, m.hbuf, h.n_embd, n, m.hbuf->nb[1], 0)));
    ggml_tensor* rows = m_rows == n ? hn : ggml_get_rows(c, hn, in.out_ids);
    head_outputs(c, gf, b, ggml_mul_mat(c, m.output, rows), m_rows, want_logits, want_ppl);
    if (want_ppl && !m.o.dump_logits.empty()) ggml_set_output(b.logits);
    G.alloc(0, &b);
    return b;
}

// --batch: one step of every slot (N = --batch rows, row i = slot i's next token), attending over the first n_kv
// cells of each slot's own cache; no MTP rows, no drafter context.  Idle slots' rows run too (into their own cells,
// which a new admission overwrites), so the graph has one shape per n_kv.
Built& batch_graph(Model& m, Graphs& G, int n_kv, bool want_logits) {
    const int N = m.o.batch;
    char key[64];
    std::snprintf(key, sizeof key, "b N%d kv%d L%d", N, n_kv, want_logits);
    auto [bp, hit] = G.get(m, key, 4);
    Built& b = *bp;
    if (hit) return b;
    b.ctx = graph_ctx();
    ggml_context* c = b.ctx;
    b.gf = ggml_new_graph_custom(c, GRAPH_NODES, false);
    Inputs& in = b.in;
    in.nseq = N;
    in.tok = ggml_new_tensor_1d(c, GGML_TYPE_I32, N);
    in.pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t) N * 4);
    in.mask = ggml_new_tensor_4d(c, GGML_TYPE_F16, n_kv, 1, 1, N);
    in.kv_idx = ggml_new_tensor_1d(c, GGML_TYPE_I64, N);
    for (ggml_tensor* t : {in.tok, in.pos, in.mask, in.kv_idx}) ggml_set_input(t);
    std::vector<ggml_tensor*> feats;
    ggml_tensor* x = ggml_get_rows(c, m.tok_embd, in.tok);
    x = trunk_layers(m, c, b.gf, in, x, N, n_kv, 1, feats);
    ggml_tensor* hn = rms(c, x, m.out_norm, m.hp.eps);
    head_outputs(c, b.gf, b, ggml_mul_mat(c, m.output, hn), N, want_logits, false);
    G.alloc(4, &b);
    // On a layer split each card's part of the step is synchronized once it has run (an eval callback that asks
    // for no node does just that).  Without it the second card now and then read the first card's output before the
    // copy had landed: single wrong tokens in a slot, Qwen3.8-27B on cards 0 and 1, 2026-11-30.
    if (m.gpu.size() > 1)
        ggml_backend_sched_set_eval_callback(b.sched, [](ggml_tensor*, bool, void*) { return false; }, nullptr);
    return b;
}

// The MTP block over r rows (tokens at pos0.., the last cell for padding rows).  Its h rows are hbuf columns hidx
// (catch-up windows, kind 1: afterwards pending <- hbuf column pidx), or the block's own last h (a draft step, r == 1,
// kind 2).  The head reads row out_ids.  The catch-up graph of a decode round always has the same r (padded), so it
// is built once and replayed.
Built& mtp_graph(Model& m, Graphs& G, int r, int64_t pos0, bool step, int n_img = 0) {
    const Hp& h = m.hp;
    Layer& l = m.L[h.n_layer];
    const int n_kv = pad_kv(pos0 + r, m.o.max_ctx);
    char key[160];
    std::snprintf(key, sizeof key, "m r%d kv%d s%d I%d", r, n_kv, step, n_img);
    const int kind = step ? 2 : 1;
    auto [bp, hit] = G.get(m, key, kind);
    Built& b = *bp;
    if (hit) return b;
    b.ctx = graph_ctx();
    ggml_context* c = b.ctx;
    b.gf = ggml_new_graph_custom(c, GRAPH_NODES, false);
    ggml_cgraph* gf = b.gf;
    Inputs& in = b.in;
    in.tok = ggml_new_tensor_1d(c, GGML_TYPE_I32, r);
    in.pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t) r * 4);
    in.mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv, r);
    in.kv_idx = ggml_new_tensor_1d(c, GGML_TYPE_I64, r);
    in.out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    in.hidx = ggml_new_tensor_1d(c, GGML_TYPE_I32, r);
    in.pidx = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    for (ggml_tensor* t : {in.tok, in.pos, in.mask, in.kv_idx, in.out_ids, in.hidx, in.pidx}) ggml_set_input(t);
    ggml_tensor* e = ggml_get_rows(c, m.tok_embd, in.tok);
    if (n_img > 0) {   // a picture's rows: the block reads them as the trunk did, not the <|image_pad|> embedding
        in.img = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.n_embd, n_img);
        in.img_idx = ggml_new_tensor_1d(c, GGML_TYPE_I64, n_img);
        ggml_set_input(in.img);
        ggml_set_input(in.img_idx);
        e = ggml_set_rows(c, e, in.img, in.img_idx);
    }
    ggml_tensor* hr = step ? m.mtph : ggml_get_rows(c, m.hbuf, in.hidx);
    ggml_tensor* cur = ggml_concat(c, rms(c, e, l.enorm, h.eps), rms(c, hr, l.hnorm, h.eps), 0);
    cur = ggml_mul_mat(c, l.eh_proj, cur);
    ggml_tensor* a = attn_block(m, c, gf, l, rms(c, cur, l.attn_norm, h.eps), in, r, n_kv);
    cur = ggml_add(c, a, cur);
    cur = ggml_add(c, ffn(c, l, rms(c, cur, l.post_norm, h.eps)), cur);
    ggml_tensor* hn = rms(c, cur, l.head_norm ? l.head_norm : m.out_norm, h.eps);
    ggml_tensor* last = r == 1 ? hn : ggml_get_rows(c, hn, in.out_ids);
    ggml_build_forward_expand(gf, ggml_cpy(c, last, m.mtph));
    head_outputs(c, gf, b, ggml_mul_mat(c, m.output, last), 1, false, false);
    if (!step)
        ggml_build_forward_expand(
            gf, ggml_cpy(c, ggml_get_rows(c, m.hbuf, in.pidx),
                         ggml_view_2d(c, m.hbuf, h.n_embd, 1, m.hbuf->nb[1], (size_t) m.pend_col() * m.hbuf->nb[1])));
    G.alloc(kind, &b);
    return b;
}

// DFlash2's two-tap dynamic convolution over the block (one block of B rows): w_t = base[:, t, side] + the row's own
// coefficients (one per group of conv_g channels), out_i = w_0 * x_i + w_1 * x_{i-1} (x_{-1} = 0).
ggml_tensor* df_conv(ggml_context* c, const Drafter& d, ggml_tensor* x, ggml_tensor* dyn, ggml_tensor* base, int side,
                     int B) {
    const int64_t E = x->ne[0], G = E / d.conv_g, K = d.conv_k;
    x = ggml_cont(c, x);
    ggml_tensor* co = ggml_reshape_4d(c, ggml_cont(c, dyn), G, K, 2, B);
    co = ggml_cont(c, ggml_view_3d(c, co, G, K, B, co->nb[1], co->nb[3], side * co->nb[2]));
    co = ggml_repeat_4d(c, ggml_reshape_4d(c, co, 1, G, K, B), d.conv_g, G, K, B);
    ggml_tensor* bs = ggml_reshape_4d(c, ggml_view_1d(c, base, E * K, side * base->nb[2]), d.conv_g, G, K, 1);
    ggml_tensor* w = ggml_add(c, co, bs);   // [conv_g, G, K, B]
    ggml_tensor* out = nullptr;
    for (int t = 0; t < std::min<int64_t>(K, B); ++t) {
        ggml_tensor* vals = x;
        if (t > 0) vals = ggml_pad_ext(c, ggml_view_2d(c, x, E, B - t, x->nb[1], 0), 0, 0, t, 0, 0, 0, 0, 0);
        ggml_tensor* wt = ggml_reshape_2d(c, ggml_cont(c, ggml_view_4d(c, w, d.conv_g, G, 1, B, w->nb[1], w->nb[2],
                                                                       w->nb[3], t * w->nb[2])), E, B);
        ggml_tensor* term = ggml_mul(c, wt, vals);
        out = out ? ggml_add(c, out, term) : term;
    }
    return out;
}

// The DFlash2 block: B rows [anchor, MASK...] at pos0..; outputs the selector's candidates [top_k, B] and the
// transition scores [top_k (successor), top_k (predecessor), B-1] of rows 1..B-1.
Built& df_graph(Model& m, Graphs& G, int B) {
    const Drafter& d = *m.df;
    char key[64];
    std::snprintf(key, sizeof key, "df B%d", B);
    auto [bp, hit] = G.get(m, key, 3);
    Built& b = *bp;
    if (hit) return b;
    b.ctx = graph_ctx();
    ggml_context* c = b.ctx;
    b.gf = ggml_new_graph_custom(c, GRAPH_NODES, false);
    ggml_cgraph* gf = b.gf;
    Inputs& in = b.in;
    in.tok = ggml_new_tensor_1d(c, GGML_TYPE_I32, B);
    in.pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t) B * 4);
    in.mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, d.ring, B);
    in.ring_idx = ggml_new_tensor_1d(c, GGML_TYPE_I64, B);
    in.anchor = ggml_new_tensor_2d(c, GGML_TYPE_I32, d.top_k, 1);
    for (ggml_tensor* t : {in.tok, in.pos, in.mask, in.ring_idx, in.anchor}) ggml_set_input(t);
    int sec[4] = {d.head_dim / 2, 0, 0, 0};
    const int D = d.head_dim;
    const float sq_code = std::sqrt((float) d.sp_code);
    // DSpine's code bridge after a layer (see the Drafter comment); the last layer's pre-bridge state is kept for the
    // lattice: its rows, their rms and their own codes' gate projection
    ggml_tensor *st_raw = nullptr, *st_rms = nullptr, *st_q = nullptr;
    auto bridge = [&](const DfLayer& l, ggml_tensor* x, bool last) -> ggml_tensor* {
        if (B < 2) return x;
        ggml_tensor* rv = ggml_sqrt(c, ggml_scale(c, ggml_sum_rows(c, ggml_sqr(c, x)), 1.0f / d.n_embd));   // [1, B]
        ggml_tensor* codes = ggml_mul_mat(c, l.sp_read, ggml_rms_norm(c, x, d.eps));                       // [code, B]
        codes = ggml_scale(c, ggml_l2_norm(c, codes, d.eps), sq_code);
        ggml_tensor* anc = ggml_scale(c, ggml_get_rows(c, d.sp_codebook, ggml_view_1d(c, in.tok, 1, 0)), sq_code);
        codes = ggml_concat(c, anc, ggml_cont(c, ggml_view_2d(c, codes, d.sp_code, B - 1, codes->nb[1], codes->nb[1])), 1);
        ggml_tensor* q = ggml_mul_mat(c, d.sp_gate, codes);        // [rank, B]
        ggml_tensor* sg = ggml_mul_mat(c, d.sp_pred_gate, codes);
        ggml_tensor* v = ggml_mul_mat(c, d.sp_prev, codes);
        auto rows = [&](ggml_tensor* t, int from) {
            return ggml_cont(c, ggml_view_2d(c, t, t->ne[0], B - 1, t->nb[1], (size_t) from * t->nb[1]));
        };
        // message(t) = sigmoid(Wg c_t + Wp c_(t-1) + b) * (Wv c_(t-1)); none for the first row
        ggml_tensor* gate = ggml_sigmoid(c, ggml_add(c, ggml_add(c, rows(q, 1), rows(sg, 0)), d.sp_gate_b));
        ggml_tensor* delta = ggml_mul_mat(c, l.sp_write, ggml_mul(c, gate, rows(v, 0)));   // [E, B-1]
        delta = ggml_mul(c, ggml_pad_ext(c, delta, 0, 0, 1, 0, 0, 0, 0, 0), rv);
        if (last) { st_raw = x; st_rms = rv; st_q = q; }
        return ggml_add(c, x, delta);
    };
    ggml_tensor* x = ggml_get_rows(c, m.tok_embd, in.tok);
    for (size_t il = 0; il < d.L.size(); ++il) {
        const DfLayer& l = d.L[il];
        ggml_tensor* nn = rms(c, x, l.attn_norm, d.eps);
        ggml_tensor* adyn = nullptr;
        if (l.attn_conv_proj) {
            adyn = ggml_mul_mat(c, l.attn_conv_proj, nn);
            nn = df_conv(c, d, nn, adyn, l.attn_conv_base, 0, B);
        }
        ggml_tensor* q = ggml_reshape_3d(c, ggml_mul_mat(c, l.wq, nn), D, d.n_head, B);
        ggml_tensor* k = ggml_reshape_3d(c, ggml_mul_mat(c, l.wk, nn), D, d.n_head_kv, B);
        ggml_tensor* v = ggml_mul_mat(c, l.wv, nn);
        q = rms(c, q, l.q_norm, d.eps);
        k = rms(c, k, l.k_norm, d.eps);
        q = ggml_rope_multi(c, q, in.pos, nullptr, D, sec, GGML_ROPE_TYPE_MROPE, m.hp.n_ctx_train, d.rope_base, 1.0f,
                            0.0f, 1.0f, 32.0f, 1.0f);
        k = ggml_rope_multi(c, k, in.pos, nullptr, D, sec, GGML_ROPE_TYPE_MROPE, m.hp.n_ctx_train, d.rope_base, 1.0f,
                            0.0f, 1.0f, 32.0f, 1.0f);
        ggml_build_forward_expand(gf, ggml_set_rows(c, l.k_ring, ggml_reshape_2d(c, k, d.kv_dim(), B), in.ring_idx));
        ggml_build_forward_expand(gf, ggml_set_rows(c, l.v_ring, v, in.ring_idx));
        const size_t row = ggml_row_size(GGML_TYPE_F16, d.kv_dim()), hrow = ggml_row_size(GGML_TYPE_F16, D);
        ggml_tensor* kk = ggml_permute(c, ggml_view_3d(c, l.k_ring, D, d.n_head_kv, d.ring, hrow, row, 0), 0, 2, 1, 3);
        ggml_tensor* vv = ggml_permute(c, ggml_view_3d(c, l.v_ring, D, d.n_head_kv, d.ring, hrow, row, 0), 0, 2, 1, 3);
        ggml_tensor* o = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), kk, vv, in.mask,
                                             1.0f / std::sqrt((float) D), 0.0f, 0.0f);
        o = ggml_mul_mat(c, l.wo, ggml_reshape_2d(c, o, D * d.n_head, B));
        if (adyn) o = df_conv(c, d, o, adyn, l.attn_conv_base, 1, B);
        ggml_tensor* fi = ggml_add(c, o, x);
        ggml_tensor* cur = rms(c, fi, l.ffn_norm, d.eps);
        ggml_tensor* fdyn = nullptr;
        if (l.ffn_conv_proj) {
            fdyn = ggml_mul_mat(c, l.ffn_conv_proj, cur);
            cur = df_conv(c, d, cur, fdyn, l.ffn_conv_base, 0, B);
        }
        cur = ggml_mul_mat(c, l.ffn_down, ggml_swiglu_split(c, ggml_mul_mat(c, l.ffn_gate, cur),
                                                           ggml_mul_mat(c, l.ffn_up, cur)));
        if (fdyn) cur = df_conv(c, d, cur, fdyn, l.ffn_conv_base, 1, B);
        x = ggml_add(c, cur, fi);
        if (l.sp_write) x = bridge(l, x, il + 1 == d.L.size());
    }
    ggml_tensor* emb = rms(c, x, d.out_norm, d.eps);
    ggml_tensor* logits = ggml_mul_mat(c, m.output, emb);                      // [V, B]
    const int K = d.top_k, R = d.rank, P = B - 1;
    ggml_tensor* cand = ggml_top_k(c, logits, K);                               // [K, B] i32
    // rows 1..B-1: successors = their own candidates, predecessors = row 1: the anchor; rows 2..: row-1's candidates
    ggml_tensor* succ_ids = ggml_cont(c, ggml_view_2d(c, cand, K, P, cand->nb[1], cand->nb[1]));
    ggml_tensor* pred_ids = P > 1 ? ggml_concat(c, in.anchor, ggml_cont(c, ggml_view_2d(c, cand, K, P - 1, cand->nb[1],
                                                                                      cand->nb[1])), 1)
                                  : in.anchor;
    ggml_tensor* score = nullptr;
    if (d.dspine && st_raw) {
        // the last bridge again, once per exact predecessor candidate; table[k][j] = the head's logit of candidate k
        // after the bridge with predecessor candidate j
        const int Rk = d.sp_rank;
        ggml_tensor* pc = ggml_scale(c, ggml_get_rows(c, d.sp_codebook, ggml_reshape_1d(c, ggml_cont(c, pred_ids), K * P)),
                                     sq_code);                                  // [code, K*P]
        ggml_tensor* gp = ggml_reshape_3d(c, ggml_mul_mat(c, d.sp_pred_gate, pc), Rk, K, P);
        ggml_tensor* pv = ggml_reshape_3d(c, ggml_mul_mat(c, d.sp_prev, pc), Rk, K, P);
        auto rows3 = [&](ggml_tensor* t) {   // rows 1..B-1 as [ne0, 1, P]
            return ggml_reshape_3d(c, ggml_cont(c, ggml_view_2d(c, t, t->ne[0], P, t->nb[1], t->nb[1])), t->ne[0], 1, P);
        };
        ggml_tensor* gate = ggml_sigmoid(c, ggml_add(c, ggml_add(c, gp, rows3(st_q)), d.sp_gate_b));
        ggml_tensor* delta = ggml_mul_mat(c, d.L.back().sp_write, ggml_reshape_2d(c, ggml_mul(c, gate, pv), Rk, K * P));
        delta = ggml_reshape_3d(c, delta, d.n_embd, K, P);
        ggml_tensor* refined = ggml_add(c, ggml_mul(c, delta, rows3(st_rms)), rows3(st_raw));
        refined = rms(c, refined, d.out_norm, d.eps);                          // [E, K(pred), P]
        ggml_tensor* head = ggml_reshape_3d(c, ggml_get_rows(c, m.output, ggml_reshape_1d(c, succ_ids, K * P)),
                                            d.n_embd, K, P);                    // [E, K(succ), P]
        score = ggml_mul_mat(c, head, refined);                                 // [K(succ), K(pred), P]
    } else {
        ggml_tensor* unary = ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, logits, 1, logits->ne[0], B), cand),
                                             K, B);                              // [K, B]
        ggml_tensor* gate = ggml_mul_mat(c, d.sel_hidden, emb);                // [R, B]
        ggml_tensor* succ = ggml_reshape_3d(c, ggml_get_rows(c, d.sel_next, ggml_reshape_1d(c, succ_ids, K * P)), R, K, P);
        ggml_tensor* pred = ggml_reshape_3d(c, ggml_get_rows(c, d.sel_prev, ggml_reshape_1d(c, ggml_cont(c, pred_ids), K * P)),
                                            R, K, P);
        ggml_tensor* g1 = ggml_reshape_3d(c, ggml_cont(c, ggml_view_2d(c, gate, R, P, gate->nb[1], gate->nb[1])), R, 1, P);
        ggml_tensor* cond = ggml_mul(c, pred, g1);                              // [R, K(pred), P]
        score = ggml_mul_mat(c, succ, cond);                                    // [K(succ), K(pred), P]
        ggml_tensor* u1 = ggml_reshape_3d(c, ggml_cont(c, ggml_view_2d(c, unary, K, P, unary->nb[1], unary->nb[1])), K, 1, P);
        score = ggml_add(c, score, u1);
    }
    b.argmax = cand;   // the candidates
    b.probs = score;   // the transition scores
    ggml_set_output(cand);
    ggml_set_output(score);
    ggml_build_forward_expand(gf, cand);
    ggml_build_forward_expand(gf, score);
    G.alloc(3, &b);
    return b;
}

// Rows from n_real on are padding: their K/V go to the context's last cell (never attended: the usable context ends
// before it) and their outputs are not read.
// rp3: each row's M-RoPE position (t, h, w); null: the cache index of the row (text from position 0).
void set_inputs(const Inputs& in, const int32_t* tok, int n, int64_t pos0, int n_kv, int m_rows, int slot = 0,
                int conv_off = CONV_W - 3, int n_real = -1, int64_t scratch = 0, const int32_t* rp3 = nullptr) {
    ggml_backend_tensor_set(in.tok, tok, 0, (size_t) n * 4);
    if (in.slot) {
        const int32_t sl[1] = {slot}, ci[3] = {conv_off, conv_off + 1, conv_off + 2};
        ggml_backend_tensor_set(in.slot, sl, 0, 4);
        if (in.cidx->buffer) ggml_backend_tensor_set(in.cidx, ci, 0, 12);   // not in the graph under --tp
    }
    std::vector<int32_t> pos((size_t) n * 4);
    std::vector<int64_t> idx(n);
    for (int i = 0; i < n; ++i) {
        if (rp3) {
            pos[i] = rp3[3 * i];
            pos[n + i] = rp3[3 * i + 1];
            pos[2 * n + i] = rp3[3 * i + 2];
        } else {
            pos[i] = pos[n + i] = pos[2 * n + i] = (int32_t) (pos0 + i);
        }
        pos[3 * n + i] = 0;
        idx[i] = (n_real >= 0 && i >= n_real) ? scratch : pos0 + i;
    }
    ggml_backend_tensor_set(in.pos, pos.data(), 0, pos.size() * 4);
    ggml_backend_tensor_set(in.kv_idx, idx.data(), 0, idx.size() * 8);
    std::vector<ggml_fp16_t> mask((size_t) n_kv * n);
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
    for (int i = 0; i < n; ++i) {
        const int64_t lim = pos0 + i;
        ggml_fp16_t* row = mask.data() + (size_t) i * n_kv;
        for (int j = 0; j < n_kv; ++j) row[j] = j <= lim ? zero : ninf;
    }
    ggml_backend_tensor_set(in.mask, mask.data(), 0, mask.size() * 2);
    if (in.out_ids->buffer) {   // unused (unallocated) when the head reads every row
        std::vector<int32_t> out(m_rows);
        for (int i = 0; i < m_rows; ++i) out[i] = m_rows == 1 ? n - 1 : i;
        ggml_backend_tensor_set(in.out_ids, out.data(), 0, out.size() * 4);
    }
}

// ---------------------------------------------------------------------------------------------------------------- run
struct Sampling {
    float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    float rep = 1.0f, freq = 0.0f, pres = 0.0f;
    int last_n = 64;
    uint64_t seed = 0;
    int grammar_feed = -1;    // GEN grammar_feed=K: prompt tokens K.. are answer the grammar takes first (a continued answer)
    int grammar_after = -1;   // GEN grammar_after=ID: the grammar starts after this token (</think>)
    std::string grammar;  // GEN grammar=FILE: a GBNF file; every token is then one the grammar allows (Engine::gm)
};

struct Sampler {
    std::mt19937_64 rng{12345};
    std::vector<std::pair<float, int>> cand;
    // Penalised, tempered, truncated sampling over one row of logits (modified in place for the penalties).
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
        const int k = std::clamp(s.top_k, 1, 64);
        cand.clear();
        // top-k by a running threshold: one pass over the row
        float thr = -INFINITY;
        for (int i = 0; i < V; ++i) {
            if (lg[i] <= thr) continue;
            cand.emplace_back(lg[i], i);
            if ((int) cand.size() >= 4 * k) {
                std::nth_element(cand.begin(), cand.begin() + (k - 1), cand.end(),
                                 [](auto& a, auto& b) { return a.first > b.first; });
                cand.resize(k);
                thr = std::min_element(cand.begin(), cand.end())->first;
            }
        }
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        if ((int) cand.size() > k) cand.resize(k);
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

struct Engine {
    Model m;
    Graphs G;                           // the trunk's and the MTP block's graphs, by shape
    Sampler smp;
    // GEN grammar=FILE: the request's grammar (empty: unconstrained) and the vocabulary's bytes (read on first use)
    GrammarVocab gvoc;
    GrammarMask gm;
    std::vector<float> gbuf;
    // y was picked from a row whose logits before the penalties are `clean`: when the grammar does not allow it, the
    // row is masked and picked again (greedy: the best allowed token; sampled: a draw from the allowed ones); then
    // the grammar takes the token.
    // gcut: the grammar started at this token (the end of the thinking) and the window's later rows were not read
    // back: the verify keeps the window up to here.
    bool gcut = false;
    int32_t grammar_fix(int32_t y, const float* clean, int V, bool greedy, const Sampling& s,
                        const std::vector<int32_t>& hist) {
        gcut = false;
        if (gm.wait >= 0) {
            if (y == gm.wait) gm.wait = -1, gcut = true;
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
    std::vector<int32_t> cache;         // the tokens the trunk's state holds (cache cells 0..size-1)
    std::vector<int64_t> ckey;          // what a prompt is matched on: the token id, or an image row's key
    std::vector<int32_t> rp;            // each cached token's M-RoPE position (t, h, w)
    // what each attention KV cell was last written with (the key, as ckey): a checkpoint restores the recurrent state
    // only, so it is taken only while the cells of its tokens still hold them (another prompt read since overwrote
    // them, and the restored conversation then attended to that prompt's rows)
    std::vector<int64_t> kv_key;
    int32_t next_p = 0;                 // the position of the next text token (after a picture: p + max(nx, ny))
    // the request being read: its image rows and, per prompt token, the row it takes (-1: text)
    std::vector<float> img_buf;
    std::vector<int32_t> img_row;
    // M-RoPE positions of cache indices i0..i0+n-1: cached ones as kept, later ones text after next_p
    std::vector<int32_t> rope3(int64_t i0, int n) const {
        std::vector<int32_t> v((size_t) n * 3);
        for (int i = 0; i < n; ++i) {
            const int64_t idx = i0 + i;
            if (idx < (int64_t) cache.size()) std::copy(rp.begin() + idx * 3, rp.begin() + idx * 3 + 3, v.begin() + i * 3);
            else v[i * 3] = v[i * 3 + 1] = v[i * 3 + 2] = next_p + (int32_t) (idx - (int64_t) cache.size());
        }
        return v;
    }
    bool mtp_ok = false;                // the MTP KV and pending row follow `cache`
    int kept_prev = 0;                  // the last trunk window's rows whose MTP pairs are not made yet (hbuf 0..)
    std::atomic<bool>* stop = nullptr;
    int64_t drafts_offered = 0, drafts_accepted = 0;
    int64_t auto_rounds[2] = {0, 0};    // --spec auto: rounds drafted by MTP, by the block drafter
    // --spec auto follows the generated text: inside a ``` block or a <tool_call> the block drafter drafts, elsewhere
    // MTP.  The tokens that hold a backtick (68 of the vocabulary), as their text, and the tool-call markers.
    std::unordered_map<int32_t, std::string> tick_tok;
    int32_t tool_open = -1, tool_close = -1;
    bool in_fence = false, in_tool = false;
    int tick_run = 0;
    void code_scan_init() {
        const int64_t id = gguf_find_key(m.gguf, "tokenizer.ggml.tokens");
        if (id < 0) return;
        const size_t n = gguf_get_arr_n(m.gguf, id);
        for (size_t i = 0; i < n; ++i) {
            const char* t = gguf_get_arr_str(m.gguf, id, i);
            if (std::strchr(t, '`')) tick_tok[(int32_t) i] = t;
            if (!std::strcmp(t, "<tool_call>")) tool_open = (int32_t) i;
            if (!std::strcmp(t, "</tool_call>")) tool_close = (int32_t) i;
        }
    }
    void code_scan(int32_t y) {   // a run of three or more backticks opens or closes a fence
        if (y == tool_open) in_tool = true;
        if (y == tool_close) in_tool = false;
        auto it = tick_tok.find(y);
        if (it == tick_tok.end()) {
            if (tick_run >= 3) in_fence = !in_fence;
            tick_run = 0;
            return;
        }
        for (char ch : it->second) {
            if (ch == '`') { ++tick_run; continue; }
            if (tick_run >= 3) in_fence = !in_fence;
            tick_run = 0;
        }
    }
    bool in_code() const { return in_fence || in_tool || tick_run >= 3; }
    // ALMOND_Q35_PROF=1: time per trunk window size and per MTP call, printed at the end of a request
    bool prof = std::getenv("ALMOND_Q35_PROF") != nullptr;
    std::map<std::string, std::pair<int64_t, double>> pt;
    void prof_add(const std::string& k, Clock::time_point t0) {
        if (!prof) return;
        auto& e = pt[k];
        e.first++;
        e.second += ms_since(t0);
    }
    void prof_print() {
        if (!prof) return;
        for (auto& [k, v] : pt) std::fprintf(stderr, "prof %-10s %6lld x %7.3f ms\n", k.c_str(), (long long) v.first, v.second / v.first);
        pt.clear();
    }

    // Runs the trunk over tok[0..n) at the end of the cache.  m_rows: 1 or n.  Returns argmax rows; logits to `lg`
    // when asked.
    // The prompt's own rows (keys, positions, image rows) come from `rq_*` when it reads a prompt window; generated
    // tokens are text at next_p...
    const int64_t* rq_key = nullptr;
    const int32_t* rq_rp = nullptr;
    const int32_t* rq_img = nullptr;   // per row: the image row index into img_buf, -1 text
    void trunk(const int32_t* tok, int n, int m_rows, int ksnap, std::vector<int32_t>* am, std::vector<float>* lg,
               float* pmax = nullptr) {
        const auto tp = Clock::now();
        const int64_t pos0 = (int64_t) cache.size();
        if (pos0 + n > m.o.max_ctx - 1) die("the context is full (" + std::to_string(m.o.max_ctx) + " tokens)");
        std::vector<int32_t> r3 = rq_rp ? std::vector<int32_t>(rq_rp, rq_rp + 3 * n) : rope3(pos0, n);
        std::vector<int64_t> iidx;
        std::vector<float> irows;
        if (rq_img)
            for (int i = 0; i < n; ++i)
                if (rq_img[i] >= 0) {
                    iidx.push_back(i);
                    irows.insert(irows.end(), img_buf.begin() + (size_t) rq_img[i] * m.hp.n_embd,
                                 img_buf.begin() + (size_t) (rq_img[i] + 1) * m.hp.n_embd);
                }
        Built& b = trunk_graph(m, G, n, pos0, m_rows, ksnap, lg != nullptr, false, (int) iidx.size());
        set_inputs(b.in, tok, n, pos0, pad_kv(pos0 + n, m.o.max_ctx), m_rows, m.ssm_slot, m.conv_off, -1, 0, r3.data());
        if (!iidx.empty()) {
            ggml_backend_tensor_set(b.in.img, irows.data(), 0, irows.size() * 4);
            ggml_backend_tensor_set(b.in.img_idx, iidx.data(), 0, iidx.size() * 8);
        }
        if (b.in.ring_idx) {   // the drafter's context rows go to the ring cells of their positions
            std::vector<int64_t> ri(n);
            for (int i = 0; i < n; ++i) {
                ri[i] = (pos0 + i) % m.df->ring;
                m.df->ring_pos[ri[i]] = pos0 + i;
            }
            ggml_backend_tensor_set(b.in.ring_idx, ri.data(), 0, ri.size() * 8);
        }
        if (ggml_backend_sched_graph_compute(b.sched, b.gf) != GGML_STATUS_SUCCESS) die("the trunk graph failed");
        if (am) {
            am->resize(m_rows);
            ggml_backend_tensor_get(b.argmax, am->data(), 0, (size_t) m_rows * 4);
        }
        if (pmax && b.pmax) ggml_backend_tensor_get(b.pmax, pmax, 0, 4);
        if (lg) {
            lg->resize((size_t) m_rows * m.hp.n_vocab);
            ggml_backend_tensor_get(b.logits, lg->data(), 0, lg->size() * 4);
        }
        prof_add("trunk" + std::to_string(n), tp);
        if (kv_key.size() < (size_t) (pos0 + n)) kv_key.resize((size_t) (pos0 + n), -1);
        for (int i = 0; i < n; ++i) kv_key[(size_t) (pos0 + i)] = rq_key ? rq_key[i] : tok[i];
        cache.insert(cache.end(), tok, tok + n);
        rp.insert(rp.end(), r3.begin(), r3.end());
        if (rq_key) ckey.insert(ckey.end(), rq_key, rq_key + n);
        else {
            ckey.insert(ckey.end(), tok, tok + n);
            next_p = r3[3 * (n - 1)] + 1;   // generated text: the next position follows the last
        }
        // a full window kept: the state is the newest snapshot and the conv window's tail
        m.ssm_slot = 0;
        m.conv_off = CONV_W - 3;
    }

    // After a verify window of n tokens of which `keep` stay: roll the recurrent state back and drop the rest.
    void keep_window(int n, int keep) {
        cache.resize(cache.size() - (n - keep));
        ckey.resize(cache.size());
        rp.resize(cache.size() * 3);
        next_p -= n - keep;
        m.ssm_slot = n - keep;
        m.conv_off = CONV_W - (n + 3) + keep;
        if (m.o.tp && m.conv_off != CONV_W - 3) conv_realign();
    }

    // --tp: the conv window's offset is part of the trunk's graph, so after a verify that dropped tokens its 3 live
    // columns are copied back to the window's end (one small cached graph per offset) and the trunk keeps one graph.
    std::map<int, std::unique_ptr<Built>> realign;
    void conv_realign() {
        const int off = m.conv_off;
        auto& slot = realign[off];
        if (!slot) {
            slot = std::make_unique<Built>();
            Built& b = *slot;
            b.tp = true;
            b.ctx = graph_ctx();
            b.gf = ggml_new_graph_custom(b.ctx, GRAPH_NODES, false);
            for (Layer& l : m.L) {
                if (!l.conv) continue;
                const int64_t C = l.conv->ne[1];
                ggml_tensor* src = ggml_cont(b.ctx, ggml_view_2d(b.ctx, l.conv, 3, C, l.conv->nb[1], (size_t) off * 4));
                ggml_build_forward_expand(
                    b.gf, ggml_cpy(b.ctx, src, ggml_view_2d(b.ctx, l.conv, 3, C, l.conv->nb[1], (size_t) (CONV_W - 3) * 4)));
            }
            b.sched = ggml_backend_sched_new(m.bk.data(), nullptr, (int) m.bk.size(), GRAPH_NODES, false, false);
            b.own_sched = true;
            ggml_backend_meta_set_view_owner(&b);
            const bool ok = ggml_backend_sched_alloc_graph(b.sched, b.gf);
            ggml_backend_meta_set_view_owner(nullptr);
            if (!ok) die("cannot allocate the conv realign graph");
        }
        if (ggml_backend_sched_graph_compute(slot->sched, slot->gf) != GGML_STATUS_SUCCESS) die("the conv realign failed");
        m.conv_off = CONV_W - 3;
    }

    // The MTP block over r rows (see mtp_graph); returns its draft (argmax) and the draft's probability.
    // An MTP catch-up window: k pairs (tok[i], hbuf column hcols[i]) at pos0.., padded to R rows; pending <- hbuf
    // column pcol.  Returns the draft after the last pair (argmax) and its probability.
    int mtp_catch(const int32_t* tok, int k, int64_t pos0, const std::vector<int32_t>& hcols, int pcol, int R,
                  float* p, const int32_t* img = nullptr) {   // img: per row, its image row in img_buf (-1 text)
        const auto tp = Clock::now();
        std::vector<int64_t> iidx;
        std::vector<float> irows;
        if (img)
            for (int i = 0; i < k; ++i)
                if (img[i] >= 0) {
                    iidx.push_back(i);
                    irows.insert(irows.end(), img_buf.begin() + (size_t) img[i] * m.hp.n_embd,
                                 img_buf.begin() + (size_t) (img[i] + 1) * m.hp.n_embd);
                }
        Built& b = mtp_graph(m, G, R, pos0, false, (int) iidx.size());
        if (!iidx.empty()) {
            ggml_backend_tensor_set(b.in.img, irows.data(), 0, irows.size() * 4);
            ggml_backend_tensor_set(b.in.img_idx, iidx.data(), 0, iidx.size() * 8);
        }
        std::vector<int32_t> t(R, 0), hc(R, hcols.empty() ? 0 : hcols[0]);
        std::copy(tok, tok + k, t.begin());
        std::copy(hcols.begin(), hcols.end(), hc.begin());
        const std::vector<int32_t> r3 = rope3(pos0, R);
        set_inputs(b.in, t.data(), R, pos0, pad_kv(pos0 + R, m.o.max_ctx), 1, 0, CONV_W - 3, k, m.o.max_ctx - 1,
                   r3.data());
        const int32_t out[1] = {k - 1}, pc[1] = {pcol};
        if (b.in.out_ids->buffer) ggml_backend_tensor_set(b.in.out_ids, out, 0, 4);
        ggml_backend_tensor_set(b.in.hidx, hc.data(), 0, (size_t) R * 4);
        ggml_backend_tensor_set(b.in.pidx, pc, 0, 4);
        if (ggml_backend_sched_graph_compute(b.sched, b.gf) != GGML_STATUS_SUCCESS) die("the MTP graph failed");
        int32_t a = 0;
        ggml_backend_tensor_get(b.argmax, &a, 0, 4);
        if (p) ggml_backend_tensor_get(b.pmax, p, 0, 4);
        prof_add("mtpc" + std::to_string(R), tp);
        return a;
    }
    // A draft step: (tok, the block's own last h) at pos.
    int mtp_step(int32_t tok, int64_t pos, float* p) {
        const auto tp = Clock::now();
        Built& b = mtp_graph(m, G, 1, pos, true);
        const std::vector<int32_t> r3 = rope3(pos, 1);
        set_inputs(b.in, &tok, 1, pos, pad_kv(pos + 1, m.o.max_ctx), 1, 0, CONV_W - 3, -1, 0, r3.data());
        if (ggml_backend_sched_graph_compute(b.sched, b.gf) != GGML_STATUS_SUCCESS) die("the MTP graph failed");
        int32_t a = 0;
        ggml_backend_tensor_get(b.argmax, &a, 0, 4);
        if (p) ggml_backend_tensor_get(b.pmax, p, 0, 4);
        prof_add("mtps", tp);
        return a;
    }
    std::vector<int32_t> cols(int first_pending, int from, int count) {   // [P?] from, from+1, ...
        std::vector<int32_t> v;
        if (first_pending) v.push_back(m.pend_col());
        for (int i = 0; i < count; ++i) v.push_back(from + i);
        return v;
    }

    // A DFlash2 block at pos L: [t, MASK x n] -> up to n drafts, walked through the selector's lattice (greedy).
    void df_draft(int32_t t, int64_t L, std::vector<int32_t>& out) {
        const auto tp = Clock::now();
        Drafter& d = *m.df;
        const int B = m.o.dflash_n + 1, K = d.top_k;
        Built& b = df_graph(m, G, B);
        std::vector<int32_t> tok(B, d.mask_id), pos((size_t) B * 4), anc(K, t);
        std::vector<int64_t> ri(B);
        tok[0] = t;
        for (int i = 0; i < B; ++i) {
            pos[i] = pos[B + i] = pos[2 * B + i] = next_p + i;
            pos[3 * B + i] = 0;
            ri[i] = (L + i) % d.ring;
            d.ring_pos[ri[i]] = L + i;
        }
        std::vector<ggml_fp16_t> mask((size_t) d.ring * B);
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
        for (int i = 0; i < B; ++i) {
            const int64_t q = L + i;
            ggml_fp16_t* row = mask.data() + (size_t) i * d.ring;
            for (int cidx = 0; cidx < d.ring; ++cidx) {
                const int64_t p = d.ring_pos[cidx];
                // DFlash2: non-causal in the block; DSpine: causal
                row[cidx] = (p >= 0 && p <= (d.causal ? q : L + B - 1) && q - p < d.swa) ? zero : ninf;
            }
        }
        ggml_backend_tensor_set(b.in.tok, tok.data(), 0, tok.size() * 4);
        ggml_backend_tensor_set(b.in.pos, pos.data(), 0, pos.size() * 4);
        ggml_backend_tensor_set(b.in.ring_idx, ri.data(), 0, ri.size() * 8);
        ggml_backend_tensor_set(b.in.anchor, anc.data(), 0, anc.size() * 4);
        ggml_backend_tensor_set(b.in.mask, mask.data(), 0, mask.size() * 2);
        if (ggml_backend_sched_graph_compute(b.sched, b.gf) != GGML_STATUS_SUCCESS) die("the DFlash2 graph failed");
        std::vector<int32_t> cand((size_t) K * B);
        std::vector<float> score((size_t) K * K * (B - 1));
        ggml_backend_tensor_get(b.argmax, cand.data(), 0, cand.size() * 4);
        ggml_backend_tensor_get(b.probs, score.data(), 0, score.size() * 4);
        out.clear();
        int pred = 0;
        for (int i = 1; i < B; ++i) {
            const float* sc = score.data() + (size_t) (i - 1) * K * K + (size_t) pred * K;
            pred = (int) (std::max_element(sc, sc + K) - sc);
            out.push_back(cand[(size_t) i * K + pred]);
        }
        prof_add("dflash", tp);
    }

    // ---- Conversations on disk: SAVE <path> / RESTORE <path> between requests (serve_qwen.py's conversation_dir).
    // The file holds what the engine holds for the conversation: its tokens, match keys, M-RoPE positions and next
    // position, each DeltaNet layer's live SSM state and conv rows, the KV rows of every attention layer (the MTP
    // block's too) up to its length, the MTP rows not paired yet, and the DFlash2 ring.  Written to <path>.tmp, then
    // renamed; a restore checks the header and the file's size before it touches the device.
    static constexpr uint32_t kSessMagic = 0x53353351;   // "Q35S"
    struct SessHead {
        uint32_t magic, version;
        int32_t n_layer, n_embd, n_vocab, kv_type, mtp, df_layers, conv_ch, kv_dim;
        int64_t ssm_d, len, next_p, kept_prev, mtp_ok;
    };
    std::string sess_err;
    uint64_t sess_bytes(const SessHead& h) const {
        uint64_t n = sizeof(SessHead) + (uint64_t) h.len * (4 + 8 + 12);
        for (const Layer& l : m.L) {
            if (l.conv) n += (uint64_t) h.ssm_d * 4 + (uint64_t) 3 * h.conv_ch * 4;
            if (l.k_cache) n += 2 * (uint64_t) h.len * l.k_cache->nb[1];
        }
        n += (uint64_t) (h.kept_prev + 1) * h.n_embd * 4;
        if (m.df) n += (uint64_t) m.df->ring * 8 + (uint64_t) m.df->L.size() * 2 * m.df->ring * m.df->kv_dim() * 2;
        return n;
    }
    SessHead sess_head() const {
        SessHead h{};
        h.magic = kSessMagic;
        h.version = 1;
        h.n_layer = m.hp.n_layer;
        h.n_embd = m.hp.n_embd;
        h.n_vocab = m.hp.n_vocab;
        h.kv_type = (int32_t) m.o.kv_type;
        h.mtp = m.o.mtp > 0;
        h.df_layers = m.df ? (int32_t) m.df->L.size() : 0;
        h.conv_ch = m.hp.conv_ch();
        h.kv_dim = m.hp.kv_dim();
        h.ssm_d = m.hp.ssm_d();
        h.len = (int64_t) cache.size();
        h.next_p = next_p;
        h.kept_prev = kept_prev;
        h.mtp_ok = mtp_ok;
        return h;
    }
    // moves `bytes` between a device tensor (from byte `off`) and the file through a 16 MiB stage
    bool sess_io(FILE* f, ggml_tensor* t, size_t off, size_t bytes, bool save, uint64_t& done, uint64_t total) {
        static std::vector<uint8_t> stage(16u << 20);
        // --tp: a split tensor is read and written in whole rows, so the chunks are whole rows
        const size_t chunk = m.o.tp ? std::max<size_t>(1, stage.size() / t->nb[1]) * t->nb[1] : stage.size();
        if (stage.size() < chunk) stage.resize(chunk);
        for (size_t at = 0; at < bytes;) {
            const size_t n = std::min(chunk, bytes - at);
            if (save) {
                ggml_backend_tensor_get(t, stage.data(), off + at, n);
                if (std::fwrite(stage.data(), 1, n, f) != n) return false;
            } else {
                if (std::fread(stage.data(), 1, n, f) != n) return false;
                ggml_backend_tensor_set(t, stage.data(), off + at, n);
            }
            at += n;
            done += n;
            std::printf("SESSION %llu %llu\n", (unsigned long long) done, (unsigned long long) total);
            std::fflush(stdout);
        }
        return true;
    }
    bool sess_host(FILE* f, void* p, size_t bytes, bool save, uint64_t& done) {
        const bool ok = save ? std::fwrite(p, 1, bytes, f) == bytes : std::fread(p, 1, bytes, f) == bytes;
        done += bytes;
        return ok;
    }
    // the body after the header, both ways (the state goes to / comes from the live slot and conv rows)
    bool sess_body(FILE* f, const SessHead& h, bool save, uint64_t total) {
        uint64_t done = sizeof(SessHead);
        const size_t L = (size_t) h.len;
        if (!save) {
            cache.resize(L);
            ckey.resize(L);
            rp.resize(L * 3);
        }
        if (!sess_host(f, cache.data(), L * 4, save, done) || !sess_host(f, ckey.data(), L * 8, save, done) ||
            !sess_host(f, rp.data(), L * 12, save, done))
            return false;
        const int C = h.conv_ch;
        const int slot = save ? m.ssm_slot : 0, coff = save ? m.conv_off : CONV_W - 3;
        for (Layer& l : m.L) {
            if (l.conv) {
                if (!sess_io(f, l.ssm, (size_t) slot * h.ssm_d * 4, (size_t) h.ssm_d * 4, save, done, total))
                    return false;
                if (m.o.tp) {   // the window's 3 columns through the host, in the same [3][C] layout
                    std::vector<float> w((size_t) 3 * C);
                    if (save) conv3(l, coff, w.data(), false);
                    if (!sess_host(f, w.data(), w.size() * 4, save, done)) return false;
                    if (!save) conv3(l, coff, w.data(), true);
                } else if (!sess_io(f, l.conv, (size_t) coff * C * 4, (size_t) 3 * C * 4, save, done, total))
                    return false;
            }
            if (l.k_cache) {
                if (!sess_io(f, l.k_cache, 0, L * l.k_cache->nb[1], save, done, total) ||
                    !sess_io(f, l.v_cache, 0, L * l.v_cache->nb[1], save, done, total))
                    return false;
            }
        }
        for (int64_t c = 0; c < h.kept_prev; ++c)
            if (!sess_io(f, m.hbuf, (size_t) c * m.hbuf->nb[1], (size_t) h.n_embd * 4, save, done, total)) return false;
        if (!sess_io(f, m.hbuf, (size_t) m.pend_col() * m.hbuf->nb[1], (size_t) h.n_embd * 4, save, done, total))
            return false;
        if (m.df) {
            if (!sess_host(f, m.df->ring_pos.data(), (size_t) m.df->ring * 8, save, done)) return false;
            for (DfLayer& l : m.df->L)
                if (!sess_io(f, l.k_ring, 0, ggml_nbytes(l.k_ring), save, done, total) ||
                    !sess_io(f, l.v_ring, 0, ggml_nbytes(l.v_ring), save, done, total))
                    return false;
        }
        return true;
    }
    // -> the answer line (SAVED / RESTORED <tokens> <bytes> <ms>, or SERR <kind> <published> <reason>)
    std::string session(bool save, const std::string& path) {
        const auto t0 = Clock::now();
        char buf[512];
        auto serr = [&](const char* kind, const std::string& why) {
            std::snprintf(buf, sizeof buf, "SERR %s 0 %s", kind, why.c_str());
            return std::string(buf);
        };
        if (path.empty()) return serr("invalid", "no path");
        if (save) {
            const SessHead h = sess_head();
            const uint64_t total = sess_bytes(h);
            const std::string tmp = path + ".tmp";
            FILE* f = std::fopen(tmp.c_str(), "wb");
            if (!f) return serr("storage", "cannot write " + tmp);
            bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 && sess_body(f, h, true, total);
            ok = (std::fflush(f) == 0) && ok;
            ok = (std::fclose(f) == 0) && ok;
            if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
                std::remove(tmp.c_str());
                return serr("io", "writing " + path + " failed");
            }
            std::snprintf(buf, sizeof buf, "SAVED %lld %llu %.1f", (long long) h.len, (unsigned long long) total,
                          ms_since(t0));
            return buf;
        }
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return serr("invalid", "cannot open " + path);
        SessHead h{};
        const SessHead me = sess_head();
        if (std::fread(&h, sizeof h, 1, f) != 1 || h.magic != kSessMagic || h.version != 1 || h.n_layer != me.n_layer ||
            h.n_embd != me.n_embd || h.n_vocab != me.n_vocab || h.kv_type != me.kv_type || h.mtp != me.mtp ||
            h.df_layers != me.df_layers || h.conv_ch != me.conv_ch || h.kv_dim != me.kv_dim || h.ssm_d != me.ssm_d) {
            std::fclose(f);
            return serr("invalid", path + " was saved by another model or configuration");
        }
        if (h.len <= 0 || h.len + KSNAP + 1 >= m.o.max_ctx) {
            std::fclose(f);
            return serr("invalid", path + " holds more tokens than this context");
        }
        const uint64_t total = sess_bytes(h);
        std::fseek(f, 0, SEEK_END);
        const long size = std::ftell(f);
        std::fseek(f, sizeof h, SEEK_SET);
        if (size < 0 || (uint64_t) size != total) {
            std::fclose(f);
            return serr("invalid", path + " is not the size its header says");
        }
        const bool ok = sess_body(f, h, false, total);
        std::fclose(f);
        kv_key.clear();
        if (!ok) {   // the device state is partly written: start from nothing rather than from half a conversation
            clear();
            return serr("io", "reading " + path + " failed; the conversation was dropped");
        }
        m.ssm_slot = 0;
        m.conv_off = CONV_W - 3;
        kv_key = ckey;
        next_p = (int32_t) h.next_p;
        kept_prev = (int) h.kept_prev;
        mtp_ok = h.mtp_ok != 0;
        std::snprintf(buf, sizeof buf, "RESTORED %lld %llu %.1f", (long long) h.len, (unsigned long long) total,
                      ms_since(t0));
        return buf;
    }

    // Reset to an empty sequence.
    void clear() {
        cache.clear();
        ckey.clear();
        rp.clear();
        next_p = 0;
        mtp_ok = false;
        kept_prev = 0;
        if (m.df) std::fill(m.df->ring_pos.begin(), m.df->ring_pos.end(), -1);
        m.conv_off = CONV_W - 3;
        m.ssm_slot = 0;
        for (Layer& l : m.L)
            if (l.conv) {
                ggml_backend_tensor_memset(l.conv, 0, 0, ggml_nbytes(l.conv));
                ggml_backend_tensor_memset(l.ssm, 0, 0, ggml_nbytes(l.ssm));
            }
    }

    // Reads the prompt (from where the cache stops matching), in ubatch windows; the MTP block reads its pairs.
    // Returns the last row's logits (or argmax when greedy).
    struct PromptOut {
        int64_t reused = 0;
        double ms = 0;
    };
    // Checkpoints of the recurrent state in host RAM: the DeltaNet layers' SSM state and conv rows and the MTP
    // block's pending row after a prefix of a prompt.  Everything else the engine keeps (the KV caches, the MTP
    // block's KV, the DFlash2 ring) is indexed by position, so it is still right for any prefix of what was read.  A
    // chat client resends the conversation with the last answer rendered again (its thinking dropped), so the new
    // prompt leaves the cached tokens inside the last assistant turn: the checkpoint in front of the prompt's last
    // <|im_start|> is the point the next turn shares.
    struct Ckpt {
        std::vector<int32_t> tok, rp;
        std::vector<int64_t> key;
        int32_t next_p = 0;
        std::vector<float> ssm, conv, pend;
        uint64_t used = 0;
        bool pin = false;   // in front of the first answer to a user's message (see save_ck)
        bool shared = false;   // --shared-prefix: the end of a system prompt other requests start with
    };
    static constexpr size_t kCkMax = 4;   // ~150 MB each
    static constexpr size_t kPinMax = 2;  // pinned ones among them (two conversations)
    static constexpr size_t kShMax = 2;   // --shared-prefix: shared system prompts kept (on top of kCkMax)
    static constexpr int32_t kImStart = 248045, kUser = 846, kAssistant = 74455, kToolResponse = 248066;
    std::vector<Ckpt> cks;
    uint64_t ck_tick = 0;
    // after a trunk window (state in slot 0, the conv window's tail) and its MTP pairs
    // pin: n is in front of the answer to a user's message (not a tool result).  The template keeps the thinking of
    // the assistant turns after it while tool calls go on, and drops it all when the next user message comes: that
    // prompt shares only up to here, after any number of tool rounds, so this one is evicted after the others.
    void save_ck(size_t n, int32_t np, bool pin, bool shared = false) {   // the first n cached tokens; np: the next
                                                                           // text position after them
        for (Ckpt& c : cks)
            if (c.key.size() == n && std::equal(c.key.begin(), c.key.end(), ckey.begin())) {
                c.used = ++ck_tick;
                c.pin = c.pin || pin;
                c.shared = c.shared || shared;
                return;
            }
        const auto tp = Clock::now();
        const int C = m.hp.conv_ch();
        const size_t D = (size_t) m.hp.ssm_d();
        Ckpt* c;
        // --shared-prefix: kShMax more places, for the shared ones; a shared checkpoint is evicted after the others
        const size_t cap = kCkMax + (m.o.shared_prefix > 0 ? kShMax : 0);
        if (shared) {   // at most kShMax shared: the least recently used other one becomes an ordinary checkpoint
            Ckpt* old = nullptr;
            size_t ns = 0;
            for (Ckpt& o : cks)
                if (o.shared) {
                    ++ns;
                    if (!old || o.used < old->used) old = &o;
                }
            if (ns >= kShMax) old->shared = false;
        }
        if (cks.size() < cap) c = &cks.emplace_back();
        else c = &*std::min_element(cks.begin(), cks.end(), [](const Ckpt& a, const Ckpt& b) {
            // the ordinary first, then the pinned, then the shared; among them the least recently used
            const int ra = a.shared ? 2 : a.pin, rb = b.shared ? 2 : b.pin;
            return ra != rb ? ra < rb : a.used < b.used;
        });
        if (pin) {   // at most kPinMax pinned: the oldest other one becomes an ordinary checkpoint
            Ckpt* old = nullptr;
            size_t np_ = 0;
            for (Ckpt& o : cks)
                if (&o != c && o.pin) {
                    ++np_;
                    if (!old || o.used < old->used) old = &o;
                }
            if (np_ >= kPinMax) old->pin = false;
        }
        c->pin = pin;
        c->shared = shared;
        c->tok.assign(cache.begin(), cache.begin() + n);
        c->key.assign(ckey.begin(), ckey.begin() + n);
        c->rp.assign(rp.begin(), rp.begin() + n * 3);
        c->next_p = np;
        c->used = ++ck_tick;
        int nl = 0;
        for (Layer& l : m.L) nl += l.conv ? 1 : 0;
        c->ssm.resize(D * nl);
        c->conv.resize((size_t) 3 * C * nl);
        int i = 0;
        for (Layer& l : m.L) {
            if (!l.conv) continue;
            ggml_backend_tensor_get(l.ssm, c->ssm.data() + D * i, 0, D * 4);
            conv3(l, CONV_W - 3, c->conv.data() + (size_t) 3 * C * i, false);
            ++i;
        }
        c->pend.clear();
        if (m.o.mtp > 0) {
            c->pend.resize(m.hp.n_embd);
            ggml_backend_tensor_get(m.hbuf, c->pend.data(), (size_t) m.pend_col() * m.hbuf->nb[1], (size_t) m.hp.n_embd * 4);
        }
        prof_add("ckpt_save", tp);
    }
    // The 3 window columns from off, as [3][C] (channel-inner), out of (set false) or into (set true) a DeltaNet
    // layer's conv window.  Under --tp the window is [CONV_W, C] and split: the whole of it goes through the host.
    void conv3(Layer& l, int off, float* buf, bool set) {
        const int C = m.hp.conv_ch();
        if (!m.o.tp) {
            if (set) ggml_backend_tensor_set(l.conv, buf, (size_t) off * C * 4, (size_t) 3 * C * 4);
            else ggml_backend_tensor_get(l.conv, buf, (size_t) off * C * 4, (size_t) 3 * C * 4);
            return;
        }
        std::vector<float> w((size_t) CONV_W * C);
        ggml_backend_tensor_get(l.conv, w.data(), 0, w.size() * 4);
        for (int r = 0; r < 3; ++r)
            for (int i = 0; i < C; ++i) {
                float& x = w[(size_t) i * CONV_W + off + r];
                if (set) x = buf[(size_t) r * C + i];
                else buf[(size_t) r * C + i] = x;
            }
        if (set) ggml_backend_tensor_set(l.conv, w.data(), 0, w.size() * 4);
    }
    void restore_ck(Ckpt& c) {
        const int C = m.hp.conv_ch();
        const size_t D = (size_t) m.hp.ssm_d();
        int i = 0;
        for (Layer& l : m.L) {
            if (!l.conv) continue;
            ggml_backend_tensor_set(l.ssm, c.ssm.data() + D * i, 0, D * 4);
            conv3(l, CONV_W - 3, c.conv.data() + (size_t) 3 * C * i, true);
            ++i;
        }
        if (!c.pend.empty())
            ggml_backend_tensor_set(m.hbuf, c.pend.data(), (size_t) m.pend_col() * m.hbuf->nb[1], (size_t) m.hp.n_embd * 4);
        m.ssm_slot = 0;
        m.conv_off = CONV_W - 3;
        cache = c.tok;
        ckey = c.key;
        rp = c.rp;
        next_p = c.next_p;
        mtp_ok = m.o.mtp > 0 && !c.pend.empty();
        kept_prev = 0;
        c.used = ++ck_tick;
    }

    // A prompt: its token ids, what each is matched on (the id, or an image row's key), each one's M-RoPE position,
    // the next text position after it, and per token the image row it takes (-1: text; rows in img_buf).
    struct Req {
        std::vector<int32_t> ids, rp, img_row;
        std::vector<int64_t> key;
        int32_t next_p = 0;
        void text(const std::vector<int32_t>& t) {
            ids = t;
            key.assign(t.begin(), t.end());
            rp.resize(t.size() * 3);
            for (size_t i = 0; i < t.size(); ++i) rp[i * 3] = rp[i * 3 + 1] = rp[i * 3 + 2] = (int32_t) i;
            img_row.assign(t.size(), -1);
            next_p = (int32_t) t.size();
        }
    };
    PromptOut prompt(const std::vector<int32_t>& ids_in, bool greedy, std::vector<float>& last_logits, int32_t& last_am,
                     bool report, const Req* rq = nullptr) {
        Req text_rq;
        if (!rq) {
            text_rq.text(ids_in);
            rq = &text_rq;
        }
        const std::vector<int32_t>& ids = rq->ids;
        const std::vector<int64_t>& keys = rq->key;
        PromptOut po;
        const auto t0 = Clock::now();
        // reuse: the cache when it is a prefix of the prompt, or the longest checkpoint that is (the recurrent state
        // cannot go back by itself)
        size_t common = 0;
        if (cache.size() < ids.size() && std::equal(ckey.begin(), ckey.end(), keys.begin())) common = cache.size();
        Ckpt* best = nullptr;
        for (Ckpt& c : cks)
            if (c.key.size() > common && c.key.size() < ids.size() && std::equal(c.key.begin(), c.key.end(), keys.begin()) &&
                c.key.size() <= kv_key.size() && std::equal(c.key.begin(), c.key.end(), kv_key.begin()) &&
                (!best || c.key.size() > best->key.size()))
                best = &c;
        if (best) {
            restore_ck(*best);
            common = cache.size();
        } else if (common == 0 && !cache.empty()) {
            clear();
        }
        po.reused = (int64_t) common;
        // where this prompt's checkpoint goes: in front of its last <|im_start|> (the turn the next request renders
        // again), when that is past what is reused
        size_t ck_at = 0;
        for (size_t i = ids.size(); i-- > common + 1;)
            if (ids[i] == kImStart) { ck_at = i; break; }
        // pinned when ck_at opens the assistant turn and the turn before it is a user's message, not a tool result
        bool ck_pin = false;
        if (ck_at > 0 && ck_at + 1 < ids.size() && ids[ck_at + 1] == kAssistant)
            for (size_t j = ck_at; j-- > 0;)
                if (ids[j] == kImStart) {
                    ck_pin = j + 3 < ck_at && ids[j + 1] == kUser && ids[j + 3] != kToolResponse;
                    break;
                }
        // --shared-prefix: a checkpoint in front of the second <|im_start|> (the end of the first turn: the system
        // prompt that a batch's requests, a subagent's calls or a client's conversations repeat), when it is long enough
        // and past what is reused
        size_t sp_at = 0;
        if (m.o.shared_prefix > 0 && !ids.empty() && ids[0] == kImStart)
            for (size_t i = 1; i < ids.size(); ++i)
                if (ids[i] == kImStart) {
                    if (i >= (size_t) m.o.shared_prefix && i > common && i + 1 < ids.size() && i != ck_at) sp_at = i;
                    break;
                }
        size_t at = cache.size();
        const bool use_mtp = m.o.mtp > 0;
        if (use_mtp && at > 0 && mtp_ok && kept_prev > 0) {
            // the last generation's kept rows: their pairs first (the trunk window below overwrites hbuf)
            mtp_catch(cache.data() + at - kept_prev, kept_prev, (int64_t) at - kept_prev, cols(1, 0, kept_prev - 1),
                      kept_prev - 1, kept_prev, nullptr);
        }
        kept_prev = 0;
        const int64_t total = (int64_t) ids.size();
        while (at < ids.size()) {
            // the window shrinks with the depth: its mask and attention scratch grow with rows x context, and past
            // 64K a 1024-row window of the MTP block alone wanted 0.8-1.2 GiB more than one card had left at 256K
            const int64_t depth = pad_kv((int64_t) at + m.o.ubatch, m.o.max_ctx);
            int win = m.o.ubatch;
            if (depth > 65536) win = std::max(256, (int) ((int64_t) m.o.ubatch * 65536 / depth) / 256 * 256);
            int n = (int) std::min<size_t>(win, ids.size() - at);
            if (ck_at > at && ck_at < at + n) n = (int) (ck_at - at);   // a window ends at the checkpoint
            if (sp_at > at && sp_at < at + n) n = (int) (sp_at - at);   // and at the shared prefix's
            const bool lastw = at + n == ids.size();
            std::vector<int32_t> am;
            rq_key = keys.data() + at;
            rq_rp = rq->rp.data() + at * 3;
            rq_img = rq->img_row.data() + at;
            trunk(ids.data() + at, n, 1, 1, lastw ? &am : nullptr, lastw && !greedy ? &last_logits : nullptr);
            rq_key = nullptr;
            rq_rp = nullptr;
            rq_img = nullptr;
            next_p = at + n < ids.size() ? rq->rp[(at + n) * 3] : rq->next_p;
            if (lastw) last_am = am[0];
            if (use_mtp) {
                // pairs (h_{p-1}, x_p) at position p for the window's tokens; the first window skips x_0
                if (at == 0) {
                    if (n > 1)
                        mtp_catch(ids.data() + 1, n - 1, 1, cols(0, 0, n - 1), n - 1, n - 1, nullptr,
                                  rq->img_row.data() + 1);
                    else {
                        // a one-token prompt: pending <- h_0 through a 1-row pass that writes nothing useful
                        mtp_catch(ids.data(), 1, 0, cols(0, 0, 1), 0, 1, nullptr);
                    }
                } else if (mtp_ok) {
                    mtp_catch(ids.data() + at, n, (int64_t) at, cols(1, 0, n - 1), n - 1, n, nullptr,
                              rq->img_row.data() + at);
                }
                mtp_ok = true;
            }
            at += n;
            if (at == ck_at || at == ids.size()) save_ck(at, next_p, at == ck_at && ck_pin);
            else if (at == sp_at) save_ck(at, next_p, false, true);
            if (report) {
                const double ms = ms_since(t0);
                std::printf("PP %lld %lld %.0f %.1f\n", (long long) at, (long long) total, ms,
                            (at - common) / std::max(1e-3, ms / 1000));
                std::fflush(stdout);
            }
            if (stop && stop->load()) break;
        }
        po.ms = ms_since(t0);
        return po;
    }

    // --batch N: the request slots.  A slot is admitted after its prompt was read on the trunk's own state (BGEN:
    // the prompt and its first token as a GEN 1), which is then copied into the slot; from there every step feeds
    // each active slot's next token in one graph (batch_graph), without drafts.
    struct Slot {
        bool active = false, stop = false;
        int64_t len = 0;                 // the cells the slot's cache holds
        int32_t pos = 0;                 // the position of the token fed next
        int32_t t = 0;                   // the token fed next (produced, not in the cache yet)
        int64_t produced = 0, max_new = 0;
        bool greedy = true;
        Sampling s;
        Sampler smp;
        std::vector<int32_t> hist;
        Clock::time_point t0;
    };
    std::vector<Slot> slots;
    bool slots_busy() const {
        for (const Slot& x : slots)
            if (x.active) return true;
        return false;
    }
    // the trunk's state after the prompt just read (cells 0..cache.size()-1, the live conv rows and SSM state) into
    // slot b
    void copy_to_slot(int b) {
        const Hp& h = m.hp;
        const int64_t len = (int64_t) cache.size();
        Built cp;
        cp.ctx = graph_ctx();
        cp.gf = ggml_new_graph_custom(cp.ctx, GRAPH_NODES, false);
        ggml_context* c = cp.ctx;
        for (int il = 0; il < h.n_layer; ++il) {
            Layer& l = m.L[il];
            if (l.k_slot) {
                for (auto [src, dst] : {std::pair{l.k_cache, l.k_slot}, std::pair{l.v_cache, l.v_slot}})
                    ggml_build_forward_expand(cp.gf, ggml_cpy(c, ggml_view_2d(c, src, h.kv_dim(), len, src->nb[1], 0),
                                                              ggml_view_2d(c, dst, h.kv_dim(), len, dst->nb[1],
                                                                           (size_t) b * dst->nb[2])));
            } else if (l.sconv) {
                const int64_t C = h.conv_ch();
                ggml_tensor* src = ggml_transpose(c, ggml_view_2d(c, l.conv, C, 3, l.conv->nb[1],
                                                                  (size_t) m.conv_off * l.conv->nb[1]));
                ggml_build_forward_expand(cp.gf, ggml_cpy(c, src, ggml_view_2d(c, l.sconv, 3, C, l.sconv->nb[1],
                                                                               (size_t) b * l.sconv->nb[2])));
                ggml_build_forward_expand(cp.gf, ggml_cpy(c, ggml_view_1d(c, l.ssm, h.ssm_d(), (size_t) m.ssm_slot * l.ssm->nb[1]),
                                                          ggml_view_1d(c, l.sssm, h.ssm_d(), (size_t) b * l.sssm->nb[1])));
            }
        }
        cp.sched = ggml_backend_sched_new(m.bk.data(), nullptr, (int) m.bk.size(), GRAPH_NODES, false, false);
        if (!ggml_backend_sched_alloc_graph(cp.sched, cp.gf)) die("cannot allocate the slot copy graph");
        if (ggml_backend_sched_graph_compute(cp.sched, cp.gf) != GGML_STATUS_SUCCESS) die("the slot copy failed");
    }
    void slot_done(int i, const char* fin) {
        Slot& x = slots[(size_t) i];
        std::printf("BDONE %d %lld %s %.1f\n", i, (long long) x.produced, fin, ms_since(x.t0));
        x.active = x.stop = false;
    }
    // one step of every active slot: BT <slot> <id> for each, BDONE <slot> <produced> <finish> <ms> for those that end
    std::vector<int32_t> b_am;
    std::vector<float> b_lg;
    void batch_step() {
        const int N = m.o.batch, V = m.hp.n_vocab;
        const int64_t SC = m.o.batch_ctx;
        bool any = false, greedy = true;
        int64_t top = 1;
        for (int i = 0; i < N; ++i) {
            Slot& x = slots[(size_t) i];
            if (!x.active) continue;
            if (x.stop) { slot_done(i, "cancel"); continue; }
            any = true;
            greedy = greedy && x.greedy;
            top = std::max(top, x.len + 1);
        }
        if (!any) { std::fflush(stdout); return; }
        const auto tp = Clock::now();
        const int n_kv = pad_kv(top, SC);
        Built& b = batch_graph(m, G, n_kv, !greedy);
        std::vector<int32_t> tok(N, 0), pos((size_t) N * 4, 0);
        std::vector<int64_t> idx(N);
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
        std::vector<ggml_fp16_t> mask((size_t) n_kv * N, ninf);
        for (int i = 0; i < N; ++i) {
            const Slot& x = slots[(size_t) i];
            ggml_fp16_t* row = mask.data() + (size_t) i * n_kv;
            if (x.active) {
                tok[i] = x.t;
                pos[i] = pos[N + i] = pos[2 * N + i] = x.pos;
                idx[i] = (int64_t) i * SC + x.len;
                for (int64_t j = 0; j <= x.len; ++j) row[j] = zero;
            } else {   // an idle slot's row: its own last cell, attending to its first
                idx[i] = (int64_t) i * SC + SC - 1;
                row[0] = zero;
            }
        }
        ggml_backend_tensor_set(b.in.tok, tok.data(), 0, tok.size() * 4);
        ggml_backend_tensor_set(b.in.pos, pos.data(), 0, pos.size() * 4);
        ggml_backend_tensor_set(b.in.kv_idx, idx.data(), 0, idx.size() * 8);
        ggml_backend_tensor_set(b.in.mask, mask.data(), 0, mask.size() * 2);
        if (ggml_backend_sched_graph_compute(b.sched, b.gf) != GGML_STATUS_SUCCESS) die("the batch graph failed");
        b_am.resize(N);
        ggml_backend_tensor_get(b.argmax, b_am.data(), 0, (size_t) N * 4);
        if (!greedy) {
            b_lg.resize((size_t) N * V);
            ggml_backend_tensor_get(b.logits, b_lg.data(), 0, b_lg.size() * 4);
        }
        prof_add("batch", tp);
        for (int i = 0; i < N; ++i) {
            Slot& x = slots[(size_t) i];
            if (!x.active) continue;
            ++x.len;
            ++x.pos;
            const int32_t y = x.greedy ? b_am[i] : x.smp.sample(b_lg.data() + (size_t) i * V, V, x.s, x.hist);
            x.hist.push_back(y);
            x.t = y;
            ++x.produced;
            std::printf("BT %d %d\n", i, (int) y);
            if (std::find(m.o.eos.begin(), m.o.eos.end(), y) != m.o.eos.end()) slot_done(i, "stop");
            else if (x.produced >= x.max_new || x.len + 1 >= SC) slot_done(i, "length");
            else if (x.stop) slot_done(i, "cancel");
        }
        std::fflush(stdout);
    }
};

// ---------------------------------------------------------------------------------------------------------------- decode
struct GenResult {
    int64_t produced = 0;
    std::string finish = "length";
    double ms = 0;
};

// Generates up to max_new tokens after the prompt; `emit` gets each token.  With MTP: draft d tokens on the block,
// verify them in one trunk window, keep the agreeing prefix plus the trunk's own next token.
template <class Emit>
GenResult generate(Engine& E, int32_t first, const Sampling& s, int max_new, Emit emit) {
    Model& m = E.m;
    const int V = m.hp.n_vocab;
    GenResult gr;
    const auto t0 = Clock::now();
    const bool greedy = s.temp <= 0.0f && s.rep == 1.0f && s.freq == 0.0f && s.pres == 0.0f;
    auto is_eos = [&](int32_t t) { return std::find(m.o.eos.begin(), m.o.eos.end(), t) != m.o.eos.end(); };
    std::vector<int32_t> hist = E.cache;
    int32_t t = first;   // the next token: produced, not yet in the trunk
    const bool keep_lg = !greedy;   // sampling reads the logits rows back; greedy takes the device's argmax
    // the rows are read while the grammar constrains (not while it waits for the end of the thinking)
    auto lg_now = [&] { return keep_lg || E.gm.active(); };
    auto out = [&](int32_t y) -> bool {
        emit(y);
        hist.push_back(y);
        ++gr.produced;
        if (is_eos(y)) { gr.finish = "stop"; return false; }
        if (gr.produced >= max_new) { gr.finish = "length"; return false; }
        if (E.stop && E.stop->load()) { gr.finish = "cancel"; return false; }
        return true;
    };
    if (!out(t)) { gr.ms = ms_since(t0); return gr; }
    std::vector<int32_t> am;
    std::vector<float> lg, raw;   // raw: a sampled row before sample() changes it, for the grammar
    // row i of the last trunk window: its token
    auto pick = [&](int i) -> int32_t {
        float* row = keep_lg || E.gm.active() ? lg.data() + (size_t) i * V : nullptr;
        if (E.gm.active() && !greedy) raw.assign(row, row + V);   // sample() applies the penalties in place
        int32_t y = greedy ? am[i] : E.smp.sample(row, V, s, hist);
        if (E.gm) y = E.grammar_fix(y, greedy ? row : raw.data(), V, greedy, s, hist);   // may set gcut
        return y;
    };
    if (m.df && m.o.spec_auto && m.o.mtp > 0) {
        // Both drafters, chosen by the text: inside a ``` block or a <tool_call> (Engine::code_scan) the block drafter
        // drafts, elsewhere MTP.  The MTP block is caught up every round (its pairs must follow the cache whichever
        // drafter drafts; the catch-up also gives its first draft); the block drafter's ring is filled by every trunk
        // window.  Each drafter's rate (tokens kept per millisecond of the round, a moving average) is kept: inside
        // code, when the block drafter's falls below MTP's, MTP drafts until the code ends.
        const int D = m.o.mtp;
        const int R = std::max(D, m.o.dflash_n) + 2;   // catch-up rows: up to dflash_n + 1 kept, then t
        static const double alpha = 0.25;
        // off by default: the block drafter's rate in code against MTP's on prose gave it up after its first round
        // in every block measured, and the code went slower (docs/MODELS.md); ALMOND_Q35_AUTO_GIVEUP=0.9 brings it back
        static const double give_up = std::getenv("ALMOND_Q35_AUTO_GIVEUP") ? std::atof(std::getenv("ALMOND_Q35_AUTO_GIVEUP")) : 0.0;
        double rate[2] = {-1.0, -1.0};                 // 0 = MTP, 1 = the block drafter
        bool gave_up = false;
        if (E.tick_tok.empty()) E.code_scan_init();
        E.in_fence = E.in_tool = false;
        E.tick_run = 0;
        E.code_scan(t);
        int mode = E.in_code() ? 1 : 0;
        std::fprintf(stderr, "qwen35: --spec auto: starts with %s\n", mode == 1 ? (m.df->dspine ? "DSpine" : "DFlash2") : "MTP");
        // the server's console shows the drafter: a SPEC line on the protocol (servers that do not know it skip it)
        std::printf("SPEC %s\n", mode == 1 ? (m.df->dspine ? "DSpine" : "DFlash2") : "MTP");
        std::vector<int32_t> win, catchup, acc, drafts;
        for (;;) {
            const auto tr = Clock::now();
            const int64_t L = (int64_t) E.cache.size();
            const int kp = E.kept_prev;
            catchup.assign(E.cache.end() - kp, E.cache.end());
            catchup.push_back(t);
            float p = 1.0f;
            const int32_t d = E.mtp_catch(catchup.data(), (int) catchup.size(), L - kp, E.cols(1, 0, kp),
                                          kp > 0 ? kp - 1 : m.pend_col(), R, &p);
            win.assign(1, t);
            if (mode == 1) {
                E.df_draft(t, L, drafts);
                win.insert(win.end(), drafts.begin(), drafts.end());
            } else {
                if (p >= m.o.spec_min_p) win.push_back(d);
                while ((int) win.size() <= D && win.size() > 1) {
                    const int32_t d2 = E.mtp_step(win.back(), L + (int64_t) win.size() - 1, &p);
                    if (p < m.o.spec_min_p) break;
                    win.push_back(d2);
                }
            }
            const int n = (int) win.size();
            E.trunk(win.data(), n, n, n > 1 ? KSNAP : 1, &am, lg_now() ? &lg : nullptr);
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
            if (n > 1) E.keep_window(n, keep);
            E.kept_prev = keep;
            E.auto_rounds[mode]++;
            // the round's rate, into its drafter's average
            const double r = keep / std::max(1e-3, ms_since(tr));
            rate[mode] = rate[mode] < 0 ? r : (1 - alpha) * rate[mode] + alpha * r;
            for (int i = 0; i < keep; ++i) E.code_scan(acc[i]);
            // the next round's drafter: the text's, unless the block drafter did worse than MTP inside this code
            const bool code = E.in_code();
            const double rate_blk = rate[1];   // before a block's end resets it
            if (!code) {
                gave_up = false;
                rate[1] = -1.0;   // each block of code measures it again
            } else if (mode == 1 && rate[0] > 0 && rate[1] > 0 && rate[1] < give_up * rate[0]) {
                gave_up = true;
            }
            const bool was_gave_up = gave_up && mode == 1;
            const int next = code && !gave_up ? 1 : 0;
            if (next != mode) {
                // the engine log (stderr): every switch, at which generated token and why
                const char* why = next == 1 ? (E.in_tool ? "a tool call opened" : "a ``` block opened")
                                  : was_gave_up ? "the block drafter fell below MTP's rate inside this code"
                                  : "the code ended";
                std::fprintf(stderr, "qwen35: --spec auto: %s -> %s at token %lld (%s; rates MTP %.3f, %s %.3f tok/ms)\n",
                             mode == 1 ? (m.df->dspine ? "DSpine" : "DFlash2") : "MTP",
                             next == 1 ? (m.df->dspine ? "DSpine" : "DFlash2") : "MTP", (long long) (gr.produced + keep), why,
                             rate[0], m.df->dspine ? "DSpine" : "DFlash2", rate_blk);
                std::printf("SPEC %s\n", next == 1 ? (m.df->dspine ? "DSpine" : "DFlash2") : "MTP");
            }
            mode = next;
            bool go = true;
            for (int i = 0; i < keep && go; ++i) go = out(acc[i]);
            if (!go) break;
            t = acc.back();
        }
        gr.ms = ms_since(t0);
        return gr;
    }
    if (m.df) {
        // DFlash2 rounds: a block of drafts from (t, L), one verify window, the agreeing prefix plus the trunk's token
        std::vector<int32_t> drafts, win, acc;
        for (;;) {
            const int64_t L = (int64_t) E.cache.size();
            E.df_draft(t, L, drafts);
            win.assign(1, t);
            win.insert(win.end(), drafts.begin(), drafts.end());
            const int n = (int) win.size();
            E.trunk(win.data(), n, n, KSNAP, &am, lg_now() ? &lg : nullptr);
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
            E.keep_window(n, keep);
            bool go = true;
            for (int i = 0; i < keep && go; ++i) go = out(acc[i]);
            if (!go) break;
            t = acc.back();
        }
        gr.ms = ms_since(t0);
        return gr;
    }
    const int D = m.o.mtp;
    if (D <= 0) {
        for (;;) {
            E.trunk(&t, 1, 1, 1, &am, lg_now() ? &lg : nullptr);
            t = pick(0);
            if (!out(t)) break;
        }
        gr.ms = ms_since(t0);
        return gr;
    }
    // MTP rounds.  Invariant at the top: cache = confirmed tokens (positions 0..L-1), t at position L, pending =
    // h_{L-1}; the MTP KV holds pairs up to position L-1.  `kept` = the previous verify's accepted rows (their pairs
    // are made in this round's first MTP pass).
    std::vector<int32_t> win, catchup, acc;
    for (;;) {
        const int64_t L = (int64_t) E.cache.size();
        const int kp = E.kept_prev;
        // first draft step, merged with the catch-up: the previous window's kept tokens (their h rows are hbuf
        // 0..kp-1, the row before them is pending) and then (t, h_{L-1}); pending <- h_{L-1}
        catchup.assign(E.cache.end() - kp, E.cache.end());
        catchup.push_back(t);
        float p = 1.0f;
        const int32_t d = E.mtp_catch(catchup.data(), (int) catchup.size(), L - kp, E.cols(1, 0, kp),
                                      kp > 0 ? kp - 1 : m.pend_col(), D + 2, &p);   // kp <= D+1
        win.assign(1, t);
        if (p >= m.o.spec_min_p) win.push_back(d);
        while ((int) win.size() <= D && win.size() > 1) {
            const int32_t d2 = E.mtp_step(win.back(), L + (int64_t) win.size() - 1, &p);
            if (p < m.o.spec_min_p) break;
            win.push_back(d2);
        }
        const int n = (int) win.size();
        E.trunk(win.data(), n, n, n > 1 ? (std::getenv("Q35_K1") ? 1 : KSNAP) : 1, &am, lg_now() ? &lg : nullptr);
        // row i's own token against the draft at i+1: the agreeing drafts stay, then the trunk's own token
        acc.clear();
        for (int i = 0; i < n; ++i) {
            const int32_t y = pick(i);
            acc.push_back(y);
            if (E.gcut || !(i + 1 < n && y == win[i + 1])) break;
            hist.push_back(y);   // the next row's penalties see it (out() below pushes it again: pop first)
        }
        hist.resize(hist.size() - (acc.size() - 1));
        const int keep = (int) acc.size();   // window rows kept: t and the keep-1 agreeing drafts
        E.drafts_offered += n - 1;
        E.drafts_accepted += keep - 1;
        if (n > 1) E.keep_window(n, keep);
        E.kept_prev = keep;
        bool go = true;
        for (int i = 0; i < keep && go; ++i) go = out(acc[i]);
        if (!go) break;
        t = acc.back();
    }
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
    }
    bool try_pop(std::string& s) {
        std::lock_guard<std::mutex> lk(mu);
        if (q.empty()) return false;
        s = q.front();
        q.pop_front();
        return true;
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
        long v = std::strtol(p, &e, 10);
        if (e == p) return false;
        out.push_back((int32_t) v);
        p = e;
        if (*p == ',') ++p;
        else if (*p) return false;
    }
    return !out.empty();
}

// A GENI request's pictures: the embeddings file holds one record per picture in prompt order (int32 'SVE1', n,
// nx, ny, n_embd, then n x n_embd floats, qwen-vision's / almond-vision's format); picture k's rows take the k-th run
// of <|image_pad|> tokens, in order.  Their M-RoPE positions are mtmd's for Qwen3.5: t = p, h = p + y, w = p + x
// (p the position of the run's first token, rows in row-major x fastest), and the text after the picture goes on at
// p + max(nx, ny).  Each row is matched on a key of its picture (the server's img_keys=, or a hash of its rows) and
// its index, so two pictures of the same size are never taken for each other.
bool image_request(Engine& E, const std::string& file, const std::vector<std::string>& f, Engine::Req& rq,
                   std::string& why) {
    constexpr int32_t kImagePad = 248056;
    const int E_ = E.m.hp.n_embd;
    std::vector<std::string> keys;
    for (const std::string& x : f)
        if (x.rfind("img_keys=", 0) == 0)
            for (size_t p = 9; p <= x.size();) {
                size_t q = x.find(',', p);
                if (q == std::string::npos) q = x.size();
                keys.push_back(x.substr(p, q - p));
                p = q + 1;
            }
    FILE* fp = std::fopen(file.c_str(), "rb");
    if (!fp) { why = "cannot open the embeddings file " + file; return false; }
    struct Rec { int32_t n, nx, ny; size_t row0; uint64_t h; };
    std::vector<Rec> recs;
    E.img_buf.clear();
    for (;;) {
        int32_t hd[5];
        if (std::fread(hd, 4, 5, fp) != 5) break;
        if (std::memcmp(hd, "SVE1", 4) != 0 || hd[4] != E_ || hd[1] <= 0 || (int64_t) hd[2] * hd[3] != hd[1]) {
            std::fclose(fp);
            why = "the embeddings file is not a qwen-vision record set for this model (n_embd " + std::to_string(hd[4]) + ")";
            return false;
        }
        const size_t row0 = E.img_buf.size() / E_;
        E.img_buf.resize(E.img_buf.size() + (size_t) hd[1] * E_);
        if (std::fread(E.img_buf.data() + row0 * E_, 4, (size_t) hd[1] * E_, fp) != (size_t) hd[1] * E_) {
            std::fclose(fp);
            why = "the embeddings file is cut short";
            return false;
        }
        uint64_t h = 1469598103934665603ull;   // FNV-1a over the picture's key, or its rows
        const size_t k = recs.size();
        if (k < keys.size()) {
            for (char ch : keys[k]) h = (h ^ (uint8_t) ch) * 1099511628211ull;
        } else {
            const uint8_t* b = (const uint8_t*) (E.img_buf.data() + row0 * E_);
            for (size_t i = 0; i < (size_t) hd[1] * E_ * 4; i += 61) h = (h ^ b[i]) * 1099511628211ull;
        }
        recs.push_back({hd[1], hd[2], hd[3], row0, h});
    }
    std::fclose(fp);
    // the runs of <|image_pad|>
    size_t k = 0;
    int32_t p = 0;
    for (size_t i = 0; i < rq.ids.size();) {
        if (rq.ids[i] != kImagePad) {
            rq.rp[i * 3] = rq.rp[i * 3 + 1] = rq.rp[i * 3 + 2] = p++;
            rq.key[i] = rq.ids[i];
            ++i;
            continue;
        }
        size_t j = i;
        while (j < rq.ids.size() && rq.ids[j] == kImagePad) ++j;
        if (k >= recs.size() || (size_t) recs[k].n != j - i) {
            why = "the prompt's picture " + std::to_string(k + 1) + " has " + std::to_string(j - i) +
                  " image tokens, the embeddings file " + (k < recs.size() ? std::to_string(recs[k].n) : "none");
            return false;
        }
        const Rec& r = recs[k];
        for (int32_t t = 0; t < r.n; ++t) {
            const size_t q = i + t;
            rq.rp[q * 3] = p;
            rq.rp[q * 3 + 1] = p + t / r.nx;
            rq.rp[q * 3 + 2] = p + t % r.nx;
            rq.img_row[q] = (int32_t) (r.row0 + t);
            rq.key[q] = (int64_t) (((r.h ^ ((uint64_t) t * 0x9E3779B97F4A7C15ull)) | (1ull << 62)) & ~(1ull << 63));
        }
        p += std::max(r.nx, r.ny);
        ++k;
        i = j;
    }
    if (k != recs.size()) {
        why = "the embeddings file has " + std::to_string(recs.size()) + " pictures, the prompt " + std::to_string(k);
        return false;
    }
    rq.next_p = p;
    return true;
}

// VLEND: free the last layers' FFN buffers until `want` bytes are free on card 0 -> the bytes freed (0: nothing
// lendable or already free); VRECLAIM: allocate them again and read the weights back from the GGUF (false while the
// memory is still taken: then nothing more is done).  The weights come back byte for byte; the graphs read them
// through their tensors, so the new addresses are picked up (ggml's HIP graphs see the change and capture again).
size_t lend_out(Model& m, size_t want) {
    if (m.lend.empty()) return 0;
    ggml_backend_synchronize(m.gpu[0]);
    size_t got = 0;
    for (size_t i = m.lend.size(); i-- > 0 && free_vram(m.o.gpus[0]) < want;) {
        Model::Lend& L = m.lend[i];
        if (!L.buf) continue;
        got += ggml_backend_buffer_get_size(L.buf);
        ggml_backend_buffer_free(L.buf);
        L.buf = nullptr;
        for (ggml_tensor* t = ggml_get_first_tensor(L.ctx); t; t = ggml_get_next_tensor(L.ctx, t)) { t->data = nullptr; t->buffer = nullptr; }
    }
    return got;
}
bool lend_owed(const Model& m) { for (const Model::Lend& L : m.lend) if (!L.buf) return true; return false; }
bool lend_back(Model& m) {
    const int fd = ::open(m.o.model.c_str(), O_RDONLY);
    if (fd < 0) return false;
    const size_t data_off = gguf_get_data_offset(m.gguf);
    std::vector<uint8_t> stage(64u << 20);
    bool ok = true;
    for (Model::Lend& L : m.lend) {
        if (L.buf) continue;
        L.buf = ggml_backend_alloc_ctx_tensors_from_buft(L.ctx, ggml_backend_get_default_buffer_type(m.gpu[0]));
        if (!L.buf) { ok = false; break; }
        ggml_backend_buffer_set_usage(L.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (ggml_tensor* t = ggml_get_first_tensor(L.ctx); t; t = ggml_get_next_tensor(L.ctx, t)) {
            const int64_t id = gguf_find_tensor(m.gguf, ggml_get_name(t));
            const size_t off = data_off + gguf_get_tensor_offset(m.gguf, id), n = ggml_nbytes(t);
            for (size_t done = 0; done < n;) {
                const size_t c = std::min(stage.size(), n - done);
                if (::pread(fd, stage.data(), c, (off_t) (off + done)) != (ssize_t) c) die("short read of " + std::string(ggml_get_name(t)));
                ggml_backend_tensor_set(t, stage.data(), done, c);
                done += c;
            }
        }
    }
    ::close(fd);
    return ok;
}

int serve(Engine& E) {
    LineQueue lq;
    E.stop = &lq.stop;
    std::thread rd([&] { lq.run(); });
    rd.detach();
    const Model& m = E.m;
    std::printf("INFO engine=%s model=qwen35 context=%lld kv=%s mtp=%d dflash=%d%s\n", ALMOND_VERSION,
                (long long) m.o.max_ctx, ggml_type_name(m.o.kv_type), m.o.mtp, m.df ? m.o.dflash_n : 0,
                m.o.batch > 1 ? (" batch_slots=" + std::to_string(m.o.batch)).c_str() : "");
    E.slots.resize((size_t) std::max(0, m.o.batch));
    // grammar: GEN takes grammar=FILE (a GBNF file)
    std::printf("READY %lld stop grammar\n", (long long) m.o.max_ctx);
    std::fflush(stdout);
    std::string line;
    for (;;) {
        // --batch: while a slot decodes, a line waiting is taken between steps; otherwise the next step runs
        if (E.slots_busy()) {
            if (!lq.try_pop(line)) {
                E.batch_step();
                continue;
            }
        } else if (!lq.pop(line)) {
            break;
        }
        if (line.empty()) continue;
        if (line.rfind("BSTOP ", 0) == 0) {   // BSTOP <slot>: it ends (BDONE ... cancel) at the next step
            const int b = std::atoi(line.c_str() + 6);
            if (b >= 0 && b < (int) E.slots.size() && E.slots[(size_t) b].active) E.slots[(size_t) b].stop = true;
            continue;
        }
        if (line.rfind("BYIELD ", 0) == 0 || line.rfind("BCO ", 0) == 0) continue;   // not used by this engine
        int admit = -1;            // BGEN <slot> <max_new> ...: read as a GEN 1, then on in that slot
        int64_t admit_max = 0;
        if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
            const bool bimg = line.rfind("BGENI ", 0) == 0;
            char* e1 = nullptr;
            const long b = std::strtol(line.c_str() + (bimg ? 6 : 5), &e1, 10);
            char* e2 = nullptr;
            const long long mn = std::strtoll(e1, &e2, 10);
            if (b < 0 || b >= (long) E.slots.size() || E.slots[(size_t) b].active || mn < 1 || e2 == e1) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", m.o.batch);
                std::fflush(stdout);
                continue;
            }
            admit = (int) b;
            admit_max = mn;
            line = std::string(bimg ? "GENI 1" : "GEN 1") + e2;
        }
        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            const bool save = line[0] == 'S';
            std::printf("%s\n", E.session(save, line.substr(save ? 5 : 8)).c_str());
            std::fflush(stdout);
            continue;
        }
        if (line == "CONVCLEAR") {
            E.clear();
            std::printf("CLEARED\n");
            std::fflush(stdout);
            continue;
        }
        // VLEND / VRECLAIM (between requests, as the GLM engine): the on-demand image encoder starts on card 0 in the
        // FFN memory of the last layers ("VLENT <bytes>") and has ended ("VRECLAIMED", or ERR: the server asks again)
        Model& mm = const_cast<Model&>(E.m);
        if (line == "VLEND" && E.slots_busy()) {
            std::printf("ERR the batch slots are decoding\n");
            std::fflush(stdout);
            continue;
        }
        if (line == "VLEND") {
            const char* e = std::getenv("ALMOND_VISION_LEND_MB");
            if (!e) e = std::getenv("ALMOND_GLM_VISION_LEND_MB");
            if (mm.lend.empty()) std::printf("ERR nothing to lend (two cards or --tp: the FFN weights are not lendable)\n");
            else std::printf("VLENT %zu\n", lend_out(mm, (size_t) ((e ? std::atof(e) : 1024.0) * 1048576) + (256u << 20)));
            std::fflush(stdout);
            continue;
        }
        if (line == "VRECLAIM") {
            std::printf(lend_back(mm) ? "VRECLAIMED\n" : "ERR the lent memory is not free yet\n");
            std::fflush(stdout);
            continue;
        }
        if (lend_owed(mm) && !lend_back(mm)) {
            std::printf("ERR the FFN memory lent to the image encoder is not back yet\n");
            std::fflush(stdout);
            continue;
        }
        const bool geni = line.rfind("GENI ", 0) == 0;
        if (geni) line = "GEN " + line.substr(5);   // GENI <max_new> [keys] [img_keys=..] <embeddings file> <ids>
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR unknown command\n");
            std::fflush(stdout);
            continue;
        }
        // GEN <max_new> [key=value ...] <ids>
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
        Engine::Req rq;
        rq.text(ids);
        if (geni) {
            std::string why;
            if (!image_request(E, f[f.size() - 2], f, rq, why)) {
                std::printf("ERR %s\n", why.c_str());
                std::fflush(stdout);
                continue;
            }
            f.erase(f.end() - 2);   // the file is not a sampling key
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
            if (admit >= 0) why = "grammar is not supported in --batch slots";
            if (why.empty()) {
                FILE* gf = std::fopen(s.grammar.c_str(), "rb");
                std::string text;
                if (gf) {
                    char buf[65536];
                    size_t r;
                    while ((r = std::fread(buf, 1, sizeof buf, gf)) > 0) text.append(buf, r);
                    std::fclose(gf);
                } else {
                    why = "cannot read the grammar file " + s.grammar;
                }
                if (why.empty()) {
                    if (!E.gvoc.ok) E.gvoc.load(m.gguf);
                    if (!E.gvoc.ok) why = "the GGUF has no token list for a grammar";
                    else if (!E.gm.init(text, E.gvoc, m.o.eos)) why = "the grammar does not parse (GBNF, root rule 'root')";
                    else {
                        E.gm.wait = s.grammar_after;
                        // a continued answer (the server sent it back as prompt): the grammar takes it first
                        if (s.grammar_feed >= 0 && E.gm.wait < 0) {
                            for (size_t j = (size_t) s.grammar_feed; j < ids.size(); ++j) {
                                if (!E.gm.allows(ids[j])) {
                                    std::fprintf(stderr, "qwen35: grammar: the continued answer leaves the grammar at "
                                                         "prompt token %zu: the grammar goes on from there\n", j);
                                    break;
                                }
                                E.gm.accept(ids[j]);
                            }
                        }
                    }
                }
            }
            if (!why.empty()) {
                std::printf("ERR %s\n", why.c_str());
                if (admit >= 0) std::printf("BADM %d 0\n", admit);
                std::fflush(stdout);
                continue;
            }
        }
        if (s.seed) E.smp.rng.seed(s.seed);
        if ((int64_t) ids.size() + 1 > m.o.max_ctx) {
            std::printf("ERR the prompt (%zu tokens) does not fit the context (%lld)\n", ids.size(),
                        (long long) m.o.max_ctx);
            std::fflush(stdout);
            continue;
        }
        lq.stop = false;
        E.drafts_offered = E.drafts_accepted = 0;
        const bool greedy = s.temp <= 0.0f && s.rep == 1.0f && s.freq == 0.0f && s.pres == 0.0f;
        // a prompt that is exactly the cache plus nothing new: read its last token again
        if (E.cache.size() >= ids.size() && std::equal(ids.begin(), ids.end(), E.cache.begin())) E.clear();
        std::vector<float> lg;
        int32_t am = 0;
        auto po = E.prompt(ids, greedy && !E.gm.active(), lg, am, true, &rq);
        if (po.reused > 0) {
            std::printf("RESUME %lld\n", (long long) po.reused);
        }
        if (lq.stop) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %lld\n", ids.size(), po.ms, (long long) po.reused);
            if (admit >= 0) std::printf("BADM %d 0\n", admit);
            std::fflush(stdout);
            continue;
        }
        std::vector<int32_t> hist = E.cache;
        std::vector<float> raw0;
        if (E.gm.active()) raw0 = lg;
        int32_t first = greedy ? am : E.smp.sample(lg.data(), m.hp.n_vocab, s, hist);
        if (E.gm) first = E.grammar_fix(first, raw0.data(), m.hp.n_vocab, greedy, s, hist);
        const int64_t ctx_left = m.o.max_ctx - (int64_t) E.cache.size() - KSNAP;
        auto gr = generate(E, first, s, (int) std::min<int64_t>(max_new, std::max<int64_t>(1, ctx_left)),
                           [&](int32_t y) {
                               std::printf("T %d\n", y);
                               std::fflush(stdout);
                           });
        if (m.o.spec_auto) {
            std::fprintf(stderr, "qwen35: --spec auto rounds: MTP %lld, %s %lld\n", (long long) E.auto_rounds[0], m.df->dspine ? "DSpine" : "DFlash2",
                         (long long) E.auto_rounds[1]);
            E.auto_rounds[0] = E.auto_rounds[1] = 0;
        }
        if (E.gm) std::fprintf(stderr, "qwen35: grammar: %lld of %lld tokens masked, %.1f ms masking\n",
                                (long long) E.gm.masks, (long long) gr.produced, E.gm.mask_ms);
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %lld\n", (long long) gr.produced, ids.size(), po.ms, gr.ms,
                    gr.finish.c_str(), (long long) E.drafts_accepted, (long long) E.drafts_offered,
                    (long long) po.reused);
        if (admit >= 0) {   // BADM <slot> <1: it continues in the slot | 0: done>
            const bool eos = std::find(m.o.eos.begin(), m.o.eos.end(), first) != m.o.eos.end();
            bool cont = !lq.stop && gr.produced == 1 && gr.finish == "length" && admit_max > 1 && !eos;
            if (cont && (int64_t) E.cache.size() + 2 > m.o.batch_ctx) {
                std::fprintf(stderr, "qwen35: --batch: the prompt (%zu tokens) does not fit a slot (--batch-ctx %lld): "
                                     "it ends after its first token\n", E.cache.size(), (long long) m.o.batch_ctx);
                cont = false;
            }
            if (cont) {
                E.copy_to_slot(admit);
                Engine::Slot& x = E.slots[(size_t) admit];
                x.active = true;
                x.stop = false;
                x.len = (int64_t) E.cache.size();
                x.pos = E.next_p;
                x.t = first;
                x.produced = 1;
                x.max_new = admit_max;
                x.s = s;
                x.greedy = greedy;
                if (s.seed) x.smp.rng.seed(s.seed + 1);
                x.hist = E.cache;
                x.hist.push_back(first);
                x.t0 = Clock::now();
            }
            std::printf("BADM %d %d\n", admit, cont ? 1 : 0);
        }
        std::fflush(stdout);
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------- ppl
int ppl(Engine& E) {
    Model& m = E.m;
    FILE* f = std::fopen(m.o.ppl_file.c_str(), "rb");
    if (!f) die("cannot open " + m.o.ppl_file);
    std::vector<int32_t> ids;
    int32_t v;
    while (std::fread(&v, 4, 1, f) == 1) ids.push_back(v);
    std::fclose(f);
    const int n_ctx = m.o.ppl_ctx, V = m.hp.n_vocab;
    const int n_chunks = (int) (ids.size() / n_ctx);
    if (n_chunks < 1) die("the file has fewer tokens than --ppl-ctx");
    const int ub = std::min(m.o.ubatch, 512);   // the probabilities of a window are ub x vocab floats
    double nll = 0;
    int64_t count = 0;
    std::vector<float> probs, lg;
    FILE* dump = m.o.dump_logits.empty() ? nullptr : std::fopen(m.o.dump_logits.c_str(), "wb");
    if (!m.o.dump_logits.empty() && !dump) die("cannot write " + m.o.dump_logits);
    const auto t0 = Clock::now();
    for (int ch = 0; ch < n_chunks; ++ch) {
        E.clear();
        const int32_t* tok = ids.data() + (size_t) ch * n_ctx;
        for (int at = 0; at < n_ctx; at += ub) {
            const int n = std::min(ub, n_ctx - at);
            const int64_t pos0 = (int64_t) E.cache.size();
            Built& b = trunk_graph(m, E.G, n, pos0, n, 1, false, true);
            set_inputs(b.in, tok + at, n, pos0, pad_kv(pos0 + n, m.o.max_ctx), n, m.ssm_slot, m.conv_off);
            if (ggml_backend_sched_graph_compute(b.sched, b.gf) != GGML_STATUS_SUCCESS) die("the trunk graph failed");
            probs.resize((size_t) n * V);
            ggml_backend_tensor_get(b.probs, probs.data(), 0, probs.size() * 4);
            if (dump) {
                lg.resize((size_t) n * V);
                ggml_backend_tensor_get(b.logits, lg.data(), 0, lg.size() * 4);
                std::fwrite(lg.data(), 4, lg.size(), dump);
            }
            E.cache.insert(E.cache.end(), tok + at, tok + at + n);
            m.ssm_slot = 0;
            m.conv_off = CONV_W - 3;
            // llama-perplexity's rule: score the second half of each chunk
            for (int i = 0; i < n; ++i) {
                const int p = at + i;
                if (p < n_ctx / 2 || p + 1 >= n_ctx) continue;
                const double pr = std::max(1e-30, (double) probs[(size_t) i * V + tok[p + 1]]);
                nll -= std::log(pr);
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
int bench(Engine& E) {
    Model& m = E.m;
    std::vector<int32_t> ids;
    if (!m.o.prompt_ids.empty() && m.o.prompt_ids[0] == '@') {   // @file.i32[:N]: N int32 ids from a file
        std::string fn = m.o.prompt_ids.substr(1);
        size_t want = SIZE_MAX, c = fn.rfind(':');
        if (c != std::string::npos) { want = std::stoull(fn.substr(c + 1)); fn = fn.substr(0, c); }
        FILE* f = std::fopen(fn.c_str(), "rb");
        if (!f) die("cannot open " + fn);
        std::vector<int32_t> all;
        int32_t v;
        while (std::fread(&v, 4, 1, f) == 1) all.push_back(v);
        std::fclose(f);
        if (want == SIZE_MAX) want = all.size();   // no :N: the file once (it looped until out of memory)
        while (ids.size() < want && !all.empty())
            for (int32_t x : all) { if (ids.size() >= want) break; ids.push_back(x); }
    } else if (!m.o.prompt_ids.empty()) {
        if (!parse_ids(m.o.prompt_ids, ids)) die("bad --prompt-ids");
    } else {
        for (int i = 0; i < 512; ++i) ids.push_back(1000 + (i * 7919) % 50000);
    }
    const int reps = ids.size() > 8192 ? 1 : 2;
    for (int rep = 0; rep < reps; ++rep) {
        E.clear();
        E.drafts_offered = E.drafts_accepted = 0;
        E.auto_rounds[0] = E.auto_rounds[1] = 0;
        std::vector<float> lg;
        int32_t am = 0;
        auto po = E.prompt(ids, true, lg, am, false);
        Sampling s;
        std::vector<int32_t> outv;
        auto gr = generate(E, am, s, m.o.bench, [&](int32_t y) { outv.push_back(y); });
        std::printf("bench: prompt %zu tok in %.1f ms (%.1f tok/s), decode %lld tok in %.1f ms (%.2f tok/s), drafts "
                    "%lld/%lld\n",
                    ids.size(), po.ms, ids.size() / (po.ms / 1000), (long long) gr.produced, gr.ms,
                    (gr.produced - 1) / (gr.ms / 1000), (long long) E.drafts_accepted, (long long) E.drafts_offered);
        E.prof_print();
        if (m.o.spec_auto)
            std::printf("bench: --spec auto rounds: MTP %lld, DFlash2 %lld\n", (long long) E.auto_rounds[0],
                        (long long) E.auto_rounds[1]);
        if (rep == 0) {
            std::printf("ids:");
            for (size_t i = 0; i < std::min<size_t>(outv.size(), std::getenv("ALMOND_Q35_IDS_ALL") ? outv.size() : 48); ++i) std::printf(" %d", outv[i]);
            std::printf("\n");
        }
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace

int qwen35_main(int argc, char** argv) {
    // ggml's debug lines (a "CUDA Graph id N reused" per token) stay out of the log
    ggml_log_set([](ggml_log_level lv, const char* text, void*) {
        if (lv != GGML_LOG_LEVEL_DEBUG) std::fputs(text, stderr);
    }, nullptr);
    Engine E;
    Opts& o = E.m.o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die(a + " needs a value");
            return argv[++i];
        };
        if (a == "-m" || a == "--model") o.model = next();
        else if (a == "--gpus" || a == "--gpu") {
            o.gpus.clear();
            std::string s = next();
            for (size_t p = 0; p <= s.size();) {
                size_t q = s.find(',', p);
                if (q == std::string::npos) q = s.size();
                o.gpus.push_back(std::atoi(s.substr(p, q - p).c_str()));
                p = q + 1;
            }
        } else if (a == "--split") o.split = std::atoi(next().c_str());
        else if (a == "--tp") o.tp = true;
        else if (a == "--max-context") o.max_ctx = std::atoll(next().c_str());
        else if (a == "--kv") {
            const std::string k = next();
            if (k == "f16") o.kv_type = GGML_TYPE_F16;
            else if (k == "q8_0" || k == "int8") o.kv_type = GGML_TYPE_Q8_0;
            else die("--kv: f16 or q8_0");
        } else if (a == "--ubatch") o.ubatch = std::atoi(next().c_str());
        else if (a == "--mtp") o.mtp = std::atoi(next().c_str());
        else if (a == "--spec-min-p") o.spec_min_p = (float) std::atof(next().c_str());
        else if (a == "--dflash") o.dflash = next();
        else if (a == "--dflash-n") o.dflash_n = std::atoi(next().c_str());
        else if (a == "--spec") {
            const std::string k = next();
            if (k == "auto") o.spec_auto = true;
            else if (k != "fixed") die("--spec: auto or fixed");
        }
        else if (a == "--serve") o.serve = true;
        else if (a == "--batch") o.batch = std::atoi(next().c_str());
        else if (a == "--batch-ctx") o.batch_ctx = std::atoll(next().c_str());
        else if (a == "--shared-prefix") o.shared_prefix = std::atoi(next().c_str());
        else if (a == "--batch-reserve-mib") o.batch_reserve_mib = std::atoll(next().c_str());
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
            std::fprintf(stderr, "qwen35: ignoring argument %s\n", a.c_str());
        }
    }
    if (o.model.empty()) die("-m <qwen35 GGUF> is required");
    if (o.gpus.empty() || o.gpus.size() > 2) die("--gpus takes one or two cards");
    o.max_ctx = (o.max_ctx + 255) / 256 * 256;
    if (!o.ppl_file.empty()) {
        o.mtp = 0;
        o.max_ctx = std::max<int64_t>(o.max_ctx, (o.ppl_ctx + 255) / 256 * 256);
    }
    load(E.m);
    if (!o.dflash.empty() && o.ppl_file.empty()) load_drafter(E.m);
    if (o.serve && o.batch > 1) alloc_slots(E.m);
    else o.batch = 0;
    if (!o.ppl_file.empty()) return ppl(E);
    if (o.bench > 0) return bench(E);
    if (o.serve) return serve(E);
    die("nothing to do: --serve, --bench N or --ppl FILE");
}
