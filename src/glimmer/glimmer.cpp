// src/glimmer/glimmer.cpp - native Muse Glimmer 1.5 path of almond-engine (GGUF architecture `muse-glimmer`):
// 52 layers (3 SWA-2048 RoPE layers to 1 global NoPE layer), weightless embd_norm, QK-norm, attention output gate,
// post-attention and post-FFN RMSNorm (eps 1e-8), dense SwiGLU FFN, logit_scale + tanh softcap, native DFlash2 block
// drafter, and native 50-layer ViT vision encoder (glimmer_vision.cpp).
//
// Runs on Almond's vendored ggml-hip backend (1-GPU, 2-GPU layer split, or 2-GPU --tp) and speaks Almond's serve
// protocol (INFO / READY / GEN / GENI / RESUME / PP / T / DONE / SAVE / RESTORE / CONVCLEAR / STOP / QUIT).
//
//   almond-engine --glimmer -m <glimmer.gguf> [--gpus 0[,1]] [--split N | --tp] [--ctx N | --max-context N]
//                 [--kv f16|q8_0] [--ubatch N] [--dflash <dflash2.gguf> [--dflash-n N]]
//                 [--mmproj <mmproj.gguf> [--vision-cpu]] [--eos-ids a,b]
//                 [--serve | --bench N [--prompt-ids ...] | --ppl ids.i32 --ppl-ctx N [--dump-logits FILE]]
#include "glimmer_vision.hpp"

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
#include <deque>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "glimmer: %s\n", m.c_str());
    std::printf("ERR %s\n", m.c_str());
    std::fflush(stdout);
    std::exit(1);
}

constexpr int GRAPH_NODES = 16384;
constexpr float POST_NORM_EPS = 1e-8f;
constexpr int32_t kImagePatch = 200092;  // <|patch|>

struct Hp {
    int n_layer = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
    int n_vocab = 0, n_ctx_train = 0, swa = 2048;
    float eps = 1e-5f, rope_base = 500000.0f;
    float logit_scale = 1.0f, softcap = 0.0f;
    std::vector<bool> is_swa;
    int kv_dim() const { return head_dim * n_head_kv; }
    int q_dim() const { return head_dim * n_head; }
};

struct Layer {
    ggml_tensor *attn_norm = nullptr, *post_attn_norm = nullptr;
    ggml_tensor *wq = nullptr, *wk = nullptr, *wv = nullptr, *wgate = nullptr, *wo = nullptr;
    ggml_tensor *q_norm = nullptr, *k_norm = nullptr;
    ggml_tensor *ffn_norm = nullptr, *post_ffn_norm = nullptr;
    ggml_tensor *ffn_gate = nullptr, *ffn_up = nullptr, *ffn_down = nullptr;
    ggml_tensor *k_cache = nullptr, *v_cache = nullptr;
    bool swa = true;
    int dev = 0;
};

struct Opts {
    std::string model;
    std::vector<int> gpus = {0};
    int split = -1;
    bool tp = false;
    int64_t max_ctx = 262144;
    ggml_type kv_type = GGML_TYPE_Q8_0;
    int ubatch = 1024;
    std::string dflash;
    int dflash_n = 15;
    std::string mmproj;
    bool vision_cpu = false;
    bool serve = false;
    int bench = 0;
    std::string ppl_file;
    int ppl_ctx = 1024;
    std::string dump_logits;
    std::string prompt_ids;
    std::vector<int32_t> eos = {200001, 200008};
};

struct DfLayer {
    ggml_tensor *attn_norm = nullptr, *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
    ggml_tensor *q_norm = nullptr, *k_norm = nullptr;
    ggml_tensor *attn_conv_base = nullptr, *attn_conv_proj = nullptr;
    ggml_tensor *ffn_norm = nullptr, *ffn_gate = nullptr, *ffn_up = nullptr, *ffn_down = nullptr;
    ggml_tensor *ffn_conv_base = nullptr, *ffn_conv_proj = nullptr;
    ggml_tensor *k_ring = nullptr, *v_ring = nullptr;
};

struct Drafter {
    gguf_context* gguf = nullptr;
    ggml_context* meta = nullptr;
    int n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
    int block = 16, conv_k = 2, conv_g = 16, rank = 256, top_k = 16, swa = 2048, ring = 4096;
    bool causal = false, final_norm = false;
    float eps = 1e-5f, rope_base = 500000.0f;
    float logit_scale = 0.0f, softcap = 0.0f;
    int32_t mask_id = 201818;
    std::vector<int> target_layers;
    ggml_tensor *fc = nullptr, *enc_norm = nullptr, *out_norm = nullptr;
    ggml_tensor *sel_hidden = nullptr, *sel_prev = nullptr, *sel_next = nullptr;
    std::vector<DfLayer> L;
    std::vector<int64_t> ring_pos;
    ggml_backend_buffer_t ring_buf = nullptr;  // owned by Model::bufs; cleared on Engine::clear() to prevent stale NaN
    int kv_dim() const { return head_dim * n_head_kv; }
};

struct Model {
    Hp hp;
    std::unique_ptr<Drafter> df;
    almond::glimmer::VisionEncoder vision;
    Opts o;
    gguf_context* gguf = nullptr;
    ggml_context* meta = nullptr;
    std::vector<ggml_backend_t> gpu;
    ggml_backend_t cpu = nullptr;
    std::vector<ggml_context*> wctx;
    std::vector<ggml_backend_buffer_t> bufs;
    ggml_tensor *tok_embd = nullptr, *out_norm = nullptr, *output = nullptr;
    std::vector<Layer> L;
    std::vector<ggml_backend_t> bk;
    int swa_ring = 8192;
    std::vector<int64_t> swa_pos;
};

// ---------------------------------------------------------------------------------------------------------------- load
uint32_t kv_u32(gguf_context* g, const std::string& k, bool req = true, uint32_t def = 0) {
    const int64_t id = gguf_find_key(g, k.c_str());
    if (id < 0) {
        if (req) die("the GGUF has no " + k);
        return def;
    }
    return gguf_get_val_u32(g, id);
}

float kv_f32(gguf_context* g, const std::string& k, bool req = true, float def = 0.0f) {
    const int64_t id = gguf_find_key(g, k.c_str());
    if (id < 0) {
        if (req) die("the GGUF has no " + k);
        return def;
    }
    return gguf_get_val_f32(g, id);
}

ggml_tensor* need(Model& m, const std::string& name, bool req = true) {
    ggml_tensor* t = ggml_get_tensor(m.meta, name.c_str());
    if (!t && req) die("the GGUF has no tensor " + name);
    return t;
}

std::set<const ggml_tensor*>& tp_mirrored() {
    static std::set<const ggml_tensor*> s;
    return s;
}

ggml_backend_meta_split_state tp_split_state(const ggml_tensor* t, void*) {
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
    auto whole = [&](int axis) {
        s.axis = (ggml_backend_meta_split_axis) axis;
        s.n_segments = 1;
        s.ne[0] = t->ne[axis] / 2;
        s.ne[1] = t->ne[axis] - s.ne[0];
        s.nr[0] = 1;
        return s;
    };
    if (n.rfind("blk.", 0) == 0) {
        if (ends(".ffn_gate.weight") || ends(".ffn_up.weight")) return whole(1);
        if (ends(".ffn_down.weight")) return whole(0);
        if (ends(".attn_q.weight") || ends(".attn_k.weight") || ends(".attn_v.weight") || ends(".attn_gate.weight"))
            return whole(1);
        if (ends(".attn_output.weight")) return whole(0);
        return s;
    }
    if (n.rfind("cache_k_l", 0) == 0 || n.rfind("cache_v_l", 0) == 0) return whole(0);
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
        const int64_t id = gguf_find_key(m.gguf, "general.architecture");
        const std::string arch = id >= 0 ? gguf_get_val_str(m.gguf, id) : "";
        if (arch != "muse-glimmer") die(m.o.model + " is '" + arch + "', not muse-glimmer");
    }
    Hp& h = m.hp;
    const std::string A = "muse-glimmer.";
    auto K = [&](const char* k) { return A + k; };
    h.n_layer = (int) kv_u32(m.gguf, K("block_count"));
    h.n_embd = (int) kv_u32(m.gguf, K("embedding_length"));
    h.n_ff = (int) kv_u32(m.gguf, K("feed_forward_length"));
    h.n_head = (int) kv_u32(m.gguf, K("attention.head_count"));
    h.n_head_kv = (int) kv_u32(m.gguf, K("attention.head_count_kv"));
    h.head_dim = (int) kv_u32(m.gguf, K("attention.key_length"));
    h.n_ctx_train = (int) kv_u32(m.gguf, K("context_length"), false, 1048576);
    h.swa = (int) kv_u32(m.gguf, K("attention.sliding_window"), false, 2048);
    h.eps = kv_f32(m.gguf, K("attention.layer_norm_rms_epsilon"), false, 1e-5f);
    h.rope_base = kv_f32(m.gguf, K("rope.freq_base"), false, 500000.0f);
    h.logit_scale = kv_f32(m.gguf, K("logit_scale"), false, 1.0f);
    h.softcap = kv_f32(m.gguf, K("final_logit_softcapping"), false, 0.0f);

    h.is_swa.assign(h.n_layer, true);
    {
        const int64_t pid = gguf_find_key(m.gguf, K("attention.sliding_window_pattern").c_str());
        if (pid >= 0 && gguf_get_arr_n(m.gguf, pid) > 0) {
            const size_t pn = gguf_get_arr_n(m.gguf, pid);
            const auto* pat = (const int8_t*) gguf_get_arr_data(m.gguf, pid);
            for (int i = 0; i < h.n_layer; ++i) h.is_swa[i] = pat[i % pn] != 0;
        } else {
            for (int i = 0; i < h.n_layer; ++i) h.is_swa[i] = ((i + 1) % 4) != 0;
        }
    }
    m.tok_embd = need(m, "token_embd.weight");
    h.n_vocab = (int) m.tok_embd->ne[1];

    // SWA ring: enough for swa + ubatch + draft block + multi-turn rollback
    m.swa_ring = 4096;
    while (m.swa_ring < h.swa + m.o.ubatch + 64) m.swa_ring *= 2;
    if (m.o.max_ctx >= 8192 && m.swa_ring < 8192) m.swa_ring = 8192;
    m.swa_pos.assign(m.swa_ring, -1);

    // ---- backends
    if (m.o.tp) {
        if (m.o.gpus.size() != 2) die("--tp takes two cards (--gpus 0,1)");
        ggml_backend_dev_t devs[2];
        for (int i = 0; i < 2; ++i) devs[i] = ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), m.o.gpus[i]);
        ggml_backend_dev_t meta = ggml_backend_meta_device(devs, 2, tp_split_state, &m.hp);
        ggml_backend_t b = ggml_backend_dev_init(meta, nullptr);
        if (!b) die("cannot start the meta backend over the two cards");
        m.gpu.push_back(b);
        m.o.gpus.resize(1);
    } else {
        for (int g : m.o.gpus) {
            ggml_backend_t b = ggml_backend_cuda_init(g);
            if (!b) die("cannot start the HIP backend on card " + std::to_string(g));
            m.gpu.push_back(b);
        }
    }
    m.cpu = ggml_backend_cpu_init();
    const int ng = (int) m.gpu.size();

    // ---- layer placement
    m.L.resize(h.n_layer);
    int split = h.n_layer;
    if (ng == 2) {
        if (m.o.split > 0) {
            split = m.o.split;
        } else {
            double f0 = (double) free_vram(m.o.gpus[0]);
            double f1 = (double) free_vram(m.o.gpus[1]);
            // Leave room on last card for DFlash2 drafter + output head + mmproj
            if (!m.o.dflash.empty()) {
                struct stat st{};
                if (::stat(m.o.dflash.c_str(), &st) == 0) f1 -= (double) st.st_size + 512.0 * 1048576.0;
            }
            if (!m.o.mmproj.empty() && !m.o.vision_cpu) {
                struct stat st{};
                if (::stat(m.o.mmproj.c_str(), &st) == 0) f1 -= (double) st.st_size + 256.0 * 1048576.0;
            }
            // Output head sits on last card
            if (ggml_tensor* out_t = need(m, "output.weight", false)) f1 -= (double) ggml_nbytes(out_t);
            f1 = std::max(f1, 2.0 * 1073741824.0);
            split = (int) std::lround(h.n_layer * f0 / (f0 + f1));
        }
        split = std::clamp(split, 1, h.n_layer - 1);
    }
    for (int il = 0; il < h.n_layer; ++il) {
        m.L[il].dev = (ng == 2 && il >= split) ? 1 : 0;
        m.L[il].swa = h.is_swa[il];
    }
    const int last = ng - 1;

    // ---- weights
    m.wctx.resize(ng + 1);
    for (auto& c : m.wctx) {
        ggml_init_params ip = {ggml_tensor_overhead() * 2048, nullptr, true};
        c = ggml_init(ip);
    }
    auto place = [&](const std::string& name, int dev, bool req = true) -> ggml_tensor* {
        ggml_tensor* t = need(m, name, req);
        if (!t) return nullptr;
        ggml_tensor* d = ggml_dup_tensor(m.wctx[dev < 0 ? ng : dev], t);
        ggml_set_name(d, name.c_str());
        return d;
    };
    m.tok_embd = place("token_embd.weight", m.o.tp ? -1 : 0);
    m.out_norm = place("output_norm.weight", last);
    m.output = place("output.weight", last);
    for (int il = 0; il < h.n_layer; ++il) {
        Layer& l = m.L[il];
        const int d = l.dev;
        auto P = [&](const char* suf) { return place("blk." + std::to_string(il) + "." + suf, d); };
        l.attn_norm = P("attn_norm.weight");
        l.post_attn_norm = P("post_attention_norm.weight");
        l.wq = P("attn_q.weight");
        l.wk = P("attn_k.weight");
        l.wv = P("attn_v.weight");
        l.wgate = P("attn_gate.weight");
        l.wo = P("attn_output.weight");
        l.q_norm = P("attn_q_norm.weight");
        l.k_norm = P("attn_k_norm.weight");
        l.ffn_norm = P("ffn_norm.weight");
        l.post_ffn_norm = P("post_ffw_norm.weight");
        l.ffn_gate = P("ffn_gate.weight");
        l.ffn_up = P("ffn_up.weight");
        l.ffn_down = P("ffn_down.weight");
    }

    for (int d = 0; d <= ng; ++d) {
        if (!ggml_get_first_tensor(m.wctx[d])) continue;
        ggml_backend_buffer_type_t bt = d < ng ? ggml_backend_get_default_buffer_type(m.gpu[d])
                                               : ggml_backend_cuda_host_buffer_type();
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(m.wctx[d], bt);
        if (!b) die("cannot allocate weights on " + std::string(d < ng ? "card " + std::to_string(m.o.gpus[d]) : "host"));
        ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        m.bufs.push_back(b);
    }

    const int fd = ::open(m.o.model.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open " + m.o.model);
    const size_t data_off = gguf_get_data_offset(m.gguf);
    std::vector<uint8_t> stage(64u << 20);
    size_t total = 0;
    for (ggml_context* wc : m.wctx) {
        for (ggml_tensor* t = ggml_get_first_tensor(wc); t; t = ggml_get_next_tensor(wc, t)) {
            const int64_t id = gguf_find_tensor(m.gguf, ggml_get_name(t));
            const size_t off = data_off + gguf_get_tensor_offset(m.gguf, id);
            const size_t n = ggml_nbytes(t);
            if (m.o.tp && stage.size() < n) stage.resize(n);
            for (size_t done = 0; done < n;) {
                const size_t c = std::min(stage.size(), n - done);
                if (::pread(fd, stage.data(), c, (off_t) (off + done)) != (ssize_t) c)
                    die("short read of " + std::string(ggml_get_name(t)));
                ggml_backend_tensor_set(t, stage.data(), done, c);
                done += c;
            }
            total += n;
        }
    }
    ::close(fd);

    // ---- KV caches: ring buffer for SWA layers, full max_ctx for global layers
    std::vector<ggml_context*> sctx(ng);
    for (auto& c : sctx) {
        ggml_init_params ip = {ggml_tensor_overhead() * 512, nullptr, true};
        c = ggml_init(ip);
    }
    int n_swa = 0, n_glob = 0;
    for (int il = 0; il < h.n_layer; ++il) {
        Layer& l = m.L[il];
        const int64_t cap = l.swa ? (int64_t) m.swa_ring : m.o.max_ctx;
        l.k_cache = ggml_new_tensor_2d(sctx[l.dev], m.o.kv_type, h.kv_dim(), cap);
        l.v_cache = ggml_new_tensor_2d(sctx[l.dev], m.o.kv_type, h.kv_dim(), cap);
        ggml_format_name(l.k_cache, "cache_k_l%d", il);
        ggml_format_name(l.v_cache, "cache_v_l%d", il);
        if (l.swa) ++n_swa;
        else ++n_glob;
    }
    size_t kv_bytes = 0;
    for (int d = 0; d < ng; ++d) {
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(sctx[d], m.gpu[d]);
        if (!b) die("cannot allocate KV cache on card " + std::to_string(m.o.gpus[d]));
        ggml_backend_buffer_clear(b, 0);
        kv_bytes += ggml_backend_buffer_get_size(b);
        m.bufs.push_back(b);
    }

    m.bk = m.gpu;
    m.bk.push_back(m.cpu);
    std::fprintf(stderr,
                 "glimmer: %d layers (%d SWA-%d ring %d, %d global %lld), embd %d, ff %d, heads %d/%d, vocab %d; "
                 "weights %.2f GiB in %.1f s; KV %s %.2f GiB; %s\n",
                 h.n_layer, n_swa, h.swa, m.swa_ring, n_glob, (long long) m.o.max_ctx, h.n_embd, h.n_ff, h.n_head,
                 h.n_head_kv, h.n_vocab, total / 1073741824.0, ms_since(t0) / 1000, ggml_type_name(m.o.kv_type),
                 kv_bytes / 1073741824.0,
                 m.o.tp ? "TP=2"
                        : (ng == 2 ? ("layers 0-" + std::to_string(split - 1) + " on card " +
                                      std::to_string(m.o.gpus[0]) + ", rest on card " + std::to_string(m.o.gpus[1]))
                                         .c_str()
                                   : ("card " + std::to_string(m.o.gpus[0])).c_str()));
}

void load_drafter(Model& m) {
    auto d = std::make_unique<Drafter>();
    gguf_init_params gp = {true, &d->meta};
    d->gguf = gguf_init_from_file(m.o.dflash.c_str(), gp);
    if (!d->gguf) die("cannot read " + m.o.dflash);
    {
        const int64_t id = gguf_find_key(d->gguf, "general.architecture");
        const std::string arch = id >= 0 ? gguf_get_val_str(d->gguf, id) : "";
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
    d->rank = (int) u("dflash.selector_rank", false, 256);
    d->top_k = (int) u("dflash.selector_top_k", false, 16);
    d->swa = (int) u("dflash.attention.sliding_window", false, 2048);
    d->eps = kv_f32(d->gguf, "dflash.attention.layer_norm_rms_epsilon", false, 1e-5f);
    d->rope_base = kv_f32(d->gguf, "dflash.rope.freq_base", false, 500000.0f);
    d->logit_scale = kv_f32(d->gguf, "dflash.logit_scale", false, 0.0f);
    d->softcap = kv_f32(d->gguf, "dflash.final_logit_softcapping", false, 0.0f);
    {
        int64_t id = gguf_find_key(d->gguf, "tokenizer.ggml.mask_token_id");
        if (id >= 0) d->mask_id = (int32_t) gguf_get_val_u32(d->gguf, id);
        id = gguf_find_key(d->gguf, "dflash.target_layers");
        if (id < 0) die("the drafter has no dflash.target_layers");
        const int n = (int) gguf_get_arr_n(d->gguf, id);
        const int32_t* v = (const int32_t*) gguf_get_arr_data(d->gguf, id);
        d->target_layers.assign(v, v + n);
        id = gguf_find_key(d->gguf, "dflash.attention.causal");
        d->causal = id >= 0 && gguf_get_val_bool(d->gguf, id);
    }
    if (d->n_embd != m.hp.n_embd) die("drafter width does not match model");
    if (d->conv_k != 2) die("DFlash2 conv_kernel_size != 2 not supported");
    d->ring = 4096;
    while (d->ring < d->swa + d->block + 64) d->ring *= 2;
    m.o.dflash_n = std::clamp(m.o.dflash_n, 1, d->block - 1);

    const int dev = (int) m.gpu.size() - 1;
    ggml_init_params ip = {ggml_tensor_overhead() * 256, nullptr, true};
    ggml_context* wc = ggml_init(ip);
    auto P = [&](const std::string& name) -> ggml_tensor* {
        ggml_tensor* t = ggml_get_tensor(d->meta, name.c_str());
        if (!t) die("drafter missing tensor " + name);
        ggml_tensor* x = ggml_dup_tensor(wc, t);
        ggml_set_name(x, name.c_str());
        return x;
    };
    d->fc = P("fc.weight");
    const int64_t nt = (int64_t) d->target_layers.size();
    if (d->fc->ne[0] == (nt + 1) * d->n_embd) d->final_norm = true;
    else if (d->fc->ne[0] != nt * d->n_embd) die("drafter fc.weight width mismatch");
    d->enc_norm = P("enc.output_norm.weight");
    d->out_norm = P("output_norm.weight");
    d->sel_hidden = P("selector_hidden.weight");
    d->sel_prev = P("selector_predecessor.weight");
    d->sel_next = P("selector_successor.weight");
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
        l.attn_conv_base = B("attn_conv_base");
        l.attn_conv_proj = B("attn_conv_proj.weight");
        l.ffn_norm = B("ffn_norm.weight");
        l.ffn_gate = B("ffn_gate.weight");
        l.ffn_up = B("ffn_up.weight");
        l.ffn_down = B("ffn_down.weight");
        l.ffn_conv_base = B("ffn_conv_base");
        l.ffn_conv_proj = B("ffn_conv_proj.weight");
    }
    for (ggml_tensor* t = ggml_get_first_tensor(wc); t; t = ggml_get_next_tensor(wc, t)) tp_mirrored().insert(t);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(wc, ggml_backend_get_default_buffer_type(m.gpu[dev]));
    if (!b) die("cannot allocate drafter weights");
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
            die("short read of drafter " + std::string(ggml_get_name(t)));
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
    if (!rb) die("cannot allocate drafter KV ring");
    ggml_backend_buffer_clear(rb, 0);
    d->ring_buf = rb;
    m.bufs.push_back(rb);
    d->ring_pos.assign(d->ring, -1);

    std::fprintf(stderr, "glimmer: DFlash2 drafter %d layers, block %d (%d drafts), top-%d, window %d (ring %d), layers",
                 d->n_layer, d->block, m.o.dflash_n, d->top_k, d->swa, d->ring);
    for (int t : d->target_layers) std::fprintf(stderr, " %d", t);
    std::fprintf(stderr, "; %.2f GiB\n", total / 1073741824.0);
    m.df = std::move(d);
}

// ---------------------------------------------------------------------------------------------------------------- graphs
ggml_tensor* rms(ggml_context* c, ggml_tensor* x, ggml_tensor* w, float eps) {
    x = ggml_rms_norm(c, x, eps);
    return w ? ggml_mul(c, x, w) : x;
}

int pad_kv(int64_t n, int64_t cap) { return (int) std::min<int64_t>(cap, (n + 255) / 256 * 256); }

struct Inputs {
    ggml_tensor *tok = nullptr, *pos = nullptr;
    ggml_tensor *mask_full = nullptr, *mask_swa = nullptr;
    ggml_tensor *kv_idx = nullptr, *swa_idx = nullptr, *out_ids = nullptr;
    ggml_tensor *ring_idx = nullptr, *anchor = nullptr;
    ggml_tensor *img = nullptr, *img_idx = nullptr;
};

struct Built {
    std::string key;
    ggml_context* ctx = nullptr;
    ggml_cgraph* gf = nullptr;
    ggml_backend_sched_t sched = nullptr;
    Inputs in;
    ggml_tensor *logits = nullptr, *argmax = nullptr, *probs = nullptr;
    bool tp = false;
    ~Built() {
        if (tp) ggml_backend_meta_release_views(this);
        if (ctx) ggml_free(ctx);
    }
};

struct Graphs {
    ggml_backend_sched_t sched[2] = {nullptr, nullptr};  // 0: trunk, 1: DFlash2
    std::unique_ptr<Built> live[2];
    bool tp = false;

    std::pair<Built*, bool> get(Model& m, const std::string& key, int kind) {
        if (!sched[kind])
            sched[kind] = ggml_backend_sched_new(m.bk.data(), nullptr, (int) m.bk.size(), GRAPH_NODES, false, false);
        if (live[kind] && live[kind]->key == key && !std::getenv("ALMOND_GLIMMER_NO_REUSE"))
            return {live[kind].get(), true};
        ggml_backend_sched_reset(sched[kind]);
        live[kind] = std::make_unique<Built>();
        live[kind]->tp = tp = m.o.tp;
        live[kind]->key = key;
        live[kind]->sched = sched[kind];
        return {live[kind].get(), false};
    }
    void alloc(int kind, Built* b) {
        if (tp) ggml_backend_meta_set_view_owner(b);
        const bool ok = ggml_backend_sched_alloc_graph(sched[kind], b->gf);
        if (tp) ggml_backend_meta_set_view_owner(nullptr);
        if (!ok) die("cannot allocate graph (" + b->key + ")");
    }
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
    ggml_init_params ip = {
        ggml_tensor_overhead() * GRAPH_NODES + ggml_graph_overhead_custom(GRAPH_NODES, false),
        nullptr, true
    };
    return ggml_init(ip);
}

ggml_tensor* df_conv(ggml_context* c, const Drafter& d, ggml_tensor* x, ggml_tensor* dyn, ggml_tensor* base, int side,
                     int B) {
    const int64_t E = x->ne[0], G = E / d.conv_g, K = d.conv_k;
    x = ggml_cont(c, x);
    ggml_tensor* co = ggml_reshape_4d(c, ggml_cont(c, dyn), G, K, 2, B);
    co = ggml_cont(c, ggml_view_3d(c, co, G, K, B, co->nb[1], co->nb[3], side * co->nb[2]));
    co = ggml_repeat_4d(c, ggml_reshape_4d(c, co, 1, G, K, B), d.conv_g, G, K, B);
    ggml_tensor* bs = ggml_reshape_4d(c, ggml_view_1d(c, base, E * K, side * base->nb[2]), d.conv_g, G, K, 1);
    ggml_tensor* w = ggml_add(c, co, bs);
    ggml_tensor* out = nullptr;
    for (int t = 0; t < std::min<int64_t>(K, B); ++t) {
        ggml_tensor* vals = x;
        if (t > 0) vals = ggml_pad_ext(c, ggml_view_2d(c, x, E, B - t, x->nb[1], 0), 0, 0, t, 0, 0, 0, 0, 0);
        ggml_tensor* wt = ggml_reshape_2d(
            c,
            ggml_cont(c, ggml_view_4d(c, w, d.conv_g, G, 1, B, w->nb[1], w->nb[2], w->nb[3], t * w->nb[2])),
            E, B);
        ggml_tensor* term = ggml_mul(c, wt, vals);
        out = out ? ggml_add(c, out, term) : term;
    }
    return out;
}

Built& trunk_graph(Model& m, Graphs& G, int n, int64_t pos0, int m_rows, bool want_logits, bool want_ppl,
                   int n_img = 0) {
    const Hp& h = m.hp;
    const int n_kv_full = pad_kv(pos0 + n, m.o.max_ctx);
    const int n_kv_swa = (pos0 + n <= m.swa_ring) ? pad_kv(pos0 + n, m.swa_ring) : m.swa_ring;
    const bool inject = m.df && !want_ppl;
    char key[160];
    std::snprintf(key, sizeof key, "t n%d kv%d sw%d m%d L%d P%d D%d I%d", n, n_kv_full, n_kv_swa, m_rows, want_logits,
                  want_ppl, inject, n_img);
    auto [bp, hit] = G.get(m, key, 0);
    Built& b = *bp;
    if (hit) return b;

    b.ctx = graph_ctx();
    ggml_context* c = b.ctx;
    b.gf = ggml_new_graph_custom(c, GRAPH_NODES, false);
    ggml_cgraph* gf = b.gf;
    Inputs& in = b.in;

    in.tok = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    in.pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    in.mask_full = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv_full, n);
    in.mask_swa = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv_swa, n);
    in.kv_idx = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    in.swa_idx = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    in.out_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, m_rows);
    for (ggml_tensor* t : {in.tok, in.pos, in.mask_full, in.mask_swa, in.kv_idx, in.swa_idx, in.out_ids})
        ggml_set_input(t);
    if (inject) {
        in.ring_idx = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
        ggml_set_input(in.ring_idx);
    }

    ggml_tensor* x = ggml_get_rows(c, m.tok_embd, in.tok);
    if (n_img > 0) {
        in.img = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.n_embd, n_img);
        in.img_idx = ggml_new_tensor_1d(c, GGML_TYPE_I64, n_img);
        ggml_set_input(in.img);
        ggml_set_input(in.img_idx);
        x = ggml_set_rows(c, x, in.img, in.img_idx);
    }
    // Weightless embd_norm (muse-glimmer.cpp:70)
    x = ggml_rms_norm(c, x, h.eps);

    const int D = h.head_dim;
    const float kq_scale = 1.0f / std::sqrt((float) D);
    const size_t kv_row = ggml_row_size(m.o.kv_type, h.kv_dim());
    const size_t kv_hrow = ggml_row_size(m.o.kv_type, D);
    std::vector<ggml_tensor*> feats(inject ? m.df->target_layers.size() : 0, nullptr);

    for (int il = 0; il < h.n_layer; ++il) {
        Layer& l = m.L[il];
        for (size_t k = 0; k < feats.size(); ++k)
            if (m.df->target_layers[k] == il) feats[k] = x;

        ggml_tensor* inpSA = x;
        ggml_tensor* attn_inp = rms(c, inpSA, l.attn_norm, h.eps);

        ggml_tensor* q = ggml_reshape_3d(c, ggml_mul_mat(c, l.wq, attn_inp), D, h.n_head, n);
        ggml_tensor* k = ggml_reshape_3d(c, ggml_mul_mat(c, l.wk, attn_inp), D, h.n_head_kv, n);
        ggml_tensor* v = ggml_reshape_3d(c, ggml_mul_mat(c, l.wv, attn_inp), D, h.n_head_kv, n);

        q = rms(c, q, l.q_norm, h.eps);
        k = rms(c, k, l.k_norm, h.eps);

        // RoPE on SWA layers only; global layers are NoPE
        if (l.swa) {
            q = ggml_rope_ext(c, q, in.pos, nullptr, D, GGML_ROPE_TYPE_NORMAL, h.n_ctx_train, h.rope_base, 1.0f, 0.0f,
                              1.0f, 32.0f, 1.0f);
            k = ggml_rope_ext(c, k, in.pos, nullptr, D, GGML_ROPE_TYPE_NORMAL, h.n_ctx_train, h.rope_base, 1.0f, 0.0f,
                              1.0f, 32.0f, 1.0f);
        }

        ggml_tensor* idx = l.swa ? in.swa_idx : in.kv_idx;
        const int n_kv = l.swa ? n_kv_swa : n_kv_full;
        ggml_tensor* mask = l.swa ? in.mask_swa : in.mask_full;

        ggml_build_forward_expand(gf, ggml_set_rows(c, l.k_cache, ggml_reshape_2d(c, k, h.kv_dim(), n), idx));
        ggml_build_forward_expand(gf, ggml_set_rows(c, l.v_cache, ggml_reshape_2d(c, v, h.kv_dim(), n), idx));

        ggml_tensor* kk = ggml_permute(c, ggml_view_3d(c, l.k_cache, D, h.n_head_kv, n_kv, kv_hrow, kv_row, 0), 0, 2, 1, 3);
        ggml_tensor* vv = ggml_permute(c, ggml_view_3d(c, l.v_cache, D, h.n_head_kv, n_kv, kv_hrow, kv_row, 0), 0, 2, 1, 3);
        ggml_tensor* qq = ggml_permute(c, q, 0, 2, 1, 3);

        ggml_tensor* cur = ggml_flash_attn_ext(c, qq, kk, vv, mask, kq_scale, 0.0f, 0.0f);
        cur = ggml_reshape_2d(c, cur, h.q_dim(), n);

        // Attention output gate: sigmoid(wgate @ attn_inp) * attn_out -> wo
        ggml_tensor* gate = ggml_sigmoid(c, ggml_mul_mat(c, l.wgate, attn_inp));
        cur = ggml_mul(c, cur, gate);
        cur = ggml_mul_mat(c, l.wo, cur);

        cur = rms(c, cur, l.post_attn_norm, POST_NORM_EPS);
        ggml_tensor* ffn_inp = ggml_add(c, cur, inpSA);

        cur = rms(c, ffn_inp, l.ffn_norm, h.eps);
        cur = ggml_mul_mat(c, l.ffn_down, ggml_swiglu_split(c, ggml_mul_mat(c, l.ffn_gate, cur),
                                                            ggml_mul_mat(c, l.ffn_up, cur)));
        cur = rms(c, cur, l.post_ffn_norm, POST_NORM_EPS);
        x = ggml_add(c, cur, ffn_inp);
    }

    ggml_tensor* hn = rms(c, x, m.out_norm, h.eps);

    // Inject target hidden features into DFlash2 drafter's KV ring
    if (inject) {
        const Drafter& d = *m.df;
        ggml_tensor* f = feats[0];
        for (size_t k = 1; k < feats.size(); ++k) f = ggml_concat(c, f, feats[k], 0);
        if (d.final_norm) f = ggml_concat(c, f, hn, 0);
        ggml_tensor* g = rms(c, ggml_mul_mat(c, d.fc, f), d.enc_norm, d.eps);
        for (const DfLayer& dl : d.L) {
            ggml_tensor* k = ggml_reshape_3d(c, ggml_mul_mat(c, dl.wk, g), d.head_dim, d.n_head_kv, n);
            k = rms(c, k, dl.k_norm, d.eps);
            k = ggml_rope_ext(c, k, in.pos, nullptr, d.head_dim, GGML_ROPE_TYPE_NEOX, h.n_ctx_train, d.rope_base,
                              1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_tensor* v = ggml_mul_mat(c, dl.wv, g);
            ggml_build_forward_expand(gf, ggml_set_rows(c, dl.k_ring, ggml_reshape_2d(c, k, d.kv_dim(), n), in.ring_idx));
            ggml_build_forward_expand(gf, ggml_set_rows(c, dl.v_ring, v, in.ring_idx));
        }
    }

    ggml_tensor* rows = (m_rows == n) ? hn : ggml_get_rows(c, hn, in.out_ids);
    ggml_tensor* logits = ggml_mul_mat(c, m.output, rows);
    if (h.logit_scale != 1.0f && h.logit_scale != 0.0f) logits = ggml_scale(c, logits, h.logit_scale);
    if (h.softcap > 0.0f) {
        logits = ggml_scale(c, logits, 1.0f / h.softcap);
        logits = ggml_tanh(c, logits);
        logits = ggml_scale(c, logits, h.softcap);
    }
    b.logits = logits;

    if (want_ppl) {
        b.probs = ggml_soft_max(c, logits);
        ggml_set_output(b.probs);
        ggml_build_forward_expand(gf, b.probs);
        if (!m.o.dump_logits.empty()) ggml_set_output(logits);
    } else {
        b.argmax = ggml_argmax(c, logits);
        ggml_set_output(b.argmax);
        ggml_build_forward_expand(gf, b.argmax);
        if (want_logits) {
            ggml_set_output(logits);
            ggml_build_forward_expand(gf, logits);
        }
    }
    G.alloc(0, &b);
    return b;
}

Built& df_graph(Model& m, Graphs& G, int B) {
    const Drafter& d = *m.df;
    char key[64];
    std::snprintf(key, sizeof key, "df B%d", B);
    auto [bp, hit] = G.get(m, key, 1);
    Built& b = *bp;
    if (hit) return b;

    b.ctx = graph_ctx();
    ggml_context* c = b.ctx;
    b.gf = ggml_new_graph_custom(c, GRAPH_NODES, false);
    ggml_cgraph* gf = b.gf;
    Inputs& in = b.in;

    in.tok = ggml_new_tensor_1d(c, GGML_TYPE_I32, B);
    in.pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, B);
    in.mask_swa = ggml_new_tensor_2d(c, GGML_TYPE_F16, d.ring, B);
    in.ring_idx = ggml_new_tensor_1d(c, GGML_TYPE_I64, B);
    in.anchor = ggml_new_tensor_2d(c, GGML_TYPE_I32, d.top_k, 1);
    for (ggml_tensor* t : {in.tok, in.pos, in.mask_swa, in.ring_idx, in.anchor}) ggml_set_input(t);

    const int D = d.head_dim;
    const size_t row = ggml_row_size(GGML_TYPE_F16, d.kv_dim()), hrow = ggml_row_size(GGML_TYPE_F16, D);
    ggml_tensor* x = ggml_get_rows(c, m.tok_embd, in.tok);

    for (const DfLayer& l : d.L) {
        ggml_tensor* nn = rms(c, x, l.attn_norm, d.eps);
        ggml_tensor* adyn = ggml_mul_mat(c, l.attn_conv_proj, nn);
        nn = df_conv(c, d, nn, adyn, l.attn_conv_base, 0, B);

        ggml_tensor* q = ggml_reshape_3d(c, ggml_mul_mat(c, l.wq, nn), D, d.n_head, B);
        ggml_tensor* k = ggml_reshape_3d(c, ggml_mul_mat(c, l.wk, nn), D, d.n_head_kv, B);
        ggml_tensor* v = ggml_mul_mat(c, l.wv, nn);
        q = rms(c, q, l.q_norm, d.eps);
        k = rms(c, k, l.k_norm, d.eps);
        q = ggml_rope_ext(c, q, in.pos, nullptr, D, GGML_ROPE_TYPE_NEOX, m.hp.n_ctx_train, d.rope_base, 1.0f, 0.0f,
                          1.0f, 32.0f, 1.0f);
        k = ggml_rope_ext(c, k, in.pos, nullptr, D, GGML_ROPE_TYPE_NEOX, m.hp.n_ctx_train, d.rope_base, 1.0f, 0.0f,
                          1.0f, 32.0f, 1.0f);

        ggml_build_forward_expand(gf, ggml_set_rows(c, l.k_ring, ggml_reshape_2d(c, k, d.kv_dim(), B), in.ring_idx));
        ggml_build_forward_expand(gf, ggml_set_rows(c, l.v_ring, v, in.ring_idx));
        ggml_tensor* kk = ggml_permute(c, ggml_view_3d(c, l.k_ring, D, d.n_head_kv, d.ring, hrow, row, 0), 0, 2, 1, 3);
        ggml_tensor* vv = ggml_permute(c, ggml_view_3d(c, l.v_ring, D, d.n_head_kv, d.ring, hrow, row, 0), 0, 2, 1, 3);
        ggml_tensor* o = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), kk, vv, in.mask_swa,
                                             1.0f / std::sqrt((float) D), 0.0f, 0.0f);
        o = ggml_mul_mat(c, l.wo, ggml_reshape_2d(c, o, D * d.n_head, B));
        o = df_conv(c, d, o, adyn, l.attn_conv_base, 1, B);
        ggml_tensor* fi = ggml_add(c, o, x);

        ggml_tensor* cur = rms(c, fi, l.ffn_norm, d.eps);
        ggml_tensor* fdyn = ggml_mul_mat(c, l.ffn_conv_proj, cur);
        cur = df_conv(c, d, cur, fdyn, l.ffn_conv_base, 0, B);
        cur = ggml_mul_mat(c, l.ffn_down, ggml_swiglu_split(c, ggml_mul_mat(c, l.ffn_gate, cur),
                                                            ggml_mul_mat(c, l.ffn_up, cur)));
        cur = df_conv(c, d, cur, fdyn, l.ffn_conv_base, 1, B);
        x = ggml_add(c, cur, fi);
    }

    ggml_tensor* emb = rms(c, x, d.out_norm, d.eps);
    ggml_tensor* logits = ggml_mul_mat(c, m.output, emb);
    if (d.logit_scale != 0.0f) logits = ggml_scale(c, logits, d.logit_scale);
    if (d.softcap > 0.0f) {
        logits = ggml_scale(c, logits, 1.0f / d.softcap);
        logits = ggml_tanh(c, logits);
        logits = ggml_scale(c, logits, d.softcap);
    }

    const int K = d.top_k, R = d.rank, P = B - 1;
    ggml_tensor* cand = ggml_top_k(c, logits, K);
    ggml_tensor* succ_ids = ggml_cont(c, ggml_view_2d(c, cand, K, P, cand->nb[1], cand->nb[1]));
    ggml_tensor* pred_ids = P > 1
        ? ggml_concat(c, in.anchor, ggml_cont(c, ggml_view_2d(c, cand, K, P - 1, cand->nb[1], cand->nb[1])), 1)
        : in.anchor;

    ggml_tensor* unary = ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, logits, 1, logits->ne[0], B), cand),
                                         K, B);
    ggml_tensor* gate = ggml_mul_mat(c, d.sel_hidden, emb);
    ggml_tensor* succ = ggml_reshape_3d(c, ggml_get_rows(c, d.sel_next, ggml_reshape_1d(c, succ_ids, K * P)), R, K, P);
    ggml_tensor* pred = ggml_reshape_3d(c, ggml_get_rows(c, d.sel_prev, ggml_reshape_1d(c, ggml_cont(c, pred_ids), K * P)),
                                        R, K, P);
    ggml_tensor* g1 = ggml_reshape_3d(c, ggml_cont(c, ggml_view_2d(c, gate, R, P, gate->nb[1], gate->nb[1])), R, 1, P);
    ggml_tensor* cond = ggml_mul(c, pred, g1);
    ggml_tensor* score = ggml_mul_mat(c, succ, cond);
    ggml_tensor* u1 = ggml_reshape_3d(c, ggml_cont(c, ggml_view_2d(c, unary, K, P, unary->nb[1], unary->nb[1])), K, 1, P);
    score = ggml_add(c, score, u1);

    b.argmax = cand;
    b.probs = score;
    ggml_set_output(cand);
    ggml_set_output(score);
    ggml_build_forward_expand(gf, cand);
    ggml_build_forward_expand(gf, score);
    G.alloc(1, &b);
    return b;
}

// ---------------------------------------------------------------------------------------------------------------- sampling
struct Sampling {
    float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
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
        const int k = std::clamp(s.top_k, 1, 64);
        cand.clear();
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

// ---------------------------------------------------------------------------------------------------------------- engine
struct Engine {
    Model m;
    Graphs G;
    Sampler smp;
    GrammarVocab gvoc;
    GrammarMask gm;
    std::vector<float> gbuf;
    bool gcut = false;

    std::vector<int32_t> cache;
    std::vector<int64_t> ckey;
    std::vector<float> img_buf;
    struct VisCacheEntry {
        uint64_t hash = 0;
        std::string key;
        int32_t width = 0, height = 0;
        size_t rgb_bytes = 0;
        int32_t n_out = 0;
        std::vector<float> embd;
    };
    std::vector<VisCacheEntry> vis_cache;
    size_t vis_cache_max = []() -> size_t {
        if (const char* s = std::getenv("ALMOND_VISION_CACHE")) {
            const int v = std::atoi(s);
            return v > 0 ? (size_t) v : 0;
        }
        return 256;
    }();
    std::atomic<bool>* stop = nullptr;
    int64_t drafts_offered = 0, drafts_accepted = 0;
    int64_t nan_events = 0;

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

    void clear() {
        cache.clear();
        ckey.clear();
        std::fill(m.swa_pos.begin(), m.swa_pos.end(), -1);
        if (m.df) {
            std::fill(m.df->ring_pos.begin(), m.df->ring_pos.end(), -1);
            if (m.df->ring_buf) ggml_backend_buffer_clear(m.df->ring_buf, 0);
        }
    }

    void set_trunk_inputs(const Inputs& in, const int32_t* tok, int n, int64_t pos0, int m_rows) {
        const int n_kv_full = pad_kv(pos0 + n, m.o.max_ctx);
        const int n_kv_swa = (pos0 + n <= m.swa_ring) ? pad_kv(pos0 + n, m.swa_ring) : m.swa_ring;
        ggml_backend_tensor_set(in.tok, tok, 0, (size_t) n * 4);

        std::vector<int32_t> pos(n);
        std::vector<int64_t> gidx(n), sidx(n);
        for (int i = 0; i < n; ++i) {
            const int64_t p = pos0 + i;
            pos[i] = (int32_t) p;
            gidx[i] = p;
            sidx[i] = p % m.swa_ring;
            m.swa_pos[sidx[i]] = p;
        }
        ggml_backend_tensor_set(in.pos, pos.data(), 0, (size_t) n * 4);
        ggml_backend_tensor_set(in.kv_idx, gidx.data(), 0, (size_t) n * 8);
        ggml_backend_tensor_set(in.swa_idx, sidx.data(), 0, (size_t) n * 8);

        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
        static thread_local std::vector<ggml_fp16_t> mfull, mswa;
        mfull.resize((size_t) n_kv_full * n);
        for (int i = 0; i < n; ++i) {
            const int64_t q = pos0 + i;
            const int64_t ok = std::min<int64_t>(q + 1, n_kv_full);
            ggml_fp16_t* row = mfull.data() + (size_t) i * n_kv_full;
            std::fill_n(row, ok, zero);
            std::fill_n(row + ok, n_kv_full - ok, ninf);
        }
        ggml_backend_tensor_set(in.mask_full, mfull.data(), 0, mfull.size() * 2);

        mswa.resize((size_t) n_kv_swa * n);
        for (int i = 0; i < n; ++i) {
            const int64_t q = pos0 + i;
            ggml_fp16_t* row = mswa.data() + (size_t) i * n_kv_swa;
            if (pos0 + n <= m.swa_ring) {
                const int64_t lo = std::max<int64_t>(0, q - m.hp.swa + 1);
                const int64_t hi = std::min<int64_t>(q + 1, n_kv_swa);
                std::fill_n(row, lo, ninf);
                std::fill_n(row + lo, std::max<int64_t>(0, hi - lo), zero);
                std::fill_n(row + hi, n_kv_swa - hi, ninf);
            } else {
                for (int cidx = 0; cidx < n_kv_swa; ++cidx) {
                    const int64_t p = m.swa_pos[cidx];
                    row[cidx] = (p >= 0 && p <= q && q - p < m.hp.swa) ? zero : ninf;
                }
            }
        }
        ggml_backend_tensor_set(in.mask_swa, mswa.data(), 0, mswa.size() * 2);

        if (in.out_ids->buffer) {
            std::vector<int32_t> out(m_rows);
            for (int i = 0; i < m_rows; ++i) out[i] = (m_rows == 1) ? (n - 1) : i;
            ggml_backend_tensor_set(in.out_ids, out.data(), 0, out.size() * 4);
        }
        if (in.ring_idx) {
            std::vector<int64_t> ri(n);
            for (int i = 0; i < n; ++i) {
                ri[i] = (pos0 + i) % m.df->ring;
                m.df->ring_pos[ri[i]] = pos0 + i;
            }
            ggml_backend_tensor_set(in.ring_idx, ri.data(), 0, ri.size() * 8);
        }
    }

    const int64_t* rq_key = nullptr;
    const int32_t* rq_img = nullptr;

    void trunk(const int32_t* tok, int n, int m_rows, std::vector<int32_t>* am, std::vector<float>* lg) {
        const int64_t pos0 = (int64_t) cache.size();
        if (pos0 + n > m.o.max_ctx - 1) die("context is full (" + std::to_string(m.o.max_ctx) + ")");
        std::vector<int64_t> iidx;
        std::vector<float> irows;
        if (rq_img) {
            for (int i = 0; i < n; ++i) {
                if (rq_img[i] >= 0) {
                    iidx.push_back(i);
                    const size_t off = (size_t) rq_img[i] * m.hp.n_embd;
                    irows.insert(irows.end(), img_buf.begin() + off, img_buf.begin() + off + m.hp.n_embd);
                }
            }
        }
        Built& b = trunk_graph(m, G, n, pos0, m_rows, lg != nullptr, false, (int) iidx.size());
        set_trunk_inputs(b.in, tok, n, pos0, m_rows);
        if (!iidx.empty()) {
            ggml_backend_tensor_set(b.in.img, irows.data(), 0, irows.size() * 4);
            ggml_backend_tensor_set(b.in.img_idx, iidx.data(), 0, iidx.size() * 8);
        }
        if (ggml_backend_sched_graph_compute(b.sched, b.gf) != GGML_STATUS_SUCCESS) die("trunk graph failed");
        if (am) {
            am->resize(m_rows);
            ggml_backend_tensor_get(b.argmax, am->data(), 0, (size_t) m_rows * 4);
        }
        if (lg) {
            lg->resize((size_t) m_rows * m.hp.n_vocab);
            ggml_backend_tensor_get(b.logits, lg->data(), 0, lg->size() * 4);
        }
        cache.insert(cache.end(), tok, tok + n);
        if (rq_key) ckey.insert(ckey.end(), rq_key, rq_key + n);
        else ckey.insert(ckey.end(), tok, tok + n);
    }

    void keep_window(int n, int keep) {
        const int64_t new_len = (int64_t) cache.size() - (n - keep);
        for (int64_t p = new_len; p < (int64_t) cache.size(); ++p) {
            const int64_t sc = p % m.swa_ring;
            if (m.swa_pos[sc] == p) m.swa_pos[sc] = -1;
            if (m.df) {
                const int64_t rc = p % m.df->ring;
                if (m.df->ring_pos[rc] == p) m.df->ring_pos[rc] = -1;
            }
        }
        cache.resize((size_t) new_len);
        ckey.resize((size_t) new_len);
    }

    void df_draft(int32_t t, int64_t L, std::vector<int32_t>& out) {
        Drafter& d = *m.df;
        const int B = m.o.dflash_n + 1, K = d.top_k;
        Built& b = df_graph(m, G, B);
        std::vector<int32_t> tok(B, d.mask_id), pos(B), anc(K, t);
        std::vector<int64_t> ri(B);
        tok[0] = t;
        for (int i = 0; i < B; ++i) {
            pos[i] = (int32_t) (L + i);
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
                row[cidx] = (p >= 0 && p <= (d.causal ? q : L + B - 1) && q - p < d.swa) ? zero : ninf;
            }
        }
        ggml_backend_tensor_set(b.in.tok, tok.data(), 0, tok.size() * 4);
        ggml_backend_tensor_set(b.in.pos, pos.data(), 0, pos.size() * 4);
        ggml_backend_tensor_set(b.in.ring_idx, ri.data(), 0, ri.size() * 8);
        ggml_backend_tensor_set(b.in.anchor, anc.data(), 0, anc.size() * 4);
        ggml_backend_tensor_set(b.in.mask_swa, mask.data(), 0, mask.size() * 2);
        if (ggml_backend_sched_graph_compute(b.sched, b.gf) != GGML_STATUS_SUCCESS) die("DFlash2 graph failed");

        std::vector<int32_t> cand((size_t) K * B);
        std::vector<float> score((size_t) K * K * (B - 1));
        ggml_backend_tensor_get(b.argmax, cand.data(), 0, cand.size() * 4);
        ggml_backend_tensor_get(b.probs, score.data(), 0, score.size() * 4);
        bool bad = false;
        for (float v : score) {
            if (!std::isfinite(v)) { bad = true; break; }
        }
        if (bad) {
            ++nan_events;
            std::fprintf(stderr, "glimmer: non-finite DFlash2 draft score (pos %lld, total %lld)\n",
                         (long long) L, (long long) nan_events);
            if (nan_events == 1 || (nan_events % 64) == 0) {
                std::printf("NAN %lld dflash_score pos=%lld\n", (long long) nan_events, (long long) L);
                std::fflush(stdout);
            }
        }
        out.clear();
        int pred = 0;
        for (int i = 1; i < B; ++i) {
            const float* sc = score.data() + (size_t) (i - 1) * K * K + (size_t) pred * K;
            pred = (int) (std::max_element(sc, sc + K) - sc);
            out.push_back(cand[(size_t) i * K + pred]);
        }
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

        // Prefix reuse: valid up to common prefix length provided SWA & DFlash2 rings still hold [common - swa, common)
        size_t common = 0;
        const size_t lim = std::min(ckey.size(), ids.size() > 0 ? ids.size() - 1 : 0);
        while (common < lim && ckey[common] == keys[common]) ++common;
        if (common > 0) {
            bool swa_ok = true;
            const int64_t w0 = std::max<int64_t>(0, (int64_t) common - m.hp.swa);
            for (int64_t p = w0; p < (int64_t) common; ++p)
                if (m.swa_pos[p % m.swa_ring] != p) { swa_ok = false; break; }
            if (swa_ok && m.df) {
                const int64_t dw0 = std::max<int64_t>(0, (int64_t) common - m.df->swa);
                for (int64_t p = dw0; p < (int64_t) common; ++p)
                    if (m.df->ring_pos[p % m.df->ring] != p) { swa_ok = false; break; }
            }
            if (!swa_ok) {
                common = 0;
                clear();
            } else if (common < cache.size()) {
                for (int64_t p = (int64_t) common; p < (int64_t) cache.size(); ++p) {
                    if (m.swa_pos[p % m.swa_ring] == p) m.swa_pos[p % m.swa_ring] = -1;
                    if (m.df && m.df->ring_pos[p % m.df->ring] == p) m.df->ring_pos[p % m.df->ring] = -1;
                }
                cache.resize(common);
                ckey.resize(common);
            }
        } else if (!cache.empty()) {
            clear();
        }
        po.reused = (int64_t) common;

        size_t at = cache.size();
        const int64_t total = (int64_t) ids.size();
        while (at < ids.size()) {
            const int64_t depth = pad_kv((int64_t) at + m.o.ubatch, m.o.max_ctx);
            int win = m.o.ubatch;
            if (depth > 65536) win = std::max(256, (int) ((int64_t) m.o.ubatch * 65536 / depth) / 256 * 256);
            const int n = (int) std::min<size_t>(win, ids.size() - at);
            const bool lastw = (at + n == ids.size());
            std::vector<int32_t> am;
            rq_key = keys.data() + at;
            rq_img = rq->img_row.data() + at;
            trunk(ids.data() + at, n, 1, lastw ? &am : nullptr, lastw && !greedy ? &last_logits : nullptr);
            rq_key = nullptr;
            rq_img = nullptr;
            if (lastw) last_am = am[0];
            at += n;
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

    // ---- Session SAVE / RESTORE
    static constexpr uint32_t kSessMagic = 0x534D4C47;  // "GLMS"
    struct SessHead {
        uint32_t magic, version;
        int32_t n_layer, n_embd, n_vocab, kv_type, df_layers, kv_dim, swa_ring;
        int64_t len;
    };
    uint64_t sess_bytes(const SessHead& h) const {
        uint64_t n = sizeof(SessHead) + (uint64_t) h.len * (4 + 8) + (uint64_t) h.swa_ring * 8;
        for (const Layer& l : m.L) {
            const uint64_t rows = l.swa ? (uint64_t) h.swa_ring : (uint64_t) h.len;
            n += 2 * rows * l.k_cache->nb[1];
        }
        if (m.df) n += (uint64_t) m.df->ring * 8 + (uint64_t) m.df->L.size() * 2 * m.df->ring * m.df->kv_dim() * 2;
        return n;
    }
    bool sess_io(FILE* f, ggml_tensor* t, size_t off, size_t bytes, bool save, uint64_t& done, uint64_t total) {
        static std::vector<uint8_t> stage(16u << 20);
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
    std::string session(bool save, const std::string& path) {
        const auto t0 = Clock::now();
        char buf[512];
        auto serr = [&](const char* kind, const std::string& why) {
            std::snprintf(buf, sizeof buf, "SERR %s 0 %s", kind, why.c_str());
            return std::string(buf);
        };
        if (path.empty()) return serr("invalid", "no path");
        SessHead me{};
        me.magic = kSessMagic;
        me.version = 1;
        me.n_layer = m.hp.n_layer;
        me.n_embd = m.hp.n_embd;
        me.n_vocab = m.hp.n_vocab;
        me.kv_type = (int32_t) m.o.kv_type;
        me.df_layers = m.df ? (int32_t) m.df->L.size() : 0;
        me.kv_dim = m.hp.kv_dim();
        me.swa_ring = m.swa_ring;
        me.len = (int64_t) cache.size();

        auto body = [&](FILE* f, const SessHead& h, bool sv, uint64_t tot) -> bool {
            uint64_t done = sizeof(SessHead);
            const size_t L = (size_t) h.len;
            if (!sv) { cache.resize(L); ckey.resize(L); }
            auto host_io = [&](void* p, size_t nb) {
                const bool ok = sv ? std::fwrite(p, 1, nb, f) == nb : std::fread(p, 1, nb, f) == nb;
                done += nb;
                return ok;
            };
            if (!host_io(cache.data(), L * 4) || !host_io(ckey.data(), L * 8) ||
                !host_io(m.swa_pos.data(), (size_t) h.swa_ring * 8))
                return false;
            for (Layer& l : m.L) {
                const size_t rows = l.swa ? (size_t) h.swa_ring : L;
                if (!sess_io(f, l.k_cache, 0, rows * l.k_cache->nb[1], sv, done, tot) ||
                    !sess_io(f, l.v_cache, 0, rows * l.v_cache->nb[1], sv, done, tot))
                    return false;
            }
            if (m.df) {
                if (!host_io(m.df->ring_pos.data(), (size_t) m.df->ring * 8)) return false;
                for (DfLayer& dl : m.df->L)
                    if (!sess_io(f, dl.k_ring, 0, ggml_nbytes(dl.k_ring), sv, done, tot) ||
                        !sess_io(f, dl.v_ring, 0, ggml_nbytes(dl.v_ring), sv, done, tot))
                        return false;
            }
            return true;
        };

        if (save) {
            const uint64_t tot = sess_bytes(me);
            const std::string tmp = path + ".tmp";
            FILE* f = std::fopen(tmp.c_str(), "wb");
            if (!f) return serr("storage", "cannot write " + tmp);
            bool ok = std::fwrite(&me, sizeof me, 1, f) == 1 && body(f, me, true, tot);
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
        if (std::fread(&h, sizeof h, 1, f) != 1 || h.magic != kSessMagic || h.version != 1 || h.n_layer != me.n_layer ||
            h.n_embd != me.n_embd || h.n_vocab != me.n_vocab || h.kv_type != me.kv_type || h.df_layers != me.df_layers ||
            h.kv_dim != me.kv_dim || h.swa_ring != me.swa_ring) {
            std::fclose(f);
            return serr("invalid", path + " was saved by another model or configuration");
        }
        if (h.len <= 0 || h.len + 32 >= m.o.max_ctx) {
            std::fclose(f);
            return serr("invalid", path + " exceeds current context");
        }
        const uint64_t tot = sess_bytes(h);
        const bool ok = body(f, h, false, tot);
        std::fclose(f);
        if (!ok) { clear(); return serr("io", "reading " + path + " failed"); }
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
GenOut generate(Engine& E, int32_t first, const Sampling& s, int max_new, Emit&& emit) {
    const Model& m = E.m;
    const int V = m.hp.n_vocab;
    const bool greedy = s.temp <= 0.0f && s.rep == 1.0f && s.freq == 0.0f && s.pres == 0.0f;
    auto lg_now = [&] { return !greedy || E.gm.active(); };

    GenOut gr;
    std::vector<int32_t> hist = E.cache;
    auto is_eos = [&](int32_t y) { return std::find(m.o.eos.begin(), m.o.eos.end(), y) != m.o.eos.end(); };
    auto out = [&](int32_t y) -> bool {
        emit(y);
        hist.push_back(y);
        ++gr.produced;
        if (is_eos(y)) { gr.finish = "stop"; return false; }
        if (gr.produced >= max_new) { gr.finish = "length"; return false; }
        if (E.stop && E.stop->load()) { gr.finish = "cancel"; return false; }
        if ((int64_t) E.cache.size() + 32 >= m.o.max_ctx) { gr.finish = "length"; return false; }
        return true;
    };

    const auto t0 = Clock::now();
    if (!out(first)) { gr.ms = ms_since(t0); return gr; }

    int32_t t = first;
    std::vector<int32_t> am;
    std::vector<float> lg;
    auto pick = [&](int row) -> int32_t {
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

    if (m.df) {
        std::vector<int32_t> drafts, win, acc;
        for (;;) {
            const int64_t L = (int64_t) E.cache.size();
            E.df_draft(t, L, drafts);
            win.assign(1, t);
            win.insert(win.end(), drafts.begin(), drafts.end());
            const int n = (int) win.size();
            E.trunk(win.data(), n, n, &am, lg_now() ? &lg : nullptr);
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
    } else {
        for (;;) {
            E.trunk(&t, 1, 1, &am, lg_now() ? &lg : nullptr);
            t = pick(0);
            if (!out(t)) break;
        }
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

// GENI image loader: supports native MMI1 raw RGB records (encoded in-process via glimmer::VisionEncoder)
// as well as pre-encoded SVE1 float embedding records.
bool image_request(Engine& E, const std::string& file, const std::vector<std::string>& f, Engine::Req& rq,
                   std::string& why) {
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
    if (!fp) { why = "cannot open image file " + file; return false; }

    // Pre-scan <|patch|> spans so we can compute exact KV-prefix reuse before invoking the ViT encoder.
    struct Span { size_t start, len; };
    std::vector<Span> spans;
    for (size_t i = 0; i < rq.ids.size();) {
        if (rq.ids[i] != kImagePatch) { rq.key[i] = rq.ids[i]; ++i; continue; }
        size_t j = i;
        while (j < rq.ids.size() && rq.ids[j] == kImagePatch) ++j;
        spans.push_back({i, j - i});
        i = j;
    }

    struct RecMeta {
        bool is_mmi1 = false;
        int w = 0, h = 0;
        size_t rgb_bytes = 0;
        int32_t n = 0;
        long data_off = 0;
        std::string key;
        uint64_t hsh = 0;
    };
    std::vector<RecMeta> metas;
    auto mix_u64 = [](uint64_t& hsh, uint64_t v) {
        for (int b = 0; b < 8; ++b) hsh = (hsh ^ ((v >> (b * 8)) & 0xffu)) * 1099511628211ull;
    };
    auto make_patch_key = [](uint64_t hsh, int32_t t) -> int64_t {
        return (int64_t) (((hsh ^ ((uint64_t) t * 0x9E3779B97F4A7C15ull)) | (1ull << 62)) & ~(1ull << 63));
    };

    for (;;) {
        char magic[4];
        if (std::fread(magic, 1, 4, fp) != 4) break;
        const size_t k = metas.size();
        if (std::memcmp(magic, "MMI1", 4) == 0) {
            uint32_t wh[2];
            if (std::fread(wh, 4, 2, fp) != 2) { std::fclose(fp); why = "truncated MMI1 header"; return false; }
            const int w = (int) wh[0], h = (int) wh[1];
            const size_t rgb_bytes = (size_t) w * h * 3;
            const long data_off = std::ftell(fp);
            const std::string key = (k < keys.size()) ? keys[k] : std::string();
            uint64_t hsh = 1469598103934665603ull;
            mix_u64(hsh, (uint64_t) (uint32_t) w);
            mix_u64(hsh, (uint64_t) (uint32_t) h);
            mix_u64(hsh, (uint64_t) rgb_bytes);
            if (!key.empty()) {
                for (char ch : key) hsh = (hsh ^ (uint8_t) ch) * 1099511628211ull;
                if (std::fseek(fp, (long) rgb_bytes, SEEK_CUR) != 0) {
                    std::fclose(fp);
                    why = "truncated MMI1 pixel payload";
                    return false;
                }
            } else {
                std::vector<uint8_t> rgb(rgb_bytes);
                if (std::fread(rgb.data(), 1, rgb_bytes, fp) != rgb_bytes) {
                    std::fclose(fp);
                    why = "truncated MMI1 pixel payload";
                    return false;
                }
                size_t i = 0;
                for (; i + 8 <= rgb_bytes; i += 8) {
                    uint64_t word;
                    std::memcpy(&word, rgb.data() + i, 8);
                    hsh = (hsh ^ word) * 1099511628211ull;
                }
                for (; i < rgb_bytes; ++i) hsh = (hsh ^ rgb[i]) * 1099511628211ull;
            }
            if (!E.m.vision.loaded()) {
                std::fclose(fp);
                why = "no --mmproj loaded";
                return false;
            }
            const int mult = E.m.vision.patch_size() * E.m.vision.merge_size();
            if (w <= 0 || h <= 0 || mult <= 0 || (w % mult) != 0 || (h % mult) != 0) {
                std::fclose(fp);
                why = "image size " + std::to_string(w) + "x" + std::to_string(h) +
                      " must be a positive multiple of " + std::to_string(mult);
                return false;
            }
            const int32_t n_est = (int32_t) (((int64_t) (w / mult)) * (int64_t) (h / mult));
            metas.push_back({true, w, h, rgb_bytes, n_est, data_off, key, hsh});
        } else if (std::memcmp(magic, "SVE1", 4) == 0) {
            int32_t hd[4];
            if (std::fread(hd, 4, 4, fp) != 4 || hd[3] != E_ || hd[0] <= 0) {
                std::fclose(fp);
                why = "bad SVE1 record";
                return false;
            }
            const long data_off = std::ftell(fp);
            const size_t nbytes = (size_t) hd[0] * E_ * 4;
            const std::string key = (k < keys.size()) ? keys[k] : std::string();
            uint64_t hsh = 1469598103934665603ull;
            if (!key.empty()) {
                for (char ch : key) hsh = (hsh ^ (uint8_t) ch) * 1099511628211ull;
                if (std::fseek(fp, (long) nbytes, SEEK_CUR) != 0) {
                    std::fclose(fp);
                    why = "truncated SVE1 payload";
                    return false;
                }
            } else {
                std::vector<uint8_t> raw(nbytes);
                if (std::fread(raw.data(), 1, nbytes, fp) != nbytes) {
                    std::fclose(fp);
                    why = "truncated SVE1 payload";
                    return false;
                }
                for (size_t i = 0; i < nbytes; i += 61) hsh = (hsh ^ raw[i]) * 1099511628211ull;
            }
            metas.push_back({false, 0, 0, nbytes, hd[0], data_off, key, hsh});
        } else {
            std::fclose(fp);
            why = "unknown GENI image magic (expected MMI1 or SVE1)";
            return false;
        }
    }

    // Map each encoded image record to its exact <|patch|> slice.
    // Glimmer's chat template emits `<|patch|>` with no separator between adjacent images,
    // so multiple consecutive images appear as a single contiguous run in rq.ids.
    std::vector<Span> pic_spans;
    pic_spans.reserve(metas.size());
    size_t si = 0, soff = 0;
    for (size_t k = 0; k < metas.size(); ++k) {
        const size_t need = (size_t) metas[k].n;
        if (si >= spans.size() || need == 0 || need > spans[si].len - soff) {
            std::fclose(fp);
            why = "image count mismatch (" + std::to_string(metas.size()) + " encoded vs " +
                  std::to_string(spans.size()) + " runs, failed at image " + std::to_string(k + 1) +
                  " needing " + std::to_string(need) + " <|patch|> tokens)";
            return false;
        }
        pic_spans.push_back({spans[si].start + soff, need});
        soff += need;
        if (soff == spans[si].len) {
            ++si;
            soff = 0;
        }
    }
    if (si != spans.size() || soff != 0) {
        std::fclose(fp);
        why = "image token count mismatch (" + std::to_string(metas.size()) + " encoded images do not fill " +
              std::to_string(spans.size()) + " <|patch|> run(s))";
        return false;
    }

    // Fill rq.key for every image slice so we can compute the exact same reusable prefix `common` as Engine::run().
    for (size_t k = 0; k < metas.size(); ++k) {
        for (size_t t = 0; t < pic_spans[k].len; ++t) {
            rq.key[pic_spans[k].start + t] = make_patch_key(metas[k].hsh, (int32_t) t);
        }
    }

    size_t common = 0;
    const size_t lim = std::min(E.ckey.size(), rq.ids.size() > 0 ? rq.ids.size() - 1 : 0);
    while (common < lim && E.ckey[common] == rq.key[common]) ++common;
    if (common > 0) {
        bool swa_ok = true;
        const int64_t w0 = std::max<int64_t>(0, (int64_t) common - E.m.hp.swa);
        for (int64_t p = w0; p < (int64_t) common; ++p)
            if (E.m.swa_pos[p % E.m.swa_ring] != p) { swa_ok = false; break; }
        if (swa_ok && E.m.df) {
            const int64_t dw0 = std::max<int64_t>(0, (int64_t) common - E.m.df->swa);
            for (int64_t p = dw0; p < (int64_t) common; ++p)
                if (E.m.df->ring_pos[p % E.m.df->ring] != p) { swa_ok = false; break; }
        }
        if (!swa_ok) common = 0;
    }

    E.img_buf.clear();
    size_t skipped = 0;
    for (size_t k = 0; k < metas.size(); ++k) {
        const RecMeta& rm = metas[k];
        const Span& sp = pic_spans[k];
        if (sp.start + sp.len <= common) {
            // Already resident in the live KV prefix: never read by trunk(), so skip RGB I/O, ViT encode & LRU churn.
            ++skipped;
            continue;
        }
        if (std::fseek(fp, rm.data_off, SEEK_SET) != 0) {
            std::fclose(fp);
            why = "seek failed on image record " + std::to_string(k);
            return false;
        }
        const size_t row0 = E.img_buf.size() / E_;
        int32_t n_out = 0;
        if (rm.is_mmi1) {
            bool hit = false;
            if (E.vis_cache_max > 0) {
                for (size_t ci = 0; ci < E.vis_cache.size(); ++ci) {
                    const auto& ce = E.vis_cache[ci];
                    if (ce.hash == rm.hsh && ce.width == rm.w && ce.height == rm.h &&
                        ce.rgb_bytes == rm.rgb_bytes && ce.key == rm.key) {
                        if (ci + 1 < E.vis_cache.size()) {
                            auto entry = std::move(E.vis_cache[ci]);
                            E.vis_cache.erase(E.vis_cache.begin() + (ptrdiff_t) ci);
                            E.vis_cache.push_back(std::move(entry));
                        }
                        const auto& cached = E.vis_cache.back();
                        E.img_buf.insert(E.img_buf.end(), cached.embd.begin(), cached.embd.end());
                        n_out = cached.n_out;
                        hit = true;
                        std::fprintf(stderr, "glimmer-vision: cache hit %dx%d (%d tokens)\n", rm.w, rm.h, n_out);
                        break;
                    }
                }
            }
            if (!hit) {
                std::vector<uint8_t> rgb(rm.rgb_bytes);
                if (std::fread(rgb.data(), 1, rm.rgb_bytes, fp) != rm.rgb_bytes) {
                    std::fclose(fp);
                    why = "truncated MMI1 pixel payload";
                    return false;
                }
                std::string verr;
                std::vector<float> enc_new;
                n_out = E.m.vision.encode_rgb(rgb.data(), rm.w, rm.h, enc_new, verr);
                if (n_out <= 0) { std::fclose(fp); why = "vision encode failed: " + verr; return false; }
                E.img_buf.insert(E.img_buf.end(), enc_new.begin(), enc_new.end());
                if (E.vis_cache_max > 0) {
                    while (E.vis_cache.size() >= E.vis_cache_max) E.vis_cache.erase(E.vis_cache.begin());
                    E.vis_cache.push_back({rm.hsh, rm.key, rm.w, rm.h, rm.rgb_bytes, n_out, std::move(enc_new)});
                }
            }
        } else {
            E.img_buf.resize(E.img_buf.size() + (size_t) rm.n * E_);
            if (std::fread(E.img_buf.data() + row0 * E_, 4, (size_t) rm.n * E_, fp) != (size_t) rm.n * E_) {
                std::fclose(fp);
                why = "truncated SVE1 payload";
                return false;
            }
            n_out = rm.n;
        }
        if ((size_t) n_out != sp.len) {
            std::fclose(fp);
            why = "prompt image " + std::to_string(k + 1) + " has " + std::to_string(sp.len) +
                  " <|patch|> tokens, encoded has " + std::to_string(n_out);
            return false;
        }
        for (int32_t t = 0; t < n_out; ++t) {
            rq.img_row[sp.start + t] = (int32_t) (row0 + t);
        }
    }
    std::fclose(fp);
    if (skipped > 0) {
        std::fprintf(stderr, "glimmer-vision: skipped %zu image(s) already in KV prefix (common=%zu)\n",
                     skipped, common);
    }
    return true;
}

int serve(Engine& E) {
    auto lq = std::make_shared<LineQueue>();
    E.stop = &lq->stop;
    std::thread rd([lq] { lq->run(); });
    rd.detach();
    const Model& m = E.m;
    std::printf("INFO engine=%s model=glimmer context=%lld kv=%s dflash=%d vision=%d\n", ALMOND_VERSION,
                (long long) m.o.max_ctx, ggml_type_name(m.o.kv_type), m.df ? m.o.dflash_n : 0,
                m.vision.loaded() ? 1 : 0);
    std::printf("READY %lld stop grammar\n", (long long) m.o.max_ctx);
    std::fflush(stdout);

    std::string line;
    while (lq->pop(line)) {
        if (line.empty()) continue;
        if (line == "QUIT") break;
        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            const bool sv = (line[0] == 'S');
            std::printf("%s\n", E.session(sv, line.substr(sv ? 5 : 8)).c_str());
            std::fflush(stdout);
            continue;
        }
        if (line == "CONVCLEAR") {
            E.clear();
            std::printf("CLEARED\n");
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
        Engine::Req rq;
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
                if (!E.gvoc.ok) E.gvoc.load(m.gguf);
                if (!E.gvoc.ok) why = "GGUF has no token list for grammar";
                else if (!E.gm.init(text, E.gvoc, m.o.eos)) why = "cannot parse GBNF grammar";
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
        if ((int64_t) ids.size() + 32 > m.o.max_ctx) {
            std::printf("ERR prompt (%zu) exceeds context (%lld)\n", ids.size(), (long long) m.o.max_ctx);
            std::fflush(stdout);
            continue;
        }
        lq->stop = false;
        E.drafts_offered = E.drafts_accepted = 0;
        const bool greedy = s.temp <= 0.0f && s.rep == 1.0f && s.freq == 0.0f && s.pres == 0.0f;
        if (E.cache.size() >= ids.size() && std::equal(ids.begin(), ids.end(), E.cache.begin())) E.clear();

        std::vector<float> lg;
        int32_t am = 0;
        auto po = E.prompt(ids, greedy && !E.gm.active(), lg, am, true, &rq);
        if (po.reused > 0) std::printf("RESUME %lld\n", (long long) po.reused);
        if (lq->stop) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %lld\n", ids.size(), po.ms, (long long) po.reused);
            std::fflush(stdout);
            continue;
        }
        std::vector<int32_t> hist = E.cache;
        std::vector<float> raw0;
        if (E.gm.active()) raw0 = lg;
        int32_t first = greedy ? am : E.smp.sample(lg.data(), m.hp.n_vocab, s, hist);
        if (E.gm) first = E.grammar_fix(first, raw0.data(), m.hp.n_vocab, greedy, s, hist);

        const int64_t ctx_left = m.o.max_ctx - (int64_t) E.cache.size() - 32;
        auto gr = generate(E, first, s, (int) std::min<int64_t>(max_new, std::max<int64_t>(1, ctx_left)),
                           [&](int32_t y) {
                               std::printf("T %d\n", y);
                               std::fflush(stdout);
                           });
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %lld\n", (long long) gr.produced, ids.size(), po.ms, gr.ms,
                    gr.finish.c_str(), (long long) E.drafts_accepted, (long long) E.drafts_offered,
                    (long long) po.reused);
        std::fflush(stdout);
    }
    E.stop = nullptr;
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
    if (n_chunks < 1) die("file has fewer tokens than --ppl-ctx");
    const int ub = std::min(m.o.ubatch, 512);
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
            Built& b = trunk_graph(m, E.G, n, pos0, n, false, true);
            E.set_trunk_inputs(b.in, tok + at, n, pos0, n);
            if (ggml_backend_sched_graph_compute(b.sched, b.gf) != GGML_STATUS_SUCCESS) die("trunk graph failed");
            probs.resize((size_t) n * V);
            ggml_backend_tensor_get(b.probs, probs.data(), 0, probs.size() * 4);
            if (dump) {
                lg.resize((size_t) n * V);
                ggml_backend_tensor_get(b.logits, lg.data(), 0, lg.size() * 4);
                std::fwrite(lg.data(), 4, lg.size(), dump);
            }
            E.cache.insert(E.cache.end(), tok + at, tok + at + n);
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
    if (!m.o.prompt_ids.empty() && m.o.prompt_ids[0] == '@') {
        std::string fn = m.o.prompt_ids.substr(1);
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
    } else if (!m.o.prompt_ids.empty()) {
        if (!parse_ids(m.o.prompt_ids, ids)) die("bad --prompt-ids");
    } else {
        for (int i = 0; i < 512; ++i) ids.push_back(1000 + (i * 7919) % 50000);
    }
    const int reps = ids.size() > 8192 ? 1 : 2;
    for (int rep = 0; rep < reps; ++rep) {
        E.clear();
        E.drafts_offered = E.drafts_accepted = 0;
        std::vector<float> lg;
        int32_t am = 0;
        auto po = E.prompt(ids, true, lg, am, false);
        Sampling s;
        std::vector<int32_t> outv;
        auto gr = generate(E, am, s, m.o.bench, [&](int32_t y) { outv.push_back(y); });
        std::printf("bench: prompt %zu tok in %.1f ms (%.1f tok/s), decode %lld tok in %.1f ms (%.2f tok/s), drafts %lld/%lld\n",
                    ids.size(), po.ms, ids.size() / (po.ms / 1000), (long long) gr.produced, gr.ms,
                    std::max<int64_t>(1, gr.produced - 1) / std::max(1e-3, gr.ms / 1000),
                    (long long) E.drafts_accepted, (long long) E.drafts_offered);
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

int glimmer_main(int argc, char** argv) {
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
        else if (a == "--ctx" || a == "--max-context") o.max_ctx = std::atoll(next().c_str());
        else if (a == "--kv") {
            const std::string k = next();
            if (k == "f16") o.kv_type = GGML_TYPE_F16;
            else if (k == "q8_0" || k == "int8") o.kv_type = GGML_TYPE_Q8_0;
            else die("--kv: f16 or q8_0");
        } else if (a == "--ubatch") o.ubatch = std::atoi(next().c_str());
        else if (a == "--dflash" || a == "-md") o.dflash = next();
        else if (a == "--dflash-n" || a == "--draft-max") o.dflash_n = std::atoi(next().c_str());
        else if (a == "--mmproj") o.mmproj = next();
        else if (a == "--vision-cpu") o.vision_cpu = true;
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
            std::fprintf(stderr, "glimmer: ignoring argument %s\n", a.c_str());
        }
    }
    if (o.model.empty()) die("-m <muse-glimmer GGUF> is required");
    if (o.gpus.empty() || o.gpus.size() > 2) die("--gpus takes one or two cards");
    o.max_ctx = (o.max_ctx + 255) / 256 * 256;
    if (!o.ppl_file.empty()) {
        o.max_ctx = std::max<int64_t>(o.max_ctx, (o.ppl_ctx + 255) / 256 * 256);
    }

    load(E.m);
    if (!o.dflash.empty() && o.ppl_file.empty()) load_drafter(E.m);
    if (!o.mmproj.empty() && o.ppl_file.empty()) {
        ggml_backend_t vdev = (o.vision_cpu || o.tp) ? E.m.cpu : E.m.gpu.back();
        const std::string verr = E.m.vision.load(o.mmproj, vdev, E.m.cpu);
        if (!verr.empty()) die("cannot load mmproj: " + verr);
    }
    if (!o.ppl_file.empty()) return ppl(E);
    if (o.bench > 0) return bench(E);
    if (o.serve) return serve(E);
    die("nothing to do: --serve, --bench N or --ppl FILE");
}
