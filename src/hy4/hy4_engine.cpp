// src/hy4/hy4_engine.cpp - see hy4_engine.hpp. The graph follows PR #32517 (llama.cpp hy_v4_flash) and the CPU
// blocks in this folder that were checked against it (docs/hy4/GGUF_NOTES.md).
#include "hy4_engine.hpp"

#include "hy4_attn.hpp"
#include "hy4_engram.hpp"
#include "hy4_pack.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <map>
#include <thread>
#include <sys/stat.h>
#include <tuple>
#include <condition_variable>
#include <mutex>
#include <unordered_map>
#include "hy4_exl3.hpp"

#include <atomic>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace almond::hy4 {

namespace {

constexpr int64_t KV_PAD = 256;      // the HIP flash attention wants n_kv in multiples of 256
constexpr size_t GRAPH_NODES = 49152;      // a 4,096-token prompt step needs more nodes than 24K (ggml_new_object assert)

int64_t pad_to(int64_t v, int64_t p) { return (v + p - 1) / p * p; }

float bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

}  // namespace

struct Hy4Engine::Impl {
    std::unique_ptr<GgufModel> model;
    Hy4Geometry G;
    EngramLayout L;
    Hy4EngineOptions o;
    int64_t n_trunk = 0, n_ctx = 0, n_past = 0;
    int64_t hiw = 0;    // the highest position written to the rings (sliding KV, indexer tokens) since n_past was last 0
    // the rings as they were at the end of the last prompt (mark()): a next request that keeps that prompt as its prefix
    // takes them back instead of reading the whole prompt again (the answer, its thinking above all, overwrote them)
    int64_t snap_pos = 0, snap_hiw = 0;
    std::vector<int64_t> hist;

    std::vector<ggml_backend_t> gpu;
    ggml_backend_t cpu = nullptr;
    std::vector<ggml_backend_t> all;    // gpus then cpu
    ggml_backend_sched_t sched = nullptr;

    // weights: one no_alloc context per device (index ng = CPU); the CPU tensors point into the mapping
    std::vector<ggml_context *> wctx;
    std::vector<ggml_backend_buffer_t> wbuf;
    std::map<std::string, ggml_tensor *> w;
    std::vector<int> dev;       // [layer] card of the layer's dense weights and KV
    std::vector<int> edev;      // [layer] card of its routed experts, or ng for the CPU
    mutable std::vector<std::pair<ggml_tensor *, int>> pins;
    std::map<std::string, void *> dense_lin;                      // --exl3-dense: name -> its ggml_ext_moe user
    mutable std::map<std::pair<ggml_context *, int64_t>, std::pair<ggml_tensor *, ggml_tensor *>> ext_shared;
    mutable std::vector<std::pair<ggml_tensor *, ggml_tensor *>> ext_ones;   // the dense ops' constant ids (0) / weights (1)

    /// x [n_in, ...] times the weight `name`: from its EXL3 trellis when --exl3-dense keeps it there, else ggml_mul_mat
    ggml_tensor * mm(ggml_context * c, const std::string & name, ggml_tensor * x) const {
        auto it = dense_lin.find(name);
        if (it == dense_lin.end()) return ggml_mul_mat(c, W(name), x);
        const hy4p::PackLinear * l = hy4p::pack_linear(pack, name);
        const int64_t n_in = x->ne[0], nt = ggml_nelements(x) / n_in;
        // the ids / weights the op does not read: one pair per card and token count, not one per linear (each input
        // is a host copy at every step)
        const int card = l->layer >= 0 && l->layer < (int) dev.size() ? dev[(size_t) l->layer] : 0;
        auto & pr = ext_shared[std::make_pair(c, nt * 16 + card)];
        if (!pr.first) {
            pr.first = ggml_new_tensor_2d(c, GGML_TYPE_I32, 1, nt);  ggml_set_input(pr.first);
            pr.second = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, 1, nt);  ggml_set_input(pr.second);
            ext_ones.emplace_back(pr.first, pr.second);
        }
        ggml_tensor * ids = pr.first, * w = pr.second;
        ggml_tensor * y = ggml_ext_moe(c, ggml_cont(c, ggml_reshape_2d(c, x, n_in, nt)), ids, w, l->out, hy4x::exl3_dense_fn(), it->second);
        // the trellis lives on its layer's card: the node runs there whatever card its input comes from
        if (l->layer >= 0 && l->layer < (int) dev.size()) pins.emplace_back(y, dev[(size_t) l->layer]);
        return ggml_reshape_2d(c, y, l->out, nt);
    }   // nodes to run on a given card (set after the scheduler's reset)
    std::vector<ggml_tensor *> kv;   // [layer] F16 [kv_lora + rope, rows]: n_ctx rows, a ring of r_swa on SWA layers
    std::vector<ggml_tensor *> itok;  // [layer] F32 [2 * idx_dim, r_tok]: the indexer's value | gate, a ring
    std::vector<ggml_tensor *> kv_snap, itok_snap;   // copies of the sliding rings and of itok taken by mark()
    std::vector<ggml_tensor *> ipool; // [layer] F32 [idx_dim, n_ctx / kpool]: the pooled keys
    int64_t r_swa = 0, r_tok = 0;
    // --fused-proj: per layer, the row offsets of attn_q_a / attn_kv_a_mqa / attn_gate / indexer.attn_k (-1 when the
    // layer has none) inside blk.L.attn_in_cat, the four Q8_0 matrices that read the attention input stacked as one
    struct ProjCat { int64_t qa = -1, kv = -1, gate = -1, ik = -1; };
    std::map<int64_t, ProjCat> proj_cat;
    struct FfnCat { int64_t rd = -1, sg = -1, su = -1; };   // ffn_routed_down, ffn_gate_shexp, ffn_up_shexp in blk.L.ffn_in_cat
    std::map<int64_t, FfnCat> ffn_cat;
    enum ggml_type down_type = GGML_TYPE_COUNT;
    enum ggml_type ram_type = GGML_TYPE_COUNT;    // --ram-requant's type for the down experts in RAM, COUNT when off
    std::vector<std::vector<uint8_t>> ram_bufs;   // and their requantized bytes   // --down-requant's type, COUNT when off
    int64_t n_alloc = 0;              // layers with weights and caches: the trunk, plus the MTP block with --mtp
    int64_t draft_off = 0;            // a chained draft: its position past n_past
    double mtp_p0 = -1.0;             // the draft model's own confidence for its first guess, averaged over the round
    int mtp_probe = 0;                // rounds since --mtp-adaptive last let a round draft anyway
    std::vector<float> draft_h;       // and the state it starts from (the previous draft's), empty = the trunk's
    // HY4_ROUTE_STATS=<file>: how often each layer routes to each expert, written when the engine ends (a diagnostic
    // for an expert cache)
    const char * route_stats = std::getenv("HY4_ROUTE_STATS");
    std::vector<std::pair<int64_t, ggml_tensor *>> route_ids;
    std::vector<std::vector<uint64_t>> route_count;
    // --dfly: the drafter's weights (dfly.*), the trunk layers its layers read, and per such layer the attention mask
    // rows of the last 8 positions the trunk ran (column = position % 8), whose picks the drafter's context follows
    std::unique_ptr<GgufModel> dmodel;
    std::unique_ptr<GgufModel> mmodel;   // --mtp-from: the file the MTP block (layer n_trunk) is read from
    std::vector<int64_t> dfly_tl;
    int64_t dfly_mask_tok = 120009;
    std::map<int64_t, ggml_tensor *> dmask;
    int64_t dm_pos[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    bool dfly_picks = false;
    // HY4_STEP_STATS: where a step's time goes (Engram rows read, the wait for them, the graph's compute)
    double st_read_us = 0, st_wait_us = 0, st_comp_us = 0;
    int64_t vram_step = 0;               // steps computed, for HY4_VRAM_STATS
    std::vector<int64_t> dfly_out;
    bool dfly_layer(int64_t il) const { return dmask.count(il) != 0; }
    // --host-moe: in steps of up to 8 tokens a layer whose routed experts are in RAM hands its expert input to this
    // host thread through mapped pinned memory and waits on a mapped flag inside the GPU graph (ggml_host_moe), in
    // place of the scheduler's GPU -> CPU -> GPU split and its synchronizations
    struct HostMoe {
        uint8_t * mem = nullptr;
        ggml_host_moe_bell bell{};
        std::thread th;
        std::atomic<bool> stop{false}, active{false};
        std::mutex mu;
        std::condition_variable cv;
        ggml_threadpool * pool = nullptr;
        int n_threads = 1;
        uint64_t calls = 0;
        double us = 0;
        struct G { ggml_context * c = nullptr; ggml_cgraph * gf = nullptr; std::vector<uint8_t> work; ggml_cplan plan{}; };
        std::map<std::pair<int, int>, G> graphs;
        // --pcie-share N: up to N of a step's experts copied to card 0 and computed there while the CPU does the rest
        std::vector<int32_t> cids; std::vector<float> cw, cout;        // the CPU's share: ids, weights (0 for card 0's), out
        ggml_backend_t gbe = nullptr;                                   // a backend of its own on card 0
        ggml_context * gwc = nullptr; ggml_backend_buffer_t gwb = nullptr;
        ggml_tensor * sg = nullptr, * su = nullptr, * sd = nullptr;     // the staged experts, [.., .., N] each
        struct GG { ggml_context * c = nullptr; ggml_cgraph * gf = nullptr; ggml_gallocr_t ga = nullptr;
                    ggml_tensor * x = nullptr, * ids = nullptr, * w = nullptr, * out = nullptr; };
        std::map<int, GG> ggraphs;                                      // per token count
        std::vector<int32_t> gids; std::vector<float> gw, gout;         // card 0's share
        std::vector<std::pair<int, int>> gjob;                          // (expert, slot) to stage
        int glayer = 0, gnt = 0;
        std::thread gth;
        std::atomic<int> gstate{0};                                     // 1 = job posted, 2 = done
        uint64_t gcalls = 0, gexperts = 0; double gus = 0;
    } hm;
    bool host_moe_layer(int64_t il, int64_t nt) const {
        return o.host_moe && hm.mem && nt <= 8 && il < n_trunk && il >= G.n_dense && edev[(size_t) il] == ng();
    }
    std::vector<float> hhist;         // --mtp: the trunk's final state (output-normed) of every position in the cache

    bool is_swa(int64_t il) const { return G.swa_pattern[(size_t) il] != 0 && G.swa > 0; }
    // HY4_COPY_DEBUG: ggml's op-offload copies of the experts in RAM, as seen through the scheduler's copy callback.
    static bool copy_diag(ggml_backend_t, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph *, void * ud) {
        auto * p = (Impl *) ud;
        if (p->copy_log < 64)
            std::fprintf(stderr, "hy4: copy %-52s %7.1f MiB -> %p\n", src->name, ggml_nbytes(src) / 1048576.0, dst->data);
        ++p->copy_log;
        return false;   // let ggml do the copy
    }
    int copy_log = 0;

    // HY4_PREFETCH=1 / --prefetch-experts: overlap the op-offload copies of the experts in RAM with the graph's
    // compute. ggml copies each layer's experts to card 0 synchronously, one split at a time, just before that split's
    // compute; the 13 RAM layers reuse the same two device regions (297 MiB gate, 297 MiB up, 648 MiB down). We stage
    // one copy at a time in our own device buffer on a private stream: while split L computes, split L+1's weights are
    // copied there, and the copy callback turns each host->device copy into a short device->device copy. Needs the
    // mapped expert pages registered with hipHostRegister: otherwise hipMemcpyAsync from them blocks (measured: 45 ms
    // returned against 17 us when registered). The staging is charged to card 0's placement budget (place()).
    struct Prefetch {
        // one copy at a time: the largest offloaded expert is a layer's ffn_down_exps (648 MiB), gate/up are 297 MiB.
        // a copy that does not fit is left to ggml (copy_prefetch), never written past the end of stg.
        static constexpr size_t kStaging = 660ull << 20;
        bool on = false;
        hipStream_t stream = nullptr;
        hipEvent_t ev = nullptr;
        void * stg = nullptr;                            // one staging buffer on card 0, reused per copy
        struct Pair { std::string name; void * src; size_t size; };
        // the copy order, recorded once per step length: the 1,024-token prompt steps all copy the same 39 tensors in
        // the same order, other step lengths (a shorter last step, --ubatch) get their own sequence
        std::map<int64_t, std::vector<Pair>> seqs;
        std::vector<Pair> * cur = nullptr;               // the sequence of the step being staged
        bool step_on = false;                            // this step replays or records it (decode steps do not)
        size_t idx = 0;
        bool recording = true;
        int pending = -1;                                // pair whose H2D prefetch is in flight
        long copies = 0, fallbacks = 0;
        ~Prefetch() {
            if (stg) (void) hipFree(stg);
            if (ev) (void) hipEventDestroy(ev);
            if (stream) (void) hipStreamDestroy(stream);
        }
    } prefetch;

    void prefetch_init() {
        auto & pf = prefetch;
        size_t fr = 0, tot = 0;
        ggml_backend_cuda_get_device_memory(o.gpus[0], &fr, &tot);
        // the staging plus room for cuBLAS workspaces. place() already took the staging out of card 0's budget, so this
        // only fires when something else ate the room (a longer context, another process on the card): turn the prefetch
        // off there instead of letting the graph compute run out of memory.
        const size_t need = Prefetch::kStaging + (256ull << 20);
        if (fr < need) {
            if (o.verbose)
                std::fprintf(stderr, "hy4: prefetch off, %.2f GiB free on card 0, %.2f needed\n",
                             fr / 1073741824.0, need / 1073741824.0);
            return;
        }
        (void) hipSetDevice(o.gpus[0]);
        if (hipStreamCreateWithFlags(&pf.stream, hipStreamNonBlocking) != hipSuccess ||
            hipEventCreateWithFlags(&pf.ev, hipEventDisableTiming) != hipSuccess) { prefetch_off(); return; }
        if (hipMalloc(&pf.stg, Prefetch::kStaging) != hipSuccess) { prefetch_off(); return; }
        pf.on = true;
        if (o.verbose)
            std::fprintf(stderr, "hy4: prefetch: %.0f MiB staged on card 0, %.2f GiB free with it\n",
                         Prefetch::kStaging / 1048576.0, (fr - Prefetch::kStaging) / 1073741824.0);
        ggml_backend_sched_set_copy_callback(sched, copy_prefetch, this);
    }
    void prefetch_off() {
        auto & pf = prefetch;
        pf.on = false;
        if (pf.stg) { (void) hipFree(pf.stg); pf.stg = nullptr; }
        if (pf.ev) { (void) hipEventDestroy(pf.ev); pf.ev = nullptr; }
        if (pf.stream) { (void) hipStreamDestroy(pf.stream); pf.stream = nullptr; }
    }
    void prefetch_fail(const char * what) {   // a HIP call on the private stream failed: ggml does the copies again
        if (o.verbose)
            std::fprintf(stderr, "hy4: prefetch off: %s (%ld copies staged until now)\n", what, prefetch.copies);
        prefetch_off();
    }
    // before every step's compute. A prompt step's 39 expert copies come in the same order every time, so the first
    // step of a length records them and the later ones are staged against that record. A decode step (nt < 32) copies
    // a few MB and is left entirely to ggml: staging it costs the round trip through the device buffer.
    void prefetch_first(int64_t nt) {
        auto & pf = prefetch;
        pf.step_on = false; pf.cur = nullptr;
        if (!pf.on || nt < 32) return;
        if (pf.seqs.size() > 8) pf.seqs.clear();                    // the step lengths seen: bounded
        auto & seq = pf.seqs[nt];
        pf.cur = &seq;
        pf.idx = 0; pf.pending = -1;
        if (seq.empty()) { pf.recording = true; pf.step_on = true; return; }
        pf.recording = false; pf.step_on = true;
        auto & nxt = seq[0];
        if (hipMemcpyAsync(pf.stg, nxt.src, nxt.size, hipMemcpyHostToDevice, pf.stream) != hipSuccess ||
            hipEventRecord(pf.ev, pf.stream) != hipSuccess) { prefetch_fail("the first prefetch of the step"); return; }
        pf.pending = 0;
    }
    static bool copy_prefetch(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph *, void * ud) {
        auto * p = (Impl *) ud;
        auto & pf = p->prefetch;
        if (!pf.on || !pf.step_on) return false;                    // let ggml copy
        if (backend != ggml_backend_sched_get_backend(p->sched, 0)) return false;   // staging is on card 0 only
        const size_t size = ggml_nbytes(src);
        if (size > Prefetch::kStaging) return false;                // it would go past the staging: ggml copies it
        const std::string name = src->name;
        if (pf.recording) {
            pf.cur->push_back({ name, (void *) src->data, size });
            return false;
        }
        if (pf.idx >= pf.cur->size() || (*pf.cur)[pf.idx].name != name || (*pf.cur)[pf.idx].size != size) {
            // not the recorded order (another split layout): this whole step goes to ggml, the next one is recorded
            // and the ones after it staged again
            ++pf.fallbacks;
            if (p->o.verbose)
                std::fprintf(stderr, "hy4: prefetch: copy %zu of the step is %s %.0f MiB, ggml copies the step\n",
                             pf.idx, name.c_str(), size / 1048576.0);
            pf.cur->clear(); pf.idx = 0; pf.recording = false; pf.step_on = false; pf.pending = -1;
            return false;
        }
        if (pf.pending == (int) pf.idx && hipEventSynchronize(pf.ev) != hipSuccess) {
            p->prefetch_fail("waiting for the prefetch"); return false;
        }
        if (hipMemcpyAsync(dst->data, pf.stg, size, hipMemcpyDeviceToDevice, pf.stream) != hipSuccess ||
            hipStreamSynchronize(pf.stream) != hipSuccess) { p->prefetch_fail("staging to the destination"); return false; }
        pf.idx++;
        if (pf.idx < pf.cur->size()) {
            auto & nxt = (*pf.cur)[pf.idx];
            if (hipMemcpyAsync(pf.stg, nxt.src, nxt.size, hipMemcpyHostToDevice, pf.stream) != hipSuccess) {
                p->prefetch_fail("the next prefetch"); return false;
            }
            if (hipEventRecord(pf.ev, pf.stream) != hipSuccess) { p->prefetch_fail("recording the prefetch"); return false; }
            pf.pending = (int) pf.idx;
        } else pf.pending = -1;
        ++pf.copies;
        return true;
    }
    // indexer.attn_q_b, not indexer.attn_k: --fused-proj stacks attn_k into blk.L.attn_in_cat, and checking it left the
    // sparse layers without their indexer (full attention past 2,048 positions) from e4d4d56 to 2026-11-20
    bool has_indexer(int64_t il) const {   // the query projection in the file, or kept in the pack's trellis (--exl3-dense)
        const std::string n = "blk." + std::to_string(il) + ".indexer.attn_q_b.weight";
        return W(n) != nullptr || hy4p::pack_linear(pack, n) != nullptr;
    }
    int64_t n_top_max() const { return G.idx_topk / G.idx_kpool - G.idx_tail; }
    std::vector<std::pair<const uint8_t *, size_t>> cpu_ranges;   // the mapped weights the CPU reads

    // the per-step graph
    std::vector<uint8_t> meta;

    ~Impl() {
        hy4p::pack_close(pack);   // the image's mapping (in model) outlives the descriptor; nothing reads it after this
        if (route_stats && !route_count.empty()) {
            if (std::FILE * f = std::fopen(route_stats, "w")) {
                for (size_t l = 0; l < route_count.size(); ++l) {
                    std::fprintf(f, "%zu", l);
                    for (uint64_t v : route_count[l]) std::fprintf(f, " %llu", (unsigned long long) v);
                    std::fprintf(f, "\n");
                }
                std::fclose(f);
            }
        }
        if (prefetch.on)
            std::fprintf(stderr, "hy4: prefetch: %ld copies staged, %ld fallbacks\n", prefetch.copies, prefetch.fallbacks);
        if (eng_fd >= 0) ::close(eng_fd);
        if (exl3) {
            long dc = 0, bc = 0;
            hy4x::exl3_stats(exl3, dc, bc);
            hy4x::exl3_cache_stats(exl3);
            if (o.verbose) std::fprintf(stderr, "hy4: --exl3-experts: %ld small calls, %ld batched calls\n", dc, bc);
            hy4x::exl3_close(exl3);
        }
        if (eng_ram) ::munmap(eng_ram - (eng_off & 4095ull), eng_ram_bytes);
        for (auto & d : direct_bufs) ::munmap(d.first, d.second);
        host_moe_stop();
        if (std::getenv("HY4_STEP_STATS"))
            std::fprintf(stderr, "hy4: steps: Engram read %.2f s (waited %.2f s), compute %.2f s\n", st_read_us / 1e6,
                         st_wait_us / 1e6, st_comp_us / 1e6);
        if (sched) ggml_backend_sched_free(sched);
        for (auto b : wbuf) if (b) ggml_backend_buffer_free(b);
        for (auto c : wctx) if (c) ggml_free(c);
        for (auto b : gpu) ggml_backend_free(b);
        if (cpu) ggml_backend_free(cpu);
    }

    int ng() const { return (int) gpu.size(); }
    std::vector<GgufModel *> sources() const {
        std::vector<GgufModel *> v{ model.get() };
        if (dmodel) v.push_back(dmodel.get());
        if (mmodel) v.push_back(mmodel.get());
        return v;
    }

    ggml_tensor * W(const std::string & n) const {
        auto it = w.find(n);
        return it == w.end() ? nullptr : it->second;
    }

    static bool as_f32(const TensorInfo & t) {
        if (t.type != ty::BF16) return false;
        if (t.shape.size() == 1) return true;
        return t.name.find("engram_") != std::string::npos && t.name.find("engram_kv.weight") == std::string::npos;
    }

    /// The type a weight is kept in: BF16 vectors and the small Engram tensors become F32 (ggml's element-wise ops
    /// want F32); with --dense-q8 the 2-D BF16 matrices become Q8_0 (the batched per-head attn_k_b / attn_v_b stay).
    enum ggml_type kept_type(const TensorInfo & t) const {
        if (as_f32(t)) return GGML_TYPE_F32;
        if (o.dense_q8 && t.type == ty::BF16 && t.shape.size() == 2 && t.shape[0] % 32 == 0 &&
            t.name != "token_embd.weight" && t.name.find("attn_k_b") == std::string::npos &&
            t.name.find("attn_v_b") == std::string::npos)
            return GGML_TYPE_Q8_0;
        if (down_type != GGML_TYPE_COUNT && t.name.find("ffn_down_exps") != std::string::npos && t.type == ty::Q4_K)
            return down_type;    // --down-requant: on the cards only (a layer whose experts stay in RAM reads the file)
        return (enum ggml_type) t.type;
    }
    uint64_t kept_bytes(const TensorInfo & t) const {
        const auto ty_ = kept_type(t);
        if (ty_ == (enum ggml_type) t.type) return tensor_payload_bytes(t);
        uint64_t b = ggml_row_size(ty_, (int64_t) t.shape[0]);
        for (size_t i = 1; i < t.shape.size(); ++i) b *= t.shape[i];
        return b;
    }

    // ---- placement ------------------------------------------------------------------------------------------------
    int layer_of(const std::string & n) const {
        if (n.rfind("blk.", 0) != 0) return -1;
        return std::atoi(n.c_str() + 4);
    }

    bool model_has_indexer(int64_t l) const {
        const std::string n = "blk." + std::to_string(l) + ".indexer.attn_k.weight";
        for (size_t s = 0; s < model->size(); ++s)
            for (const auto & t : model->shard(s).tensors()) if (t.name == n) return true;
        return false;
    }

    /// --exl3-dense: the trunk linears' trellis to their layer's card and the prompt scratch, before the expert cache
    /// takes what is left of the cards
    bool upload_dense(std::string & err) {
    if (pack && o.exl3_dense) {   // --exl3-dense: the trunk linears' trellis to their layer's card, the prompt scratch reserved
            struct U { Impl * p; std::string err; std::map<int, std::array<int64_t, 3>> mx; uint64_t bytes = 0; } u{ this, {}, {}, 0 };
            hy4p::pack_linears(pack, [](const std::string & name, const hy4p::PackLinear & l, void * ud) {
                U & u = *(U *) ud;
                if (!u.err.empty() || l.layer < 0 || l.layer >= (int) u.p->dev.size()) return;
                const int dev = u.p->o.gpus[(size_t) u.p->dev[(size_t) l.layer]];
                hy4x::DenseHost h{ l.trellis, l.suh, l.svh, l.ki, l.nj, l.bits, l.cb, l.out };
                void * user = hy4x::exl3_dense_upload(dev, h, u.err);
                if (!user) return;
                u.p->dense_lin[name] = user;
                auto & m = u.mx[dev];
                m[0] = std::max<int64_t>(m[0], (int64_t) l.ki * 16 * l.nj * 16);
                m[1] = std::max<int64_t>(m[1], (int64_t) l.ki * 16);
                m[2] = std::max<int64_t>(m[2], (int64_t) l.nj * 16);
                u.bytes += l.bytes;
            }, &u);
            if (!u.err.empty()) { err = "--exl3-dense: " + u.err; return false; }
            for (auto & [dev, m] : u.mx)
                if (!hy4x::exl3_dense_reserve(dev, m[0], m[1], o.n_ubatch, err, m[2])) { err = "--exl3-dense: " + err; return false; }
            if (o.verbose)
                std::fprintf(stderr, "hy4: --exl3-dense: %zu linears in their trellis, %.2f GiB on the cards\n", dense_lin.size(), u.bytes / 1073741824.0);
        }

        return true;
    }

    bool place(std::string & err) {
        const int NG = ng();
        // bytes per layer from the file
        std::vector<uint64_t> dense((size_t) n_trunk, 0), exps((size_t) n_trunk, 0);
        uint64_t head = 0;
        for (size_t s = 0; s < model->size(); ++s)
            for (const auto & t : model->shard(s).tensors()) {
                const int l = layer_of(t.name);
                const uint64_t b = kept_bytes(t);
                if (l >= 0 && l < n_trunk) {
                    if (t.name.find("_exps") != std::string::npos) exps[(size_t) l] += b; else dense[(size_t) l] += b;
                } else if (t.name.rfind("output", 0) == 0) head += b;
            }
        if (pack)            // --exl3-dense: the linears that stay in their trellis, on their layer's card
            hy4p::pack_linears(pack, [](const std::string &, const hy4p::PackLinear & l, void * ud) {
                auto & d = *(std::vector<uint64_t> *) ud;
                if (l.layer >= 0 && l.layer < (int) d.size()) d[(size_t) l.layer] += l.bytes;
            }, &dense);
        if (!o.exl3_experts.empty()) {   // --exl3-experts: a layer on a card holds the pack's experts instead
            std::string e2;
            exl3 = hy4x::exl3_open(o.exl3_experts, e2);
            if (!exl3) { err = "--exl3-experts: " + e2; return false; }
            for (int64_t l = G.n_dense; l < n_trunk; ++l) {   // --exl3-cache: the cache takes what is left after the weights
                xl_bytes = hy4x::exl3_layer_bytes(exl3, (int) l, (int) G.n_expert);
                exps[(size_t) l] = o.exl3_cache ? 0 : xl_bytes + (64ull << 20);
            }
        }
        // each layer's caches: a full layer keeps n_ctx KV rows, a sliding one a ring of r_swa rows; an indexer layer
        // also its pooled keys and its ring of token rows (measured 2026-11-19: charging every layer a full layer's
        // KV left 20 expert layers in VRAM at 256K instead of what fits)
        const uint64_t r_swa_rows = (uint64_t) pad_to(o.n_ubatch + G.swa, KV_PAD);
        auto kv_of = [&](int64_t l) -> uint64_t {
            uint64_t b = is_swa(l) ? (uint64_t) (G.kv_lora + G.d_rope) * 2 * r_swa_rows
                                   : (uint64_t) ggml_row_size(o.kv_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16, G.kv_lora + G.d_rope) * (uint64_t) n_ctx;
            if (is_swa(l)) b *= 2;                                                       // and its copy (mark())
            if (model_has_indexer(l))
                b += (uint64_t) ggml_row_size(GGML_TYPE_F32, G.idx_dim) * ((uint64_t) n_ctx / G.idx_kpool) +
                     (uint64_t) 2 * 2 * G.idx_dim * 4 * (uint64_t) (o.n_ubatch + 2 * G.idx_kpool);
            return b;
        };
        std::vector<uint64_t> kvb((size_t) n_trunk);
        for (int64_t l = 0; l < n_trunk; ++l) kvb[(size_t) l] = kv_of(l);
        const uint64_t kv_layer = kvb[0];
        std::vector<int64_t> budget((size_t) NG);
        for (int g = 0; g < NG; ++g) {
            size_t fr = 0, tot = 0;
            ggml_backend_cuda_get_device_memory(o.gpus[(size_t) g], &fr, &tot);
            budget[(size_t) g] = (int64_t) fr - o.reserve_of(g) * 1048576;
            if (o.verbose)
                std::fprintf(stderr, "hy4: card %d: %.1f GiB free\n", o.gpus[(size_t) g], fr / 1073741824.0);
        }
        // --prefetch-experts stages the RAM experts in a device buffer on card 0: charge it to card 0's budget like
        // any other weight, or the placement fills the card and the staging, allocated after the compute buffers,
        // leaves nothing for cuBLAS (2026-11-20: card 0 free 1.10 -> 0.45 GiB, "ROCm pool[0]: alloc failed, flushing")
        if (o.prefetch_experts || std::getenv("HY4_PREFETCH"))
            budget[0] -= (int64_t) Prefetch::kStaging;
        budget[(size_t) NG - 1] -= (int64_t) head;
        if (dmodel) {           // --dfly: the drafter's weights and mask rows on the last card, with the layers it reads
            uint64_t d = (uint64_t) dfly_tl.size() * (uint64_t) n_ctx * 8 * 2;
            for (size_t s = 0; s < dmodel->size(); ++s)
                for (const auto & t : dmodel->shard(s).tensors()) d += kept_bytes(t);
            budget[(size_t) NG - 1] -= (int64_t) d;
        }
        // dense layers split between the cards in proportion to what each can hold of the whole trunk
        uint64_t dense_all = 0;
        for (int64_t l = 0; l < n_trunk; ++l) dense_all += dense[(size_t) l] + kvb[(size_t) l];
        dev.assign((size_t) n_alloc, NG - 1);
        edev.assign((size_t) n_alloc, NG);
        if (n_alloc > n_trunk) {         // the MTP block's dense weights and caches on the last card, its experts in RAM
            uint64_t d = 0;
            const GgufModel & mm = mmodel ? *mmodel : *model;
            for (size_t s = 0; s < mm.size(); ++s)
                for (const auto & t : mm.shard(s).tensors())
                    if (layer_of(t.name) == n_trunk && t.name.find("_exps") == std::string::npos) d += kept_bytes(t);
            budget[(size_t) NG - 1] -= (int64_t) (d + kv_layer);
        }
        // The dense part of each layer goes to the cards in contiguous ranges (one card-to-card step per token); every
        // cut between the ranges is tried, and on each card its layers' experts go into what is left, in layer order.
        // The cut that keeps the most expert layers in VRAM wins (a card that cannot take the next layer's experts
        // still takes dense layers, which leaves the other card room for experts).
        int64_t l = n_trunk;
        {
            const int expert_cap = o.expert_layers_gpu < 0 ? (int) n_trunk : o.expert_layers_gpu;
            std::vector<int> best_dev, best_edev;
            int best = -1;
            int64_t best_bal = INT64_MAX;
            std::vector<int64_t> cuts;
            if (NG == 1) cuts.push_back(n_trunk);
            else for (int64_t a = 0; a <= n_trunk; ++a) cuts.push_back(a);
            for (int64_t a : cuts) {
                std::vector<int> dv((size_t) n_alloc, NG - 1), ev((size_t) n_alloc, NG);
                std::vector<int64_t> b(budget);
                bool ok = true;
                for (int64_t k = 0; k < n_trunk; ++k) {
                    const int g = NG == 1 || k < a ? 0 : 1;
                    dv[(size_t) k] = g;
                    b[(size_t) g] -= (int64_t) (dense[(size_t) k] + kvb[(size_t) k]);
                }
                for (int g = 0; g < NG; ++g) ok = ok && b[(size_t) g] >= 0;
                if (dmodel)        // --dfly reads these layers' caches on the last card
                    for (int64_t t : dfly_tl) ok = ok && (t >= n_trunk || dv[(size_t) t] == NG - 1);
                if (!ok) continue;
                int n_exp = 0;
                for (int64_t k = 0; k < n_trunk && n_exp < expert_cap; ++k) {
                    const int g = dv[(size_t) k];
                    if ((int64_t) exps[(size_t) k] <= b[(size_t) g]) {
                        ev[(size_t) k] = g;
                        b[(size_t) g] -= (int64_t) exps[(size_t) k];
                        ++n_exp;
                    }
                }
                // a layer whose experts are in RAM costs more on an earlier card than on the last one (measured
                // 2026-11-19, 64K: 13.6-14.7 tok/s with one to three such layers on card 0, 16.0-17.1 without), so a
                // cut that leaves one on an earlier card is not taken
                for (int64_t k = 0; k < n_trunk; ++k) ok = ok && (dv[(size_t) k] == NG - 1 || ev[(size_t) k] < NG);
                // --exl3-cache: the experts take what is left, so among equal cuts the one that leaves the cards the most
                // even room (each card caches its own layers' experts)
                // ... and the last card (card 1 here sits on a PCIe x2 link, 3.3 GB/s) takes no more layers than it can
                // hold whole, so its misses are few; the first card's misses cross x16
                int64_t bal = NG > 1 ? std::llabs(b[0] - b[(size_t) NG - 1]) : 0;
                if (o.exl3_cache && NG > 1 && xl_bytes) {
                    int64_t nlast = 0;
                    for (int64_t k = G.n_dense; k < n_trunk; ++k) nlast += dv[(size_t) k] == NG - 1;
                    const int64_t room = b[(size_t) NG - 1] - (int64_t) (((size_t) o.reserve_of(NG - 1) + 512) << 20) - (int64_t) (700ull << 20);
                    bal = room >= nlast * (int64_t) xl_bytes ? -nlast : INT64_MAX / 4 + nlast;   // the most layers that fit whole, else the fewest
                }
                if (ok && (n_exp > best || (o.exl3_cache && n_exp == best && bal < best_bal))) {
                    best = n_exp; best_dev = dv; best_edev = ev; best_bal = bal;
                }
            }
            if (best < 0) l = 0;
            else { dev = best_dev; edev = best_edev; }
            // --exl3-cache with --dfly: the drafter needs trunk layers 25-41's caches on the last card, so that card
            // takes 17 layers and cannot hold their experts whole; its misses then cross its x2 link. The experts of
            // the first of those layers go to the first card's cache instead (x16), as many as the last card cannot
            // hold whole; their dense part and caches stay (HY4_DFLY_EXPERTS_LAST=1 keeps the old placement)
            if (best >= 0 && o.exl3_cache && dmodel && NG > 1 && xl_bytes && !std::getenv("HY4_DFLY_EXPERTS_LAST")) {
                int64_t used = 0, nlast = 0;
                for (int64_t k = 0; k < n_trunk; ++k)
                    if (dev[(size_t) k] == NG - 1) { used += (int64_t) (dense[(size_t) k] + kvb[(size_t) k]); nlast += k >= G.n_dense; }
                const int64_t room = budget[(size_t) NG - 1] - used - (int64_t) (((size_t) o.reserve_of(NG - 1) + 512) << 20) - (int64_t) (700ull << 20);
                const int64_t whole = std::max<int64_t>(0, room / (int64_t) xl_bytes);
                int64_t move = nlast - whole;
                for (int64_t k = G.n_dense; k < n_trunk && move > 0; ++k)
                    if (dev[(size_t) k] == NG - 1) { edev[(size_t) k] = 0; --move; }
                if (o.verbose) std::fprintf(stderr, "hy4: --dfly: the experts of %lld of the last card's %lld layers on card 0\n",
                                            (long long) (nlast - whole > 0 ? nlast - whole : 0), (long long) nlast);
            }
        }
        if (l < n_trunk) {
            uint64_t ds = 0, es = 0;
            for (int64_t k = 0; k < n_trunk; ++k) { ds += dense[(size_t) k]; es += exps[(size_t) k]; }
            err = "the dense weights do not fit in VRAM (stopped at layer " + std::to_string(l) + "; dense " +
                  std::to_string(ds >> 20) + " MiB, experts " + std::to_string(es >> 20) + " MiB, head " +
                  std::to_string(head >> 20) + " MiB)";
            return false;
        }
        (void) dense_all;
        if (o.verbose) {
            int on_gpu = 0;
            for (int64_t k = 0; k < n_trunk; ++k) on_gpu += edev[(size_t) k] < NG;
            std::fprintf(stderr, "hy4: layers per card:");
            for (int g = 0; g < NG; ++g)
                std::fprintf(stderr, " %d", (int) std::count(dev.begin(), dev.end(), g));
            std::fprintf(stderr, "; routed experts in VRAM for %d of %lld layers, the rest on the CPU\n", on_gpu,
                         (long long) n_trunk);
            std::string map;   // per layer: the card of its dense part, upper case when its experts are there too
            for (int64_t k = 0; k < n_trunk; ++k) map += (char) ((edev[(size_t) k] < NG ? 'A' : 'a') + dev[(size_t) k]);
            std::fprintf(stderr, "hy4: placement %s\n", map.c_str());
        }
        return true;
    }

    // ---- weights --------------------------------------------------------------------------------------------------
    /// A weight whose bytes now live elsewhere (in VRAM, or requantized): its pages leave the mapping (MADV_DONTNEED)
    /// and the page cache (POSIX_FADV_DONTNEED). MADV_PAGEOUT alone left them resident: the process kept 108 GB of
    /// RSS at 256K, and with the Engram table in RAM the experts the CPU reads were paged out (2026-11-20).
    std::map<std::string, int> rel_fd;
    uint64_t rel_bytes = 0, rel_fail = 0;
    /// A weight copied to VRAM from the mapping through a heap buffer: given the mapping itself, ROCm locks the source
    /// pages for the copy and keeps them (the process held ~40 GB of file pages that MADV_DONTNEED could not drop,
    /// 2026-11-20), so they cannot be released afterwards
    std::vector<uint8_t> stage;
    void set_staged(ggml_tensor * t, const uint8_t * src, size_t off, size_t n) {
        const size_t CH = (size_t) 64 << 20;
        if (stage.size() < std::min(n, CH)) stage.resize(std::min(n, CH));
        for (size_t d = 0; d < n; d += CH) {
            const size_t k = std::min(CH, n - d);
            std::memcpy(stage.data(), src + d, k);
            ggml_backend_tensor_set(t, stage.data(), off + d, k);
        }
    }

    /// --expert-readahead-gib: the mapped CPU expert weights in load (= layer) order; when the scheduler copies one of
    /// them, a thread asks the kernel (MADV_WILLNEED) for the next ones up to the window, in large reads, instead of
    /// the 4 KiB page faults the copy would take
    struct Readahead {
        struct R { const uint8_t * p; size_t n; int fd; uint64_t off; };
        std::vector<R> r;
        std::unordered_map<const void *, size_t> at;
        std::map<std::string, int> fds;
        uint64_t window = 0;
        std::mutex mu;
        std::condition_variable cv;
        size_t want = 0, next = 0;       // ranges [next, want) still to read
        bool stop = false;
        std::vector<std::thread> th;
        void add(const std::string & path, uint64_t off, const uint8_t * p, size_t n) {
            auto it = fds.find(path);
            if (it == fds.end()) it = fds.emplace(path, ::open(path.c_str(), O_RDONLY)).first;
            if (it->second < 0) return;
            at[p] = r.size();
            r.push_back({ p, n, it->second, off });
        }
        /// buffered reads of 32 MiB by 8 threads: the pages land in the page cache, where the copy finds them
        void start() {
            for (int k = 0; k < 8; ++k)
                th.emplace_back([this] {
                    std::vector<uint8_t> buf((size_t) 32 << 20);
                    std::unique_lock<std::mutex> lk(mu);
                    for (;;) {
                        cv.wait(lk, [this] { return stop || next < want; });
                        if (stop) return;
                        const R x = r[next++];
                        lk.unlock();
                        for (uint64_t d = 0; d < x.n; d += buf.size())
                            if (::pread(x.fd, buf.data(), std::min<uint64_t>(buf.size(), x.n - d), (off_t) (x.off + d)) <= 0) break;
                        lk.lock();
                    }
                });
        }
        void seen(const void * p) {
            auto it = at.find(p);
            if (it == at.end()) return;
            const size_t i = it->second;
            size_t j = i + 1;
            for (uint64_t b = 0; j < r.size() && b < window; ++j) b += r[j].n;
            std::lock_guard<std::mutex> lk(mu);
            if (next <= i || next > j) next = i + 1;     // a new pass (or a jump): start after the one being copied
            want = j;
            cv.notify_all();
        }
        ~Readahead() {
            { std::lock_guard<std::mutex> lk(mu); stop = true; }
            cv.notify_all();
            for (auto & t : th) t.join();
            for (auto & f : fds) if (f.second >= 0) ::close(f.second);
        }
    } ra;
    std::vector<uint8_t> ra_stage;
    hy4x::Exl3Experts * exl3 = nullptr;   // --exl3-experts
    bool kv_lent = false;                  // --kv-lend: the full layers' KV tails registered with the expert cache
    /// --kv-lend: before rows [0, rows) of the KV caches are read or written
    void kv_need(int64_t rows) {
        if (!o.kv_lend || !exl3 || !o.exl3_cache) return;
        if (!kv_lent) {
            kv_lent = true;
            for (int64_t l = 0; l < n_trunk && l < (int64_t) kv.size(); ++l)
                if (kv[(size_t) l] && !is_swa(l) && kv[(size_t) l]->data)
                    hy4x::exl3_kv_lend(exl3, o.gpus[(size_t) dev[(size_t) l]], kv[(size_t) l]->data, kv[(size_t) l]->nb[1],
                                       kv[(size_t) l]->ne[1]);
            const int64_t a = hy4x::exl3_kv_need(exl3, rows);
            if (o.verbose) std::fprintf(stderr, "hy4: --kv-lend: %lld expert slots in the KV rows not reached yet\n", (long long) a);
            return;
        }
        hy4x::exl3_kv_need(exl3, rows);
    }
    uint64_t xl_bytes = 0;                // one layer's experts in the pack
    static bool copy_readahead(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * g, void * ud) {
        auto * p = (Impl *) ud;
        p->ra.seen(src->data);
        if (p->ra.at.count(src->data) && ggml_backend_buffer_is_host(src->buffer)) {
            // a mapped tensor: copied through a heap buffer, since ROCm keeps the pages of a mapped source locked
            // after the copy (see set_staged) and the RAM fills up
            ggml_backend_synchronize(backend);
            const size_t n = ggml_nbytes(src), CH = (size_t) 64 << 20;
            if (p->ra_stage.size() < std::min(n, CH)) p->ra_stage.resize(std::min(n, CH));
            for (size_t d = 0; d < n; d += CH) {
                const size_t k = std::min(CH, n - d);
                std::memcpy(p->ra_stage.data(), (const uint8_t *) src->data + d, k);
                ggml_backend_tensor_set(dst, p->ra_stage.data(), d, k);
            }
            return true;
        }
        return p->prefetch.on ? copy_prefetch(backend, src, dst, g, ud) : false;
    }

    /// --ram-experts-gib: CPU weights copied into anonymous memory (pointer, length of the mapping)
    std::vector<std::pair<void *, size_t>> direct_bufs;
    uint64_t direct_bytes = 0;
    double direct_s = 0;
    /// Bytes [off, off + n) of a file into dst with parallel O_DIRECT reads of 64 MiB (buffered when O_DIRECT fails).
    /// dst must be 4 KiB aligned and off a multiple of 4 KiB; the reads cover n rounded up to 4 KiB.
    static bool direct_read(const std::string & path, uint64_t off, uint64_t n, uint8_t * dst) {
        int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        const bool direct = fd >= 0;
        if (!direct) fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { std::fprintf(stderr, "hy4: cannot open %s: %s\n", path.c_str(), std::strerror(errno)); return false; }
        const uint64_t span = (n + 4095) & ~4095ull, piece = 64ull << 20;
        std::atomic<uint64_t> next{0};
        std::atomic<bool> bad{false};
        std::vector<std::thread> th;
        for (int k = 0; k < 16; ++k)
            th.emplace_back([&] {
                for (uint64_t at; (at = next.fetch_add(piece)) < span && !bad;) {
                    const uint64_t len = std::min(piece, span - at);
                    uint64_t done = 0;
                    while (done < len) {
                        const ssize_t r = ::pread(fd, dst + at + done, len - done, (off_t) (off + at + done));
                        if (r < 0 && errno == EINTR) continue;
                        if (r <= 0) { if (r < 0) std::fprintf(stderr, "hy4: pread at %llu: %s\n", (unsigned long long) (off + at + done), std::strerror(errno)); break; }
                        done += (uint64_t) r;
                    }
                    if (done < len && at + done < n) {
                        std::fprintf(stderr, "hy4: %s: read %llu of %llu at %llu\n", path.c_str(), (unsigned long long) done,
                                     (unsigned long long) len, (unsigned long long) (off + at));
                        bad = true; return;
                    }    // short only past the file's end, beyond n
                }
            });
        for (auto & t : th) t.join();
        ::close(fd);
        return !bad;
    }

    std::vector<std::tuple<GgufModel *, size_t, const TensorInfo *>> released;
    void release_pages(GgufModel & m, size_t shard, const TensorInfo & t) {
        released.emplace_back(&m, shard, &t);
        const uint64_t len = tensor_payload_bytes(t) ? tensor_payload_bytes(t) : t.elements();
        if (!len) return;
        const GgufFile & f = m.shard(shard);
        const uint8_t * src = f.tensor_data(t);
        const uintptr_t a = ((uintptr_t) src + 4095) & ~(uintptr_t) 4095;          // whole pages only: a neighbour
        const uintptr_t e = ((uintptr_t) src + len) & ~(uintptr_t) 4095;           // may share the edge pages
        if (e > a) {
            if (::madvise((void *) a, e - a, MADV_DONTNEED) == 0) rel_bytes += e - a; else ++rel_fail;
        }
        auto it = rel_fd.find(f.path());
        if (it == rel_fd.end()) it = rel_fd.emplace(f.path(), ::open(f.path().c_str(), O_RDONLY)).first;
        if (it->second >= 0) {
            const uint64_t off = f.data_start() + t.offset;
            const uint64_t o0 = (off + 4095) & ~4095ull, o1 = (off + len) & ~4095ull;
            if (o1 > o0) ::posix_fadvise(it->second, (off_t) o0, (off_t) (o1 - o0), POSIX_FADV_DONTNEED);
        }
    }

    bool upload(std::string & err) {
        const int NG = ng();
        wctx.assign((size_t) NG + 1, nullptr);
        for (auto & c : wctx) {
            ggml_init_params ip = { 4096 * ggml_tensor_overhead(), nullptr, true };
            c = ggml_init(ip);
        }
        struct Item { const TensorInfo * t; size_t shard; ggml_tensor * g; int d; GgufModel * m; };
        std::vector<Item> items;
        // two groups of matrices that read the same input: the attention's (0) and the MoE's (1); key = 2 * layer + group
        static const char * PROJ_PARTS[2][4] = {
            { "attn_q_a.weight", "attn_kv_a_mqa.weight", "attn_gate.weight", "indexer.attn_k.weight" },
            { "ffn_routed_down.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", nullptr } };
        static const char * CAT_NAME[2] = { "attn_in_cat", "ffn_in_cat" };
        std::map<int64_t, std::array<std::pair<const TensorInfo *, size_t>, 4>> cat_parts;
        for (GgufModel * gm : sources())
        for (size_t s = 0; s < gm->size(); ++s)
            for (const auto & t : gm->shard(s).tensors()) {
                const std::string & n = t.name;
                if (n == "per_layer_token_embd.weight") continue;            // the Engram table: host gathers
                const int l = layer_of(n);
                if (l >= n_alloc) continue;                                 // the MTP block without --mtp
                if (gm == mmodel.get() && l != n_trunk) continue;          // --mtp-from: only its MTP block
                int d;
                if (n == "token_embd.weight") d = NG;
                else if (l < 0) d = dev[(size_t) n_trunk - 1];
                else d = n.find("_exps") != std::string::npos ? edev[(size_t) l] : dev[(size_t) l];
                if (exl3 && l >= 0 && l < n_trunk && d < NG && n.find("_exps") != std::string::npos) continue;
                auto type = d == NG ? (enum ggml_type) t.type : kept_type(t);
                if (d == NG && ram_type != GGML_TYPE_COUNT && n.find("ffn_down_exps") != std::string::npos && t.type == ty::Q4_K)
                    type = ram_type;      // --ram-requant: the down experts kept in RAM, requantized (fewer bytes a token)
                if (o.fused_proj && l >= 0 && d < NG && type == GGML_TYPE_Q8_0 && t.shape.size() == 2 &&
                    (int64_t) t.shape[0] == G.n_embd) {
                    const std::string b = "blk." + std::to_string(l) + ".";
                    int k = -1, grp = -1;
                    for (int gi = 0; gi < 2; ++gi)
                        for (int j = 0; j < 4; ++j) if (PROJ_PARTS[gi][j] && n == b + PROJ_PARTS[gi][j]) { k = j; grp = gi; }
                    if (k >= 0 && gm == model.get()) { cat_parts[2 * (int64_t) l + grp][(size_t) k] = { &t, s }; continue; }
                }
                int64_t ne[4] = { 1, 1, 1, 1 };
                for (size_t i = 0; i < t.shape.size() && i < 4; ++i) ne[i] = (int64_t) t.shape[i];
                ggml_tensor * g = ggml_new_tensor(wctx[(size_t) d], type, (int) std::max<size_t>(1, t.shape.size()), ne);
                ggml_set_name(g, n.c_str());
                w[n] = g;
                items.push_back({ &t, s, g, d, gm });
            }
        // --fused-proj: the stacked matrix of each layer whose parts were all kept as Q8_0
        std::map<int64_t, ggml_tensor *> cat_t;
        for (auto & [key, parts] : cat_parts) {
            const int64_t l = key / 2;
            const int grp = (int) (key % 2);
            ProjCat pc;
            FfnCat fc;
            int64_t rows = 0;
            int64_t * offs[4] = { &pc.qa, &pc.kv, &pc.gate, &pc.ik };
            int64_t * offs_f[4] = { &fc.rd, &fc.sg, &fc.su, nullptr };
            for (int j = 0; j < 4; ++j)
                if (parts[(size_t) j].first) {
                    *(grp == 0 ? offs[j] : offs_f[j]) = rows;
                    rows += (int64_t) parts[(size_t) j].first->shape[1];
                }
            ggml_tensor * g = ggml_new_tensor_2d(wctx[(size_t) dev[(size_t) l]], GGML_TYPE_Q8_0, G.n_embd, rows);
            const std::string name = "blk." + std::to_string(l) + "." + CAT_NAME[grp];
            ggml_set_name(g, name.c_str());
            w[name] = g;
            cat_t[key] = g;
            if (grp == 0) proj_cat[l] = pc; else ffn_cat[l] = fc;
        }
        wbuf.assign((size_t) NG + 1, nullptr);
        for (int d = 0; d < NG; ++d) {
            wbuf[(size_t) d] = ggml_backend_alloc_ctx_tensors_from_buft(wctx[(size_t) d],
                                                                          ggml_backend_get_default_buffer_type(gpu[(size_t) d]));
            if (!wbuf[(size_t) d]) { err = "cannot allocate the weights on card " + std::to_string(o.gpus[(size_t) d]); return false; }
            ggml_backend_buffer_set_usage(wbuf[(size_t) d], GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        // CPU tensors: a buffer over each tensor's bytes in the mapping (zero copy)
        uint64_t up = 0;
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> conv;
        for (auto & it : items) {
            const uint8_t * src = it.m->shard(it.shard).tensor_data(*it.t);
            const size_t bytes = ggml_nbytes(it.g);
            if (it.d == NG && it.g->type != (enum ggml_type) it.t->type && it.t->type == ty::Q4_K) {   // --ram-requant
                const int64_t ne0 = it.g->ne[0], nrows = ggml_nrows(it.g);
                const auto * tr = ggml_get_type_traits(GGML_TYPE_Q4_K);
                const size_t srb = ggml_row_size(GGML_TYPE_Q4_K, ne0), drb = ggml_row_size(it.g->type, ne0);
                ram_bufs.emplace_back(bytes + 64);
                uint8_t * dst = (uint8_t *) (((uintptr_t) ram_bufs.back().data() + 63) & ~(uintptr_t) 63);
                const int nth = (int) std::max(1u, std::thread::hardware_concurrency());
                std::vector<std::thread> th;
                for (int k = 0; k < nth; ++k)
                    th.emplace_back([&, k] {
                        const int64_t r0 = nrows * k / nth, r1 = nrows * (k + 1) / nth;
                        std::vector<float> f((size_t) (ne0 * 64));
                        for (int64_t r = r0; r < r1; r += 64) {
                            const int64_t n = std::min<int64_t>(64, r1 - r);
                            tr->to_float(src + (size_t) r * srb, f.data(), n * ne0);
                            ggml_quantize_chunk(it.g->type, f.data(), dst + (size_t) r * drb, 0, n, ne0, nullptr);
                        }
                    });
                for (auto & t : th) t.join();
                release_pages(*it.m, it.shard, *it.t);
                ggml_backend_buffer_t b = ggml_backend_cpu_buffer_from_ptr(dst, bytes);
                ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                ggml_backend_tensor_alloc(b, it.g, dst);
                wbuf.push_back(b);
                continue;
            }
            if (it.d == NG && o.ram_experts_gib > 0 && it.g->type == (enum ggml_type) it.t->type &&
                it.t->name.find("_exps") != std::string::npos &&
                (double) (direct_bytes + bytes) <= o.ram_experts_gib * 1073741824.0) {
                // --ram-experts-gib: the bytes into anonymous memory with O_DIRECT, the mapping's pages released
                const GgufFile & f = it.m->shard(it.shard);
                const uint64_t off = f.data_start() + it.t->offset, base = off & ~4095ull, lead = off - base;
                const size_t span = (size_t) ((lead + bytes + 4095) & ~4095ull);
                void * p = ::mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p == MAP_FAILED) { err = "cannot allocate " + it.t->name + " in RAM"; return false; }
                const auto r0 = std::chrono::steady_clock::now();
                if (!direct_read(f.path(), base, lead + bytes, (uint8_t *) p)) {
                    ::munmap(p, span); err = "reading " + it.t->name + " failed"; return false;
                }
                direct_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count();
                direct_bufs.emplace_back(p, span);
                direct_bytes += bytes;
                uint8_t * dst = (uint8_t *) p + lead;
                release_pages(*it.m, it.shard, *it.t);
                ggml_backend_buffer_t b = ggml_backend_cpu_buffer_from_ptr(dst, bytes);
                ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                ggml_backend_tensor_alloc(b, it.g, dst);
                cpu_ranges.emplace_back(dst, bytes);
                wbuf.push_back(b);
                continue;
            }
            if (it.d == NG) {
                if (it.g->type != (enum ggml_type) it.t->type) { err = it.t->name + ": CPU tensor needs conversion"; return false; }
                ggml_backend_buffer_t b = ggml_backend_cpu_buffer_from_ptr(const_cast<uint8_t *>(src), bytes);
                ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                ggml_backend_tensor_alloc(b, it.g, const_cast<uint8_t *>(src));
                cpu_ranges.emplace_back(src, bytes);
                if (o.expert_readahead_gib > 0 && it.t->name.find("_exps") != std::string::npos) {
                    const GgufFile & f = it.m->shard(it.shard);
                    ra.add(f.path(), f.data_start() + it.t->offset, src, bytes);
                }
                wbuf.push_back(b);
                continue;
            }
            const std::string & tn = it.t->name;
            if (o.fused_hc && it.t->type == ty::F32 && tn.rfind("blk.", 0) == 0 && tn.find("hc_") != std::string::npos &&
                tn.size() > 12 && tn.compare(tn.size() - 12, 12, "_base.weight") == 0) {
                // --fused-hc: Hy4 adds eps inside the gates' sigmoid; folded into the base here, so the fused op (eps 0)
                // gives the same pre gate, and the post gate lacks only Hy4's +eps after it
                const uint64_t n = it.t->elements();
                conv.assign(reinterpret_cast<const float *>(src), reinterpret_cast<const float *>(src) + n);
                for (auto & v : conv) v += (float) G.rms_eps;
                ggml_backend_tensor_set(it.g, conv.data(), 0, bytes);
            } else if (it.g->type == GGML_TYPE_F32 && it.t->type == ty::BF16) {
                const uint64_t n = it.t->elements();
                conv.resize(n);
                const uint16_t * h = reinterpret_cast<const uint16_t *>(src);
                for (uint64_t i = 0; i < n; ++i) conv[i] = bf16_to_f32(h[i]);
                ggml_backend_tensor_set(it.g, conv.data(), 0, bytes);
            } else if (it.t->type == ty::Q4_K && it.g->type != GGML_TYPE_Q4_K) {   // --down-requant: Q4_K -> down_type
                const int64_t ne0 = it.g->ne[0], nrows = ggml_nrows(it.g);
                const auto * tr = ggml_get_type_traits(GGML_TYPE_Q4_K);
                const size_t srb = ggml_row_size(GGML_TYPE_Q4_K, ne0), drb = ggml_row_size(it.g->type, ne0);
                std::vector<uint8_t> q(bytes);
                const int nth = (int) std::max(1u, std::thread::hardware_concurrency());
                std::vector<std::thread> th;
                for (int k = 0; k < nth; ++k)
                    th.emplace_back([&, k] {
                        const int64_t r0 = nrows * k / nth, r1 = nrows * (k + 1) / nth;
                        std::vector<float> f((size_t) (ne0 * 64));
                        for (int64_t r = r0; r < r1; r += 64) {
                            const int64_t n = std::min<int64_t>(64, r1 - r);
                            tr->to_float(src + (size_t) r * srb, f.data(), n * ne0);
                            ggml_quantize_chunk(it.g->type, f.data(), q.data() + (size_t) r * drb, 0, n, ne0, nullptr);
                        }
                    });
                for (auto & t : th) t.join();
                ggml_backend_tensor_set(it.g, q.data(), 0, bytes);
            } else if (it.g->type != (enum ggml_type) it.t->type) {     // BF16 -> Q8_0, rows split over threads
                const int64_t ne0 = it.g->ne[0], nrows = ggml_nrows(it.g);
                conv.resize((size_t) (ne0 * nrows));
                const uint16_t * h = reinterpret_cast<const uint16_t *>(src);
                std::vector<uint8_t> q(bytes);
                const int nth = (int) std::max(1u, std::thread::hardware_concurrency());
                std::vector<std::thread> th;
                for (int k = 0; k < nth; ++k)
                    th.emplace_back([&, k] {
                        const int64_t r0 = nrows * k / nth, r1 = nrows * (k + 1) / nth;
                        for (int64_t i = r0 * ne0; i < r1 * ne0; ++i) conv[(size_t) i] = bf16_to_f32(h[i]);
                        ggml_quantize_chunk(it.g->type, conv.data(), q.data(), r0 * ne0, r1 - r0, ne0, nullptr);  // start in elements
                    });
                for (auto & t : th) t.join();
                ggml_backend_tensor_set(it.g, q.data(), 0, bytes);
            } else {
                set_staged(it.g, src, 0, bytes);
            }
            up += bytes;
            // the file's copy of a weight now in VRAM is not needed in RAM: give its pages back, so they do not
            // compete with the experts the CPU reads (with the Engram table in RAM they pushed those out to disk)
            release_pages(*it.m, it.shard, *it.t);
        }
        for (auto & [key, parts] : cat_parts) {
            ggml_tensor * g = cat_t[key];
            const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, G.n_embd);
            size_t at = 0;
            for (int j = 0; j < 4; ++j) {
                const TensorInfo * t = parts[(size_t) j].first;
                if (!t) continue;
                const uint8_t * src = model->shard(parts[(size_t) j].second).tensor_data(*t);
                const int64_t nr = (int64_t) t->shape[1];
                if (t->type == ty::Q8_0) {
                    set_staged(g, src, at, rb * (size_t) nr);
                } else {                                   // BF16 -> Q8_0
                    const uint16_t * h = reinterpret_cast<const uint16_t *>(src);
                    conv.resize((size_t) (G.n_embd * nr));
                    for (size_t i = 0; i < conv.size(); ++i) conv[i] = bf16_to_f32(h[i]);
                    std::vector<uint8_t> q(rb * (size_t) nr);
                    ggml_quantize_chunk(GGML_TYPE_Q8_0, conv.data(), q.data(), 0, nr, G.n_embd, nullptr);
                    ggml_backend_tensor_set(g, q.data(), at, q.size());
                }
                at += rb * (size_t) nr;
                up += rb * (size_t) nr;
                release_pages(*model, parts[(size_t) j].second, *t);
            }
        }
        if (o.verbose)
            std::fprintf(stderr, "hy4: %.1f GiB of the file's pages released (%llu failed)\n", rel_bytes / 1073741824.0,
                         (unsigned long long) rel_fail);
        if (!upload_dense(err)) return false;
        if (exl3 && o.exl3_cache) {   // --exl3-cache: every MoE layer, a per-expert cache on its card
            std::vector<std::pair<int, int>> ld;
            std::map<int, size_t> budget;
            for (int64_t l = G.n_dense; l < n_trunk; ++l) ld.emplace_back((int) l, o.gpus[(size_t) edev[(size_t) l]]);
            for (int g = 0; g < NG; ++g)    // the compute buffers, allocated after this, and the reserve
                budget[o.gpus[(size_t) g]] = ((size_t) o.reserve_of(g) + 512) << 20;
            std::string e2;
            if (!hy4x::exl3_load_cached(exl3, ld, (int) G.n_dense, o.exl3_profile, budget, o.exl3_prefetch, e2)) { err = "--exl3-cache: " + e2; return false; }
        } else if (exl3) {    // --exl3-experts: the pack's experts for every layer whose experts are on a card
            const auto x0 = std::chrono::steady_clock::now();
            size_t xb = 0;
            int nl = 0;
            for (int64_t l = G.n_dense; l < n_trunk; ++l) {
                if (edev[(size_t) l] >= NG) continue;
                (void) hipSetDevice(o.gpus[(size_t) edev[(size_t) l]]);
                std::string e2;
                if (!hy4x::exl3_load_layer(exl3, (int) l, (int) G.n_expert, xb, e2)) { err = "--exl3-experts: " + e2; return false; }
                ++nl;
            }
            if (o.verbose)
                std::fprintf(stderr, "hy4: --exl3-experts: %d layers' experts from %s, %.1f GiB in %.1f s\n", nl,
                             o.exl3_experts.c_str(), xb / 1073741824.0,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - x0).count());
        }
        if (o.verbose && direct_bytes)
            std::fprintf(stderr, "hy4: --ram-experts-gib: %.1f GiB of CPU expert weights read into RAM with O_DIRECT in %.1f s\n",
                         direct_bytes / 1073741824.0, direct_s);
        if (o.verbose)
            std::fprintf(stderr, "hy4: %.1f GiB of weights uploaded in %.1f s\n", up / 1073741824.0,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        // KV cache
        kv.assign((size_t) n_alloc, nullptr);
        itok.assign((size_t) n_alloc, nullptr);
        ipool.assign((size_t) n_alloc, nullptr);
        kv_snap.assign((size_t) n_alloc, nullptr);
        itok_snap.assign((size_t) n_alloc, nullptr);
        r_swa = pad_to(o.n_ubatch + G.swa, KV_PAD);      // a ubatch never overwrites a row its own tokens still see
        r_tok = o.n_ubatch + 2 * G.idx_kpool;            // the current group's members, up to kpool-1 back
        for (int d = 0; d < NG; ++d) {
            ggml_init_params ip = { (size_t) (6 * n_alloc + 1) * ggml_tensor_overhead(), nullptr, true };
            ggml_context * c = ggml_init(ip);
            int cnt = 0;
            for (int64_t l = 0; l < n_alloc; ++l)
                if (dev[(size_t) l] == d) {
                    // --kv-q8: a full layer's rows as Q8_0 (576 = 18 blocks); the sliding rings stay F16
                    kv[(size_t) l] = ggml_new_tensor_2d(c, o.kv_q8 && !is_swa(l) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16,
                                                        G.kv_lora + G.d_rope, is_swa(l) ? r_swa : n_ctx);
                    ggml_set_name(kv[(size_t) l], ("kv-" + std::to_string(l)).c_str());
                    if (is_swa(l)) kv_snap[(size_t) l] = ggml_dup_tensor(c, kv[(size_t) l]);
                    if (has_indexer(l)) {
                        itok[(size_t) l] = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2 * G.idx_dim, r_tok);
                        ipool[(size_t) l] = ggml_new_tensor_2d(c, GGML_TYPE_F32, G.idx_dim, n_ctx / G.idx_kpool);
                        ggml_set_name(itok[(size_t) l], ("itok-" + std::to_string(l)).c_str());
                        itok_snap[(size_t) l] = ggml_dup_tensor(c, itok[(size_t) l]);
                        ggml_set_name(ipool[(size_t) l], ("ipool-" + std::to_string(l)).c_str());
                    }
                    if (std::find(dfly_tl.begin(), dfly_tl.end(), l) != dfly_tl.end()) {
                        dmask[l] = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_ctx, 8);
                        ggml_set_name(dmask[l], ("dmask-" + std::to_string(l)).c_str());
                    }
                    ++cnt;
                }
            wctx.push_back(c);
            if (!cnt) continue;
            ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(c, ggml_backend_get_default_buffer_type(gpu[(size_t) d]));
            if (!b) { err = "cannot allocate the KV cache"; return false; }
            ggml_backend_buffer_clear(b, 0);
            wbuf.push_back(b);
        }
        return true;
    }

    // ---- graph ----------------------------------------------------------------------------------------------------
    /// What one step looks like, from where it starts in the sequence and how many tokens it has.
    struct Shape {
        int64_t first = 0, nt = 0, n_kv = 0;
        bool index = false;                  // the sparse layers select through the indexer (some token past top-k)
        bool img = false;                    // some positions take an image row instead of a token embedding
        bool mrope = false;                  // some rotation in the step has h or w apart from t
        int64_t n_pool = 0, n_top = 0, n_sel = 0, n_new = 0, g_new = 0;   // g_new: the first group completed here
    };

    Shape shape(int64_t first, int64_t nt) const {
        Shape sh;
        sh.first = first; sh.nt = nt;
        sh.n_kv = std::min(n_ctx, pad_to(first + nt, KV_PAD));
        const int64_t kp = G.idx_kpool, last = first + nt - 1;
        sh.g_new = (first + kp - 1) / kp;                       // groups whose last member is in [first, last]
        const int64_t g_end = (last + 1) / kp;
        sh.n_new = std::max<int64_t>(0, g_end - sh.g_new);
        // a step that completes no group pools the last complete one again (the same rows, the same result): the
        // graph keeps one shape from token to token, so the HIP graphs it was captured into are reused, not rebuilt
        if (sh.n_new == 0 && g_end > 0) { sh.g_new = g_end - 1; sh.n_new = 1; }
        sh.n_pool = std::max<int64_t>(1, last / kp);            // the pools the last token can see
        sh.index = last / kp > n_top_max() && !std::getenv("HY4_FULL_ATTENTION");   // (a diagnostic: full attention)
        sh.n_top = std::min(sh.n_pool, n_top_max());
        sh.n_sel = kp * sh.n_top + (G.idx_tail ? kp : 0);
        return sh;
    }

    struct Inputs {
        ggml_tensor * tok = nullptr, * pos = nullptr, * kidx = nullptr, * mask = nullptr, * mask_swa = nullptr;
        ggml_tensor * kidx_swa = nullptr, * kidx_tok = nullptr;
        ggml_tensor * new_cells = nullptr, * new_rep = nullptr, * new_pos = nullptr;
        ggml_tensor * pool_mask = nullptr, * pool_idx = nullptr, * tail = nullptr, * live = nullptr, * dump = nullptr;
        ggml_tensor * mask_base = nullptr, * zeros = nullptr;
        ggml_tensor * hprev = nullptr, * h = nullptr;
        ggml_tensor * emb_over = nullptr, * emb_sel = nullptr, * eng_valid = nullptr;   // image positions
        ggml_tensor * pos4 = nullptr, * new_pos4 = nullptr;   // M-RoPE positions (t, h, w, t) when the step needs them   // --mtp: the state before the first token; the states out
        std::vector<ggml_tensor *> eng;      // [module] F32 [dim, cols, nt]
        ggml_tensor * logits = nullptr;
        ggml_tensor * dm_idx = nullptr;      // --dfly: the mask columns this step's last rows go to
        ggml_tensor * kv_all = nullptr;      // --kv-q8: 0..n_kv-1, the rows a mask-path step dequantizes
        ggml_tensor * dtail = nullptr;       // the drafter's step: its mask past the context (or all of it)
        std::vector<ggml_tensor *> idv;      // and its guesses, [1] I32 each
        Shape sh;
    };

    ggml_tensor * input(ggml_context * c, enum ggml_type t, int64_t a, int64_t b_, const char * name, int64_t c3 = 1) {
        ggml_tensor * x = ggml_new_tensor_3d(c, t, a, b_, c3);
        ggml_set_input(x);
        ggml_set_name(x, name);
        return x;
    }

    /// The rotation of x [rope_dim, heads, n]: consecutive pairs (Tencent's rotate_half over 0::2 / 1::2). With `pos4`
    /// ([4 n]: t, h, w, then t again) it is the interleaved M-RoPE of Tencent's config.json (mrope_section [12, 10, 10]:
    /// pair i takes h when i % 3 == 1 and w when i % 3 == 2 below pair 30, t otherwise). ggml's IMROPE pairs (i, i + 32),
    /// so the pairs are moved to that order and back around it. A step of text only has t = h = w, which is the plain
    /// rotation, and takes it.
    ggml_tensor * rope(ggml_context * c, ggml_tensor * x, ggml_tensor * pos, ggml_tensor * pos4, float base) {
        const int64_t R = G.d_rope;
        if (!pos4) return ggml_rope_ext(c, x, pos, nullptr, (int) R, 0, 0, base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        const int64_t H = x->ne[1], n = x->ne[2];
        ggml_tensor * v = ggml_reshape_4d(c, cont(c, x), 2, R / 2, H, n);
        v = ggml_reshape_3d(c, cont(c, ggml_permute(c, v, 1, 0, 2, 3)), R, H, n);       // (2j + r) -> (j + 32 r)
        int sections[GGML_MROPE_SECTIONS] = { 12, 10, 10, 0 };
        v = ggml_rope_multi(c, v, pos4, nullptr, (int) R, sections, GGML_ROPE_TYPE_IMROPE, 0, base, 1.0f, 0.0f, 1.0f,
                            0.0f, 0.0f);
        v = ggml_reshape_4d(c, v, R / 2, 2, H, n);
        return ggml_reshape_3d(c, cont(c, ggml_permute(c, v, 1, 0, 2, 3)), R, H, n);    // back to (2j + r)
    }

    /// The trailing rope_dim values of each indexer head rotated, the front left as it is.
    ggml_tensor * idx_rope(ggml_context * c, ggml_tensor * x, ggml_tensor * pos, ggml_tensor * pos4, float base) {
        const int64_t R = G.d_rope, nope = G.idx_dim - R;
        ggml_tensor * front = ggml_view_3d(c, x, nope, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0);
        ggml_tensor * back = ggml_view_3d(c, x, R, x->ne[1], x->ne[2], x->nb[1], x->nb[2], ggml_row_size(x->type, nope));
        back = rope(c, cont(c, back), pos, pos4, base);
        return ggml_concat(c, cont(c, front), back, 0);
    }

    /// PR #32517's build_kpool_select: stores this ubatch's indexer rows, pools the groups it completed, and (when
    /// the context is past top-k) returns the sparse layer's mask [n_kv, nt] F16; otherwise nullptr (causal mask).
    ggml_tensor * indexer(ggml_context * c, ggml_cgraph * gf, ggml_tensor * x, ggml_tensor * qr, int64_t il,
                          float base, const Inputs & in, ggml_tensor * ik_raw = nullptr,
                          ggml_tensor ** gather_idx = nullptr, ggml_tensor ** gather_live = nullptr) {
        const Shape & sh = in.sh;
        const std::string b = "blk." + std::to_string(il) + ".";
        const int64_t NI = G.idx_dim, NH = G.idx_heads, kp = G.idx_kpool, nt = sh.nt;
        const float eps = (float) G.rms_eps;
        ggml_tensor * ik = ggml_mul(c, ggml_rms_norm(c, ik_raw ? ik_raw : ggml_mul_mat(c, W(b + "indexer.attn_k.weight"), x), eps),
                                    W(b + "indexer.k_norm.weight"));
        ggml_tensor * iv = ggml_mul_mat(c, W(b + "indexer_compressor_value.weight"), ik);
        ggml_tensor * ig = ggml_mul_mat(c, W(b + "indexer_compressor_gate.weight"), ik);
        ggml_tensor * tokc = ggml_set_rows(c, itok[(size_t) il], ggml_concat(c, iv, ig, 0), in.kidx_tok);
        ggml_build_forward_expand(gf, tokc);
        ggml_tensor * poolc = ipool[(size_t) il];
        if (sh.n_new > 0) {
            ggml_tensor * rows = ggml_get_rows(c, tokc, in.new_cells);                // [2NI, kp * n_new]
            rows = ggml_reshape_3d(c, rows, 2 * NI, kp, sh.n_new);
            ggml_tensor * pk = ggml_view_3d(c, rows, NI, kp, sh.n_new, rows->nb[1], rows->nb[2], 0);
            ggml_tensor * pg = ggml_view_3d(c, rows, NI, kp, sh.n_new, rows->nb[1], rows->nb[2], ggml_row_size(rows->type, NI));
            ggml_tensor * lg = ggml_add(c, pg, W(b + "indexer_compressor_ape.weight"));      // ape [NI, kp]
            lg = cont(c, ggml_permute(c, lg, 1, 0, 2, 3));                       // [kp, NI, n_new]
            ggml_tensor * pr = ggml_reshape_3d(c, ggml_soft_max(c, ggml_reshape_2d(c, lg, kp, NI * sh.n_new)), kp, NI, sh.n_new);
            pk = cont(c, ggml_permute(c, pk, 1, 0, 2, 3));
            ggml_tensor * pooled = ggml_reshape_2d(c, ggml_sum_rows(c, ggml_mul(c, pr, pk)), NI, sh.n_new);
            pooled = ggml_mul(c, ggml_rms_norm(c, pooled, eps), W(b + "indexer_compressor_norm.weight"));
            pooled = ggml_reshape_2d(c, idx_rope(c, ggml_reshape_3d(c, pooled, NI, 1, sh.n_new), in.new_pos, in.new_pos4, base), NI, sh.n_new);
            poolc = ggml_set_rows(c, poolc, pooled, in.new_rep);
            ggml_build_forward_expand(gf, poolc);
        }
        if (!sh.index) return nullptr;
        ggml_tensor * iq = ggml_reshape_3d(c, mm(c, b + "indexer.attn_q_b.weight", qr), NI, NH, nt);
        iq = idx_rope(c, iq, in.pos, in.pos4, base);
        ggml_tensor * pooled = ggml_view_3d(c, poolc, NI, sh.n_pool, 1, poolc->nb[1], poolc->nb[1] * sh.n_pool, 0);
        ggml_tensor * wts = ggml_scale(c, ggml_mul_mat(c, W(b + "indexer.proj.weight"), x), 1.0f / sqrtf((float) (NI * NH)));
        ggml_tensor * score;
        if (o.fused_indexer) {
            // --fused-indexer: the vendored ggml's lightning indexer (sum over heads of w * relu(q . k), plus the mask) in
            // one kernel, without the [n_pool, nt, NH] scores in memory (5 GB of compute buffer at 256K, 512 tokens)
            ggml_tensor * k4 = ggml_view_4d(c, poolc, NI, 1, sh.n_pool, 1, poolc->nb[1], poolc->nb[1], poolc->nb[1] * sh.n_pool, 0);
            score = ggml_lightning_indexer(c, ggml_reshape_4d(c, cont(c, iq), NI, NH, nt, 1), k4,
                                           ggml_reshape_4d(c, cont(c, wts), NH, nt, 1, 1),
                                           ggml_cast(c, in.pool_mask, GGML_TYPE_F16));
            score = ggml_reshape_2d(c, score, sh.n_pool, nt);
        } else {
            ggml_tensor * qp = ggml_permute(c, iq, 0, 2, 1, 3);                          // [NI, nt, NH]
            ggml_tensor * kq = ggml_mul_mat(c, pooled, qp);                               // [n_pool, nt, NH]
            kq = ggml_relu(c, cont(c, ggml_permute(c, kq, 2, 1, 0, 3)));             // [NH, nt, n_pool]
            kq = ggml_mul(c, kq, ggml_reshape_3d(c, wts, NH, nt, 1));
            score = ggml_sum_rows(c, kq);                                                 // [1, nt, n_pool]
            score = ggml_reshape_2d(c, cont(c, ggml_permute(c, score, 2, 1, 0, 3)), sh.n_pool, nt);
            score = ggml_add(c, score, in.pool_mask);
        }
        // --fused-indexer used to pick the top groups with ggml_top_k (no full sort of every pool; the order of the
        // picks does not matter to the mask or the gather) - but ggml_top_k places the keys equal to the k-th with
        // atomicAdd, so on ties the picks, and the answer, changed between runs.  The sorted pick is the default now;
        // --indexer-topk buys the old 0.8% back.  docs/hy4/SPEED_WORK.md, "The cause is the pick".
        ggml_tensor * top;
        if (o.fused_indexer && o.indexer_argsort) {
            // Repeatable and cheap (2026-11-23): the full sort cost 4-5% of decode at 32K and grows with the context
            // (it orders every pool, n_past / 4 of them, for every token of 12 layers). Instead the ties are broken by
            // the pool's index - minus idx x 1e-15, below a float's resolution for any score that is not exactly 0 and
            // so deciding only among equal ones, the zeros of the ReLU above all - which makes ggml_top_k's set the same
            // on every run, and only those n_top picks are then put in index order, so the attention adds them up in
            // the same order too.
            ggml_tensor * ramp = ggml_scale(c, ggml_arange(c, 0.0f, (float) sh.n_pool, 1.0f), -1e-15f);
            ggml_tensor * t = ggml_top_k(c, ggml_add(c, score, ramp), (int) sh.n_top);          // [n_top, nt], any order
            ggml_tensor * tf = ggml_cast(c, cont(c, t), GGML_TYPE_F32);
            ggml_tensor * ord = ggml_argsort(c, tf, GGML_SORT_ORDER_ASC);
            tf = ggml_get_rows(c, ggml_reshape_3d(c, tf, 1, sh.n_top, nt), ord);                // [1, n_top, nt]
            top = ggml_cast(c, ggml_reshape_2d(c, tf, sh.n_top, nt), GGML_TYPE_I32);
        } else if (o.fused_indexer) {
            top = ggml_top_k(c, score, (int) sh.n_top);                                         // --indexer-topk
        } else {
            top = ggml_argsort_top_k(c, score, (int) sh.n_top);                                 // [n_top, nt]
        }
        ggml_tensor * sel = ggml_get_rows(c, in.pool_idx, ggml_reshape_1d(c, cont(c, top), sh.n_top * nt));
        sel = ggml_reshape_2d(c, sel, kp * sh.n_top, nt);
        if (G.idx_tail) sel = ggml_concat(c, sel, in.tail, 0);                        // [n_sel, nt]
        // a slot that is not real (a pool the token cannot see yet, a tail cell before the start) writes its own dump
        // row past n_kv: idx = dump + live * (idx - dump)
        ggml_tensor * f = ggml_cast(c, sel, GGML_TYPE_F32);
        if (gather_idx) {       // the gather path: the picked rows themselves (row 0 for a dead slot) and which are live
            *gather_idx = ggml_cast(c, ggml_mul(c, f, in.live), GGML_TYPE_I32);   // [n_sel, nt]
            *gather_live = in.live;
            return nullptr;
        }
        f = ggml_add(c, ggml_mul(c, ggml_sub(c, f, in.dump), in.live), in.dump);
        ggml_tensor * idx = ggml_cast(c, f, GGML_TYPE_I32);
        ggml_tensor * m = ggml_set_rows(c, ggml_dup(c, in.mask_base), in.zeros, ggml_reshape_3d(c, idx, sh.n_sel, nt, 1));
        m = cont(c, ggml_view_2d(c, m, sh.n_kv, nt, m->nb[2], 0));
        return ggml_cast(c, m, GGML_TYPE_F16);
    }

    /// ggml_cont only where the tensor is not laid out contiguously already: in a one-token step most views are, and
    /// a copy of them is a kernel (a device memcpy) for nothing
    static ggml_tensor * cont(ggml_context * c, ggml_tensor * t) { return ggml_is_contiguous(t) ? t : ggml_cont(c, t); }

    /// The iHC mixes: fn [HC*D, m] (F32, m = 4 or 8) times the normed streams [HC*D, nt]. Past 8 tokens the product
    /// is taken the other way round, streams x fn, then transposed: ggml runs an output of m rows over many tokens as
    /// an F32 GEMM with 128x128 tiles (1.2 ms a call, ~85 calls a 1,024-token step), while a right-hand side of at
    /// most 8 columns goes to its matrix-vector kernel, which reads the streams once (2026-11-20).
    ggml_tensor * hc_mix(ggml_context * c, ggml_tensor * fn, ggml_tensor * xn, int64_t nt) {
        if (nt <= 8 || fn->ne[1] > 8) return ggml_mul_mat(c, fn, xn);
        return ggml_cont(c, ggml_transpose(c, ggml_mul_mat(c, xn, fn)));      // [nt, m] -> [m, nt]
    }

    ggml_tensor * hc_pre(ggml_context * c, ggml_tensor * x, const std::string & p, int64_t nt, ggml_tensor ** post) {
        const int64_t D = G.n_embd, HC = G.hc;
        const float eps = (float) G.rms_eps;
        ggml_tensor * fn = W(p + "_fn.weight"), * sc = W(p + "_scale.weight"), * bs = W(p + "_base.weight");
        ggml_tensor * flat = ggml_reshape_2d(c, x, HC * D, nt);
        ggml_tensor * mixes = hc_mix(c, fn, ggml_rms_norm(c, flat, eps), nt);       // [2HC, nt]
        if (o.fused_hc && G.hc_mag == 2.0) {
            // --fused-hc: DeepSeek-V4's fused ops (vendored ggml); Hy4's eps inside the sigmoid is in the base (upload)
            ggml_tensor * g = ggml_dsv41_hc_mixes(c, cont(c, mixes), sc, bs, 0.0f);         // [HC, 2 nt]
            ggml_tensor * pre = ggml_view_2d(c, g, HC, nt, g->nb[1], 0);
            *post = ggml_view_2d(c, g, HC, nt, g->nb[1], (size_t) nt * g->nb[1]);
            return ggml_dsv4_hc_pre(c, x, pre);
        }
        ggml_tensor * mg = ggml_view_2d(c, mixes, HC, nt, mixes->nb[1], 0);
        ggml_tensor * pg = ggml_view_2d(c, mixes, HC, nt, mixes->nb[1], (size_t) HC * mixes->nb[0]);
        ggml_tensor * s0 = ggml_view_1d(c, sc, 1, 0), * s1 = ggml_view_1d(c, sc, 1, 4);
        ggml_tensor * b0 = ggml_view_1d(c, bs, HC, 0), * b1 = ggml_view_1d(c, bs, HC, (size_t) HC * 4);
        ggml_tensor * pre = ggml_sigmoid(c, ggml_scale_bias(c, ggml_add(c, ggml_mul(c, mg, s0), b0), 1.0f, eps));
        ggml_tensor * po = ggml_sigmoid(c, ggml_scale_bias(c, ggml_add(c, ggml_mul(c, pg, s1), b1), 1.0f, eps));
        *post = ggml_scale_bias(c, ggml_scale(c, po, (float) G.hc_mag), 1.0f, eps);
        // sum_h x[:, h, :] * pre[h, :]
        ggml_tensor * pw = ggml_reshape_3d(c, cont(c, pre), 1, HC, nt);
        ggml_tensor * prod = ggml_mul(c, x, pw);                                      // [D, HC, nt]
        ggml_tensor * red = ggml_sum_rows(c, cont(c, ggml_permute(c, prod, 1, 0, 2, 3)));   // [1, D, nt]
        return ggml_reshape_2d(c, red, D, nt);
    }

    ggml_tensor * hc_post(ggml_context * c, ggml_tensor * y, ggml_tensor * residual, ggml_tensor * post, int64_t nt) {
        const int64_t D = G.n_embd, HC = G.hc;
        if (o.fused_hc) return ggml_dsv4_hc_post(c, y, residual, post, nullptr);   // residual + y * post, one kernel
        // residual[:, h, :] + y * post[h, :]
        ggml_tensor * yb = ggml_reshape_3d(c, y, D, 1, nt);
        ggml_tensor * pw = ggml_reshape_3d(c, cont(c, post), 1, HC, nt);
        ggml_tensor * add = ggml_mul(c, ggml_repeat_4d(c, yb, D, HC, nt, 1), pw);
        return ggml_add(c, residual, add);
    }

    ggml_tensor * norm(ggml_context * c, ggml_tensor * x, const std::string & n) {
        return ggml_mul(c, ggml_rms_norm(c, x, (float) G.rms_eps), W(n));
    }

    ggml_tensor * engram(ggml_context * c, ggml_tensor * x, ggml_tensor * rows, const std::string & b, int64_t nt,
                         ggml_tensor * in_valid = nullptr) {
        const int64_t D = G.n_embd, HC = G.hc, cols = L.heads * (L.n_gram - 1), dim = L.dim;
        const float eps = 1.1920929e-07f;
        ggml_tensor * r = ggml_mul(c, ggml_rms_norm(c, rows, eps), W(b + "engram_lookup_norm.weight"));
        r = ggml_reshape_2d(c, r, dim * cols, nt);
        ggml_tensor * kvt = ggml_mul_mat(c, W(b + "engram_kv.weight"), r);
        kvt = ggml_add(c, ggml_reshape_3d(c, kvt, D, HC + 1, nt), W(b + "engram_kv_b.weight"));
        ggml_tensor * key = cont(c, ggml_view_3d(c, kvt, D, HC, nt, kvt->nb[1], kvt->nb[2], 0));
        ggml_tensor * value = cont(c, ggml_view_3d(c, kvt, D, 1, nt, kvt->nb[1], kvt->nb[2], HC * kvt->nb[1]));
        ggml_tensor * dot = ggml_mul(c, ggml_mul(c, ggml_rms_norm(c, x, eps), ggml_rms_norm(c, key, eps)),
                                     W(b + "engram_gate.weight"));
        dot = ggml_scale(c, ggml_sum_rows(c, dot), 1.0f / sqrtf((float) D));
        ggml_tensor * mag = ggml_sqrt(c, ggml_clamp(c, ggml_abs(c, dot), 1e-6f, INFINITY));
        ggml_tensor * sign = ggml_scale_bias(c, ggml_step(c, ggml_neg(c, dot)), -2.0f, 1.0f);
        ggml_tensor * gate = ggml_sigmoid(c, ggml_mul(c, mag, sign));
        ggml_tensor * signal = ggml_mul(c, ggml_rms_norm(c, value, eps), W(b + "engram_pre_gamma.weight"));
        ggml_tensor * scale = ggml_add(c, ggml_repeat_4d(c, gate, D, HC, nt, 1), W(b + "engram_hc_scale.weight"));
        ggml_tensor * delta = ggml_mul(c, ggml_repeat_4d(c, signal, D, HC, nt, 1), scale);
        if (in_valid) delta = ggml_mul(c, delta, in_valid);   // an image position takes no Engram delta (the PR's mask)
        return ggml_add(c, x, delta);
    }

    ggml_tensor * attention(ggml_context * c, ggml_cgraph * gf, ggml_tensor * x, int64_t il, int64_t nt,
                            const Inputs & in) {
        const std::string b = "blk." + std::to_string(il) + ".";
        const int64_t KR = G.kv_lora, R = G.d_rope, H = G.head_count[(size_t) il];
        const int64_t qhead = G.d_key_mla, khead = KR + R, nope = qhead - R, VD = G.d_val_mla;
        const float eps = (float) G.rms_eps;
        const bool swa = is_swa(il);
        const float base = swa ? (float) G.rope_base_swa : (float) G.rope_base;
        const int64_t n_kv = swa ? r_swa : in.sh.n_kv;

        // --fused-proj: one product for the four projections of x, then views of its rows
        ggml_tensor * cat = nullptr, * v_qa = nullptr, * v_kv = nullptr, * v_gate = nullptr, * v_ik = nullptr;
        if (auto it = proj_cat.find(il); it != proj_cat.end()) {
            cat = ggml_mul_mat(c, W(b + "attn_in_cat"), x);                          // [rows, nt]
            auto rows = [&](int64_t off, int64_t n) {
                return ggml_view_2d(c, cat, n, nt, cat->nb[1], (size_t) off * ggml_element_size(cat));
            };
            v_qa = rows(it->second.qa, G.q_lora);
            v_kv = rows(it->second.kv, KR + R);
            v_gate = rows(it->second.gate, H * VD);
            if (it->second.ik >= 0) v_ik = rows(it->second.ik, G.idx_dim);
        }
        auto contig = [&](ggml_tensor * v) { return ggml_is_contiguous(v) ? v : cont(c, v); };   // one token: as is
        if (v_ik) v_ik = contig(v_ik);
        ggml_tensor * qr = norm(c, v_qa ? contig(v_qa) : mm(c, b + "attn_q_a.weight", x),
                                b + "attn_q_a_norm.weight");
        ggml_tensor * q = ggml_reshape_3d(c, mm(c, b + "attn_q_b.weight", qr), qhead, H, nt);
        ggml_tensor * qn = ggml_view_3d(c, q, nope, H, nt, q->nb[1], q->nb[2], 0);
        ggml_tensor * qp = ggml_view_3d(c, q, R, H, nt, q->nb[1], q->nb[2], (size_t) nope * ggml_element_size(q));
        qp = rope(c, qp, in.pos, in.pos4, base);
        qp = ggml_permute(c, qp, 0, 2, 1, 3);                                       // [R, nt, H]
        qn = ggml_permute(c, qn, 0, 2, 1, 3);                                       // [nope, nt, H]
        ggml_tensor * wkb = ggml_reshape_3d(c, W(b + "attn_k_b.weight"), nope, KR, H);
        qn = ggml_mul_mat(c, wkb, qn);                                              // [KR, nt, H]
        ggml_tensor * Q = ggml_concat(c, qn, qp, 0);                                // [khead, nt, H]

        ggml_tensor * kvc = v_kv ? v_kv : mm(c, b + "attn_kv_a_mqa.weight", x);   // [KR + R, nt]
        ggml_tensor * lat = ggml_view_2d(c, kvc, KR, nt, kvc->nb[1], 0);
        ggml_tensor * kp = ggml_view_2d(c, kvc, R, nt, kvc->nb[1], (size_t) KR * ggml_element_size(kvc));
        lat = norm(c, cont(c, lat), b + "attn_kv_a_norm.weight");
        kp = rope(c, ggml_reshape_3d(c, cont(c, kp), R, 1, nt), in.pos, in.pos4, base);
        ggml_tensor * Knew = ggml_concat(c, lat, ggml_reshape_2d(c, kp, R, nt), 0);    // [khead, nt]
        ggml_tensor * cache = ggml_set_rows(c, kv[(size_t) il], Knew, swa ? in.kidx_swa : in.kidx);
        ggml_build_forward_expand(gf, cache);
        ggml_tensor * K = nullptr, * V = nullptr;
        if (cache->type == GGML_TYPE_Q8_0) {      // --kv-q8, the mask path: the rows 0..n_kv as F16 for the attention
            ggml_tensor * rows = ggml_get_rows_type(c, cache, in.kv_all, GGML_TYPE_F16);
            K = ggml_reshape_3d(c, rows, khead, n_kv, 1);
            V = ggml_view_3d(c, rows, KR, n_kv, 1, rows->nb[1], rows->nb[1] * n_kv, 0);
        } else {
            K = ggml_view_3d(c, cache, khead, n_kv, 1, cache->nb[1], cache->nb[1] * n_kv, 0);
            V = ggml_view_3d(c, cache, KR, n_kv, 1, cache->nb[1], cache->nb[1] * n_kv, 0);
        }

        ggml_tensor * mask = swa ? in.mask_swa : in.mask;
        if (!swa && has_indexer(il)) {
            // --gather-attn, a step of up to 8 tokens past top-k: attention over the picked rows only, each token its
            // own batch of n_sel rows, instead of every cache row under a mask (its cost then does not grow with the
            // context)
            static const bool gather_non_dfly = std::getenv("HY4_GATHER_NON_DFLY") && std::getenv("HY4_GATHER_NON_DFLY")[0] == '1';
            const bool gather = o.gather_attn && in.sh.index && (gather_non_dfly ? !dfly_layer(il) : dmask.empty());
            ggml_tensor * gidx = nullptr, * glive = nullptr;
            ggml_tensor * sel = indexer(c, gf, x, qr, il, base, in, v_ik, gather ? &gidx : nullptr, gather ? &glive : nullptr);
            if (gather) {
                // a prompt step goes in groups of 32 tokens, so the gathered rows (n_sel x 576 F16 a token) stay ~75 MB
                const int64_t NS = in.sh.n_sel, CH = 32;
                ggml_tensor * Qall = cont(c, ggml_permute(c, Q, 0, 2, 1, 3));                       // [khead, H, nt]
                ggml_tensor * mall = ggml_scale_bias(c, glive, 1e30f, -1e30f);                     // 0 live, -1e30 dead
                ggml_tensor * out = nullptr;
                for (int64_t t0 = 0; t0 < nt; t0 += CH) {
                    const int64_t n = std::min(CH, nt - t0);
                    ggml_tensor * gi = ggml_view_2d(c, gidx, NS, n, gidx->nb[1], (size_t) t0 * gidx->nb[1]);
                    ggml_tensor * rows = ggml_get_rows_type(c, cache, ggml_reshape_1d(c, cont(c, gi), NS * n), GGML_TYPE_F16);
                    ggml_tensor * Kg = ggml_reshape_4d(c, rows, khead, NS, 1, n);
                    ggml_tensor * Vg = ggml_view_4d(c, rows, KR, NS, 1, n, rows->nb[1], rows->nb[1] * NS, rows->nb[1] * NS, 0);
                    ggml_tensor * Qg = ggml_view_4d(c, Qall, khead, 1, H, n, Qall->nb[1], Qall->nb[1], Qall->nb[2], (size_t) t0 * Qall->nb[2]);
                    ggml_tensor * mg = ggml_view_2d(c, mall, NS, n, mall->nb[1], (size_t) t0 * mall->nb[1]);
                    mg = ggml_cast(c, ggml_reshape_4d(c, cont(c, mg), NS, 1, 1, n), GGML_TYPE_F16);
                    ggml_tensor * attn = ggml_flash_attn_ext(c, Qg, Kg, Vg, mg, 1.0f / sqrtf((float) qhead), 0.0f, 0.0f);
                    ggml_flash_attn_ext_add_sinks(attn, W(b + "attn_sinks.weight"));
                    ggml_prec_set_acc(attn, GGML_PREC_F32);
                    attn = ggml_reshape_3d(c, attn, KR, H, n);
                    out = out ? ggml_concat(c, out, attn, 2) : attn;
                }
                return attn_out(c, out, x, b, v_gate, H, VD, KR, nt);
            }
            if (sel) mask = sel;
        }
        if (in.dm_idx && dfly_layer(il)) {     // --dfly: the last rows' masks (the indexer's picks), kept for the drafter
            const int64_t k = in.dm_idx->ne[0];
            ggml_tensor * rows = ggml_view_2d(c, mask, n_kv, k, mask->nb[1], (size_t) (nt - k) * mask->nb[1]);
            ggml_tensor * dst = ggml_view_2d(c, dmask[il], n_kv, 8, dmask[il]->nb[1], 0);
            ggml_build_forward_expand(gf, ggml_set_rows(c, dst, rows, in.dm_idx));
        }
        ggml_tensor * attn = ggml_flash_attn_ext(c, Q, K, V, mask, 1.0f / sqrtf((float) qhead), 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(attn, W(b + "attn_sinks.weight"));
        ggml_prec_set_acc(attn, GGML_PREC_F32);
        return attn_out(c, attn, x, b, v_gate, H, VD, KR, nt);
    }

    /// The attention's output [KR, H, nt] (any 4-D layout with those elements in that order) -> v_b, gate, output, norm
    ggml_tensor * attn_out(ggml_context * c, ggml_tensor * attn, ggml_tensor * x, const std::string & b, ggml_tensor * v_gate,
                           int64_t H, int64_t VD, int64_t KR, int64_t nt) {
        ggml_tensor * A = ggml_reshape_3d(c, attn, KR, H, nt);
        ggml_tensor * wvb = ggml_reshape_3d(c, W(b + "attn_v_b.weight"), KR, VD, H);
        A = ggml_mul_mat(c, wvb, ggml_permute(c, A, 0, 2, 1, 3));                   // [VD, nt, H]
        A = ggml_reshape_2d(c, cont(c, ggml_permute(c, A, 0, 2, 1, 3)), H * VD, nt);
        if (v_gate && !ggml_is_contiguous(v_gate)) v_gate = ggml_cont(c, v_gate);
        A = ggml_mul(c, A, ggml_sigmoid(c, v_gate ? v_gate : mm(c, b + "attn_gate.weight", x)));
        ggml_tensor * y = mm(c, b + "attn_output.weight", A);
        return norm(c, y, b + "post_attention_norm.weight");
    }

    /// The routed experts: x [LAT, 1, nt], ids [USED, nt], wts [1, USED, nt] -> [1, LAT, nt]
    ggml_tensor * experts(ggml_context * c, ggml_tensor * routed, ggml_tensor * ids, ggml_tensor * wts, const std::string & b) const {
        if (exl3) {
            const int il = layer_of(b + "x");
            if (void * u = il < 0 ? nullptr : o.exl3_cache ? hy4x::exl3_user_cached(exl3, il) : hy4x::exl3_user(exl3, il)) {
                ggml_tensor * t = ggml_ext_moe(c, cont(c, routed), cont(c, ids), cont(c, wts), G.d_latent, hy4x::exl3_fn(), u);
                if (edev[(size_t) il] != dev[(size_t) il] && edev[(size_t) il] < ng()) pins.emplace_back(t, edev[(size_t) il]);
                return t;
            }
        }
        return experts_w(c, W(b + "ffn_gate_exps.weight"), W(b + "ffn_up_exps.weight"), W(b + "ffn_down_exps.weight"), routed, ids, wts, o.swiglu_clamp);
    }
    static ggml_tensor * experts_w(ggml_context * c, ggml_tensor * wg, ggml_tensor * wu, ggml_tensor * wd, ggml_tensor * routed,
                                   ggml_tensor * ids, ggml_tensor * wts, float clamp) {
        ggml_tensor * g = ggml_mul_mat_id(c, wg, routed, ids);
        ggml_tensor * u = ggml_mul_mat_id(c, wu, routed, ids);
        ggml_tensor * d = ggml_mul_mat_id(c, wd, clamp > 0 ? ggml_swiglu_clamp(c, g, u, clamp) : ggml_swiglu_split(c, g, u), ids);
        d = ggml_mul(c, d, wts);                                                    // [LAT, USED, nt]
        return ggml_sum_rows(c, cont(c, ggml_permute(c, d, 1, 0, 2, 3)));
    }

    // ---- --host-moe: the host side -------------------------------------------------------------------------------
    bool host_moe_start(int n_threads, std::string & err) {
        const int64_t LAT = G.d_latent, K = G.n_used, NT = 8;
        auto al = [](size_t v) { return (v + 255) & ~(size_t) 255; };
        const size_t ox = 0, oi = ox + al(LAT * NT * 4), ow = oi + al(K * NT * 4), oo = ow + al(K * NT * 4),
                     om = oo + al(LAT * NT * 4), os = om + 256, of = os + 256, total = of + 256;
        hm.mem = (uint8_t *) ggml_backend_cuda_alloc_mapped(total);
        if (!hm.mem) { err = "--host-moe: cannot allocate mapped pinned memory"; return false; }
        hm.bell = { (float *) (hm.mem + ox), (int32_t *) (hm.mem + oi), (float *) (hm.mem + ow), (float *) (hm.mem + oo),
                    (int32_t *) (hm.mem + om), (uint32_t *) (hm.mem + os), (uint32_t *) (hm.mem + of) };
        hm.n_threads = n_threads;
        if (o.pcie_share > 0) {
            // the staged experts take the types and shapes of the first layer kept in RAM; every RAM layer must match
            int64_t first = -1;
            for (int64_t l = G.n_dense; l < n_trunk; ++l) if (edev[(size_t) l] == ng()) { first = l; break; }
            if (first < 0) { err = "--pcie-share: no layer keeps its experts in RAM"; return false; }
            const std::string b = "blk." + std::to_string(first) + ".";
            ggml_tensor * tg = W(b + "ffn_gate_exps.weight"), * tu = W(b + "ffn_up_exps.weight"), * td = W(b + "ffn_down_exps.weight");
            for (int64_t l = first; l < n_trunk; ++l) {
                if (edev[(size_t) l] != ng()) continue;
                const std::string bl = "blk." + std::to_string(l) + ".";
                if (W(bl + "ffn_gate_exps.weight")->type != tg->type || W(bl + "ffn_up_exps.weight")->type != tu->type ||
                    W(bl + "ffn_down_exps.weight")->type != td->type) { err = "--pcie-share: the RAM layers' expert types differ"; return false; }
            }
            hm.gbe = ggml_backend_cuda_init(o.gpus[0]);
            ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
            hm.gwc = ggml_init(ip);
            const int64_t N = o.pcie_share;
            hm.sg = ggml_new_tensor_3d(hm.gwc, tg->type, tg->ne[0], tg->ne[1], N);
            hm.su = ggml_new_tensor_3d(hm.gwc, tu->type, tu->ne[0], tu->ne[1], N);
            hm.sd = ggml_new_tensor_3d(hm.gwc, td->type, td->ne[0], td->ne[1], N);
            hm.gwb = ggml_backend_alloc_ctx_tensors(hm.gwc, hm.gbe);
            if (!hm.gwb) { err = "--pcie-share: no room on card 0 for the staged experts"; return false; }
            hm.cids.resize((size_t) (K * NT)); hm.cw.resize((size_t) (K * NT)); hm.cout.resize((size_t) (LAT * NT));
            hm.gids.resize((size_t) (K * NT)); hm.gw.resize((size_t) (K * NT)); hm.gout.resize((size_t) (LAT * NT));
            hm.gth = std::thread([this] { pcie_loop(); });
            if (o.verbose) std::fprintf(stderr, "hy4: --pcie-share %d: %.1f MiB of staged experts on card %d\n", o.pcie_share,
                                        ggml_backend_buffer_get_size(hm.gwb) / 1048576.0, o.gpus[0]);
        }
        ggml_threadpool_params tp = ggml_threadpool_params_default(n_threads);
        hm.pool = ggml_threadpool_new(&tp);
        hm.th = std::thread([this] { host_moe_loop(); });
        return true;
    }

    void host_moe_stop() {
        if (!hm.mem) return;
        if (std::getenv("HY4_HM_STATS") && hm.calls)
            std::fprintf(stderr, "hy4: host-moe: %llu calls, %.1f us of expert compute each\n", (unsigned long long) hm.calls, hm.us / hm.calls);
        hm.stop = true;
        { std::lock_guard<std::mutex> l(hm.mu); }
        hm.cv.notify_all();
        if (hm.th.joinable()) hm.th.join();
        if (hm.gth.joinable()) { hm.gstate = -1; hm.gth.join(); }
        if (std::getenv("HY4_HM_STATS") && hm.gcalls)
            std::fprintf(stderr, "hy4: pcie-share: %llu calls, %.1f experts and %.1f us each\n", (unsigned long long) hm.gcalls,
                         (double) hm.gexperts / hm.gcalls, hm.gus / hm.gcalls);
        for (auto & [k, g] : hm.ggraphs) { if (g.ga) ggml_gallocr_free(g.ga); ggml_free(g.c); }
        if (hm.gwb) ggml_backend_buffer_free(hm.gwb);
        if (hm.gwc) ggml_free(hm.gwc);
        if (hm.gbe) ggml_backend_free(hm.gbe);
        for (auto & [k, g] : hm.graphs) ggml_free(g.c);
        if (hm.pool) ggml_threadpool_free(hm.pool);
        ggml_backend_cuda_free_mapped(hm.mem);
        hm.mem = nullptr;
    }

    HostMoe::G & host_moe_graph(int layer, int nt) {
        auto it = hm.graphs.find({ layer, nt });
        if (it != hm.graphs.end()) return it->second;
        const int64_t LAT = G.d_latent, K = G.n_used, FF = G.d_expert;
        const size_t mem = ggml_graph_overhead() + 64 * ggml_tensor_overhead() +
                           (size_t) nt * (size_t) K * (size_t) (4 * FF + 4 * LAT) * 4 * 2 + (1 << 20);
        HostMoe::G g;
        ggml_init_params ip = { mem, nullptr, false };
        g.c = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_3d(g.c, GGML_TYPE_F32, LAT, 1, nt);
        ggml_tensor * ids = ggml_new_tensor_2d(g.c, GGML_TYPE_I32, K, nt);
        ggml_tensor * w = ggml_new_tensor_3d(g.c, GGML_TYPE_F32, 1, K, nt);
        ggml_tensor * out = ggml_new_tensor_2d(g.c, GGML_TYPE_F32, LAT, nt);
        x->data = hm.bell.x; ids->data = hm.bell.ids; w->data = hm.bell.w; out->data = hm.bell.out;
        if (hm.gbe) { ids->data = hm.cids.data(); w->data = hm.cw.data(); out->data = hm.cout.data(); }
        const std::string b = "blk." + std::to_string(layer) + ".";
        ggml_tensor * s = experts(g.c, x, ids, w, b);
        ggml_tensor * y = ggml_cpy(g.c, ggml_reshape_2d(g.c, s, LAT, nt), out);
        g.gf = ggml_new_graph(g.c);
        ggml_build_forward_expand(g.gf, y);
        g.plan = ggml_graph_plan(g.gf, hm.n_threads, hm.pool);
        g.work.resize(g.plan.work_size + 64);
        g.plan.work_data = g.work.data();
        return hm.graphs.emplace(std::make_pair(layer, nt), std::move(g)).first->second;
    }

    /// --pcie-share: picks up to N of the step's experts (the last ones in order of first appearance) for card 0, writes
    /// the CPU's ids / weights with those slots weighted 0 (their id swapped for another of the same token's, so the CPU
    /// reads nothing more), card 0's ids as slot numbers (its other slots point at slot 0 with weight 0), and posts the job.
    bool pcie_split(int layer, int nt) {
        const int K = (int) G.n_used, N = o.pcie_share;
        const int32_t * ids = hm.bell.ids;
        const float * w = hm.bell.w;
        std::vector<int> uniq;
        for (int i = 0; i < K * nt; ++i)
            if (std::find(uniq.begin(), uniq.end(), ids[i]) == uniq.end()) uniq.push_back(ids[i]);
        const int ng_ = std::min<int>(N, (int) uniq.size() - 1);       // the CPU keeps at least one expert
        if (ng_ <= 0) {
            std::memcpy(hm.cids.data(), ids, (size_t) (K * nt) * 4);
            std::memcpy(hm.cw.data(), w, (size_t) (K * nt) * 4);
            return false;
        }
        hm.gjob.clear();
        std::map<int, int> slot;
        for (int j = 0; j < ng_; ++j) { const int e = uniq[uniq.size() - 1 - (size_t) j]; slot[e] = j; hm.gjob.emplace_back(e, j); }
        for (int t = 0; t < nt; ++t) {
            int keep = -1;                                              // a CPU id of this token for the swapped slots
            for (int k = 0; k < K; ++k) if (!slot.count(ids[t * K + k])) { keep = ids[t * K + k]; break; }
            for (int k = 0; k < K; ++k) {
                const int i = t * K + k, e = ids[i];
                auto it = slot.find(e);
                if (it != slot.end()) {
                    hm.cids[(size_t) i] = keep >= 0 ? keep : e; hm.cw[(size_t) i] = 0.0f;
                    hm.gids[(size_t) i] = it->second;           hm.gw[(size_t) i] = w[i];
                } else {
                    hm.cids[(size_t) i] = e;                    hm.cw[(size_t) i] = w[i];
                    hm.gids[(size_t) i] = 0;                    hm.gw[(size_t) i] = 0.0f;
                }
            }
        }
        hm.glayer = layer; hm.gnt = nt;
        hm.gstate.store(1, std::memory_order_release);
        return true;
    }

    HostMoe::GG & pcie_graph(int nt) {
        auto it = hm.ggraphs.find(nt);
        if (it != hm.ggraphs.end()) return it->second;
        const int64_t LAT = G.d_latent, K = G.n_used;
        HostMoe::GG g;
        ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        g.c = ggml_init(ip);
        g.x = ggml_new_tensor_3d(g.c, GGML_TYPE_F32, LAT, 1, nt);   ggml_set_input(g.x);
        g.ids = ggml_new_tensor_2d(g.c, GGML_TYPE_I32, K, nt);      ggml_set_input(g.ids);
        g.w = ggml_new_tensor_3d(g.c, GGML_TYPE_F32, 1, K, nt);     ggml_set_input(g.w);
        ggml_tensor * s = experts_w(g.c, hm.sg, hm.su, hm.sd, g.x, g.ids, g.w, o.swiglu_clamp);
        g.out = ggml_cont(g.c, ggml_reshape_2d(g.c, s, LAT, nt));
        ggml_set_output(g.out);
        g.gf = ggml_new_graph(g.c);
        ggml_build_forward_expand(g.gf, g.out);
        g.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(hm.gbe));
        ggml_gallocr_alloc_graph(g.ga, g.gf);
        return hm.ggraphs.emplace(nt, g).first->second;
    }

    /// card 0's side: stage the job's experts from the mapped file, compute them, leave the sum in gout
    void pcie_loop() {
        for (;;) {
            int st;
            while ((st = hm.gstate.load(std::memory_order_acquire)) != 1) {
                if (st < 0 || hm.stop) return;
                __builtin_ia32_pause();
            }
            const auto t0 = std::chrono::steady_clock::now();
            const std::string b = "blk." + std::to_string(hm.glayer) + ".";
            ggml_tensor * src[3] = { W(b + "ffn_gate_exps.weight"), W(b + "ffn_up_exps.weight"), W(b + "ffn_down_exps.weight") };
            ggml_tensor * dst[3] = { hm.sg, hm.su, hm.sd };
            for (auto & [e, sl] : hm.gjob)
                for (int m = 0; m < 3; ++m)
                    ggml_backend_tensor_set(dst[m], (const uint8_t *) src[m]->data + (size_t) e * src[m]->nb[2],
                                            (size_t) sl * dst[m]->nb[2], dst[m]->nb[2]);
            const int nt = hm.gnt;
            HostMoe::GG & g = pcie_graph(nt);
            const int64_t K = G.n_used, LAT = G.d_latent;
            ggml_backend_tensor_set(g.x, hm.bell.x, 0, (size_t) (LAT * nt) * 4);
            ggml_backend_tensor_set(g.ids, hm.gids.data(), 0, (size_t) (K * nt) * 4);
            ggml_backend_tensor_set(g.w, hm.gw.data(), 0, (size_t) (K * nt) * 4);
            ggml_backend_graph_compute(hm.gbe, g.gf);
            ggml_backend_tensor_get(g.out, hm.gout.data(), 0, (size_t) (LAT * nt) * 4);
            hm.gcalls++; hm.gexperts += hm.gjob.size();
            hm.gus += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            hm.gstate.store(2, std::memory_order_release);
        }
    }

    void host_moe_loop() {
        volatile uint32_t * seq = hm.bell.seq;
        volatile uint32_t * flag = hm.bell.flag;
        volatile int32_t * meta = hm.bell.meta;
        uint32_t served = *seq;
        while (!hm.stop) {
            if (!hm.active) {
                std::unique_lock<std::mutex> l(hm.mu);
                hm.cv.wait_for(l, std::chrono::milliseconds(50), [&] { return hm.active.load() || hm.stop.load(); });
                continue;
            }
            const uint32_t s = *seq;
            if (s == served) { __builtin_ia32_pause(); continue; }
            std::atomic_thread_fence(std::memory_order_acquire);
            HostMoe::G & g = host_moe_graph(meta[0], meta[1]);
            const auto t0 = std::chrono::steady_clock::now();
            const bool split = hm.gbe && pcie_split(meta[0], meta[1]);
            ggml_graph_compute(g.gf, &g.plan);
            if (hm.gbe) {
                const int64_t n = (int64_t) G.d_latent * meta[1];
                if (split) {
                    while (hm.gstate.load(std::memory_order_acquire) != 2) __builtin_ia32_pause();
                    for (int64_t i = 0; i < n; ++i) hm.bell.out[i] = hm.cout[(size_t) i] + hm.gout[(size_t) i];
                    hm.gstate = 0;
                } else {
                    std::memcpy(hm.bell.out, hm.cout.data(), (size_t) n * 4);
                }
            }
            hm.calls++;
            hm.us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *flag = s;
            served = s;
        }
    }

    ggml_tensor * ffn(ggml_context * c, ggml_cgraph * gf, ggml_tensor * x, int64_t il, int64_t nt) {
        const std::string b = "blk." + std::to_string(il) + ".";
        if (il < G.n_dense) {
            ggml_tensor * g = mm(c, b + "ffn_gate.weight", x), * u = mm(c, b + "ffn_up.weight", x);
            return mm(c, b + "ffn_down.weight", ggml_swiglu_split(c, g, u));
        }
        const int64_t NE = G.n_expert, USED = G.n_used, LAT = G.d_latent;
        ggml_tensor * logits = ggml_mul_mat(c, W(b + "ffn_gate_inp.weight"), x);   // [NE, nt]
        // the routing in llama.cpp's build_moe_ffn order (sigmoid, reshape, bias, argsort/view, get_rows, then
        // reshape, sum_rows, clamp, div, reshape, scale) and expanded here, before the experts, so its nodes stay
        // together: ggml-cuda then runs it as one fused top-k MoE kernel
        ggml_tensor * probs = ggml_sigmoid(c, logits);
        ggml_tensor * probs3 = ggml_reshape_3d(c, probs, 1, NE, nt);
        ggml_tensor * sel = ggml_add(c, probs, W(b + "exp_probs_b.bias"));
        ggml_tensor * ids = ggml_argsort_top_k(c, sel, (int) USED);                // [USED, nt]
        if (route_stats) { ggml_set_output(ids); route_ids.emplace_back(il, ids); }
        ggml_tensor * wts = ggml_get_rows(c, probs3, ids);
        ggml_tensor * w2 = ggml_reshape_2d(c, wts, USED, nt);
        ggml_tensor * wsum = ggml_clamp(c, ggml_sum_rows(c, w2), 6.103515625e-5f, INFINITY);
        wts = ggml_reshape_3d(c, ggml_div(c, w2, wsum), 1, USED, nt);
        wts = ggml_scale(c, wts, (float) G.weights_scale);
        ggml_build_forward_expand(gf, wts);
        // --fused-proj: one product for routed_down and the shared expert's gate / up, then views of its rows
        ggml_tensor * f_rd = nullptr, * f_sg = nullptr, * f_su = nullptr;
        if (auto it = ffn_cat.find(il); it != ffn_cat.end()) {
            ggml_tensor * fc = ggml_mul_mat(c, W(b + "ffn_in_cat"), x);
            auto rows = [&](int64_t off, int64_t n) {
                return cont(c, ggml_view_2d(c, fc, n, nt, fc->nb[1], (size_t) off * ggml_element_size(fc)));
            };
            f_rd = rows(it->second.rd, LAT);
            f_sg = rows(it->second.sg, G.d_expert);
            f_su = rows(it->second.su, G.d_expert);
        }
        ggml_tensor * routed = f_rd ? f_rd : mm(c, b + "ffn_routed_down.weight", x);  // [LAT, nt]
        auto shexp = [&]() {                    // the shared expert reads only x: nothing here comes from the experts
            ggml_tensor * sg = f_sg ? f_sg : mm(c, b + "ffn_gate_shexp.weight", x);
            ggml_tensor * su = f_su ? f_su : mm(c, b + "ffn_up_shexp.weight", x);
            return mm(c, b + "ffn_down_shexp.weight", ggml_swiglu_split(c, sg, su));
        };
        if (host_moe_layer(il, nt)) {
            // --host-moe, two ends: ring the bell as early as the expert input is ready, and wait for the answer only
            // after the card's own independent work - the shared expert - is issued. As one op the wait stopped the
            // stream there and the two never overlapped (docs/hy4/SPEED_WORK.md, "The decode pipeline").
            ggml_tensor * pub_x = cont(c, routed);
            ggml_tensor * ticket = ggml_host_moe_publish(c, pub_x, cont(c, ids), cont(c, ggml_reshape_2d(c, wts, USED, nt)),
                                                         &hm.bell, (int32_t) il);
            ggml_tensor * sh = shexp();
            ggml_tensor * summed = ggml_host_moe(c, ticket, pub_x, &hm.bell);
            ggml_tensor * moe = mm(c, b + "ffn_routed_up.weight", ggml_reshape_2d(c, summed, LAT, nt));
            return ggml_add(c, moe, sh);
        }
        routed = ggml_reshape_3d(c, routed, LAT, 1, nt);
        ggml_tensor * summed = experts(c, routed, ids, wts, b);          // [1, LAT, nt]
        ggml_tensor * moe = mm(c, b + "ffn_routed_up.weight", ggml_reshape_2d(c, summed, LAT, nt));
        return ggml_add(c, moe, shexp());
    }

    /// PR #32517's graph_mtp: the next token's embedding and the trunk's state before it -> eh_proj -> an ordinary
    /// sparse layer with a plain residual -> shared_head_norm. `emb` and `hs` are [D, nt].
    ggml_tensor * mtp_layer(ggml_context * c, ggml_cgraph * gf, ggml_tensor * emb, ggml_tensor * hs, int64_t nt,
                            const Inputs & in, bool cache_only = false) {
        const int64_t il = n_trunk;
        const std::string b = "blk." + std::to_string(il) + ".";
        ggml_tensor * cur = ggml_concat(c, norm(c, emb, b + "nextn.enorm.weight"), norm(c, hs, b + "nextn.hnorm.weight"), 0);
        cur = ggml_mul_mat(c, W(b + "nextn.eh_proj.weight"), cur);
        ggml_tensor * res = cur;
        cur = attention(c, gf, norm(c, cur, b + "attn_norm.weight"), il, nt, in);   // expands the cache writes
        if (cache_only) return nullptr;      // the trunk's step: only the block's caches are wanted, not its output
        cur = ggml_add(c, cur, res);
        res = cur;
        cur = norm(c, ffn(c, gf, norm(c, cur, b + "ffn_norm.weight"), il, nt), b + "post_ffw_norm.weight");
        cur = ggml_add(c, cur, res);
        return norm(c, cur, b + "nextn.shared_head_norm.weight");
    }

    /// The draft: the MTP block alone on (state before, token) at the next position -> logits [V, 1].
    ggml_cgraph * build_draft(ggml_context * c, const Shape & sh, Inputs & in) {
        ggml_cgraph * gf = ggml_new_graph_custom(c, GRAPH_NODES, false);
        make_inputs(c, sh, in);
        ggml_tensor * emb = ggml_get_rows(c, W("token_embd.weight"), in.tok);
        ggml_tensor * hm = mtp_layer(c, gf, emb, in.hprev, sh.nt, in);
        ggml_set_output(hm);
        in.h = hm;              // a chained draft feeds the block's own state back in
        ggml_tensor * y = ggml_mul_mat(c, W("output.weight"), hm);
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);
        in.logits = y;
        return gf;
    }

    /// --dfly: DFly2 (AngelSpec's Hy4 drafter) on the block [token at n_past, mask x n]. Slot 0 takes the target's MTP-style
    /// fusion of its embedding and the trunk's final state before it; each of the 5 layers is pre-norm gated MLA with a
    /// learnable sink and a post-projection norm, then a SwiGLU FFN. Layer i reads trunk layer dfly_tl[i]'s cache: the
    /// context rows the trunk's indexer picked for the last token (its saved mask row) and the block's own rows, which
    /// it writes at n_past.. (the check that follows writes those rows again). The block attends both ways. Then the
    /// final norm, and per slot the hidden correction with the previous token's embedding and the trunk's head: the
    /// guesses one after another (greedy), each feeding the next slot's correction.
    ggml_cgraph * build_dfly(ggml_context * c, const Shape & sh, Inputs & in) {
        ggml_cgraph * gf = ggml_new_graph_custom(c, GRAPH_NODES, false);
        const int64_t nt = sh.nt, D = G.n_embd, first = sh.first;
        const int64_t KR = G.kv_lora, R = G.d_rope, H = 32, qhead = 256, nope = qhead - R, VD = 256;
        const float base = (float) G.rope_base;
        const int64_t n_kv = sh.n_kv;
        in.sh = sh;
        in.hprev = input(c, GGML_TYPE_F32, D, 1, "inp_hprev");
        in.tok = input(c, GGML_TYPE_I32, nt, 1, "inp_tok");
        in.pos = input(c, GGML_TYPE_I32, nt, 1, "inp_pos");
        in.kidx = input(c, GGML_TYPE_I64, nt, 1, "inp_kidx");
        if (o.kv_q8) in.kv_all = input(c, GGML_TYPE_I32, n_kv, 1, "inp_kv_all");
        const int64_t col = (first - 1) % 8;
        const bool picks = dm_pos[col] == first - 1;
        dfly_picks = picks;
        in.dtail = input(c, GGML_TYPE_F32, picks ? n_kv - first : n_kv, 1, "inp_dtail");
        ggml_tensor * emb = ggml_get_rows(c, W("token_embd.weight"), in.tok);           // [D, nt]
        ggml_tensor * e0 = ggml_view_2d(c, emb, D, 1, emb->nb[1], 0);
        ggml_tensor * f = ggml_concat(c, norm(c, cont(c, e0), "dfly.fuse.enorm.weight"), norm(c, in.hprev, "dfly.fuse.hnorm.weight"), 0);
        ggml_tensor * fused = ggml_mul_mat(c, W("dfly.fuse.eh_proj.weight"), f);
        ggml_tensor * h = ggml_add(c, emb, ggml_pad(c, ggml_mul(c, fused, W("dfly.fuse.gate.weight")), 0, nt - 1, 0, 0));
        if (W("dfly.fuse.gate1.weight") && nt > 1)
            h = ggml_add(c, h, ggml_pad(c, ggml_pad(c, ggml_mul(c, fused, W("dfly.fuse.gate1.weight")), 0, 0, 1, 0), 0, nt - 2, 0, 0));
        if (W("dfly.fuse.gate2.weight") && nt > 2)
            h = ggml_add(c, h, ggml_pad(c, ggml_pad(c, ggml_mul(c, fused, W("dfly.fuse.gate2.weight")), 0, 0, 2, 0), 0, nt - 3, 0, 0));
        for (size_t i = 0; i < dfly_tl.size(); ++i) {
            const int64_t T = dfly_tl[i];
            const std::string b = "dfly." + std::to_string(i) + ".";
            ggml_tensor * x = norm(c, h, b + "attn_norm.weight");
            ggml_tensor * qr = norm(c, mm(c, b + "attn_q_a.weight", x), b + "attn_q_a_norm.weight");
            ggml_tensor * q = ggml_reshape_3d(c, mm(c, b + "attn_q_b.weight", qr), qhead, H, nt);
            ggml_tensor * qn = ggml_view_3d(c, q, nope, H, nt, q->nb[1], q->nb[2], 0);
            ggml_tensor * qp = ggml_view_3d(c, q, R, H, nt, q->nb[1], q->nb[2], (size_t) nope * ggml_element_size(q));
            qp = ggml_permute(c, rope(c, qp, in.pos, nullptr, base), 0, 2, 1, 3);       // [R, nt, H]
            qn = ggml_mul_mat(c, ggml_reshape_3d(c, W(b + "attn_k_b.weight"), nope, KR, H), ggml_permute(c, qn, 0, 2, 1, 3));
            ggml_tensor * Q = ggml_concat(c, qn, qp, 0);                                 // [KR + R, nt, H]
            ggml_tensor * kvc = mm(c, b + "attn_kv_a_mqa.weight", x);
            ggml_tensor * lat = norm(c, cont(c, ggml_view_2d(c, kvc, KR, nt, kvc->nb[1], 0)), b + "attn_kv_a_norm.weight");
            ggml_tensor * kp = cont(c, ggml_view_2d(c, kvc, R, nt, kvc->nb[1], (size_t) KR * ggml_element_size(kvc)));
            kp = rope(c, ggml_reshape_3d(c, kp, R, 1, nt), in.pos, nullptr, base);
            ggml_tensor * cache = ggml_set_rows(c, kv[(size_t) T], ggml_concat(c, lat, ggml_reshape_2d(c, kp, R, nt), 0), in.kidx);
            ggml_build_forward_expand(gf, cache);
            ggml_tensor * K = nullptr, * V = nullptr;
            if (cache->type == GGML_TYPE_Q8_0) {   // --kv-q8: the rows 0..n_kv as F16, as the trunk's mask path does
                ggml_tensor * rows = ggml_get_rows_type(c, cache, in.kv_all, GGML_TYPE_F16);
                K = ggml_reshape_3d(c, rows, KR + R, n_kv, 1);
                V = ggml_view_3d(c, rows, KR, n_kv, 1, rows->nb[1], rows->nb[1] * n_kv, 0);
            } else {
                K = ggml_view_3d(c, cache, KR + R, n_kv, 1, cache->nb[1], cache->nb[1] * n_kv, 0);
                V = ggml_view_3d(c, cache, KR, n_kv, 1, cache->nb[1], cache->nb[1] * n_kv, 0);
            }
            // the context: the trunk's mask row for first - 1 (0 / -inf per row), then the block (0) and what is past
            // it (-inf); without a saved row (a restored session) the host's row sees every context position
            ggml_tensor * mrow = in.dtail;
            if (picks) mrow = ggml_concat(c, ggml_cast(c, ggml_view_1d(c, dmask[T], first, (size_t) col * dmask[T]->nb[1]), GGML_TYPE_F32), in.dtail, 0);
            ggml_tensor * m = ggml_cast(c, ggml_repeat_4d(c, ggml_reshape_2d(c, mrow, n_kv, 1), n_kv, nt, 1, 1), GGML_TYPE_F16);
            ggml_tensor * attn = ggml_flash_attn_ext(c, Q, K, V, m, 1.0f / sqrtf((float) qhead), 0.0f, 0.0f);
            ggml_flash_attn_ext_add_sinks(attn, W(b + "attn_sinks.weight"));
            ggml_prec_set_acc(attn, GGML_PREC_F32);
            ggml_tensor * A = ggml_reshape_3d(c, attn, KR, H, nt);
            A = ggml_mul_mat(c, ggml_reshape_3d(c, W(b + "attn_v_b.weight"), KR, VD, H), ggml_permute(c, A, 0, 2, 1, 3));
            A = ggml_reshape_2d(c, cont(c, ggml_permute(c, A, 0, 2, 1, 3)), H * VD, nt);
            A = ggml_mul(c, A, ggml_sigmoid(c, mm(c, b + "attn_gate.weight", x)));
            h = ggml_add(c, h, norm(c, mm(c, b + "attn_output.weight", A), b + "post_proj_norm.weight"));
            ggml_tensor * x2 = norm(c, h, b + "ffn_norm.weight");
            ggml_tensor * g = mm(c, b + "ffn_gate.weight", x2), * u = mm(c, b + "ffn_up.weight", x2);
            h = ggml_add(c, h, mm(c, b + "ffn_down.weight", ggml_swiglu_split(c, g, u)));
        }
        ggml_tensor * hf = norm(c, h, "dfly.final_norm.weight");
        ggml_tensor * prev = cont(c, e0);
        const bool is_lcorr = W("dfly.lcorr.out.weight") != nullptr;
        // DFly2.1 uses sample_from_anchor=true (slots 0..nt-2); DFly2 uses slots 1..nt-1.
        const int64_t slot_off = is_lcorr ? 0 : 1;
        for (int64_t step = 0; step < nt - 1; ++step) {
            const int64_t j = step + slot_off;
            ggml_tensor * hj = cont(c, ggml_view_2d(c, hf, D, 1, hf->nb[1], (size_t) j * hf->nb[1]));
            ggml_tensor * logits = nullptr;
            if (is_lcorr) {
                // DFly2.1 logit_correction: low-rank delta added to output logits with per-slot scale.
                ggml_tensor * ci = ggml_concat(c, norm(c, hj, "dfly.lcorr.hidden_norm.weight"), norm(c, prev, "dfly.lcorr.embed_norm.weight"), 0);
                ggml_tensor * cg = ggml_mul_mat(c, W("dfly.lcorr.gate.weight"), ci), * cu = ggml_mul_mat(c, W("dfly.lcorr.up.weight"), ci);
                ggml_tensor * cd = ggml_mul_mat(c, W("dfly.lcorr.down.weight"), ggml_swiglu_split(c, cg, cu));
                ggml_tensor * cl = ggml_mul_mat(c, W("dfly.lcorr.out.weight"), cd);
                ggml_tensor * ss = W("dfly.lcorr.slot_scale.weight");
                ggml_tensor * sc = ggml_cast(c, ggml_view_1d(c, ss, 1, (size_t) std::min<int64_t>(step, ss->ne[0] - 1) * ggml_element_size(ss)), GGML_TYPE_F32);
                logits = ggml_add(c, ggml_mul_mat(c, W("output.weight"), hj), ggml_mul(c, cl, sc));
            } else {
                ggml_tensor * ci = ggml_concat(c, norm(c, hj, "dfly.corr.hidden_norm.weight"), norm(c, prev, "dfly.corr.embed_norm.weight"), 0);
                ggml_tensor * cg = ggml_mul_mat(c, W("dfly.corr.gate.weight"), ci), * cu = ggml_mul_mat(c, W("dfly.corr.up.weight"), ci);
                hj = ggml_add(c, hj, ggml_mul_mat(c, W("dfly.corr.down.weight"), ggml_swiglu_split(c, cg, cu)));
                logits = ggml_mul_mat(c, W("output.weight"), hj);
            }
            ggml_tensor * id = ggml_argmax(c, logits);   // [1] I32
            ggml_set_output(id);
            ggml_build_forward_expand(gf, id);
            in.idv.push_back(id);
            if (step + 1 < nt - 1) prev = ggml_get_rows(c, W("token_embd.weight"), id);
        }
        return gf;
    }

    ggml_cgraph * build(ggml_context * c, const Shape & sh, Inputs & in, bool all_logits = false) {
        const int64_t D = G.n_embd, HC = G.hc, nt = sh.nt;
        const float eps = (float) G.rms_eps;
        ggml_cgraph * gf = ggml_new_graph_custom(c, GRAPH_NODES, false);
        make_inputs(c, sh, in);
        return build_trunk(c, gf, sh, in, all_logits, D, HC, nt, eps);
    }

    void make_inputs(ggml_context * c, const Shape & sh, Inputs & in) {
        const int64_t nt = sh.nt, kp = G.idx_kpool;
        in.sh = sh;
        if (n_alloc > n_trunk || dmodel) in.hprev = input(c, GGML_TYPE_F32, G.n_embd, 1, "inp_hprev");
        if (sh.mrope) {
            in.pos4 = input(c, GGML_TYPE_I32, 4 * nt, 1, "inp_pos4");
            if (sh.n_new > 0) in.new_pos4 = input(c, GGML_TYPE_I32, 4 * sh.n_new, 1, "inp_new_pos4");
        }
        if (sh.img) {
            in.emb_over = input(c, GGML_TYPE_F32, G.n_embd, nt, "inp_emb_over");
            in.emb_sel = input(c, GGML_TYPE_F32, 1, nt, "inp_emb_sel");
            in.eng_valid = input(c, GGML_TYPE_F32, 1, 1, "inp_eng_valid", nt);
        }
        in.tok = input(c, GGML_TYPE_I32, nt, 1, "inp_tok");
        in.pos = input(c, GGML_TYPE_I32, nt, 1, "inp_pos");
        in.kidx = input(c, GGML_TYPE_I64, nt, 1, "inp_kidx");
        in.kidx_swa = input(c, GGML_TYPE_I64, nt, 1, "inp_kidx_swa");
        in.kidx_tok = input(c, GGML_TYPE_I64, nt, 1, "inp_kidx_tok");
        in.mask = input(c, GGML_TYPE_F16, sh.n_kv, nt, "inp_mask");
        if (o.kv_q8) in.kv_all = input(c, GGML_TYPE_I32, sh.n_kv, 1, "inp_kv_all");
        in.mask_swa = input(c, GGML_TYPE_F16, r_swa, nt, "inp_mask_swa");
        if (!dmask.empty()) in.dm_idx = input(c, GGML_TYPE_I64, std::min<int64_t>(nt, 8), 1, "inp_dm_idx");
        if (sh.n_new > 0) {
            in.new_cells = input(c, GGML_TYPE_I32, kp * sh.n_new, 1, "inp_new_cells");
            in.new_rep = input(c, GGML_TYPE_I64, sh.n_new, 1, "inp_new_rep");
            in.new_pos = input(c, GGML_TYPE_I32, sh.n_new, 1, "inp_new_pos");
        }
        if (sh.index) {
            in.pool_mask = input(c, GGML_TYPE_F32, sh.n_pool, nt, "inp_pool_mask");
            in.pool_idx = input(c, GGML_TYPE_I32, kp, sh.n_pool, "inp_pool_idx");
            in.tail = input(c, GGML_TYPE_I32, kp, nt, "inp_tail");
            in.live = input(c, GGML_TYPE_F32, sh.n_sel, nt, "inp_live");
            in.dump = input(c, GGML_TYPE_F32, sh.n_sel, 1, "inp_dump");
            in.mask_base = input(c, GGML_TYPE_F32, 1, sh.n_kv + sh.n_sel, "inp_mask_base", nt);
            in.zeros = input(c, GGML_TYPE_F32, 1, sh.n_sel, "inp_zeros", nt);
        }
        in.eng.clear();
        for (size_t e = 0; e < L.modules.size(); ++e) {
            ggml_tensor * t = ggml_new_tensor_3d(c, GGML_TYPE_F32, L.dim, L.heads * (L.n_gram - 1), nt);
            ggml_set_input(t);
            ggml_set_name(t, ("inp_engram-" + std::to_string(e)).c_str());
            in.eng.push_back(t);
        }
    }

    ggml_cgraph * build_trunk(ggml_context * c, ggml_cgraph * gf, const Shape & sh, Inputs & in, bool all_logits,
                              int64_t D, int64_t HC, int64_t nt, float eps) {
        (void) sh;
        route_ids.clear();
        ggml_tensor * emb = ggml_get_rows(c, W("token_embd.weight"), in.tok);        // [D, nt]
        if (in.emb_over) emb = ggml_add(c, emb, ggml_mul(c, ggml_sub(c, in.emb_over, emb), in.emb_sel));   // image rows
        ggml_tensor * x = ggml_repeat_4d(c, ggml_reshape_3d(c, emb, D, 1, nt), D, HC, nt, 1);
        for (int64_t il = 0; il < n_trunk; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            for (size_t e = 0; e < L.modules.size(); ++e)
                if (L.modules[e].layer == il) x = engram(c, x, in.eng[e], b, nt, in.eng_valid);
            ggml_tensor * post = nullptr;
            ggml_tensor * cur = hc_pre(c, x, b + "hc_attn", nt, &post);
            cur = norm(c, cur, b + "attn_norm.weight");
            cur = attention(c, gf, cur, il, nt, in);
            x = hc_post(c, cur, x, post, nt);
            cur = hc_pre(c, x, b + "hc_ffn", nt, &post);
            cur = norm(c, cur, b + "ffn_norm.weight");
            cur = ffn(c, gf, cur, il, nt);
            cur = norm(c, cur, b + "post_ffw_norm.weight");
            x = hc_post(c, cur, x, post, nt);
        }
        // iHC head, output norm, vocabulary projection: the last token only, or every token
        const bool mtp = n_alloc > n_trunk;
        const bool need_h = mtp || dmodel != nullptr;
        const int64_t no = all_logits || need_h ? nt : 1;
        ggml_tensor * xl = no == nt ? x : cont(c, ggml_view_3d(c, x, D, HC, 1, x->nb[1], x->nb[2],
                                                                    (size_t) (nt - 1) * x->nb[2]));
        ggml_tensor * flat = ggml_reshape_2d(c, xl, HC * D, no);
        ggml_tensor * mixes = hc_mix(c, W("output_hc_fn.weight"), ggml_rms_norm(c, flat, eps), no);   // [HC, no]
        ggml_tensor * gates = ggml_sigmoid(c, ggml_scale_bias(c, ggml_add(c, ggml_mul(c, mixes, W("output_hc_scale.weight")),
                                                                         W("output_hc_base.weight")), 1.0f, eps));
        ggml_tensor * prod = ggml_mul(c, xl, ggml_reshape_3d(c, gates, 1, HC, no));
        ggml_tensor * red = ggml_reshape_2d(c, ggml_sum_rows(c, cont(c, ggml_permute(c, prod, 1, 0, 2, 3))), D, no);
        ggml_tensor * hn = norm(c, red, "output_norm.weight");                     // [D, no]
        ggml_tensor * hl = hn;
        if (no == nt && !all_logits) hl = cont(c, ggml_view_2d(c, hn, D, 1, hn->nb[1], (size_t) (nt - 1) * hn->nb[1]));
        ggml_tensor * y = ggml_mul_mat(c, W("output.weight"), hl);
        ggml_set_output(y);
        ggml_set_name(y, "logits");
        ggml_build_forward_expand(gf, y);
        in.logits = y;
        if (need_h) {
            in.h = hn;
            ggml_set_output(hn);
            ggml_build_forward_expand(gf, hn);
        }
        if (mtp) {
            // the MTP block's own cache follows the trunk: (state at p-1, token at p) for every token of the step
            ggml_tensor * hs = nt > 1 ? ggml_concat(c, in.hprev, ggml_view_2d(c, hn, D, nt - 1, hn->nb[1], 0), 1) : in.hprev;
            mtp_layer(c, gf, emb, hs, nt, in, true);
        }
        return gf;
    }

    // ---- host inputs ----------------------------------------------------------------------------------------------
    // ---- Engram rows from the SSD ---------------------------------------------------------------------------------
    // The table (63 GB FP8) is read with O_DIRECT, one 4 KiB-aligned block per row (two when a row straddles a block),
    // never through the mapping or the page cache, so it does not push the experts in RAM out of memory.
    int eng_fd = -1;
    bool eng_direct = false;
    uint64_t eng_off = 0;     // the table's first byte in its file
    uint32_t eng_type = ty::F8_E4M3;   // the table's type: F8_E4M3 (AngelSlim) or a ggml type such as IQ4_NL (Xylolabs)
    uint64_t eng_rb = 0;      // bytes of one row
    ggml_to_float_t eng_tofl = nullptr;   // the ggml type's dequantizer (nullptr for F8_E4M3)
    uint8_t * eng_ram = nullptr;   // the whole table in RAM (--engram ram, or auto when it fits)
    hy4p::Pack * pack = nullptr;   // -m DIR: the EXL3 pack (the trunk image, the Engram rings)
    float ring_scale = 1.0f;       // HY4_ENGRAM_RING_SCALE: the rings' rows times this (docs/hy4/EXL3_NATIVE_PLAN.md)
    size_t eng_ram_bytes = 0;

    static uint64_t mem_available() {
        std::FILE * f = std::fopen("/proc/meminfo", "r");
        if (!f) return 0;
        char key[64];
        unsigned long long kb = 0, got = 0;
        while (std::fscanf(f, "%63s %llu kB", key, &kb) == 2)
            if (!std::strcmp(key, "MemAvailable:")) { got = kb; break; }
        std::fclose(f);
        return (uint64_t) got * 1024;
    }

    /// Brings the mapped weights the CPU reads into RAM now (16 threads touching one byte a page), so the first
    /// tokens do not wait on page faults to the disk.
    void warm_cpu_weights() {
        uint64_t total = 0;
        for (auto & r : cpu_ranges) {
            total += r.second;
            const uintptr_t a = (uintptr_t) r.first & ~(uintptr_t) 4095;
            ::madvise((void *) a, r.second + ((uintptr_t) r.first - a), MADV_WILLNEED);
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::atomic<size_t> next{0};
        std::atomic<uint64_t> sink{0};
        std::vector<std::thread> th;
        for (int k = 0; k < 16; ++k)
            th.emplace_back([&] {
                uint64_t acc = 0;
                for (size_t i; (i = next.fetch_add(1)) < cpu_ranges.size();) {
                    const volatile uint8_t * p = cpu_ranges[i].first;
                    for (size_t o = 0; o < cpu_ranges[i].second; o += 4096) acc += p[o];
                }
                sink += acc;
            });
        for (auto & t : th) t.join();
        if (o.verbose)
            std::fprintf(stderr, "hy4: %.1f GiB of CPU weights brought into RAM in %.1f s\n", total / 1073741824.0,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    /// The table read whole into anonymous memory with parallel O_DIRECT reads of 64 MiB.
    bool load_engram_ram(const std::string & path, uint64_t bytes, std::string & err) {
        const uint64_t base = eng_off & ~4095ull, span = ((eng_off + bytes + 4095) & ~4095ull) - base;
        void * p = ::mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) { err = "cannot allocate the Engram table in RAM"; return false; }
        int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        const bool direct = fd >= 0;
        if (!direct) fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { ::munmap(p, span); err = "cannot open " + path; return false; }
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t piece = 64ull << 20;
        std::atomic<uint64_t> next{0};
        std::atomic<bool> bad{false};
        std::vector<std::thread> th;
        for (int k = 0; k < 16; ++k)
            th.emplace_back([&] {
                for (uint64_t at; (at = next.fetch_add(piece)) < span && !bad;) {
                    const uint64_t n = std::min(piece, span - at);
                    uint64_t done = 0;
                    while (done < n) {
                        const ssize_t r = ::pread(fd, (uint8_t *) p + at + done, n - done, (off_t) (base + at + done));
                        if (r <= 0) break;
                        done += (uint64_t) r;
                    }
                    if (done < n && base + at + done < base + span - 4096) { bad = true; return; }
                }
            });
        for (auto & t : th) t.join();
        if (!direct) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
        if (bad) { ::munmap(p, span); err = "reading the Engram table failed"; return false; }
        eng_ram = (uint8_t *) p + (eng_off - base);
        eng_ram_bytes = span;
        if (o.verbose)
            std::fprintf(stderr, "hy4: Engram table in RAM: %.1f GiB read in %.1f s\n", bytes / 1073741824.0,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return true;
    }

    bool open_engram(std::string & err) {
        if (pack) {          // the pack's rings, mapped by its reader; rows decoded on the host as they are read
            if (const char * sc = std::getenv("HY4_ENGRAM_RING_SCALE")) ring_scale = std::strtof(sc, nullptr);
            if (o.verbose) std::fprintf(stderr, "hy4: Engram rows from the pack's rings (scale %g)\n", ring_scale);
            return true;
        }
        size_t which = 0;
        const TensorInfo * tt = model->find("per_layer_token_embd.weight", &which);
        if (!tt) { err = "no Engram table"; return false; }
        const GgufFile & f = model->shard(which);
        eng_off = f.data_start() + tt->offset;
        eng_type = tt->type;
        if (eng_type == ty::F8_E4M3) {
            eng_rb = (uint64_t) L.dim;           // FP8 E4M3: one byte each (ggml has no size for type 43)
        } else if (eng_type < GGML_TYPE_COUNT && ggml_get_type_traits((enum ggml_type) eng_type)->to_float &&
                   L.dim % ggml_blck_size((enum ggml_type) eng_type) == 0) {
            eng_rb = ggml_row_size((enum ggml_type) eng_type, L.dim);
            eng_tofl = ggml_get_type_traits((enum ggml_type) eng_type)->to_float;
        } else { err = "Engram table: unsupported type " + std::to_string(eng_type); return false; }
        const uint64_t bytes = eng_rb * (tt->elements() / (uint64_t) L.dim);
        // auto: the table goes to RAM when it fits next to the experts read from RAM, with 8 GiB to spare
        bool ram = o.engram == "ram";
        if (o.engram == "auto") {
            uint64_t cpu_exps = 0, gpu_w = 0;
            for (size_t s = 0; s < model->size(); ++s)
                for (const auto & t : model->shard(s).tensors()) {
                    const int l = layer_of(t.name);
                    if (l < 0 || l >= n_trunk) continue;
                    const bool e = t.name.find("_exps") != std::string::npos;
                    if (e && edev[(size_t) l] == ng()) cpu_exps += tensor_payload_bytes(t);
                    else gpu_w += tensor_payload_bytes(t);
                }
            // Until 2026-11-20 the file pages of the weights copied to VRAM stayed resident (ROCm locked them for the
            // copies), and with the table in RAM the experts read from RAM were paged out and in at every token; the
            // rule then counted those pages too. The upload now goes through a heap buffer and releases them, so the
            // table goes to RAM when it fits beside the experts the CPU reads (256K, 16K prompt: 393.6 -> 417.8 tok/s).
            const uint64_t avail = mem_available();
            (void) gpu_w;
            ram = avail > bytes + cpu_exps + (12ull << 30);
            if (o.verbose)
                std::fprintf(stderr, "hy4: --engram-place auto: %.1f GiB available, table %.1f GiB + experts in RAM %.1f GiB "
                             "+ weights in VRAM %.1f GiB -> %s\n", avail / 1073741824.0, bytes / 1073741824.0,
                             cpu_exps / 1073741824.0, gpu_w / 1073741824.0,
                             ram ? "RAM" : "SSD");
        }
        if (ram) {
            if (load_engram_ram(f.path(), bytes, err)) return true;
            if (o.engram == "ram") return false;
            std::fprintf(stderr, "hy4: %s; reading it from the SSD instead\n", err.c_str());
            err.clear();
        }
        eng_fd = ::open(f.path().c_str(), O_RDONLY | O_DIRECT);
        eng_direct = eng_fd >= 0;
        if (!eng_direct) {
            eng_fd = ::open(f.path().c_str(), O_RDONLY);
            if (eng_fd < 0) { err = "cannot open " + f.path(); return false; }
            ::posix_fadvise(eng_fd, 0, 0, POSIX_FADV_RANDOM);
        }
        if (o.verbose)
            std::fprintf(stderr, "hy4: Engram table read from %s (%s)\n", f.path().c_str(),
                         eng_direct ? "O_DIRECT" : "buffered pread");
        return true;
    }

    /// Reads row `id` (dim bytes) into `out` as floats.
    bool read_row(int64_t id, int64_t dim, float * out, uint8_t * blk) {
        if (pack) return hy4p::pack_engram_row(pack, (uint64_t) id, out, (int) dim, ring_scale);
        auto decode_row = [&](const uint8_t * r) {
            if (eng_tofl) eng_tofl(r, out, dim);
            else for (int64_t j = 0; j < dim; ++j) out[j] = hy4_f8_e4m3_to_float(r[j]);
        };
        if (eng_ram) {
            decode_row(eng_ram + (uint64_t) id * eng_rb);
            return true;
        }
        const uint64_t at = eng_off + (uint64_t) id * eng_rb;
        uint64_t base = at, len = eng_rb;
        if (eng_direct) {
            base = at & ~4095ull;
            len = ((at + eng_rb + 4095) & ~4095ull) - base;
        }
        if (::pread(eng_fd, blk, len, (off_t) base) != (ssize_t) len) return false;
        decode_row(blk + (at - base));
        return true;
    }

    bool fill_engram(const int64_t * toks, int64_t nt, int64_t first, std::vector<std::vector<float>> & rows,
                     std::string & err) {
        const int64_t cols = L.heads * (L.n_gram - 1), ng1 = L.n_gram - 1, dim = L.dim;
        const int64_t NM = (int64_t) L.modules.size();
        rows.assign((size_t) NM, std::vector<float>((size_t) (dim * cols * nt)));
        // every (token, module, column) row id first, then the reads in parallel
        std::vector<int32_t> ids((size_t) (nt * NM * cols));
        std::vector<float> valid((size_t) cols);
        std::vector<int64_t> prev((size_t) ng1);
        for (int64_t i = 0; i < nt; ++i) {
            const int64_t t = first + i;
            for (int64_t s = 0; s < ng1; ++s) {
                const int64_t p = t - 1 - s;
                prev[(size_t) s] = p < 0 ? -1 : p >= first ? toks[p - first] : hist[(size_t) p];
            }
            for (int64_t e = 0; e < NM; ++e)
                hy4_engram_hash(L, e, toks[i], prev.data(), ids.data() + (size_t) ((i * NM + e) * cols), valid.data());
        }
        const int64_t n = nt * NM * cols;
        const int nth = eng_ram ? (int) std::max<int64_t>(1, std::min<int64_t>(n / 4096, 16))
                                : (int) std::max<int64_t>(1, std::min<int64_t>(n / 8, 32));
        std::vector<std::thread> th;
        std::vector<int> bad((size_t) nth, 0);
        for (int k = 0; k < nth; ++k)
            th.emplace_back([&, k] {
                alignas(4096) static thread_local uint8_t blk[8192];
                for (int64_t q = n * k / nth; q < n * (k + 1) / nth; ++q) {
                    const int64_t i = q / (NM * cols), e = (q / cols) % NM, col = q % cols;
                    float * dst = rows[(size_t) e].data() + (size_t) ((i * cols + col) * dim);
                    if (!read_row(ids[(size_t) q], dim, dst, blk)) { bad[(size_t) k] = 1; return; }
                }
            });
        for (auto & t : th) t.join();
        for (int b : bad) if (b) { err = "Engram row read failed"; return false; }
        return true;
    }

    /// An input the graph does not read (the causal mask once the indexer selects) has no buffer: skipped.
    static void set_in(ggml_tensor * t, const void * data, size_t off, size_t bytes) {
        if (t && t->buffer) ggml_backend_tensor_set(t, data, off, bytes);
    }

    const float * const * img_rows = nullptr;   // decode(): per token of the call, an image row or nullptr
    const int32_t * img_yx = nullptr;            // decode(): per token, the row's (line, column) in its picture, or -1
    int64_t img_at = 0;                           // the call's offset of this step

    // Tencent's get_rope_index: text goes on at the next position; a picture starting at p0 puts its row (y, x) at
    // t = p0, h = p0 + y, w = p0 + x, and the text after it starts past the largest of those
    std::vector<int32_t> rpos;   // [3 per cached position] t, h, w
    int32_t next_pos = 0, img_p0 = 0;

    void recompute_next_pos() {
        next_pos = 0;
        for (int32_t v : rpos) next_pos = std::max(next_pos, v + 1);
    }

    /// Positions of `nt` tokens from `first`, without changing the state unless `commit`.
    void positions(int64_t nt, const int32_t * yx, std::vector<int32_t> & t3, bool commit) {
        int32_t np = next_pos, p0 = img_p0;
        t3.resize((size_t) (3 * nt));
        for (int64_t i = 0; i < nt; ++i) {
            const int32_t y = yx ? yx[2 * i] : -1, x = yx ? yx[2 * i + 1] : -1;
            if (y < 0) {
                t3[3 * i] = t3[3 * i + 1] = t3[3 * i + 2] = np;
                ++np;
            } else {
                if (y == 0 && x == 0) p0 = np;
                t3[3 * i] = p0; t3[3 * i + 1] = p0 + y; t3[3 * i + 2] = p0 + x;
                np = std::max(np, std::max(p0 + y, p0 + x) + 1);
            }
        }
        if (commit) { next_pos = np; img_p0 = p0; }
    }

    bool step(const int64_t * toks, int64_t nt, std::vector<float> & logits, std::string & err, bool all = false,
              bool draft = false, bool dfly = false) {
        const int64_t first = n_past + (draft ? draft_off : 0), last = first + nt - 1, kp = G.idx_kpool;
        Shape sh = shape(first, nt);
        if (!draft && img_rows)
            for (int64_t i = 0; i < nt; ++i) sh.img = sh.img || img_rows[img_at + i];
        // this step's rotation positions; a draft sits past the trunk's next position
        std::vector<int32_t> t3;
        {
            const int32_t save = next_pos;
            if (draft) next_pos += (int32_t) draft_off;
            positions(nt, draft || dfly || !img_yx ? nullptr : img_yx + 2 * img_at, t3, false);
            next_pos = save;
        }
        auto pos3 = [&](int64_t q, int k) -> int32_t {         // position plane k of sequence index q
            return q < first ? rpos[(size_t) (3 * q + k)] : t3[(size_t) (3 * (q - first) + k)];
        };
        for (int64_t i = 0; i < nt; ++i) sh.mrope = sh.mrope || t3[3 * i + 1] != t3[3 * i] || t3[3 * i + 2] != t3[3 * i];
        for (int64_t k = 0; k < sh.n_new; ++k) {
            const int64_t q = (sh.g_new + k) * kp;
            sh.mrope = sh.mrope || pos3(q, 1) != pos3(q, 0) || pos3(q, 2) != pos3(q, 0);
        }
        const int64_t n_kv = sh.n_kv;
        // the Engram rows come from the SSD while the graph is built and allocated
        std::vector<std::vector<float>> rows;
        std::string eng_err;
        std::thread reader([&] {
            const auto tr = std::chrono::steady_clock::now();
            if (!draft && !dfly && !fill_engram(toks, nt, first, rows, eng_err) && eng_err.empty()) eng_err = "Engram";
            st_read_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tr).count();
        });
        ggml_init_params ip = { meta.size(), meta.data(), true };
        ggml_context * c = ggml_init(ip);
        Inputs in;
        pins.clear();
        ext_ones.clear(); ext_shared.clear();
        ggml_cgraph * gf = dfly ? build_dfly(c, sh, in) : draft ? build_draft(c, sh, in) : build(c, sh, in, all);
        ggml_backend_sched_reset(sched);
        for (auto & [t, g] : pins) ggml_backend_sched_set_tensor_backend(sched, t, gpu[(size_t) g]);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) { reader.join(); ggml_free(c); err = "graph allocation failed"; return false; }
        for (auto & [ids, w] : ext_ones) {      // --exl3-dense: one expert (0) of weight 1 a token
            std::vector<int32_t> z((size_t) ggml_nelements(ids), 0);
            std::vector<float> one((size_t) ggml_nelements(w), 1.0f);
            ggml_backend_tensor_set(ids, z.data(), 0, z.size() * 4);
            ggml_backend_tensor_set(w, one.data(), 0, one.size() * 4);
        }

        std::vector<int32_t> tok((size_t) nt), pos((size_t) nt);
        std::vector<int64_t> kidx((size_t) nt), kswa((size_t) nt), ktok((size_t) nt);
        for (int64_t i = 0; i < nt; ++i) {
            const int64_t p = first + i;
            tok[(size_t) i] = toks[i] >= 0 ? (int32_t) toks[i] : 0; pos[(size_t) i] = t3[(size_t) (3 * i)];
            kidx[(size_t) i] = p; kswa[(size_t) i] = p % r_swa; ktok[(size_t) i] = p % r_tok;
        }
        set_in(in.tok, tok.data(), 0, tok.size() * 4);
        set_in(in.pos, pos.data(), 0, pos.size() * 4);
        if (in.pos4) {          // t, h, w, then t again (the plane IMROPE gives the pairs past the sections)
            std::vector<int32_t> p4((size_t) (4 * nt));
            for (int64_t i = 0; i < nt; ++i)
                for (int k = 0; k < 4; ++k) p4[(size_t) (k * nt + i)] = t3[(size_t) (3 * i + (k == 3 ? 0 : k))];
            set_in(in.pos4, p4.data(), 0, p4.size() * 4);
        }
        set_in(in.kidx, kidx.data(), 0, kidx.size() * 8);
        set_in(in.kidx_swa, kswa.data(), 0, kswa.size() * 8);
        set_in(in.kidx_tok, ktok.data(), 0, ktok.size() * 8);
        if (in.kv_all) {
            std::vector<int32_t> ka((size_t) n_kv);
            for (int64_t i = 0; i < n_kv; ++i) ka[(size_t) i] = (int32_t) i;
            set_in(in.kv_all, ka.data(), 0, ka.size() * 4);
        }
        if (in.dm_idx) {        // --dfly: the last rows' mask columns
            std::vector<int64_t> di((size_t) in.dm_idx->ne[0]);
            for (size_t i = 0; i < di.size(); ++i) di[i] = (first + nt - (int64_t) di.size() + (int64_t) i) % 8;
            set_in(in.dm_idx, di.data(), 0, di.size() * 8);
        }
        if (in.dtail) {         // the drafter's mask past the context (with the saved picks) or of every row
            const int64_t n = in.dtail->ne[0], at = dfly_picks ? first : 0;
            std::vector<float> dt((size_t) n);
            for (int64_t i = 0; i < n; ++i) dt[(size_t) i] = at + i < first + nt ? 0.0f : -INFINITY;
            set_in(in.dtail, dt.data(), 0, dt.size() * 4);
        }
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
        {   // full layers: causal over the cache rows; SWA layers: the ring, row r holds the last position = r mod R
            // only the masks the graph uses (with --gather-attn a step past top-k has no causal mask): built on the
            // host for every step, the [n_kv, tokens] one cost O(context x step) and its copy (2026-11-20)
            auto used = [](ggml_tensor * t) { return t && t->buffer; };
            const bool want_m = used(in.mask), want_ms = used(in.mask_swa);
            std::vector<ggml_fp16_t> m(want_m ? (size_t) (n_kv * nt) : 0), ms(want_ms ? (size_t) (r_swa * nt) : 0);
            for (int64_t i = 0; i < nt; ++i) {
                const int64_t pt = first + i;
                if (want_m) for (int64_t q = 0; q < n_kv; ++q) m[(size_t) (i * n_kv + q)] = q <= pt ? zero : ninf;
                if (want_ms) for (int64_t r = 0; r < r_swa; ++r) {
                    const int64_t q = last - ((last - r) % r_swa + r_swa) % r_swa;     // the position in row r
                    ms[(size_t) (i * r_swa + r)] = q >= 0 && q <= pt && pt - q < G.swa ? zero : ninf;
                }
            }
            set_in(in.mask, m.data(), 0, m.size() * 2);
            set_in(in.mask_swa, ms.data(), 0, ms.size() * 2);
        }
        if (sh.n_new > 0) {     // the groups this ubatch completed: their members' ring rows, their index, first position
            std::vector<int32_t> cells((size_t) (kp * sh.n_new)), npos((size_t) sh.n_new);
            std::vector<int64_t> rep((size_t) sh.n_new);
            for (int64_t k = 0; k < sh.n_new; ++k) {
                const int64_t g = sh.g_new + k;
                for (int64_t j = 0; j < kp; ++j) cells[(size_t) (k * kp + j)] = (int32_t) ((g * kp + j) % r_tok);
                rep[(size_t) k] = g;
                npos[(size_t) k] = pos3(g * kp, 0);     // the group's first member's position
            }
            set_in(in.new_cells, cells.data(), 0, cells.size() * 4);
            set_in(in.new_rep, rep.data(), 0, rep.size() * 8);
            set_in(in.new_pos, npos.data(), 0, npos.size() * 4);
            if (in.new_pos4) {
                std::vector<int32_t> p4((size_t) (4 * sh.n_new));
                for (int64_t k = 0; k < sh.n_new; ++k)
                    for (int j = 0; j < 4; ++j) p4[(size_t) (j * sh.n_new + k)] = pos3((sh.g_new + k) * kp, j == 3 ? 0 : j);
                set_in(in.new_pos4, p4.data(), 0, p4.size() * 4);
            }
        }
        if (sh.index) {         // PR #32517's set_input_kpool for one sequence at positions 0..: pool g = 4g..4g+3
            const int64_t NP = sh.n_pool, NT = sh.n_top, NS = sh.n_sel;
            std::vector<float> pm((size_t) (NP * nt)), live((size_t) (NS * nt)), dump((size_t) NS);
            std::vector<int32_t> pidx((size_t) (kp * NP)), tail((size_t) (kp * nt), 0);
            for (int64_t g = 0; g < NP; ++g) for (int64_t j = 0; j < kp; ++j) pidx[(size_t) (g * kp + j)] = (int32_t) (g * kp + j);
            for (int64_t j = 0; j < NS; ++j) dump[(size_t) j] = (float) (n_kv + j);
            for (int64_t i = 0; i < nt; ++i) {
                const int64_t pt = first + i, nv = pt / kp;            // pools that end before pt (tail is full width)
                for (int64_t g = 0; g < NP; ++g) pm[(size_t) (i * NP + g)] = g < nv ? 0.0f : -INFINITY;
                for (int64_t r = 0; r < NT; ++r)
                    for (int64_t j = 0; j < kp; ++j) live[(size_t) (i * NS + r * kp + j)] = r < nv ? 1.0f : 0.0f;
                if (G.idx_tail) {
                    const int64_t n_tail = pt % kp + 1;
                    for (int64_t k = 0; k < kp; ++k) {
                        const bool real = k < n_tail && pt - k >= 0;
                        tail[(size_t) (i * kp + k)] = real ? (int32_t) (pt - k) : 0;
                        live[(size_t) (i * NS + NT * kp + k)] = real ? 1.0f : 0.0f;
                    }
                }
            }
            const bool want_base = in.mask_base && in.mask_base->buffer;
            std::vector<float> base(want_base ? (size_t) ((n_kv + NS) * nt) : 0, -INFINITY), zeros(want_base ? (size_t) (NS * nt) : 0, 0.0f);
            set_in(in.pool_mask, pm.data(), 0, pm.size() * 4);
            set_in(in.pool_idx, pidx.data(), 0, pidx.size() * 4);
            set_in(in.tail, tail.data(), 0, tail.size() * 4);
            set_in(in.live, live.data(), 0, live.size() * 4);
            set_in(in.dump, dump.data(), 0, dump.size() * 4);
            set_in(in.mask_base, base.data(), 0, base.size() * 4);
            set_in(in.zeros, zeros.data(), 0, zeros.size() * 4);
        }
        if (sh.img) {           // image rows replace the token embedding; no Engram delta there
            std::vector<float> over((size_t) (G.n_embd * nt), 0.0f), sel((size_t) nt, 0.0f), val((size_t) nt, 1.0f);
            for (int64_t i = 0; i < nt; ++i)
                if (const float * r = img_rows[img_at + i]) {
                    std::copy(r, r + G.n_embd, over.begin() + i * G.n_embd);
                    sel[(size_t) i] = 1.0f;
                    val[(size_t) i] = 0.0f;
                }
            set_in(in.emb_over, over.data(), 0, over.size() * 4);
            set_in(in.emb_sel, sel.data(), 0, sel.size() * 4);
            set_in(in.eng_valid, val.data(), 0, val.size() * 4);
        }
        if (in.hprev) {         // the trunk's state at first-1 (zeros before the start)
            std::vector<float> hp((size_t) G.n_embd, 0.0f);
            if (draft && !draft_h.empty()) hp = draft_h;
            else if (first > 0 && (int64_t) hhist.size() >= first * G.n_embd)
                std::copy(hhist.begin() + (first - 1) * G.n_embd, hhist.begin() + first * G.n_embd, hp.begin());
            set_in(in.hprev, hp.data(), 0, hp.size() * 4);
        }
        {
            const auto tj = std::chrono::steady_clock::now();
            reader.join();
            st_wait_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tj).count();
        }
        if (!eng_err.empty()) { ggml_free(c); err = eng_err; return false; }
        for (size_t e = 0; e < in.eng.size() && e < rows.size(); ++e) set_in(in.eng[e], rows[e].data(), 0, rows[e].size() * 4);

        if (hm.mem) { hm.active = true; hm.cv.notify_all(); }
        prefetch_first(nt);
        kv_need(sh.n_kv);
        const auto tc = std::chrono::steady_clock::now();
        const bool computed = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
        hiw = std::max(hiw, first + nt);
        st_comp_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tc).count();
        if (hm.mem) hm.active = false;
        if (!computed) { ggml_free(c); err = "graph compute failed"; return false; }
        // HY4_VRAM_STATS=N: what the cards have left every N steps. hy4 fills card 0 by design; the question for the
        // deaths in libamdhip64 is whether that room gets smaller as a session goes on (docs/hy4/GGUF_NOTES.md).
        static const int64_t vram_every = [] { const char * e = std::getenv("HY4_VRAM_STATS"); return e ? std::atoll(e) : 0; }();
        if (vram_every && (++vram_step % vram_every) == 0) {
            std::fprintf(stderr, "hy4: step %lld (%lld tokens):", (long long) vram_step, (long long) n_past);
            for (size_t g = 0; g < o.gpus.size(); ++g) {
                size_t fr = 0, tot = 0;
                ggml_backend_cuda_get_device_memory(o.gpus[g], &fr, &tot);
                std::fprintf(stderr, " card %d %.0f/%.0f MiB free", o.gpus[g], fr / 1048576.0, tot / 1048576.0);
            }
            std::fprintf(stderr, "\n");
        }
        if (std::getenv("HY4_SPLITS"))
            std::fprintf(stderr, "hy4: %lld tokens: %d nodes, %d splits, %d copies\n", (long long) nt, ggml_graph_n_nodes(gf),
                         ggml_backend_sched_get_n_splits(sched), ggml_backend_sched_get_n_copies(sched));
        if (dfly) {
            dfly_out.clear();
            for (ggml_tensor * t : in.idv) {
                int32_t v = 0;
                ggml_backend_tensor_get(t, &v, 0, 4);
                if (v < 0 || v >= G.n_vocab) {
                    std::fprintf(stderr, "hy4: DFly2 returned out-of-range draft token %d (vocab %lld), stopping draft\n",
                                 v, (long long) G.n_vocab);
                    break;
                }
                dfly_out.push_back(v);
            }
            ggml_free(c);
            return true;
        }
        if (in.dm_idx) for (int64_t i = 0; i < in.dm_idx->ne[0]; ++i) {
            const int64_t p = first + nt - in.dm_idx->ne[0] + i;
            dm_pos[p % 8] = p;
        }
        logits.resize((size_t) G.n_vocab * (all ? nt : 1));
        ggml_backend_tensor_get(in.logits, logits.data(), 0, logits.size() * 4);
        if (route_stats && !draft) {
            if (route_count.empty()) route_count.assign((size_t) n_alloc, std::vector<uint64_t>((size_t) G.n_expert, 0));
            std::vector<int32_t> v;
            for (auto & [l, t] : route_ids) {
                if (!t->buffer) continue;
                v.resize((size_t) ggml_nelements(t));
                ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
                for (int32_t e : v) if (e >= 0 && e < G.n_expert) ++route_count[(size_t) l][(size_t) e];
            }
        }
        if (draft) {
            draft_h.resize((size_t) G.n_embd);
            ggml_backend_tensor_get(in.h, draft_h.data(), 0, draft_h.size() * 4);
            ggml_free(c);
            return true;
        }
        if (in.h) {
            hhist.resize((size_t) (first * G.n_embd));
            hhist.resize((size_t) ((first + nt) * G.n_embd));
            ggml_backend_tensor_get(in.h, hhist.data() + first * G.n_embd, 0, (size_t) (nt * G.n_embd) * 4);
        }
        ggml_free(c);
        rpos.resize((size_t) (3 * first));
        rpos.insert(rpos.end(), t3.begin(), t3.end());
        positions(nt, !img_yx ? nullptr : img_yx + 2 * img_at, t3, true);
        n_past += nt;
        hist.insert(hist.end(), toks, toks + nt);
        return true;
    }
};

Hy4Engine::Hy4Engine() : p_(std::make_unique<Impl>()) {}
Hy4Engine::~Hy4Engine() = default;

bool Hy4Engine::load(const std::string & gguf, const Hy4EngineOptions & o, std::string & err) {
    Impl & P = *p_;
    P.o = o;
    std::string path = gguf;
    {   // -m DIR: Hy4-flash from the EXL3 pack directory (docs/hy4/EXL3_NATIVE_PLAN.md, phase A), the metadata from the
        // MTP block's GGUF (--mtp-from), the routed experts from the same directory
        struct stat st{};
        if (::stat(gguf.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            if (o.mtp_from.empty()) { err = "-m DIR (an EXL3 pack) needs --mtp-from: the model's metadata come from it"; return false; }
            P.pack = hy4p::pack_open(gguf, o.mtp_from, o.verbose, err, o.exl3_dense);
            if (!P.pack) return false;
            path = hy4p::pack_gguf_path(P.pack);
            if (P.o.exl3_experts.empty()) P.o.exl3_experts = gguf;
            if (o.exl3_dense) P.o.fused_proj = false;   // its concatenations are of Q8_0 tensors the image no longer has
        }
    }
    try { P.model = std::make_unique<GgufModel>(GgufModel::open(path)); }
    catch (const std::exception & e) { err = e.what(); return false; }
    if (!(err = hy4_read_geometry(*P.model, P.G)).empty()) return false;
    P.L = hy4_engram_layout(P.G);
    if (!o.mtp_from.empty() && o.mtp && P.G.n_nextn == 0) {
        // --mtp-from: the main file has no MTP block; its geometry and tensors come from the other file, whose trunk
        // must have the same shape (the per-layer arrays are checked against it, entry by entry)
        try { P.mmodel = std::make_unique<GgufModel>(GgufModel::open(o.mtp_from)); }
        catch (const std::exception & e) { err = e.what(); return false; }
        bool has_mtp_tensors = false;
        const std::string mtp_pfx = "blk." + std::to_string(P.G.n_layer) + ".";
        for (size_t s = 0; s < P.mmodel->size() && !has_mtp_tensors; ++s)
            for (const auto & t : P.mmodel->shard(s).tensors())
                if (t.name.rfind(mtp_pfx, 0) == 0) { has_mtp_tensors = true; break; }
        if (!has_mtp_tensors) {
            P.mmodel.reset();
        } else {
            Hy4Geometry M;
            if (!(err = hy4_read_geometry(*P.mmodel, M, true)).empty()) { err = "--mtp-from: " + err; return false; }
            if (M.n_nextn < 1 || M.n_layer - M.n_nextn != P.G.n_layer || M.n_embd != P.G.n_embd ||
                M.n_vocab != P.G.n_vocab || M.n_expert != P.G.n_expert ||
                !std::equal(P.G.head_count.begin(), P.G.head_count.end(), M.head_count.begin()) ||
                !std::equal(P.G.swa_pattern.begin(), P.G.swa_pattern.end(), M.swa_pattern.begin()) ||
                M.idx_types != P.G.idx_types) {
                err = "--mtp-from: its trunk does not match the main file's"; return false;
            }
            P.G.n_layer = M.n_layer;
            P.G.n_nextn = M.n_nextn;
            P.G.head_count = M.head_count;
            P.G.swa_pattern = M.swa_pattern;
        }
    }
    P.n_trunk = P.G.n_layer - P.G.n_nextn;
    P.n_alloc = P.n_trunk + (o.mtp && P.G.n_nextn > 0 ? 1 : 0);
    if (!o.down_requant.empty()) {
        const std::string & d = o.down_requant;
        P.down_type = d == "q3_k" ? GGML_TYPE_Q3_K : d == "q2_k" ? GGML_TYPE_Q2_K : d == "iq3_xxs" ? GGML_TYPE_IQ3_XXS
                    : d == "iq3_s" ? GGML_TYPE_IQ3_S : d == "q4_k" ? GGML_TYPE_COUNT : GGML_TYPE_COUNT;
        if (P.down_type == GGML_TYPE_COUNT && d != "q4_k") { err = "--down-requant takes q3_k, iq3_s, iq3_xxs or q2_k"; return false; }
    }
    if (!o.ram_requant.empty()) {
        const std::string & d = o.ram_requant;
        P.ram_type = d == "q3_k" ? GGML_TYPE_Q3_K : d == "q2_k" ? GGML_TYPE_Q2_K : d == "iq3_xxs" ? GGML_TYPE_IQ3_XXS
                   : d == "iq3_s" ? GGML_TYPE_IQ3_S : d == "iq2_xxs" ? GGML_TYPE_IQ2_XXS : GGML_TYPE_COUNT;
        if (P.ram_type == GGML_TYPE_COUNT) { err = "--ram-requant takes q3_k, iq3_s, iq3_xxs, q2_k or iq2_xxs"; return false; }
    }
    P.n_ctx = pad_to(std::max<int64_t>(o.n_ctx, KV_PAD), KV_PAD);
    for (int g : o.gpus) {
        ggml_backend_t b = ggml_backend_cuda_init(g);
        if (!b) { err = "cannot start the HIP backend on card " + std::to_string(g); return false; }
        P.gpu.push_back(b);
    }
    if (P.gpu.empty()) { err = "no card given"; return false; }
    P.cpu = ggml_backend_cpu_init();
    const int th = o.threads > 0 ? o.threads : std::max(1u, std::thread::hardware_concurrency() / 2);
    ggml_backend_cpu_set_n_threads(P.cpu, th);
    if (!o.dfly.empty()) {
        try { P.dmodel = std::make_unique<GgufModel>(GgufModel::open(o.dfly)); }
        catch (const std::exception & e) { err = e.what(); return false; }
        P.dfly_tl = { 25, 29, 33, 37, 41 };
    }
    if (!P.place(err) || !P.upload(err) || !P.open_engram(err)) return false;
    if (P.dmodel) {
        for (int64_t T : P.dfly_tl)
            if (!P.dmask.count(T) || P.dev[(size_t) T] != P.dev[(size_t) P.n_trunk - 1]) {
                err = "--dfly: trunk layer " + std::to_string(T) + " is not on the last card";
                return false;
            }
        if (!P.W("dfly.4.attn_q_b.weight") || (!P.W("dfly.corr.down.weight") && !P.W("dfly.lcorr.out.weight"))) {
            err = "--dfly: not a DFly2/DFly2.1 GGUF"; return false;
        }
    }
    P.warm_cpu_weights();
    if (o.pin_experts || o.prefetch_experts || std::getenv("HY4_PREFETCH")) {  // register the mapped weights the CPU reads: the copies a
        uint64_t pinned = 0;   // prompt step makes of them to a card are then DMA (and hipMemcpyAsync is truly async)
        ::setenv("GGML_CUDA_REGISTER_HOST", "1", 0);
        std::vector<std::pair<uintptr_t, uintptr_t>> pages;     // page ranges, merged (neighbouring tensors share pages)
        for (auto & r : P.cpu_ranges)
            pages.emplace_back((uintptr_t) r.first & ~(uintptr_t) 4095, ((uintptr_t) r.first + r.second + 4095) & ~(uintptr_t) 4095);
        std::sort(pages.begin(), pages.end());
        std::vector<std::pair<uintptr_t, uintptr_t>> merged;
        for (auto & p : pages)
            if (!merged.empty() && p.first <= merged.back().second) merged.back().second = std::max(merged.back().second, p.second);
            else merged.push_back(p);
        for (auto & m : merged)
            if (ggml_backend_cuda_register_host_buffer((void *) m.first, m.second - m.first)) pinned += m.second - m.first;
        const uint64_t avail = P.mem_available();
        if (o.verbose)
            std::fprintf(stderr, "hy4: %.1f GiB of CPU weights pinned, %.1f GiB of RAM available after it\n",
                         pinned / 1073741824.0, avail / 1073741824.0);
        if (avail < (8ull << 30))   // the registered pages cannot be reclaimed and this machine has no swap
            std::fprintf(stderr, "hy4: warning: %.1f GiB of RAM available with the experts registered\n",
                         avail / 1073741824.0);
    }
    if (o.host_moe && !P.host_moe_start(th, err)) return false;
    P.all = P.gpu;
    P.all.push_back(P.cpu);
    P.meta.resize(ggml_tensor_overhead() * GRAPH_NODES + ggml_graph_overhead_custom(GRAPH_NODES, false));
    // reserve the compute buffers with the largest graph
    // a prompt step's buffers grow with the context (the sparse layers' masks): when the largest does not fit, the
    // prompt goes in steps half as long, down to 64 tokens (256K: 256-token steps, ~1 GB a card; measured 2026-11-20)
    // a failed ggml_backend_sched_reserve leaves its buffers allocated: ggml_gallocr_reserve_n_impl frees a buffer and
    // then fails its realloc, and the buffers of the other backends keep the sizes of the failed, larger graph. That
    // starves every smaller retry (2026-11-20: --ubatch 2048 fell all the way to 128 instead of back to 1024). Start
    // each attempt with a fresh scheduler so an attempt that fits from a clean state is not lost.
    // what the cards hold before any compute buffer is asked for: ggml's pool caches what a failed attempt frees, so
    // hipMemGetInfo inside the loop would tell the smaller attempts less room than they really have
    std::vector<size_t> fr0(o.gpus.size());
    for (size_t g = 0; g < o.gpus.size(); ++g) {
        size_t tot = 0;
        ggml_backend_cuda_get_device_memory(o.gpus[g], &fr0[g], &tot);
    }
    int64_t first_fit = 0;                      // the largest step whose compute buffers fit, room or no room
    bool accept_any = false;                    // set when --min-free-mib proved unreachable: take that step
    for (;;) {
        ggml_init_params ip = { P.meta.size(), P.meta.data(), true };
        ggml_context * c = ggml_init(ip);
        Impl::Inputs in;
        const int64_t nt = std::min<int64_t>(P.o.n_ubatch, P.n_ctx);
        P.pins.clear();
        P.ext_ones.clear(); P.ext_shared.clear();
        ggml_cgraph * gf = P.build(c, P.shape(P.n_ctx - nt, nt), in);
        P.sched = ggml_backend_sched_new(P.all.data(), nullptr, (int) P.all.size(), GRAPH_NODES, false, true);
        for (auto & [t, g] : P.pins) ggml_backend_sched_set_tensor_backend(P.sched, t, P.gpu[(size_t) g]);
        bool ok = ggml_backend_sched_reserve(P.sched, gf);
        // what the cards will have left once this step's compute buffers are in. The HIP runtime wants room of its own
        // for the graphs it captures and its cuBLAS workspaces, and when it cannot get it it dies inside
        // libamdhip64 with a null destination (docs/hy4/GGUF_NOTES.md, "The seven deaths of 2026-11-21").
        // --min-free-mib makes the prompt step smaller until there is that room; without it the placement is as it was.
        int64_t least_mib = INT64_MAX;
        const int64_t stg = (o.prefetch_experts || std::getenv("HY4_PREFETCH")) ? (int64_t) Impl::Prefetch::kStaging : 0;
        for (size_t g = 0; g < o.gpus.size(); ++g) {
            // card 0 also gives the prefetch its staging buffer, which is allocated after this loop
            const int64_t left = (int64_t) fr0[g] - (int64_t) ggml_backend_sched_get_buffer_size(P.sched, P.all[g]) -
                                 (g == 0 ? stg : 0);
            least_mib = std::min(least_mib, left / 1048576);
        }
        const char * why = "the compute buffers of a longer one do not fit";
        if (ok && o.min_free_mib > 0 && least_mib < o.min_free_mib && !accept_any) {
            if (!first_fit) first_fit = P.o.n_ubatch;     // this step's buffers fit; they just leave less than asked
            ok = false;
            why = "less than --min-free-mib would be left on a card";
        } else if (ok && o.verbose && least_mib < 512) {
            std::fprintf(stderr, "hy4: warning: %lld MiB left on the cards with the compute buffers in: the HIP "
                                 "runtime may find no room there (--min-free-mib, or a larger --reserve-mib)\n",
                         (long long) least_mib);
        }
        ggml_free(c);
        if (ok) break;
        ggml_backend_sched_free(P.sched);
        P.sched = nullptr;
        if (!accept_any && first_fit && P.o.n_ubatch <= 256) {   // the room asked for is not reachable at any step
            accept_any = true;                                  // length: take the largest step that fits, as before
            P.o.n_ubatch = first_fit;
            if (o.verbose)
                std::fprintf(stderr, "hy4: %.0f MiB free is not reachable with these cards at any step length: prompt "
                                     "steps of %lld tokens\n", (double) o.min_free_mib, (long long) first_fit);
            continue;
        }
        if (P.o.n_ubatch <= 64) { err = "cannot reserve the compute buffers"; return false; }
        P.o.n_ubatch /= 2;
        if (o.verbose) std::fprintf(stderr, "hy4: prompt steps of %lld tokens (%s)\n", (long long) P.o.n_ubatch, why);
    }
    if (std::getenv("HY4_COPY_DEBUG"))
        ggml_backend_sched_set_copy_callback(P.sched, Impl::copy_diag, &P);
    if (o.prefetch_experts || std::getenv("HY4_PREFETCH")) P.prefetch_init();
    if (o.expert_readahead_gib > 0 && !P.ra.r.empty()) {
        P.ra.window = (uint64_t) (o.expert_readahead_gib * 1073741824.0);
        P.ra.start();
        ggml_backend_sched_set_copy_callback(P.sched, Impl::copy_readahead, &P);
        if (o.verbose)
            std::fprintf(stderr, "hy4: --expert-readahead-gib: %zu mapped expert tensors, %.1f GiB ahead\n", P.ra.r.size(),
                         o.expert_readahead_gib);
    }
    if (o.verbose) {
        std::fprintf(stderr, "hy4: compute buffers:");
        for (auto * b : P.all)
            std::fprintf(stderr, " %s %.0f MiB", ggml_backend_name(b), ggml_backend_sched_get_buffer_size(P.sched, b) / 1048576.0);
        for (size_t g = 0; g < o.gpus.size(); ++g) {
            size_t fr = 0, tot = 0;
            ggml_backend_cuda_get_device_memory(o.gpus[g], &fr, &tot);
            std::fprintf(stderr, "; card %d %.2f GiB free", o.gpus[g], fr / 1073741824.0);
        }
        std::fprintf(stderr, "\n");
    }
    return true;
}

bool Hy4Engine::decode(const int64_t * tokens, int64_t nt, std::vector<float> & logits, std::string & err,
                       const float * const * rows, const int32_t * yx) {
    Impl & P = *p_;
    P.img_rows = rows;
    P.img_yx = rows ? yx : nullptr;
    struct Reset { Impl & p; ~Reset() { p.img_rows = nullptr; p.img_yx = nullptr; p.img_at = 0; } } reset{ P };
    if (P.n_past + nt > P.n_ctx) { err = "context full (" + std::to_string(P.n_ctx) + " tokens)"; return false; }
    for (int64_t done = 0; done < nt;) {
        const int64_t n = std::min<int64_t>(P.o.n_ubatch, nt - done);
        P.img_at = done;
        if (!P.step(tokens + done, n, logits, err)) return false;
        done += n;
    }
    return true;
}

bool Hy4Engine::decode_all(const int64_t * tokens, int64_t nt, std::vector<float> & logits, std::string & err) {
    Impl & P = *p_;
    if (P.n_past + nt > P.n_ctx) { err = "context full (" + std::to_string(P.n_ctx) + " tokens)"; return false; }
    logits.clear();
    std::vector<float> part;
    for (int64_t done = 0; done < nt;) {
        const int64_t n = std::min<int64_t>(P.o.n_ubatch, nt - done);
        if (!P.step(tokens + done, n, part, err, true)) return false;
        logits.insert(logits.end(), part.begin(), part.end());
        done += n;
    }
    return true;
}

void Hy4Engine::truncate(int64_t n) {
    Impl & P = *p_;
    n = std::max<int64_t>(0, std::min(n, P.n_past));
    // the sliding layers keep their KV in a ring of r_swa rows and the indexer its token rows in a ring of r_tok: a
    // longer context written since has overwritten the rows the kept prefix's last positions need. Keeping such a
    // prefix gave garbage after every long prompt (2026-12-04); it is computed again instead.
    // The copy mark() took at the end of the last prompt serves a prefix of that prompt whose rows it still holds.
    auto lost = [&](int64_t keep, int64_t w) { return keep - P.G.swa + P.r_swa <= w || keep - 2 * P.G.idx_kpool + P.r_tok <= w; };
    if (n > 0 && lost(n, P.hiw)) {
        if (n > P.snap_pos && P.snap_pos > 0) n = P.snap_pos;   // the first tokens of the answer: read again
        if (n > 0 && n <= P.snap_pos && !lost(n, P.snap_hiw)) {
            for (size_t l = 0; l < P.kv.size(); ++l) {
                if (P.kv_snap[l]) ggml_backend_tensor_copy(P.kv_snap[l], P.kv[l]);
                if (P.itok_snap[l]) ggml_backend_tensor_copy(P.itok_snap[l], P.itok[l]);
            }
            P.hiw = P.snap_hiw;
            if (std::getenv("HY4_RING_DEBUG")) std::fprintf(stderr, "hy4: rings taken back from the end of the last prompt (keep %lld)\n", (long long) n);
        }
        else n = 0;
    }
    if (n == 0) P.hiw = 0;
    P.snap_pos = std::min(P.snap_pos, n);   // what is computed after n differs from what the copy saw
    P.n_past = n;
    P.hist.resize((size_t) n);
    if (!P.hhist.empty()) P.hhist.resize((size_t) (n * P.G.n_embd));
    P.rpos.resize((size_t) (3 * n));
    P.recompute_next_pos();
    P.img_p0 = 0;
}

namespace {

struct SessHead {
    char magic[8] = { 'H', 'Y', '4', 'S', 'E', 'S', 'S', '2' };   // 2: the rotation positions follow the tokens; Q: --kv-q8
    int64_t n_past = 0, n_embd = 0, n_alloc = 0, r_swa = 0, r_tok = 0, kpool = 0, n_hh = 0;
};

}  // namespace

bool Hy4Engine::save(const std::string & path, int64_t & tokens, uint64_t & bytes, std::string & err) {
    Impl & P = *p_;
    SessHead h;
    if (P.o.kv_q8) h.magic[7] = 'Q';
    h.n_past = P.n_past; h.n_embd = P.G.n_embd; h.n_alloc = P.n_alloc; h.r_swa = P.r_swa; h.r_tok = P.r_tok;
    h.kpool = P.G.idx_kpool; h.n_hh = (int64_t) std::min(P.hhist.size(), (size_t) (P.n_past * P.G.n_embd));
    const std::string tmp = path + ".tmp";
    std::FILE * f = std::fopen(tmp.c_str(), "wb");
    if (!f) { err = "cannot write " + tmp; return false; }
    bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 &&
              std::fwrite(P.hist.data(), 8, (size_t) h.n_past, f) == (size_t) h.n_past &&
              std::fwrite(P.rpos.data(), 4, (size_t) (3 * h.n_past), f) == (size_t) (3 * h.n_past) &&
              std::fwrite(P.hhist.data(), 4, (size_t) h.n_hh, f) == (size_t) h.n_hh;
    // ring layers: the whole ring (a sliding layer's ring holds only its window)
    std::vector<uint8_t> buf;
    if (ok) P.kv_need(pad_to(h.n_past, KV_PAD));    // --kv-lend: the restored rows are the KV's again
    for (size_t l = 0; ok && l < P.kv.size(); ++l) {
        ggml_tensor * parts[3] = { P.kv[l], P.itok[l], P.ipool[l] };
        for (int k = 0; k < 3 && ok; ++k) {
            ggml_tensor * t = parts[k];
            if (!t) continue;
            size_t n = ggml_nbytes(t);
            if (k == 0 && !P.is_swa((int64_t) l)) n = std::min(n, (size_t) t->nb[1] * (size_t) h.n_past);
            if (k == 2) n = std::min(n, (size_t) t->nb[1] * (size_t) (h.n_past / h.kpool));
            buf.resize(n);
            if (n) ggml_backend_tensor_get(t, buf.data(), 0, n);
            const uint64_t n64 = n;
            ok = std::fwrite(&n64, 8, 1, f) == 1 && std::fwrite(buf.data(), 1, n, f) == n;
        }
    }
    ok = std::fflush(f) == 0 && ok;
    bytes = (uint64_t) std::ftell(f);
    ok = std::fclose(f) == 0 && ok;
    if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) { std::remove(tmp.c_str()); err = "writing " + path + " failed"; return false; }
    tokens = h.n_past;
    return true;
}

bool Hy4Engine::restore(const std::string & path, int64_t & tokens, uint64_t & bytes, std::string & err) {
    Impl & P = *p_;
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot read " + path; return false; }
    for (auto & v : P.dm_pos) v = -1;     // the drafter's saved picks are not in the file
    SessHead h, want;
    if (P.o.kv_q8) want.magic[7] = 'Q';
    bool ok = std::fread(&h, sizeof h, 1, f) == 1;
    if (!ok || std::memcmp(h.magic, want.magic, 8) || h.n_embd != P.G.n_embd || h.n_alloc != P.n_alloc ||
        h.r_swa != P.r_swa || h.r_tok != P.r_tok || h.kpool != P.G.idx_kpool || h.n_past < 0 || h.n_past > P.n_ctx ||
        h.n_hh != ((P.n_alloc > P.n_trunk || P.dmodel) ? h.n_past * h.n_embd : 0)) {
        std::fclose(f);
        err = "not a session of this model and layout";
        return false;
    }
    std::vector<int64_t> hist((size_t) h.n_past);
    std::vector<int32_t> rp((size_t) (3 * h.n_past));
    std::vector<float> hh((size_t) h.n_hh);
    ok = std::fread(hist.data(), 8, hist.size(), f) == hist.size() && std::fread(rp.data(), 4, rp.size(), f) == rp.size() &&
         std::fread(hh.data(), 4, hh.size(), f) == hh.size();
    std::vector<uint8_t> buf;
    for (size_t l = 0; ok && l < P.kv.size(); ++l) {
        ggml_tensor * parts[3] = { P.kv[l], P.itok[l], P.ipool[l] };
        for (int k = 0; k < 3 && ok; ++k) {
            ggml_tensor * t = parts[k];
            if (!t) continue;
            uint64_t n = 0;
            ok = std::fread(&n, 8, 1, f) == 1 && n <= ggml_nbytes(t);
            if (!ok) break;
            buf.resize((size_t) n);
            ok = std::fread(buf.data(), 1, (size_t) n, f) == n;
            if (ok && n) ggml_backend_tensor_set(t, buf.data(), 0, (size_t) n);
        }
    }
    bytes = (uint64_t) std::ftell(f);
    std::fclose(f);
    if (!ok) { P.n_past = 0; P.hist.clear(); P.hhist.clear(); P.rpos.clear(); P.next_pos = 0; err = "the session file is cut short"; return false; }
    P.n_past = h.n_past;
    P.hiw = h.n_past;
    P.snap_pos = 0;
    P.hist = std::move(hist);
    P.rpos = std::move(rp);
    P.recompute_next_pos();
    P.img_p0 = 0;
    P.hhist = std::move(hh);
    tokens = h.n_past;
    return true;
}

bool Hy4Engine::has_mtp() const { return p_->n_alloc > p_->n_trunk; }

bool Hy4Engine::draft(int64_t token, int64_t & out, std::string & err) {
    std::vector<int64_t> v;
    if (!draft_chain(token, 1, v, err)) return false;
    out = v[0];
    return true;
}

bool Hy4Engine::draft_chain(int64_t token, int n, std::vector<int64_t> & out, std::string & err) {
    Impl & P = *p_;
    if (!has_mtp()) { err = "no MTP block (--mtp)"; return false; }
    out.clear();
    std::vector<float> lg;
    P.draft_h.clear();
    int64_t t = token;
    const int bar = P.o.mtp_adaptive_pct;
    // The first guess of a round is worth a draft step only if it is likely to be accepted, and the estimate we have
    // before paying for it is the same step's confidence over the stretch of text we are in.  Every fourth round
    // drafts anyway, so a quiet stretch cannot lock the gate shut forever.
    if (bar && P.mtp_p0 >= 0 && P.mtp_p0 * 100.0 < bar && (++P.mtp_probe % 4) != 0) return true;
    for (int k = 0; k < n && P.n_past + k + 2 <= P.n_ctx; ++k) {
        P.draft_off = k;
        const bool ok = P.step(&t, 1, lg, err, false, true);
        if (!ok) { P.draft_off = 0; P.draft_h.clear(); return false; }
        t = (int64_t) (std::max_element(lg.begin(), lg.end()) - lg.begin());
        out.push_back(t);
        if (!bar) continue;
        const double top = lg[(size_t) t];
        double sum = 1.0;                                       // the top token itself
        for (float v : lg) {                                    // 157k comparisons, and exp() only for the few that matter
            const double d = (double) v - top;
            if (d > -10.0) sum += std::exp(d);                  // everything below contributes less than 1e-4 of the total
        }
        const double p = 1.0 / sum;                             // the draft's own probability for the token it just picked
        if (k == 0) P.mtp_p0 = P.mtp_p0 < 0.0 ? p : 0.9 * P.mtp_p0 + 0.1 * p;
        if (p * 100.0 < bar) break;                             // the next one would cost a step it probably loses
    }
    P.draft_off = 0;
    P.draft_h.clear();
    if (out.empty()) { err = "context full"; return false; }
    return true;
}

void Hy4Engine::mark() {
    Impl & P = *p_;
    for (size_t l = 0; l < P.kv.size(); ++l) {
        if (P.kv_snap[l]) ggml_backend_tensor_copy(P.kv[l], P.kv_snap[l]);
        if (P.itok_snap[l]) ggml_backend_tensor_copy(P.itok[l], P.itok_snap[l]);
    }
    P.snap_pos = P.n_past;
    P.snap_hiw = P.hiw;
}

int64_t Hy4Engine::n_past() const { return p_->n_past; }
int64_t Hy4Engine::n_ctx() const { return p_->n_ctx; }
int64_t Hy4Engine::n_ubatch() const { return p_->o.n_ubatch; }
const Hy4Geometry & Hy4Engine::geometry() const { return p_->G; }
const std::vector<int64_t> & Hy4Engine::history() const { return p_->hist; }

}  // namespace almond::hy4

namespace almond::hy4 {
bool Hy4Engine::has_dfly() const { return p_->dmodel != nullptr; }

bool Hy4Engine::expert_map(const std::string & path) { return p_->exl3 && hy4x::exl3_expert_map(p_->exl3, path); }
void Hy4Engine::expert_cache_info(int64_t & slots, int64_t & cache_mib) const {
    if (p_->exl3) hy4x::exl3_cache_summary(p_->exl3, slots, cache_mib);
    else { slots = 0; cache_mib = 0; }
}

bool Hy4Engine::dfly_draft(int64_t token, int n, std::vector<int64_t> & out, std::string & err) {
    Impl & P = *p_;
    out.clear();
    if (!P.dmodel) { err = "no drafter (--dfly)"; return false; }
    n = (int) std::min<int64_t>(n, P.n_ctx - P.n_past - 1);
    if (n < 1 || P.n_past < 1) return true;
    std::vector<int64_t> toks((size_t) n + 1, P.dfly_mask_tok);
    toks[0] = token;
    std::vector<float> lg;
    if (!P.step(toks.data(), n + 1, lg, err, false, false, true)) return false;
    out = P.dfly_out;
    return true;
}
}  // namespace almond::hy4
