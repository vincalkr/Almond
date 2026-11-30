// src/hy4/hy4_exl3.cu - Hy4-flash routed experts from an EXL3 pack through the Strata fork's kernels (see the header).
//
// One call per MoE layer and step (ggml_ext_moe, on the layer's card and stream): the routes come to the host (the
// EXL3 entries take host descriptors in route order), x goes to F16, then
//   - up to kSmallRoutes routes (decode, the MTP verify): exl3_moe_rows_indexed, all routes in one call, then the
//     router-weighted sum per token;
//   - more (a prompt step): grouped by expert, each expert's rows through exl3_moe_group_wmma (the matrix cores;
//     exl3_moe_group_gemm when it declines), each group's rows weighted and added into their tokens.
// Every route's FFN is the pack's own arithmetic; only the order of the weighted sum differs from the GGUF path.
#include "hy4_exl3.hpp"

#if defined(ALMOND_HY4_EXL3)

#include "strata/artifact/exl3_model.hpp"
#include "strata/kernels/exl3.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <map>
#include <memory>
#include <vector>

namespace hy4x {

using strata::kernels::Exl3Mat;
using strata::kernels::Exl3MoeWorkspace;

namespace {

constexpr int kSmallRoutes = 64;

__global__ void f32_to_f16(const float * __restrict__ x, __half * __restrict__ y, long n) {
    for (long i = (long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) y[i] = __float2half(x[i]);
}

// out[t][j] = sum_i w[t*k+i] * rows[(t*k+i)][j]  (rows F16, route-major in token order)
__global__ void weighted_sum_tokens(const __half * __restrict__ rows, const float * __restrict__ w, int k, int n,
                                    float * __restrict__ out) {
    const int t = blockIdx.y;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
        float s = 0.0f;
        for (int i = 0; i < k; ++i) s += w[t * k + i] * __half2float(rows[(size_t) (t * k + i) * n + j]);
        out[(size_t) t * n + j] = s;
    }
}

// out[tok[r]][j] += wr[r] * rows[r][j] for one expert's rows (each token at most once in a group)
__global__ void scatter_add_rows(const float * __restrict__ rows, const int * __restrict__ tok, const float * __restrict__ wr,
                                 int nrows, int n, float * __restrict__ out) {
    const int r = blockIdx.y;
    if (r >= nrows) return;
    const int t = tok[r];
    const float s = wr[r];
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x)
        out[(size_t) t * n + j] += s * rows[(size_t) r * n + j];
}

template <typename T> struct DevBuf {
    T * p = nullptr;
    size_t cap = 0;
    void need(size_t n) {
        if (n <= cap) return;
        if (p) (void) hipFree(p);
        if (hipMalloc(&p, n * sizeof(T)) != hipSuccess) { p = nullptr; cap = 0; throw std::runtime_error("exl3: hipMalloc failed"); }
        cap = n;
    }
    ~DevBuf() { if (p) (void) hipFree(p); }
};

/// what the layers on one card share: the EXL3 workspace and the staging buffers (the calls of one card run in order
/// on its stream, one layer at a time)
struct Card {
    std::unique_ptr<Exl3MoeWorkspace> ws;
    DevBuf<__half> x16, rows16;
    DevBuf<float> rows32, wdev;
    DevBuf<int> idev;
};

struct Layer {
    int layer = -1, device = -1;
    std::vector<Exl3Mat> gate, up, down;
    std::vector<void *> allocs;
    Card * card = nullptr;
    std::vector<int32_t> ids;
    std::vector<float> w;
    std::vector<int> in_rows, grp_tok, grp_first;
    std::vector<float> grp_w;
    struct Exl3Experts * owner = nullptr;
    ~Layer() {
        int prev = -1;
        (void) hipGetDevice(&prev);
        if (device >= 0) (void) hipSetDevice(device);
        for (void * p : allocs) (void) hipFree(p);
        if (prev >= 0) (void) hipSetDevice(prev);
    }
};

}  // namespace

struct Exl3Experts {
    std::unique_ptr<strata::Exl3Model> model;
    std::map<int, std::unique_ptr<Layer>> layers;
    std::map<int, std::unique_ptr<Card>> cards;
    long decode_calls = 0, batch_calls = 0;
};

static void run(void * user, void * stream, int, const float * x, const int32_t * ids, const float * w, float * out,
                int64_t n_in, int64_t k, int64_t nt, int64_t n_out) {
    auto * L = (Layer *) user;
    Card * C = L->card;
    hipStream_t st = (hipStream_t) stream;
    const int64_t routes = k * nt;
    L->ids.resize((size_t) routes);
    L->w.resize((size_t) routes);
    (void) hipMemcpyAsync(L->ids.data(), ids, (size_t) routes * 4, hipMemcpyDeviceToHost, st);
    (void) hipMemcpyAsync(L->w.data(), w, (size_t) routes * 4, hipMemcpyDeviceToHost, st);
    C->x16.need((size_t) (n_in * nt));
    f32_to_f16<<<(unsigned) std::min<int64_t>(1024, (n_in * nt + 255) / 256), 256, 0, st>>>(x, C->x16.p, n_in * nt);
    (void) hipStreamSynchronize(st);
    if (routes <= kSmallRoutes) {
        L->owner->decode_calls++;
        std::vector<Exl3Mat> g((size_t) routes), u((size_t) routes), d((size_t) routes);
        L->in_rows.resize((size_t) routes);
        for (int64_t r = 0; r < routes; ++r) {
            const int e = L->ids[(size_t) r];
            g[(size_t) r] = L->gate[(size_t) e]; u[(size_t) r] = L->up[(size_t) e]; d[(size_t) r] = L->down[(size_t) e];
            L->in_rows[(size_t) r] = (int) (r / k);
        }
        C->idev.need((size_t) routes);
        C->rows16.need((size_t) (routes * n_out));
        (void) hipMemcpyAsync(C->idev.p, L->in_rows.data(), (size_t) routes * 4, hipMemcpyHostToDevice, st);
        strata::kernels::exl3_moe_rows_indexed(g.data(), u.data(), d.data(), (int) routes, (const uint16_t *) C->x16.p,
                                               C->idev.p, (uint16_t *) C->rows16.p, st, *C->ws);
        dim3 grid((unsigned) ((n_out + 255) / 256), (unsigned) nt);
        weighted_sum_tokens<<<grid, 256, 0, st>>>(C->rows16.p, w, (int) k, (int) n_out, out);
        (void) hipStreamSynchronize(st);    // the host vectors above are read by the entry until here
        return;
    }
    L->owner->batch_calls++;
    // group the routes by expert: rows (token indices) and their weights, expert by expert
    const int NE = (int) L->gate.size();
    std::vector<int> count((size_t) NE + 1, 0);
    for (int64_t r = 0; r < routes; ++r) count[(size_t) L->ids[(size_t) r] + 1]++;
    for (int e = 0; e < NE; ++e) count[(size_t) e + 1] += count[(size_t) e];
    L->grp_first = count;
    L->grp_tok.resize((size_t) routes);
    L->grp_w.resize((size_t) routes);
    std::vector<int> at(count.begin(), count.end() - 1);
    for (int64_t r = 0; r < routes; ++r) {
        const int e = L->ids[(size_t) r], p = at[(size_t) e]++;
        L->grp_tok[(size_t) p] = (int) (r / k);
        L->grp_w[(size_t) p] = L->w[(size_t) r];
    }
    C->idev.need((size_t) routes);
    C->wdev.need((size_t) routes);
    (void) hipMemcpyAsync(C->idev.p, L->grp_tok.data(), (size_t) routes * 4, hipMemcpyHostToDevice, st);
    (void) hipMemcpyAsync(C->wdev.p, L->grp_w.data(), (size_t) routes * 4, hipMemcpyHostToDevice, st);
    (void) hipMemsetAsync(out, 0, (size_t) (nt * n_out) * 4, st);
    int maxr = 0;
    for (int e = 0; e < NE; ++e) maxr = std::max(maxr, L->grp_first[(size_t) e + 1] - L->grp_first[(size_t) e]);
    C->rows32.need((size_t) maxr * n_out);
    for (int e = 0; e < NE; ++e) {
        const int f = L->grp_first[(size_t) e], n = L->grp_first[(size_t) e + 1] - f;
        if (!n) continue;
        const Exl3Mat & G = L->gate[(size_t) e], & U = L->up[(size_t) e], & D = L->down[(size_t) e];
        if (!strata::kernels::exl3_moe_group_wmma(G, U, D, n, (const uint16_t *) C->x16.p, C->idev.p + f, C->rows32.p, st, *C->ws))
            strata::kernels::exl3_moe_group_gemm(G, U, D, n, (const uint16_t *) C->x16.p, C->idev.p + f, C->rows32.p, st, *C->ws);
        dim3 grid((unsigned) ((n_out + 255) / 256), (unsigned) n);
        scatter_add_rows<<<grid, 256, 0, st>>>(C->rows32.p, C->idev.p + f, C->wdev.p + f, n, (int) n_out, out);
    }
    (void) hipStreamSynchronize(st);
}

Exl3Experts * exl3_open(const std::string & dir, std::string & err) {
    try {
        auto * x = new Exl3Experts;
        x->model = std::make_unique<strata::Exl3Model>(dir);
        return x;
    } catch (const std::exception & e) { err = e.what(); return nullptr; }
}

bool exl3_load_layer(Exl3Experts * x, int layer, int n_expert, size_t & bytes, std::string & err) {
    try {
        auto L = std::make_unique<Layer>();
        L->layer = layer;
        L->owner = x;
        (void) hipGetDevice(&L->device);
        auto put = [&](size_t n, const void * src) -> void * {
            void * p = nullptr;
            if (hipMalloc(&p, n) != hipSuccess) throw std::runtime_error("exl3: out of device memory");
            L->allocs.push_back(p);
            if (hipMemcpy(p, src, n, hipMemcpyHostToDevice) != hipSuccess) throw std::runtime_error("exl3: upload failed");
            bytes += n;
            return p;
        };
        auto mat = [&](const std::string & name) {
            const strata::Exl3Linear & l = x->model->linear(name);
            Exl3Mat M;
            M.trellis = (const uint16_t *) put((size_t) l.ki * l.nj * l.words() * 2, l.trellis);
            M.suh = (const uint16_t *) put((size_t) l.in() * 2, l.suh);
            M.svh = (const uint16_t *) put((size_t) l.out() * 2, l.svh);
            M.ki = l.ki; M.nj = l.nj; M.bits = l.bits; M.frac = l.frac; M.cb = l.cb; M.layout = l.layout;
            return M;
        };
        const std::string pre = "model.layers." + std::to_string(layer) + ".mlp.experts.";
        for (int e = 0; e < n_expert; ++e) {
            const std::string b = pre + std::to_string(e);
            L->gate.push_back(mat(b + ".gate_proj"));
            L->up.push_back(mat(b + ".up_proj"));
            L->down.push_back(mat(b + ".down_proj"));
        }
        auto & C = x->cards[L->device];
        if (!C) {
            C = std::make_unique<Card>();
            C->ws = std::make_unique<Exl3MoeWorkspace>();
            const int n_in = L->gate[0].ki * 16, n_ff = L->gate[0].nj * 16, n_out = L->down[0].nj * 16;
            C->ws->reserve(kSmallRoutes, n_in, n_ff, n_out, true);
        }
        L->card = C.get();
        x->layers[layer] = std::move(L);
        return true;
    } catch (const std::exception & e) { err = std::string("layer ") + std::to_string(layer) + ": " + e.what(); return false; }
}

uint64_t exl3_layer_bytes(Exl3Experts * x, int layer, int n_expert) {
    uint64_t b = 0;
    const std::string pre = "model.layers." + std::to_string(layer) + ".mlp.experts.";
    static const char * P[3] = { ".gate_proj", ".up_proj", ".down_proj" }, * S[3] = { ".trellis", ".suh", ".svh" };
    for (int e = 0; e < n_expert; ++e)
        for (auto * p : P)
            for (auto * s : S) {
                std::string path; size_t off = 0, n = 0;
                if (x->model->locate(pre + std::to_string(e) + p + s, path, off, n)) b += n;
            }
    return b;
}

ggml_ext_moe_fn exl3_fn() { return &run; }
void * exl3_user(Exl3Experts * x, int layer) {
    auto it = x->layers.find(layer);
    return it == x->layers.end() ? nullptr : it->second.get();
}
void exl3_stats(Exl3Experts * x, long & d, long & b) { d = x->decode_calls; b = x->batch_calls; }
void exl3_close(Exl3Experts * x) { delete x; }

}  // namespace hy4x

#else

namespace hy4x {
struct Exl3Experts {};
Exl3Experts * exl3_open(const std::string &, std::string & err) {
    err = "this build has no EXL3 experts (configure with -DALMOND_STRATA_DIR=<the Strata fork>)";
    return nullptr;
}
bool exl3_load_layer(Exl3Experts *, int, int, size_t &, std::string & err) { err = "no EXL3"; return false; }
uint64_t exl3_layer_bytes(Exl3Experts *, int, int) { return 0; }
ggml_ext_moe_fn exl3_fn() { return nullptr; }
void * exl3_user(Exl3Experts *, int) { return nullptr; }
void exl3_stats(Exl3Experts *, long & d, long & b) { d = b = 0; }
void exl3_close(Exl3Experts *) {}
}  // namespace hy4x

#endif
