// tools/models/hy4/exl3/exl3_layer_probe.cpp - one Hy4-flash MoE layer's routed experts, EXL3 (src/exl3's kernels) against
// GGUF quantizations: the same token through the same k experts, error from a reference GGUF (the Q8_0), and the
// EXL3 kernel's time for one token. A measurement step for running EXL3 experts inside Almond (docs/hy4/EXL3.md).
//
//   exl3_layer_probe EXL3_DIR LAYER REF.gguf OTHER.gguf [TRIALS]
//
// x is a random unit-RMS vector per trial (the layer's real inputs are normalized before the experts; their
// distribution is not), the k = 16 experts and their weights drawn at random. Errors are relative L2 against the
// reference's output, computed in float on the CPU from each file's dequantized rows.
#include "almond/artifact/gguf_reader.hpp"
#include "almond/exl3/artifact/exl3_model.hpp"
#include "almond/exl3/kernels/exl3.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using almond::exl3::kernels::Exl3Mat;

static void die(const char * m) { std::fprintf(stderr, "exl3_layer_probe: %s\n", m); std::exit(1); }
#define HC(x) do { if ((x) != hipSuccess) die(#x); } while (0)

static Exl3Mat upload(const almond::exl3::Exl3Linear & L) {
    auto put = [](size_t n, const void * src) { void * p = nullptr; HC(hipMalloc(&p, n)); HC(hipMemcpy(p, src, n, hipMemcpyHostToDevice)); return p; };
    Exl3Mat M;
    M.trellis = (const uint16_t *) put((size_t) L.ki * L.nj * L.words() * 2, L.trellis);
    M.suh = (const uint16_t *) put((size_t) L.in() * 2, L.suh);
    M.svh = (const uint16_t *) put((size_t) L.out() * 2, L.svh);
    M.ki = L.ki; M.nj = L.nj; M.bits = L.bits; M.frac = L.frac; M.cb = L.cb; M.layout = L.layout;
    return M;
}

// One expert of a GGUF [n_in, n_out, n_expert] tensor as floats, row-major [n_out][n_in].
static std::vector<float> rows(const almond::GgufModel & m, const std::string & name, int e, int64_t & n_in, int64_t & n_out) {
    size_t sh = 0;
    const auto * t = m.find(name, &sh);
    if (!t) die(("no tensor " + name).c_str());
    n_in = (int64_t) t->shape[0]; n_out = (int64_t) t->shape[1];
    const auto * tr = ggml_get_type_traits((ggml_type) t->type);
    const size_t rb = ggml_row_size((ggml_type) t->type, n_in);
    const uint8_t * p = m.shard(sh).tensor_data(*t) + (size_t) e * n_out * rb;
    std::vector<float> f((size_t) (n_in * n_out));
    if (t->type == GGML_TYPE_F32) std::memcpy(f.data(), p, f.size() * 4);
    else for (int64_t r = 0; r < n_out; ++r) tr->to_float(p + r * rb, f.data() + r * n_in, n_in);
    return f;
}

static void matvec(const std::vector<float> & W, const float * x, int64_t n_in, int64_t n_out, float * y) {
    for (int64_t r = 0; r < n_out; ++r) {
        double s = 0; const float * w = W.data() + r * n_in;
        for (int64_t c = 0; c < n_in; ++c) s += (double) w[c] * x[c];
        y[r] = (float) s;
    }
}

// sum_i w_i down_e(silu(gate_e x) * up_e x), on the CPU from a GGUF
static std::vector<float> ffn_gguf(const almond::GgufModel & m, int layer, const std::vector<int> & ids,
                                   const std::vector<float> & w, const std::vector<float> & x) {
    const std::string b = "blk." + std::to_string(layer) + ".";
    std::vector<float> out;
    for (size_t i = 0; i < ids.size(); ++i) {
        int64_t ni, nf, nf2, no;
        auto G = rows(m, b + "ffn_gate_exps.weight", ids[i], ni, nf);
        auto U = rows(m, b + "ffn_up_exps.weight", ids[i], ni, nf2);
        std::vector<float> g((size_t) nf), u((size_t) nf);
        matvec(G, x.data(), ni, nf, g.data());
        matvec(U, x.data(), ni, nf, u.data());
        for (int64_t j = 0; j < nf; ++j) g[(size_t) j] = g[(size_t) j] / (1.0f + std::exp(-g[(size_t) j])) * u[(size_t) j];
        int64_t nff;
        auto D = rows(m, b + "ffn_down_exps.weight", ids[i], nff, no);
        if (out.empty()) out.assign((size_t) no, 0.0f);
        std::vector<float> d((size_t) no);
        matvec(D, g.data(), nff, no, d.data());
        for (int64_t j = 0; j < no; ++j) out[(size_t) j] += w[i] * d[(size_t) j];
    }
    return out;
}

static double rel(const std::vector<float> & a, const std::vector<float> & ref) {
    double e = 0, n = 0;
    for (size_t i = 0; i < ref.size(); ++i) { e += (double) (a[i] - ref[i]) * (a[i] - ref[i]); n += (double) ref[i] * ref[i]; }
    return std::sqrt(e / std::max(n, 1e-30));
}

int main(int argc, char ** argv) {
    if (argc < 5) die("usage: exl3_layer_probe EXL3_DIR LAYER REF.gguf OTHER.gguf [TRIALS]");
    const std::string dir = argv[1];
    const int layer = std::atoi(argv[2]), trials = argc > 5 ? std::atoi(argv[5]) : 8, K = 16, NE = 512;
    ggml_cpu_init();
    auto ref = almond::GgufModel::open(argv[3]);
    auto oth = almond::GgufModel::open(argv[4]);
    almond::exl3::Exl3Model em(dir);
    std::mt19937 rng(1234 + layer);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> ue(0, NE - 1);

    // all the experts the trials route to, uploaded once
    std::vector<std::vector<int>> tid((size_t) trials);
    std::vector<std::vector<float>> tw((size_t) trials), tx((size_t) trials);
    std::vector<Exl3Mat> G(NE), U(NE), D(NE);
    std::vector<bool> up(NE, false);
    const std::string pre = "model.layers." + std::to_string(layer) + ".mlp.experts.";
    int n_in = 0, n_out = 0, n_ff = 0;
    for (int t = 0; t < trials; ++t) {
        while ((int) tid[(size_t) t].size() < K) {
            int e = ue(rng); bool dup = false;
            for (int q : tid[(size_t) t]) dup |= q == e;
            if (!dup) tid[(size_t) t].push_back(e);
        }
        float s = 0;
        for (int i = 0; i < K; ++i) { float v = std::fabs(nd(rng)) + 0.05f; tw[(size_t) t].push_back(v); s += v; }
        for (auto & v : tw[(size_t) t]) v /= s;
        for (int e : tid[(size_t) t]) if (!up[(size_t) e]) {
            const std::string b = pre + std::to_string(e);
            G[(size_t) e] = upload(em.linear(b + ".gate_proj"));
            U[(size_t) e] = upload(em.linear(b + ".up_proj"));
            D[(size_t) e] = upload(em.linear(b + ".down_proj"));
            up[(size_t) e] = true;
        }
    }
    n_in = G[(size_t) tid[0][0]].ki * 16; n_ff = G[(size_t) tid[0][0]].nj * 16; n_out = D[(size_t) tid[0][0]].nj * 16;
    std::printf("layer %d: EXL3 experts %d -> %d -> %d, bits gate %d up %d down %d, k %d, %d trials\n", layer, n_in, n_ff,
                n_out, G[(size_t) tid[0][0]].bits, U[(size_t) tid[0][0]].bits, D[(size_t) tid[0][0]].bits, K, trials);

    almond::exl3::kernels::Exl3MoeWorkspace ws;
    ws.reserve(K, n_in, n_ff, n_out);
    uint16_t * dx = nullptr, * dout = nullptr;
    float * dw = nullptr;
    HC(hipMalloc(&dx, (size_t) n_in * 2)); HC(hipMalloc(&dout, (size_t) n_out * 2)); HC(hipMalloc(&dw, K * 4));
    hipStream_t st; HC(hipStreamCreate(&st));
    double e_exl3 = 0, e_oth = 0, us = 0;
    for (int t = 0; t < trials; ++t) {
        auto & x = tx[(size_t) t];
        x.resize((size_t) n_in);
        for (auto & v : x) v = nd(rng);
        std::vector<__half> xh((size_t) n_in);
        for (int i = 0; i < n_in; ++i) { xh[(size_t) i] = __float2half(x[(size_t) i]); x[(size_t) i] = __half2float(xh[(size_t) i]); }
        HC(hipMemcpy(dx, xh.data(), (size_t) n_in * 2, hipMemcpyHostToDevice));
        std::vector<Exl3Mat> g, u, d;
        for (int e : tid[(size_t) t]) { g.push_back(G[(size_t) e]); u.push_back(U[(size_t) e]); d.push_back(D[(size_t) e]); }
        HC(hipMemcpy(dw, tw[(size_t) t].data(), K * 4, hipMemcpyHostToDevice));
        // host weights: exl3_moe_ffn takes `weights` as a host array (see Exl3ExpertStore::run)
        almond::exl3::kernels::exl3_moe_ffn(g.data(), u.data(), d.data(), tw[(size_t) t].data(), K, dx, dout, st, &ws);
        HC(hipStreamSynchronize(st));
        const int R = 50;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < R; ++r) almond::exl3::kernels::exl3_moe_ffn(g.data(), u.data(), d.data(), tw[(size_t) t].data(), K, dx, dout, st, &ws);
        HC(hipStreamSynchronize(st));
        us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / R;
        std::vector<__half> oh((size_t) n_out);
        HC(hipMemcpy(oh.data(), dout, (size_t) n_out * 2, hipMemcpyDeviceToHost));
        std::vector<float> ye((size_t) n_out);
        for (int i = 0; i < n_out; ++i) ye[(size_t) i] = __half2float(oh[(size_t) i]);
        auto yr = ffn_gguf(ref, layer, tid[(size_t) t], tw[(size_t) t], x);
        auto yo = ffn_gguf(oth, layer, tid[(size_t) t], tw[(size_t) t], x);
        const double a = rel(ye, yr), b = rel(yo, yr);
        std::printf("trial %d: rel L2 from the reference: EXL3 %.4f, other %.4f\n", t, a, b);
        e_exl3 += a; e_oth += b;
    }
    std::printf("layer %d mean rel L2 from the reference: EXL3 %.4f, other %.4f; EXL3 kernel %.1f us per token (k %d)\n",
                layer, e_exl3 / trials, e_oth / trials, us / trials, K);
    return 0;
}
