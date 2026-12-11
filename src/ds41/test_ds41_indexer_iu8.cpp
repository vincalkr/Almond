// test_ds41_indexer_iu8 OUT.f32 - the lightning indexer (32 heads x 128) over MXFP4 keys, on the GPU, against a double
// reference on the host.  The queries are fake-quantized to FP4_POW2_32 and the keys written into an MXFP4 cache, as
// the engine does with --kv-fp4; a few positions are masked (-inf).  Run it with and without GGML_HIP_INDEXER_IU8=1
// (ggml's opt-in integer WMMA kernel on RDNA3): it prints the largest relative error against the reference and
// writes the scores to OUT.f32 so the two runs can be compared.
#include "ds41_ops.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace almond::v41;

int main(int argc, char ** argv) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) { std::printf("no GPU backend\n"); return 2; }
    const int64_t D = 128, H = 32, N = 37, NKV = 1000;   // odd sizes: partial token pairs and key tiles
    std::mt19937_64 rng(20261211);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> ex(-8, 4);
    std::vector<float> xq((size_t) (D * H * N)), xk((size_t) (D * NKV)), xw((size_t) (H * N));
    for (int64_t r = 0; r < H * N; ++r) {
        const float s = std::ldexp(1.0f, ex(rng));
        for (int64_t i = 0; i < D; ++i) xq[(size_t) (r * D + i)] = nd(rng) * s;
    }
    for (int64_t r = 0; r < NKV; ++r) {
        const float s = std::ldexp(1.0f, ex(rng));
        for (int64_t i = 0; i < D; ++i) xk[(size_t) (r * D + i)] = (r % 53 == 7 && i < 32) ? 0.0f : nd(rng) * s;
    }
    for (auto & v : xw) v = nd(rng) * 0.1f;
    std::vector<uint16_t> xm((size_t) (NKV * N));
    for (int64_t t = 0; t < N; ++t)
        for (int64_t i = 0; i < NKV; ++i) {
            const float m = i > NKV - 1 - t * 20 ? -INFINITY : 0.0f;   // each token sees fewer keys
            xm[(size_t) (t * NKV + i)] = ggml_fp32_to_fp16(m);
        }

    ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, H, N);
    ggml_tensor * kin = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, NKV);
    ggml_tensor * idx = ggml_new_tensor_1d(c, GGML_TYPE_I32, NKV);
    ggml_tensor * cache = ggml_new_tensor_2d(c, GGML_TYPE_MXFP4, D, NKV);
    ggml_tensor * w = ggml_new_tensor_2d(c, GGML_TYPE_F32, H, N);
    ggml_tensor * m = ggml_new_tensor_2d(c, GGML_TYPE_F16, NKV, N);
    for (ggml_tensor * t : { q, kin, idx, w, m }) ggml_set_input(t);
    ggml_tensor * fq = ggml_dsv41_fake_quant(c, q, (int) Ds41Quant::FP4_POW2_32);
    ggml_tensor * fk = ggml_dsv41_fake_quant(c, kin, (int) Ds41Quant::FP4_POW2_32);
    ggml_tensor * wrote = ggml_set_rows(c, cache, fk, idx);
    ggml_tensor * ks = ggml_view_3d(c, wrote, D, 1, NKV, wrote->nb[1], wrote->nb[1], 0);
    ggml_tensor * sc = ggml_lightning_indexer(c, fq, ks, w, m);
    ggml_set_output(fq); ggml_set_output(fk); ggml_set_output(sc);
    ggml_cgraph * gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, fq);
    ggml_build_forward_expand(gf, fk);
    ggml_build_forward_expand(gf, sc);
    ggml_backend_buffer_t cb = ggml_backend_alloc_ctx_tensors_from_buft(c, ggml_backend_get_default_buffer_type(be));
    (void) cb;
    ggml_gallocr_t al = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(al, gf)) { std::printf("alloc failed\n"); return 1; }
    std::vector<int32_t> ids((size_t) NKV);
    for (int64_t r = 0; r < NKV; ++r) ids[(size_t) r] = (int32_t) r;
    ggml_backend_tensor_set(q, xq.data(), 0, xq.size() * 4);
    ggml_backend_tensor_set(kin, xk.data(), 0, xk.size() * 4);
    ggml_backend_tensor_set(idx, ids.data(), 0, ids.size() * 4);
    ggml_backend_tensor_set(w, xw.data(), 0, xw.size() * 4);
    ggml_backend_tensor_set(m, xm.data(), 0, xm.size() * 2);
    ggml_backend_graph_compute(be, gf);
    std::vector<float> aq(xq.size()), ak(xk.size()), out((size_t) (NKV * N));
    ggml_backend_tensor_get(fq, aq.data(), 0, aq.size() * 4);
    ggml_backend_tensor_get(fk, ak.data(), 0, ak.size() * 4);
    ggml_backend_tensor_get(sc, out.data(), 0, out.size() * 4);

    double worst = 0.0;
    int64_t inf_bad = 0;
    for (int64_t t = 0; t < N; ++t)
        for (int64_t i = 0; i < NKV; ++i) {
            const float mk = ggml_fp16_to_fp32(xm[(size_t) (t * NKV + i)]);
            const float got = out[(size_t) (t * NKV + i)];
            if (std::isinf(mk)) { inf_bad += !(std::isinf(got) && got < 0); continue; }
            double s = 0.0, sabs = 0.0;
            for (int64_t h = 0; h < H; ++h) {
                double d = 0.0;
                for (int64_t e = 0; e < D; ++e) d += (double) aq[(size_t) ((t * H + h) * D + e)] * (double) ak[(size_t) (i * D + e)];
                const double r = std::max(d, 0.0) * (double) xw[(size_t) (t * H + h)];
                s += r; sabs += std::fabs(r);
            }
            const double rel = std::fabs((double) got - s) / std::max(sabs, 1e-30);
            worst = std::max(worst, rel);
        }
    std::printf("indexer %s: %lld x %lld scores, worst error / sum|terms| %.3e, masked not -inf %lld\n",
                std::getenv("GGML_HIP_INDEXER_IU8") ? "IU8" : "default", (long long) N, (long long) NKV, worst, (long long) inf_bad);
    if (argc > 1) { FILE * f = std::fopen(argv[1], "wb"); std::fwrite(out.data(), 4, out.size(), f); std::fclose(f); }
    ggml_gallocr_free(al);
    ggml_free(c);
    ggml_backend_free(be);
    return worst < 1e-5 && inf_bad == 0 ? 0 : 1;
}
