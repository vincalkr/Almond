// test_ds41_kvgather --cuda - ggml_dsv41_kv_gather (tools/v41/ggml/dsv41-kv-gather.patch, ALMOND_KV_GATHER) against
// the composite build_attn uses (ring cast, concat with the pass's new rows, window get_rows, compressed get_rows,
// K / mask concats, pad + fill, the two F16 casts): K and mask must match BIT FOR BIT, for every cache type the op takes
// (NVFP4 for the compressed rows, --kv-fp4), with and without compressed rows, for one token (decode) and for a
// prompt pass of several tokens (ALMOND_KV_GATHER_PF).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#if defined(GGML_USE_CUDA)
#include "ggml-cuda.h"
#endif

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    bool cuda = argc > 1 && std::string(argv[1]) == "--cuda";
    ggml_backend_t be = nullptr;
#if defined(GGML_USE_CUDA)
    if (cuda) be = ggml_backend_cuda_init(0);
#endif
    if (!be) { std::printf("needs --cuda (the op is CUDA-only)\n"); return 2; }
    const int64_t DH = 512, RAW = 128, SWA = 128, NCOMP = 3000;
    int fails = 0, cases = 0;
    for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_NVFP4 })
    for (int64_t N : { (int64_t) 1, (int64_t) 5 })
    for (int64_t K : { (int64_t) 0, (int64_t) 7, (int64_t) 512, (int64_t) 1000 }) {
        const ggml_type tr = t == GGML_TYPE_NVFP4 ? GGML_TYPE_Q8_0 : t;   // NVFP4 only for the compressed rows
        std::mt19937_64 rng(20261209 + K + t + 31 * N);
        std::normal_distribution<float> nd(0.0f, 2.0f);
        ggml_init_params ip = { ggml_tensor_overhead() * 96 + ggml_graph_overhead() * 2, nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * rawf = ggml_new_tensor_2d(c, GGML_TYPE_F32, DH, RAW);
        ggml_tensor * compf = ggml_new_tensor_2d(c, GGML_TYPE_F32, DH, NCOMP);
        ggml_tensor * raw = ggml_new_tensor_2d(c, tr, DH, RAW);
        ggml_tensor * comp = ggml_new_tensor_2d(c, t, DH, NCOMP);
        ggml_tensor * kv = ggml_new_tensor_2d(c, GGML_TYPE_F32, DH, N);
        ggml_tensor * widx = ggml_new_tensor_1d(c, GGML_TYPE_I32, SWA * N);
        ggml_tensor * wmask = ggml_new_tensor_2d(c, GGML_TYPE_F32, SWA, N);
        ggml_tensor * sel = ggml_new_tensor_2d(c, GGML_TYPE_I32, K ? K : 1, N);
        ggml_tensor * selm = ggml_new_tensor_2d(c, GGML_TYPE_F32, K ? K : 1, N);
        ggml_tensor * rid = ggml_new_tensor_1d(c, GGML_TYPE_I32, NCOMP);
        // composite (ds41_dense.cpp build_attn)
        ggml_tensor * wsrc = ggml_concat(c, tr == GGML_TYPE_F32 ? raw : ggml_cast(c, raw, GGML_TYPE_F32), kv, 1);
        ggml_tensor * Kw = ggml_reshape_3d(c, ggml_get_rows(c, wsrc, widx), DH, SWA, N);
        ggml_tensor * Kall = Kw, * Mall = wmask;
        if (K) {
            ggml_tensor * Kc = ggml_reshape_3d(c, ggml_get_rows(c, comp, ggml_reshape_1d(c, sel, K * N)), DH, K, N);
            Kall = ggml_concat(c, Kw, Kc, 1);
            Mall = ggml_concat(c, wmask, selm, 0);
        }
        int64_t M = Kall->ne[1];
        if (M % 256) {
            const int64_t pad = 256 - M % 256;
            Kall = ggml_pad(c, Kall, 0, (int) pad, 0, 0);
            Mall = ggml_concat(c, Mall, ggml_fill(c, ggml_new_tensor_2d(c, GGML_TYPE_F32, pad, N), -INFINITY), 0);
            M += pad;
        }
        ggml_tensor * k_ref = ggml_cast(c, ggml_reshape_4d(c, Kall, DH, M, 1, N), GGML_TYPE_F16);
        ggml_tensor * m_ref = ggml_cast(c, ggml_reshape_4d(c, Mall, M, 1, 1, N), GGML_TYPE_F16);
        ggml_tensor * kg = ggml_dsv41_kv_gather(c, raw, kv, widx, wmask, K ? comp : nullptr, K ? sel : nullptr, K ? selm : nullptr, M);
        ggml_tensor * fill_raw = ggml_set_rows(c, raw, rawf, ggml_view_1d(c, rid, RAW, 0));
        ggml_tensor * fill_comp = ggml_set_rows(c, comp, compf, rid);
        ggml_set_output(k_ref); ggml_set_output(m_ref); ggml_set_output(kg);
        ggml_cgraph * g0 = ggml_new_graph(c);
        ggml_build_forward_expand(g0, fill_raw);
        ggml_build_forward_expand(g0, fill_comp);
        ggml_cgraph * g1 = ggml_new_graph(c);
        ggml_build_forward_expand(g1, k_ref);
        ggml_build_forward_expand(g1, m_ref);
        ggml_build_forward_expand(g1, kg);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<float> v((size_t) (DH * NCOMP));
        for (auto & x : v) x = nd(rng) * (1.0f + std::fabs(nd(rng)));
        ggml_backend_tensor_set(rawf, v.data(), 0, ggml_nbytes(rawf));
        ggml_backend_tensor_set(compf, v.data() + 7, 0, ggml_nbytes(compf) - 7 * 4);
        ggml_backend_tensor_set(kv, v.data() + 11, 0, ggml_nbytes(kv));
        std::vector<int32_t> ids((size_t) NCOMP);
        for (int64_t i = 0; i < NCOMP; ++i) ids[(size_t) i] = (int32_t) i;
        ggml_backend_tensor_set(rid, ids.data(), 0, ggml_nbytes(rid));
        std::vector<int32_t> wi((size_t) (SWA * N)), si((size_t) ((K ? K : 1) * N));
        std::vector<float> wm((size_t) (SWA * N)), sm((size_t) ((K ? K : 1) * N));
        std::uniform_int_distribution<int> ri(0, (int) (RAW + N - 1)), ci(0, (int) NCOMP - 1), b(0, 3);
        for (int64_t i = 0; i < SWA * N; ++i) { wi[i] = i % SWA == SWA - 1 ? (int) (RAW + i / SWA) : ri(rng); wm[i] = b(rng) ? 0.0f : -INFINITY; }
        for (auto & x : si) x = ci(rng);
        for (auto & x : sm) x = b(rng) ? 0.0f : -INFINITY;
        ggml_backend_tensor_set(widx, wi.data(), 0, ggml_nbytes(widx));
        ggml_backend_tensor_set(wmask, wm.data(), 0, ggml_nbytes(wmask));
        ggml_backend_tensor_set(sel, si.data(), 0, ggml_nbytes(sel));
        ggml_backend_tensor_set(selm, sm.data(), 0, ggml_nbytes(selm));
        ggml_backend_graph_compute(be, g0);
        ggml_backend_graph_compute(be, g1);
        std::vector<uint16_t> kr((size_t) (DH * M * N)), mr((size_t) (M * N)), out((size_t) ggml_nelements(kg));
        ggml_backend_tensor_get(k_ref, kr.data(), 0, ggml_nbytes(k_ref));
        ggml_backend_tensor_get(m_ref, mr.data(), 0, ggml_nbytes(m_ref));
        ggml_backend_tensor_get(kg, out.data(), 0, ggml_nbytes(kg));
        int64_t dk = 0, dm = 0;
        for (int64_t i = 0; i < DH * M * N; ++i) dk += kr[i] != out[i];
        for (int64_t i = 0; i < M * N; ++i) dm += mr[i] != out[DH * M * N + i];
        ++cases;
        const bool ok = dk == 0 && dm == 0;
        fails += !ok;
        std::printf("%-5s n %lld K %4lld M %4lld: K differs %lld / %lld, mask %lld / %lld  %s\n", ggml_type_name(t), (long long) N,
                    (long long) K, (long long) M, (long long) dk, (long long) (DH * M * N), (long long) dm, (long long) (M * N), ok ? "ok" : "FAIL");
        ggml_backend_buffer_free(buf);
        ggml_free(c);
    }
    std::printf("%d / %d cases bit-exact\n", cases - fails, cases);
    ggml_backend_free(be);
    return fails ? 1 : 0;
}
