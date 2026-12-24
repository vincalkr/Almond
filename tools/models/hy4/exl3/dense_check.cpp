// tools/models/hy4/exl3/dense_check.cpp - phase B's check of one dense trunk linear run from its EXL3 trellis (--exl3-dense,
// src/hy4/hy4_exl3.cu): the ggml_ext_moe function on a card, for a few tokens (the multi-row GEMV) and for a prompt
// step (reconstruction + hipBLAS), against the CPU reference decode times the same inputs, in double.
//
//   dense_check PACK_DIR MTP.gguf NAME [NAME ...]        e.g. blk.1.attn_q_a.weight
#include "hy4_pack.hpp"
#include "hy4_exl3.hpp"
#include "almond/exl3/kernels/cpu/exl3.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static float h2f(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t u;
    if (e == 0) { if (!m) u = s; else { int ee = -1; uint32_t mm = m; do { ++ee; mm <<= 1; } while (!(mm & 0x400)); u = s | ((uint32_t) (127 - 15 - ee) << 23) | ((mm & 0x3ff) << 13); } }
    else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    float f; std::memcpy(&f, &u, 4); return f;
}

int main(int argc, char ** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: dense_check PACK_DIR MTP.gguf NAME [NAME ...]\n"); return 2; }
    std::string err;
    hy4p::Pack * pk = hy4p::pack_open(argv[1], argv[2], true, err, true);
    if (!pk) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    (void) hipSetDevice(0);
    hipStream_t st; (void) hipStreamCreate(&st);
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0;
    for (int a = 3; a < argc; ++a) {
        const hy4p::PackLinear * l = hy4p::pack_linear(pk, argv[a]);
        if (!l) { std::printf("%s: not kept in the pack\n", argv[a]); ++bad; continue; }
        const int64_t in = (int64_t) l->ki * 16, wide = (int64_t) l->nj * 16, out = l->out;
        std::vector<uint16_t> W((size_t) (in * wide));
        almond::exl3::kernels::cpu::exl3_reconstruct_weight(l->trellis, l->ki, l->nj, l->bits,
            (almond::exl3::kernels::cpu::Exl3Codebook) l->cb, l->suh, l->svh, W.data());
        hy4x::DenseHost h{ l->trellis, l->suh, l->svh, l->ki, l->nj, l->bits, l->cb, l->out };
        void * u = hy4x::exl3_dense_upload(0, h, err);
        if (!u || !hy4x::exl3_dense_reserve(0, in * wide, in, 1024, err, wide)) { std::printf("%s: %s\n", argv[a], err.c_str()); return 1; }
        for (int64_t nt : { (int64_t) 1, (int64_t) 4, (int64_t) 1024 }) {
            std::vector<float> x((size_t) (in * nt)), y((size_t) (out * nt));
            for (auto & v : x) v = nd(rng);
            float * dx, * dy;
            (void) hipMalloc(&dx, x.size() * 4); (void) hipMalloc(&dy, y.size() * 4);
            (void) hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice);
            hy4x::exl3_dense_fn()(u, st, 0, dx, nullptr, nullptr, dy, in, 1, nt, out);
            (void) hipStreamSynchronize(st);
            (void) hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost);
            double e = 0, s = 0;
            for (int64_t t = 0; t < std::min<int64_t>(nt, 16); ++t)
                for (int64_t o = 0; o < out; ++o) {
                    double r = 0;
                    for (int64_t i = 0; i < in; ++i) r += (double) h2f(W[(size_t) (i * wide + o)]) * x[(size_t) (t * in + i)];
                    const double d = y[(size_t) (t * out + o)] - r;
                    e += d * d; s += r * r;
                }
            const double rel = std::sqrt(e / std::max(s, 1e-30));
            bad += rel > 0.01;
            std::printf("%-36s %lldx%lld (%d bits) nt %5lld: rel L2 %.6f%s\n", argv[a], (long long) in, (long long) out, l->bits,
                        (long long) nt, rel, rel > 0.01 ? "  <-- wrong" : "");
            (void) hipFree(dx); (void) hipFree(dy);
        }
    }
    hy4p::pack_close(pk);
    return bad ? 1 : 0;
}
