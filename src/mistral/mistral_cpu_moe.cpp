#include "mistral_cpu_moe.hpp"

#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#define ALMOND_CPU_PAUSE() _mm_pause()
#else
#define ALMOND_CPU_PAUSE() ((void)0)
#endif

namespace almond::mistral {

namespace {

constexpr int QK = 32;
constexpr size_t MXFP4_BLOCK_BYTES = 17;  // 1 byte e8m0 + 16 bytes qs

// 2x E2M1 integer values shifted by +12 so they are unsigned in [0, 24] for VNNI dpbusd
alignas(64) constexpr uint8_t kLutShift12[64] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

inline float e8m0_to_fp32_half(uint8_t e) {
    uint32_t bits;
    if (e < 2) {
        bits = 0x00200000u << e;
    } else {
        bits = (uint32_t) (e - 1) << 23;
    }
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

inline void quantize_f32_to_q8(const float* src, int n, int8_t* dst_q, float* dst_d, int32_t* dst_sum) {
    const int nb = n / QK;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512i vlo = _mm512_set1_epi32(-127);
    const __m512i vhi = _mm512_set1_epi32(127);
    const __m256i vzero256 = _mm256_setzero_si256();
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * QK;
        const __m512 v0 = _mm512_loadu_ps(x);
        const __m512 v1 = _mm512_loadu_ps(x + 16);
        const __m512 am = _mm512_max_ps(_mm512_and_ps(v0, vabs_mask), _mm512_and_ps(v1, vabs_mask));
        const float amax = _mm512_reduce_max_ps(am);
        if (amax == 0.0f) {
            dst_d[b] = 0.0f;
            if (dst_sum) dst_sum[b] = 0;
            _mm256_storeu_si256((__m256i*) (dst_q + b * QK), vzero256);
            continue;
        }
        const float d = amax * (1.0f / 127.0f);
        const __m512 vid = _mm512_set1_ps(127.0f / amax);
        dst_d[b] = d;
        const __m512i i0 = _mm512_max_epi32(vlo, _mm512_min_epi32(vhi, _mm512_cvtps_epi32(_mm512_mul_ps(v0, vid))));
        const __m512i i1 = _mm512_max_epi32(vlo, _mm512_min_epi32(vhi, _mm512_cvtps_epi32(_mm512_mul_ps(v1, vid))));
        _mm_storeu_si128((__m128i*) (dst_q + b * QK), _mm512_cvtepi32_epi8(i0));
        _mm_storeu_si128((__m128i*) (dst_q + b * QK + 16), _mm512_cvtepi32_epi8(i1));
        if (dst_sum) dst_sum[b] = _mm512_reduce_add_epi32(_mm512_add_epi32(i0, i1));
    }
#else
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * QK;
        float amax = 0.0f;
        for (int i = 0; i < QK; ++i) {
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? 127.0f / amax : 0.0f;
        dst_d[b] = d;
        int32_t s = 0;
        int8_t* q = dst_q + b * QK;
        for (int i = 0; i < QK; ++i) {
            const int v = (int) std::lrintf(x[i] * id);
            const int8_t c = (int8_t) std::clamp(v, -127, 127);
            q[i] = c;
            s += c;
        }
        if (dst_sum) dst_sum[b] = s;
    }
#endif
}

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

inline float bf16_to_f32_cpu(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void quantize_bf16_to_q8(const uint16_t* src, int n, int8_t* dst_q, float* dst_d, int32_t* dst_sum) {
    thread_local std::vector<float> tmp;
    if ((int) tmp.size() < n) tmp.resize((size_t) n);
    for (int i = 0; i < n; ++i) tmp[i] = bf16_to_f32_cpu(src[i]);
    quantize_f32_to_q8(tmp.data(), n, dst_q, dst_d, dst_sum);
}

inline float clamped_relu2(float x, float scale) {
    if (x <= 0.0f) return 0.0f;
    const float t = scale * std::tanh(x / scale);
    return t * t;
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
inline float dot_mxfp4_q8_avx512(const uint8_t* row, const int8_t* xq, const float* xd, const int32_t* xsum, int nb) {
    const __m512i lut = _mm512_load_si512(kLutShift12);
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    float acc = 0.0f;
    int b = 0;
    for (; b + 2 <= nb; b += 2) {
        const uint8_t* b0 = row + (size_t) b * MXFP4_BLOCK_BYTES;
        const uint8_t* b1 = b0 + MXFP4_BLOCK_BYTES;
        const float s0 = e8m0_to_fp32_half(b0[0]) * xd[b];
        const float s1 = e8m0_to_fp32_half(b1[0]) * xd[b + 1];

        // Load 16 bytes qs for block 0 and block 1
        const __m128i q0 = _mm_loadu_si128((const __m128i*) (b0 + 1));
        const __m128i q1 = _mm_loadu_si128((const __m128i*) (b1 + 1));
        // Unpack into [lo0(16), hi0(16), lo1(16), hi1(16)] -> 64 bytes
        const __m256i p0 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), _mm_srli_epi16(q0, 4), 1);
        const __m256i p1 = _mm256_inserti128_si256(_mm256_castsi128_si256(q1), _mm_srli_epi16(q1, 4), 1);
        const __m512i nibs = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(p0), p1, 1), mask0f);
        const __m512i w_u8 = _mm512_shuffle_epi8(lut, nibs);
        const __m512i x_i8 = _mm512_loadu_si512((const __m512i*) (xq + b * QK));

        const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u8, x_i8);
        // Low 256 bits = block 0 (8 int32 lanes), high 256 bits = block 1 (8 int32 lanes)
        const __m256i lo256 = _mm512_castsi512_si256(prod);
        const __m256i hi256 = _mm512_extracti64x4_epi64(prod, 1);
        const __m128i lo128 = _mm_add_epi32(_mm256_castsi256_si128(lo256), _mm256_extracti128_si256(lo256, 1));
        const __m128i hi128 = _mm_add_epi32(_mm256_castsi256_si128(hi256), _mm256_extracti128_si256(hi256, 1));
        const __m128i hsum = _mm_hadd_epi32(lo128, hi128);
        const __m128i hsum2 = _mm_hadd_epi32(hsum, hsum);
        const int32_t d0 = _mm_cvtsi128_si32(hsum2) - 12 * xsum[b];
        const int32_t d1 = _mm_extract_epi32(hsum2, 1) - 12 * xsum[b + 1];
        acc += s0 * (float) d0 + s1 * (float) d1;
    }
    for (; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * MXFP4_BLOCK_BYTES;
        const float s = e8m0_to_fp32_half(blk[0]) * xd[b];
        int32_t sum = 0;
        const int8_t* xb = xq + b * QK;
        for (int j = 0; j < 16; ++j) {
            const int w0 = (int) kLutShift12[blk[1 + j] & 0x0F] - 12;
            const int w1 = (int) kLutShift12[blk[1 + j] >> 4] - 12;
            sum += w0 * xb[j] + w1 * xb[j + 16];
        }
        acc += s * (float) sum;
    }
    return acc;
}
#else
inline float dot_mxfp4_q8_avx512(const uint8_t* row, const int8_t* xq, const float* xd, const int32_t*, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * MXFP4_BLOCK_BYTES;
        const float s = e8m0_to_fp32_half(blk[0]) * xd[b];
        int32_t sum = 0;
        const int8_t* xb = xq + b * QK;
        for (int j = 0; j < 16; ++j) {
            const int w0 = (int) kLutShift12[blk[1 + j] & 0x0F] - 12;
            const int w1 = (int) kLutShift12[blk[1 + j] >> 4] - 12;
            sum += w0 * xb[j] + w1 * xb[j + 16];
        }
        acc += s * (float) sum;
    }
    return acc;
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
template <int CNT>
inline void dot_mxfp4_q8_avx512_c(const uint8_t* row,
                                  const int8_t* const xq[8], const float* const xd[8],
                                  const int32_t* const xsum[8], int nb, float out[8]) {
    const __m512i lut = _mm512_load_si512(kLutShift12);
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    __m512 facc[CNT];
    float corr[CNT];
    #pragma unroll
    for (int c = 0; c < CNT; ++c) {
        facc[c] = _mm512_setzero_ps();
        corr[c] = 0.0f;
    }
    int b = 0;
    for (; b + 2 <= nb; b += 2) {
        const uint8_t* b0 = row + (size_t) b * MXFP4_BLOCK_BYTES;
        const uint8_t* b1 = b0 + MXFP4_BLOCK_BYTES;
        const float e0 = e8m0_to_fp32_half(b0[0]);
        const float e1 = e8m0_to_fp32_half(b1[0]);
        const __m128i q0 = _mm_loadu_si128((const __m128i*) (b0 + 1));
        const __m128i q1 = _mm_loadu_si128((const __m128i*) (b1 + 1));
        const __m256i p0 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), _mm_srli_epi16(q0, 4), 1);
        const __m256i p1 = _mm256_inserti128_si256(_mm256_castsi128_si256(q1), _mm_srli_epi16(q1, 4), 1);
        const __m512i nibs = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(p0), p1, 1), mask0f);
        const __m512i w_u8 = _mm512_shuffle_epi8(lut, nibs);
        #pragma unroll
        for (int c = 0; c < CNT; ++c) {
            const float s0 = e0 * xd[c][b];
            const float s1 = e1 * xd[c][b + 1];
            const __m512i x_i8 = _mm512_loadu_si512((const __m512i*) (xq[c] + b * QK));
            const __m512i prod = _mm512_dpbusd_epi32(zero, w_u8, x_i8);
            const __m512 sv = _mm512_mask_mov_ps(_mm512_set1_ps(s0), 0xFF00u, _mm512_set1_ps(s1));
            facc[c] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), sv, facc[c]);
            corr[c] -= 12.0f * (s0 * (float) xsum[c][b] + s1 * (float) xsum[c][b + 1]);
        }
    }
    #pragma unroll
    for (int c = 0; c < CNT; ++c) out[c] = _mm512_reduce_add_ps(facc[c]) + corr[c];
    for (; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * MXFP4_BLOCK_BYTES;
        const float e = e8m0_to_fp32_half(blk[0]);
        #pragma unroll
        for (int c = 0; c < CNT; ++c) {
            int32_t sum = 0;
            const int8_t* xb = xq[c] + b * QK;
            for (int j = 0; j < 16; ++j) {
                sum += ((int) kLutShift12[blk[1 + j] & 0x0F] - 12) * xb[j] +
                       ((int) kLutShift12[blk[1 + j] >> 4] - 12) * xb[j + 16];
            }
            out[c] += (e * xd[c][b]) * (float) sum;
        }
    }
}

inline void dot8_mxfp4_q8_avx512(const uint8_t* row, int cnt,
                                 const int8_t* const xq[8], const float* const xd[8],
                                 const int32_t* const xsum[8], int nb, float out[8]) {
    switch (cnt) {
        case 1: dot_mxfp4_q8_avx512_c<1>(row, xq, xd, xsum, nb, out); return;
        case 2: dot_mxfp4_q8_avx512_c<2>(row, xq, xd, xsum, nb, out); return;
        case 3: dot_mxfp4_q8_avx512_c<3>(row, xq, xd, xsum, nb, out); return;
        case 4: dot_mxfp4_q8_avx512_c<4>(row, xq, xd, xsum, nb, out); return;
        case 5: dot_mxfp4_q8_avx512_c<5>(row, xq, xd, xsum, nb, out); return;
        case 6: dot_mxfp4_q8_avx512_c<6>(row, xq, xd, xsum, nb, out); return;
        case 7: dot_mxfp4_q8_avx512_c<7>(row, xq, xd, xsum, nb, out); return;
        default: dot_mxfp4_q8_avx512_c<8>(row, xq, xd, xsum, nb, out); return;
    }
}
#else
inline void dot8_mxfp4_q8_avx512(const uint8_t* row, int cnt,
                                 const int8_t* const xq[8], const float* const xd[8],
                                 const int32_t* const xsum[8], int nb, float out[8]) {
    for (int c = 0; c < cnt; ++c) out[c] = dot_mxfp4_q8_avx512(row, xq[c], xd[c], xsum[c], nb);
}
#endif

constexpr size_t IQ2XXS_BLOCK_BYTES = 66;  // 2 byte fp16 d + 64 bytes qs

inline float fp16_to_f32_cpu(uint16_t h) {
#if defined(__F16C__)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
#else
    return ggml_fp16_to_fp32(h);
#endif
}

inline uint32_t load_u32_le(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint64_t iq2xxs_sign_mask_u64(uint32_t a1, uint32_t b1) {
    // Exact packed 7-bit -> 8-bit sign bytes with even parity (zero table loads, bitwise identical to ksigns_iq2xs).
    uint64_t sb =
        (uint64_t) (a1 & 127u) | ((uint64_t) ((a1 >> 7) & 127u) << 8) |
        ((uint64_t) ((a1 >> 14) & 127u) << 16) | ((uint64_t) ((a1 >> 21) & 127u) << 24) |
        ((uint64_t) (b1 & 127u) << 32) | ((uint64_t) ((b1 >> 7) & 127u) << 40) |
        ((uint64_t) ((b1 >> 14) & 127u) << 48) | ((uint64_t) ((b1 >> 21) & 127u) << 56);
    uint64_t p = sb ^ (sb >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return sb | ((p & 0x0101010101010101ull) << 7);
}

inline void prefetch_row(const uint8_t* ptr, size_t bytes) {
    // One prefetch per 256 B (4 cache lines) avoids saturating Zen 5 fill buffers on 1,848 B down rows
    // while still covering 396 B up rows with 2 lines.
    for (size_t off = 0; off < bytes; off += 256) {
        _mm_prefetch((const char*) (ptr + off), _MM_HINT_T0);
    }
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
template <int CNT>
inline void dot_iq2xxs_q8_avx512_c(const uint8_t* row,
                                   const int8_t* const xq[8], const float* const xd[8],
                                   int nb_k, float out[8]) {
    const __m512i zero = _mm512_setzero_si512();
    __m512 facc[CNT];
    #pragma unroll
    for (int c = 0; c < CNT; ++c) facc[c] = _mm512_setzero_ps();
    for (int ib = 0; ib < nb_k; ++ib) {
        const uint8_t* b = row + (size_t) ib * IQ2XXS_BLOCK_BYTES;
        uint16_t dh;
        std::memcpy(&dh, b, 2);
        const float d = fp16_to_f32_cpu(dh) * 0.125f;
        const int xbase = ib * 256;
        const int dbase = ib * 8;
        // Keep identical FP accumulation order across all CNT so greedy outputs stay bitwise stable.
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t* q = b + 2 + 16 * j;
            const uint32_t a0 = load_u32_le(q + 0), a1 = load_u32_le(q + 4);
            const uint32_t b0 = load_u32_le(q + 8), b1 = load_u32_le(q + 12);
            const __m512i g = _mm512_set_epi64(
                (long long) iq2xxs_grid[b0 >> 24], (long long) iq2xxs_grid[(b0 >> 16) & 255],
                (long long) iq2xxs_grid[(b0 >> 8) & 255], (long long) iq2xxs_grid[b0 & 255],
                (long long) iq2xxs_grid[a0 >> 24], (long long) iq2xxs_grid[(a0 >> 16) & 255],
                (long long) iq2xxs_grid[(a0 >> 8) & 255], (long long) iq2xxs_grid[a0 & 255]);
            const __mmask64 m = _cvtu64_mask64(iq2xxs_sign_mask_u64(a1, b1));
            const int xoff = xbase + j * 64;
            const int d0 = dbase + 2 * j;
            const int d1 = d0 + 1;
            const float sa = d * (float) (2 * (int) (a1 >> 28) + 1);
            const float sb = d * (float) (2 * (int) (b1 >> 28) + 1);
            #pragma unroll
            for (int c = 0; c < CNT; ++c) {
                const __m512i x_i8 = _mm512_loadu_si512((const __m512i*) (xq[c] + xoff));
                const __m512i x_s = _mm512_mask_sub_epi8(x_i8, m, zero, x_i8);
                const __m512i prod = _mm512_dpbusd_epi32(zero, g, x_s);
                const __m512 sv = _mm512_mask_mov_ps(_mm512_set1_ps(sa * xd[c][d0]), 0xFF00u,
                                                     _mm512_set1_ps(sb * xd[c][d1]));
                facc[c] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), sv, facc[c]);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < CNT; ++c) out[c] = _mm512_reduce_add_ps(facc[c]);
}
#endif

inline float dot_iq2xxs_q8_avx512(const uint8_t* row, const int8_t* xq, const float* xd, int nb_k) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    const int8_t* xqp[8] = {xq};
    const float* xdp[8] = {xd};
    float out[8] = {};
    dot_iq2xxs_q8_avx512_c<1>(row, xqp, xdp, nb_k, out);
    return out[0];
#else
    float acc = 0.0f;
    for (int ib = 0; ib < nb_k; ++ib) {
        const uint8_t* b = row + (size_t) ib * IQ2XXS_BLOCK_BYTES;
        uint16_t dh;
        std::memcpy(&dh, b, 2);
        const float d = fp16_to_f32_cpu(dh);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t a0 = load_u32_le(b + 2 + 8 * ib32);
            const uint32_t a1 = load_u32_le(b + 2 + 8 * ib32 + 4);
            const float db = d * (0.5f + (float) (a1 >> 28)) * 0.25f * xd[ib * 8 + ib32];
            int32_t sum = 0;
            const int8_t* xb = xq + ib * 256 + ib32 * 32;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*) (iq2xxs_grid + ((a0 >> (8 * l)) & 255));
                const uint8_t signs = ksigns_iq2xs[(a1 >> (7 * l)) & 127];
                for (int j = 0; j < 8; ++j) {
                    const int w = (signs & (1u << j)) ? -(int) grid[j] : (int) grid[j];
                    sum += w * (int) xb[l * 8 + j];
                }
            }
            acc += db * (float) sum;
        }
    }
    return acc;
#endif
}

inline void dot8_iq2xxs_q8_avx512(const uint8_t* row, int cnt,
                                  const int8_t* const xq[8], const float* const xd[8],
                                  int nb_k, float out[8]) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    switch (cnt) {
        case 1: dot_iq2xxs_q8_avx512_c<1>(row, xq, xd, nb_k, out); return;
        case 2: dot_iq2xxs_q8_avx512_c<2>(row, xq, xd, nb_k, out); return;
        case 3: dot_iq2xxs_q8_avx512_c<3>(row, xq, xd, nb_k, out); return;
        case 4: dot_iq2xxs_q8_avx512_c<4>(row, xq, xd, nb_k, out); return;
        case 5: dot_iq2xxs_q8_avx512_c<5>(row, xq, xd, nb_k, out); return;
        case 6: dot_iq2xxs_q8_avx512_c<6>(row, xq, xd, nb_k, out); return;
        case 7: dot_iq2xxs_q8_avx512_c<7>(row, xq, xd, nb_k, out); return;
        default: dot_iq2xxs_q8_avx512_c<8>(row, xq, xd, nb_k, out); return;
    }
#else
    for (int c = 0; c < cnt; ++c) out[c] = dot_iq2xxs_q8_avx512(row, xq[c], xd[c], nb_k);
#endif
}

#if defined(__AVX512F__) && defined(__AVX512BF16__) && defined(__AVX512BW__)
// Native Zen 5 AVX-512 BF16 prefill GEMM for IQ2_XXS (4 rows x 6 tokens register-tiled _mm512_dpbf16_ps
// with kGridF32 LUT dequant + packed X[k32][C][32] + full-K register accumulation for up).
// Microbench on Ryzen 9 9900X: up C=40 2.772 -> 2.044 ms (1.36x, 2.59 TMAC/s), dn C=40 2.484 -> 2.065 ms (1.20x).
inline uint32_t iq2xxs_sign_mask_u32(uint32_t a1) {
    uint32_t sb = (a1 & 127u) | ((a1 >> 7) & 127u) << 8 | ((a1 >> 14) & 127u) << 16 | ((a1 >> 21) & 127u) << 24;
    uint32_t p = sb ^ (sb >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return sb | ((p & 0x01010101u) << 7);
}

struct Iq2GridF32Table {
    alignas(64) float data[256][8];
    Iq2GridF32Table() {
        for (int i = 0; i < 256; ++i) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&iq2xxs_grid[i]);
            for (int j = 0; j < 8; ++j) data[i][j] = (float) p[j];
        }
    }
};

inline const Iq2GridF32Table& iq2_grid_f32_table() {
    static const Iq2GridF32Table kTable;
    return kTable;
}

template <typename T>
struct AlignedScratch {
    T* p = nullptr;
    size_t cap = 0;
    void resize(size_t n) {
        if (n <= cap) return;
        std::free(p);
        void* raw = nullptr;
        const size_t bytes = ((n * sizeof(T)) + 63u) & ~size_t(63u);
        if (posix_memalign(&raw, 64, std::max<size_t>(64, bytes)) != 0) std::abort();
        p = static_cast<T*>(raw);
        cap = n;
    }
    ~AlignedScratch() { std::free(p); }
};

inline void iq2xxs_dequant_rows_bf16(const uint8_t* w, size_t rb, int r0, int nr,
                                     int ib0, int nb_t, const float (&grid)[256][8],
                                     __m512bh* wbuf_base, int wbuf_stride) {
    const __m512 sign_f = _mm512_set1_ps(-0.0f);
    for (int r = 0; r < nr; ++r) {
        const uint8_t* row = w + (size_t) (r0 + r) * rb;
        __m512bh* dst = wbuf_base + (size_t) r * wbuf_stride;
        for (int ibi = 0; ibi < nb_t; ++ibi) {
            const uint8_t* b = row + (size_t) (ib0 + ibi) * IQ2XXS_BLOCK_BYTES;
            uint16_t dh;
            std::memcpy(&dh, b, 2);
            const float d = fp16_to_f32_cpu(dh) * 0.125f;
            #pragma unroll
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t* q = b + 2 + 8 * ib32;
                const uint32_t a0 = load_u32_le(q + 0), a1 = load_u32_le(q + 4);
                const uint32_t sm = iq2xxs_sign_mask_u32(a1);
                const __m512 sc = _mm512_set1_ps(d * (float) (2 * (int) (a1 >> 28) + 1));
                const __m256 g0 = _mm256_load_ps(grid[a0 & 255]);
                const __m256 g1 = _mm256_load_ps(grid[(a0 >> 8) & 255]);
                const __m256 g2 = _mm256_load_ps(grid[(a0 >> 16) & 255]);
                const __m256 g3 = _mm256_load_ps(grid[a0 >> 24]);
                const __m512 lo = _mm512_insertf32x8(_mm512_castps256_ps512(g0), g1, 1);
                const __m512 hi = _mm512_insertf32x8(_mm512_castps256_ps512(g2), g3, 1);
                const __m512 slo = _mm512_mask_xor_ps(lo, (__mmask16) (sm & 0xFFFFu), lo, sign_f);
                const __m512 shi = _mm512_mask_xor_ps(hi, (__mmask16) (sm >> 16), hi, sign_f);
                dst[ibi * 8 + ib32] = _mm512_cvtne2ps_pbh(_mm512_mul_ps(shi, sc), _mm512_mul_ps(slo, sc));
            }
        }
    }
}

template <int NC, bool PACKED, bool ACCUM>
inline void iq2xxs_bf16_tile4(const __m512bh* wbuf, int stride, int k32_t,
                              const uint16_t* xpack_ptr, int xpack_stride,
                              const uint16_t* const* xp, int k_off,
                              float* out_c4, float* v_acc) {
    __m512 acc[4][NC];
    if constexpr (ACCUM) {
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < NC; ++c)
                acc[r][c] = _mm512_load_ps(v_acc + ((size_t) c * 4 + r) * 16);
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < NC; ++c) acc[r][c] = _mm512_setzero_ps();
    }
    const uint16_t* xptr = xpack_ptr;
    for (int k = 0; k < k32_t; ++k) {
        const __m512bh w0 = wbuf[0 * stride + k];
        const __m512bh w1 = wbuf[1 * stride + k];
        const __m512bh w2 = wbuf[2 * stride + k];
        const __m512bh w3 = wbuf[3 * stride + k];
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            const __m512bh xc = PACKED
                ? (__m512bh) _mm512_load_si512(xptr + c * 32)
                : (__m512bh) _mm512_loadu_si512(xp[c] + k_off + k * 32);
            acc[0][c] = _mm512_dpbf16_ps(acc[0][c], w0, xc);
            acc[1][c] = _mm512_dpbf16_ps(acc[1][c], w1, xc);
            acc[2][c] = _mm512_dpbf16_ps(acc[2][c], w2, xc);
            acc[3][c] = _mm512_dpbf16_ps(acc[3][c], w3, xc);
        }
        if constexpr (PACKED) xptr += (size_t) xpack_stride;
    }
    if constexpr (ACCUM) {
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < NC; ++c)
                _mm512_store_ps(v_acc + ((size_t) c * 4 + r) * 16, acc[r][c]);
    } else {
        #pragma unroll
        for (int c = 0; c < NC; ++c)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                out_c4[c * 4 + r] = _mm512_reduce_add_ps(acc[r][c]);
    }
}

template <bool PACKED, bool ACCUM>
inline void dispatch_tile4(int nc, const __m512bh* wbuf, int stride, int k32_t,
                           const uint16_t* xpack_ptr, int xpack_stride,
                           const uint16_t* const* xp, int k_off,
                           float* out_c4, float* v_acc) {
    switch (nc) {
        case 6: iq2xxs_bf16_tile4<6, PACKED, ACCUM>(wbuf, stride, k32_t, xpack_ptr, xpack_stride, xp, k_off, out_c4, v_acc); return;
        case 5: iq2xxs_bf16_tile4<5, PACKED, ACCUM>(wbuf, stride, k32_t, xpack_ptr, xpack_stride, xp, k_off, out_c4, v_acc); return;
        case 4: iq2xxs_bf16_tile4<4, PACKED, ACCUM>(wbuf, stride, k32_t, xpack_ptr, xpack_stride, xp, k_off, out_c4, v_acc); return;
        case 3: iq2xxs_bf16_tile4<3, PACKED, ACCUM>(wbuf, stride, k32_t, xpack_ptr, xpack_stride, xp, k_off, out_c4, v_acc); return;
        case 2: iq2xxs_bf16_tile4<2, PACKED, ACCUM>(wbuf, stride, k32_t, xpack_ptr, xpack_stride, xp, k_off, out_c4, v_acc); return;
        default: iq2xxs_bf16_tile4<1, PACKED, ACCUM>(wbuf, stride, k32_t, xpack_ptr, xpack_stride, xp, k_off, out_c4, v_acc); return;
    }
}

inline void iq2xxs_bf16_gemm_avx512(const uint8_t* w, int R, int nb_k, int cnt_all,
                                    const uint16_t* const* xp, const int* x_stride_u16,
                                    float* out_col_major, bool apply_relu2, float clamp_scale) {
    (void) x_stride_u16;
    const auto& grid = iq2_grid_f32_table().data;
    const int K = nb_k * 256;
    const int K32 = K / 32;
    const size_t rb = (size_t) nb_k * IQ2XXS_BLOCK_BYTES;

    // Only pack X into contiguous [K32][cnt_all][32] when cnt_all is large enough to amortize the copy.
    const bool use_pack = (cnt_all >= 18);
    const int xpack_stride = cnt_all * 32;
    thread_local AlignedScratch<uint16_t> xpack;
    if (use_pack) {
        xpack.resize((size_t) K32 * cnt_all * 32);
        for (int c = 0; c < cnt_all; ++c) {
            const uint16_t* src = xp[c];
            for (int k = 0; k < K32; ++k) {
                std::memcpy(xpack.p + ((size_t) k * cnt_all + c) * 32, src + k * 32, 64);
            }
        }
    }

    if (nb_k <= 6) {
        // Fast full-K register-accumulated path for up projection (nb_k=6 -> K32=48, 12 KB wbuf in L1).
        constexpr int WBUF_STRIDE = 48;
        alignas(64) __m512bh wbuf[4 * WBUF_STRIDE];
        float tmp[6 * 4];
        for (int r0 = 0; r0 < R; r0 += 4) {
            const int nr = std::min(4, R - r0);
            iq2xxs_dequant_rows_bf16(w, rb, r0, nr, 0, nb_k, grid, wbuf, WBUF_STRIDE);
            if (r0 + 4 < R) {
                for (int r = 0; r < 4 && r0 + 4 + r < R; ++r)
                    prefetch_row(w + (size_t) (r0 + 4 + r) * rb, rb);
            }
            if (nr == 4) {
                for (int c0 = 0; c0 < cnt_all; c0 += 6) {
                    const int nc = std::min(6, cnt_all - c0);
                    if (use_pack) {
                        dispatch_tile4<true, false>(nc, wbuf, WBUF_STRIDE, K32,
                                                    xpack.p + (size_t) c0 * 32, xpack_stride,
                                                    nullptr, 0, tmp, nullptr);
                    } else {
                        dispatch_tile4<false, false>(nc, wbuf, WBUF_STRIDE, K32,
                                                     nullptr, 0, xp + c0, 0, tmp, nullptr);
                    }
                    for (int c = 0; c < nc; ++c) {
                        float* dst = out_col_major + (size_t) (c0 + c) * R + r0;
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const float v = tmp[c * 4 + r];
                            dst[r] = apply_relu2 ? clamped_relu2(v, clamp_scale) : v;
                        }
                    }
                }
            } else {
                for (int c0 = 0; c0 < cnt_all; ++c0) {
                    __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                    const uint16_t* x0 = xp[c0];
                    for (int k = 0; k < K32; ++k) {
                        const __m512bh xc = (__m512bh) _mm512_loadu_si512(x0 + k * 32);
                        for (int r = 0; r < nr; ++r) acc[r] = _mm512_dpbf16_ps(acc[r], wbuf[r * WBUF_STRIDE + k], xc);
                    }
                    float* dst = out_col_major + (size_t) c0 * R + r0;
                    for (int r = 0; r < nr; ++r) {
                        const float v = _mm512_reduce_add_ps(acc[r]);
                        dst[r] = apply_relu2 ? clamped_relu2(v, clamp_scale) : v;
                    }
                }
            }
        }
        return;
    }

    // K-tiled path for down projection (nb_k=28 -> IB_TILE=4 -> 8 KB wbuf in L1, 64B-aligned __m512 v_acc).
    constexpr int IB_TILE = 4;
    constexpr int WBUF_STRIDE = IB_TILE * 8;
    alignas(64) __m512bh wbuf[4 * WBUF_STRIDE];
    thread_local AlignedScratch<float> v_acc_f;  // 16 floats per __m512 accumulator, 64B aligned
    v_acc_f.resize((size_t) cnt_all * 4 * 16);

    for (int r0 = 0; r0 < R; r0 += 4) {
        const int nr = std::min(4, R - r0);
        std::memset(v_acc_f.p, 0, (size_t) cnt_all * 4 * 64);
        for (int ib0 = 0; ib0 < nb_k; ib0 += IB_TILE) {
            const int nb_t = std::min(IB_TILE, nb_k - ib0);
            const int k32_t = nb_t * 8;
            iq2xxs_dequant_rows_bf16(w, rb, r0, nr, ib0, nb_t, grid, wbuf, WBUF_STRIDE);
            if (r0 + 4 < R && ib0 == 0) {
                for (int r = 0; r < 4 && r0 + 4 + r < R; ++r)
                    prefetch_row(w + (size_t) (r0 + 4 + r) * rb, rb);
            }
            const int k32_off = ib0 * 8;
            const int k_off = ib0 * 256;
            if (nr == 4) {
                for (int c0 = 0; c0 < cnt_all; c0 += 6) {
                    const int nc = std::min(6, cnt_all - c0);
                    float* va = v_acc_f.p + (size_t) c0 * 4 * 16;
                    if (use_pack) {
                        dispatch_tile4<true, true>(nc, wbuf, WBUF_STRIDE, k32_t,
                                                   xpack.p + ((size_t) k32_off * cnt_all + c0) * 32, xpack_stride,
                                                   nullptr, 0, nullptr, va);
                    } else {
                        dispatch_tile4<false, true>(nc, wbuf, WBUF_STRIDE, k32_t,
                                                    nullptr, 0, xp + c0, k_off, nullptr, va);
                    }
                }
            } else {
                for (int c0 = 0; c0 < cnt_all; ++c0) {
                    __m512 acc[4];
                    for (int r = 0; r < nr; ++r) acc[r] = _mm512_load_ps(v_acc_f.p + ((size_t) c0 * 4 + r) * 16);
                    const uint16_t* x0 = xp[c0] + k_off;
                    for (int k = 0; k < k32_t; ++k) {
                        const __m512bh xc = (__m512bh) _mm512_loadu_si512(x0 + k * 32);
                        for (int r = 0; r < nr; ++r) acc[r] = _mm512_dpbf16_ps(acc[r], wbuf[r * WBUF_STRIDE + k], xc);
                    }
                    for (int r = 0; r < nr; ++r) _mm512_store_ps(v_acc_f.p + ((size_t) c0 * 4 + r) * 16, acc[r]);
                }
            }
        }
        for (int c = 0; c < cnt_all; ++c) {
            float* dst = out_col_major + (size_t) c * R + r0;
            for (int r = 0; r < nr; ++r) {
                const float v = _mm512_reduce_add_ps(_mm512_load_ps(v_acc_f.p + ((size_t) c * 4 + r) * 16));
                dst[r] = apply_relu2 ? clamped_relu2(v, clamp_scale) : v;
            }
        }
    }
}

// Opt-in ALMOND_MISTRAL_CPU_OPT=1: fused IQ2_XXS up -> clamped_relu2 -> packed BF16 [K32_F][cnt_all][32],
// eliminating h_f32 (4.6 MB), f32_to_bf16_vec (2.3 MB), and down's xpack copy (2.3 MB) per expert!
inline void iq2xxs_bf16_up_to_packed_avx512(const uint8_t* w, int R, int nb_k, int cnt_all,
                                            const uint16_t* const* xp,
                                            uint16_t* h_packed, float clamp_scale) {
    const auto& grid = iq2_grid_f32_table().data;
    const int K32 = nb_k * 8;
    const size_t rb = (size_t) nb_k * IQ2XXS_BLOCK_BYTES;

    const bool use_pack = (cnt_all >= 18);
    const int xpack_stride = cnt_all * 32;
    thread_local AlignedScratch<uint16_t> xpack;
    if (use_pack) {
        xpack.resize((size_t) K32 * cnt_all * 32);
        for (int c = 0; c < cnt_all; ++c) {
            const uint16_t* src = xp[c];
            for (int k = 0; k < K32; ++k) {
                std::memcpy(xpack.p + ((size_t) k * cnt_all + c) * 32, src + k * 32, 64);
            }
        }
    }

    constexpr int WBUF_STRIDE = 48;
    alignas(64) __m512bh wbuf[4 * WBUF_STRIDE];
    float tmp[6 * 4];
    for (int r0 = 0; r0 < R; r0 += 4) {
        iq2xxs_dequant_rows_bf16(w, rb, r0, 4, 0, nb_k, grid, wbuf, WBUF_STRIDE);
        if (r0 + 4 < R) {
            for (int r = 0; r < 4; ++r) prefetch_row(w + (size_t) (r0 + 4 + r) * rb, rb);
        }
        const int k32 = r0 >> 5;
        const int sub32 = r0 & 31;
        uint16_t* kbase = h_packed + (size_t) k32 * cnt_all * 32 + sub32;
        for (int c0 = 0; c0 < cnt_all; c0 += 6) {
            const int nc = std::min(6, cnt_all - c0);
            if (use_pack) {
                dispatch_tile4<true, false>(nc, wbuf, WBUF_STRIDE, K32,
                                            xpack.p + (size_t) c0 * 32, xpack_stride,
                                            nullptr, 0, tmp, nullptr);
            } else {
                dispatch_tile4<false, false>(nc, wbuf, WBUF_STRIDE, K32,
                                             nullptr, 0, xp + c0, 0, tmp, nullptr);
            }
            for (int c = 0; c < nc; ++c) {
                uint16_t* dst = kbase + (size_t) (c0 + c) * 32;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float v = tmp[c * 4 + r];
                    dst[r] = (v <= 0.0f) ? 0u : f32_to_bf16_rne(clamped_relu2(v, clamp_scale));
                }
            }
        }
    }
}

// Opt-in ALMOND_MISTRAL_CPU_OPT=1: IQ2_XXS down directly from packed BF16 [K32][cnt_all][32] with wider IB_TILE
// tuned for Zen 5 48 KB L1D (IB_TILE=7: 14 KB wbuf, 4 K-passes instead of 7; IB_TILE=14: 28 KB wbuf, 2 passes).
template <int IB_TILE>
inline void iq2xxs_bf16_down_from_packed_avx512(const uint8_t* w, int R, int nb_k, int cnt_all,
                                                const uint16_t* h_packed, float* out_col_major) {
    const auto& grid = iq2_grid_f32_table().data;
    const size_t rb = (size_t) nb_k * IQ2XXS_BLOCK_BYTES;
    const int xpack_stride = cnt_all * 32;
    constexpr int WBUF_STRIDE = IB_TILE * 8;
    alignas(64) __m512bh wbuf[4 * WBUF_STRIDE];
    thread_local AlignedScratch<float> v_acc_f;
    v_acc_f.resize((size_t) cnt_all * 4 * 16);

    for (int r0 = 0; r0 < R; r0 += 4) {
        const int nr = std::min(4, R - r0);
        std::memset(v_acc_f.p, 0, (size_t) cnt_all * 4 * 64);
        for (int ib0 = 0; ib0 < nb_k; ib0 += IB_TILE) {
            const int nb_t = std::min(IB_TILE, nb_k - ib0);
            const int k32_t = nb_t * 8;
            iq2xxs_dequant_rows_bf16(w, rb, r0, nr, ib0, nb_t, grid, wbuf, WBUF_STRIDE);
            if (r0 + 4 < R && ib0 == 0) {
                for (int r = 0; r < 4 && r0 + 4 + r < R; ++r)
                    prefetch_row(w + (size_t) (r0 + 4 + r) * rb, rb);
            }
            const int k32_off = ib0 * 8;
            if (nr == 4) {
                for (int c0 = 0; c0 < cnt_all; c0 += 6) {
                    const int nc = std::min(6, cnt_all - c0);
                    float* va = v_acc_f.p + (size_t) c0 * 4 * 16;
                    dispatch_tile4<true, true>(nc, wbuf, WBUF_STRIDE, k32_t,
                                               h_packed + ((size_t) k32_off * cnt_all + c0) * 32, xpack_stride,
                                               nullptr, 0, nullptr, va);
                }
            } else {
                for (int c0 = 0; c0 < cnt_all; ++c0) {
                    __m512 acc[4];
                    for (int r = 0; r < nr; ++r) acc[r] = _mm512_load_ps(v_acc_f.p + ((size_t) c0 * 4 + r) * 16);
                    for (int k = 0; k < k32_t; ++k) {
                        const __m512bh xc = (__m512bh) _mm512_load_si512(
                            h_packed + ((size_t) (k32_off + k) * cnt_all + c0) * 32);
                        for (int r = 0; r < nr; ++r) acc[r] = _mm512_dpbf16_ps(acc[r], wbuf[r * WBUF_STRIDE + k], xc);
                    }
                    for (int r = 0; r < nr; ++r) _mm512_store_ps(v_acc_f.p + ((size_t) c0 * 4 + r) * 16, acc[r]);
                }
            }
        }
        for (int c = 0; c < cnt_all; ++c) {
            float* dst = out_col_major + (size_t) c * R + r0;
            for (int r = 0; r < nr; ++r) {
                dst[r] = _mm512_reduce_add_ps(_mm512_load_ps(v_acc_f.p + ((size_t) c * 4 + r) * 16));
            }
        }
    }
}

// Native Zen 5 AVX-512 BF16 prefill GEMM for MXFP4 (4x(1..6) _mm512_dpbf16_ps, E2M1 exact in BF16!).
// Uses in-register _mm512_permutexvar_ps LUT (zero memory gathers: ~6 instructions per 32 weights!).
inline void mxfp4_dequant_rows_bf16(const uint8_t* w, size_t rb, int r0, int nr,
                                    int b0, int nb_t, __m512bh* wbuf_base, int wbuf_stride) {
    const __m512 lut = _mm512_setr_ps(
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
        0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f);
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    for (int r = 0; r < nr; ++r) {
        const uint8_t* row = w + (size_t) (r0 + r) * rb;
        __m512bh* dst = wbuf_base + (size_t) r * wbuf_stride;
        for (int bi = 0; bi < nb_t; ++bi) {
            const uint8_t* blk = row + (size_t) (b0 + bi) * MXFP4_BLOCK_BYTES;
            const __m512 sc = _mm512_set1_ps(e8m0_to_fp32_half(blk[0]));
            const __m128i q = _mm_loadu_si128((const __m128i*) (blk + 1));
            const __m512i q32 = _mm512_cvtepu8_epi32(q);
            const __m512i lo_idx = _mm512_and_si512(q32, mask0f);
            const __m512i hi_idx = _mm512_srli_epi32(q32, 4);
            const __m512 f0 = _mm512_mul_ps(_mm512_permutexvar_ps(lo_idx, lut), sc);
            const __m512 f1 = _mm512_mul_ps(_mm512_permutexvar_ps(hi_idx, lut), sc);
            dst[bi] = _mm512_cvtne2ps_pbh(f1, f0);
        }
    }
}

inline void mxfp4_bf16_gemm_avx512(const uint8_t* w, int R, int nb, int cnt_all,
                                   const uint16_t* const* xp,
                                   float* out_col_major, bool apply_relu2, float clamp_scale) {
    const size_t rb = (size_t) nb * MXFP4_BLOCK_BYTES;
    const bool use_pack = (cnt_all >= 18);
    const int xpack_stride = cnt_all * 32;
    thread_local AlignedScratch<uint16_t> xpack;
    if (use_pack) {
        xpack.resize((size_t) nb * cnt_all * 32);
        for (int c = 0; c < cnt_all; ++c) {
            const uint16_t* src = xp[c];
            for (int k = 0; k < nb; ++k) {
                std::memcpy(xpack.p + ((size_t) k * cnt_all + c) * 32, src + k * 32, 64);
            }
        }
    }

    if (nb <= 48) {
        // Full-K path for up projection (Nano nb=24 -> 4*24*64 = 6 KB wbuf in L1, zero v_acc traffic!).
        constexpr int WBUF_STRIDE = 48;
        alignas(64) __m512bh wbuf[4 * WBUF_STRIDE];
        float tmp[6 * 4];
        for (int r0 = 0; r0 < R; r0 += 4) {
            const int nr = std::min(4, R - r0);
            mxfp4_dequant_rows_bf16(w, rb, r0, nr, 0, nb, wbuf, WBUF_STRIDE);
            if (r0 + 4 < R) {
                for (int r = 0; r < 4 && r0 + 4 + r < R; ++r)
                    prefetch_row(w + (size_t) (r0 + 4 + r) * rb, rb);
            }
            if (nr == 4) {
                for (int c0 = 0; c0 < cnt_all; c0 += 6) {
                    const int nc = std::min(6, cnt_all - c0);
                    if (use_pack) {
                        dispatch_tile4<true, false>(nc, wbuf, WBUF_STRIDE, nb,
                                                    xpack.p + (size_t) c0 * 32, xpack_stride,
                                                    nullptr, 0, tmp, nullptr);
                    } else {
                        dispatch_tile4<false, false>(nc, wbuf, WBUF_STRIDE, nb,
                                                     nullptr, 0, xp + c0, 0, tmp, nullptr);
                    }
                    for (int c = 0; c < nc; ++c) {
                        float* dst = out_col_major + (size_t) (c0 + c) * R + r0;
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const float v = tmp[c * 4 + r];
                            dst[r] = apply_relu2 ? clamped_relu2(v, clamp_scale) : v;
                        }
                    }
                }
            } else {
                for (int c0 = 0; c0 < cnt_all; ++c0) {
                    __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                    const uint16_t* x0 = xp[c0];
                    for (int k = 0; k < nb; ++k) {
                        const __m512bh xc = (__m512bh) _mm512_loadu_si512(x0 + k * 32);
                        for (int r = 0; r < nr; ++r) acc[r] = _mm512_dpbf16_ps(acc[r], wbuf[r * WBUF_STRIDE + k], xc);
                    }
                    float* dst = out_col_major + (size_t) c0 * R + r0;
                    for (int r = 0; r < nr; ++r) {
                        const float v = _mm512_reduce_add_ps(acc[r]);
                        dst[r] = apply_relu2 ? clamped_relu2(v, clamp_scale) : v;
                    }
                }
            }
        }
        return;
    }

    // K-tiled path for down projection (Nano nb=128 -> B_TILE=32 -> 8 KB wbuf in L1).
    constexpr int B_TILE = 32;
    alignas(64) __m512bh wbuf[4 * B_TILE];
    thread_local AlignedScratch<float> v_acc_f;
    v_acc_f.resize((size_t) cnt_all * 4 * 16);

    for (int r0 = 0; r0 < R; r0 += 4) {
        const int nr = std::min(4, R - r0);
        std::memset(v_acc_f.p, 0, (size_t) cnt_all * 4 * 64);
        for (int b0 = 0; b0 < nb; b0 += B_TILE) {
            const int nb_t = std::min(B_TILE, nb - b0);
            mxfp4_dequant_rows_bf16(w, rb, r0, nr, b0, nb_t, wbuf, B_TILE);
            if (r0 + 4 < R && b0 == 0) {
                for (int r = 0; r < 4 && r0 + 4 + r < R; ++r)
                    prefetch_row(w + (size_t) (r0 + 4 + r) * rb, rb);
            }
            const int k_off = b0 * 32;
            if (nr == 4) {
                for (int c0 = 0; c0 < cnt_all; c0 += 6) {
                    const int nc = std::min(6, cnt_all - c0);
                    float* va = v_acc_f.p + (size_t) c0 * 4 * 16;
                    if (use_pack) {
                        dispatch_tile4<true, true>(nc, wbuf, B_TILE, nb_t,
                                                   xpack.p + ((size_t) b0 * cnt_all + c0) * 32, xpack_stride,
                                                   nullptr, 0, nullptr, va);
                    } else {
                        dispatch_tile4<false, true>(nc, wbuf, B_TILE, nb_t,
                                                    nullptr, 0, xp + c0, k_off, nullptr, va);
                    }
                }
            } else {
                for (int c0 = 0; c0 < cnt_all; ++c0) {
                    __m512 acc[4];
                    for (int r = 0; r < nr; ++r) acc[r] = _mm512_load_ps(v_acc_f.p + ((size_t) c0 * 4 + r) * 16);
                    const uint16_t* x0 = xp[c0] + k_off;
                    for (int k = 0; k < nb_t; ++k) {
                        const __m512bh xc = (__m512bh) _mm512_loadu_si512(x0 + k * 32);
                        for (int r = 0; r < nr; ++r) acc[r] = _mm512_dpbf16_ps(acc[r], wbuf[r * B_TILE + k], xc);
                    }
                    for (int r = 0; r < nr; ++r) _mm512_store_ps(v_acc_f.p + ((size_t) c0 * 4 + r) * 16, acc[r]);
                }
            }
        }
        for (int c = 0; c < cnt_all; ++c) {
            float* dst = out_col_major + (size_t) c * R + r0;
            for (int r = 0; r < nr; ++r) {
                const float v = _mm512_reduce_add_ps(_mm512_load_ps(v_acc_f.p + ((size_t) c * 4 + r) * 16));
                dst[r] = apply_relu2 ? clamped_relu2(v, clamp_scale) : v;
            }
        }
    }
}

inline void f32_to_bf16_vec(const float* src, uint16_t* dst, int n) {
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 f0 = _mm512_loadu_ps(src + i);
        const __m512 f1 = _mm512_loadu_ps(src + i + 16);
        _mm512_storeu_si512((void*) (dst + i), (__m512i) _mm512_cvtne2ps_pbh(f1, f0));
    }
    for (; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, &src[i], 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        dst[i] = (uint16_t) (u >> 16);
    }
}
#endif

std::vector<int> physical_core_cpus() {
    std::vector<int> cpus;
#if defined(__linux__)
    std::vector<bool> seen(256, false);
    for (int c = 0; c < 256; ++c) {
        char path[128];
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
        FILE* f = std::fopen(path, "r");
        if (!f) break;
        int first = -1;
        if (std::fscanf(f, "%d", &first) == 1 && first >= 0 && first < 256 && !seen[first]) {
            seen[first] = true;
            cpus.push_back(first);
        }
        std::fclose(f);
    }
#endif
    return cpus;
}

void pin_worker_to_physical_core(int tid, int n_threads) {
#if defined(__linux__)
    static const std::vector<int> phys = physical_core_cpus();
    if (!phys.empty() && n_threads <= (int) phys.size()) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(phys[tid], &set);
        (void) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
#else
    (void) tid;
    (void) n_threads;
#endif
}

}  // namespace

CpuMoePool::CpuMoePool(int n_threads) : n_threads_(std::max(1, n_threads)) {
    cpu_opt_ = (std::getenv("ALMOND_MISTRAL_CPU_OPT") && std::getenv("ALMOND_MISTRAL_CPU_OPT")[0] == '1');
    if (const char* ev = std::getenv("ALMOND_MISTRAL_IB_TILE")) {
        const int v = std::atoi(ev);
        if (v == 4 || v == 7 || v == 14) ib_tile_opt_ = v;
    }
    workers_.reserve(n_threads_);
    for (int i = 0; i < n_threads_; ++i) {
        workers_.emplace_back([this, i] { worker_loop(i); });
    }
}

CpuMoePool::~CpuMoePool() {
    wait();
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
    }
    cv_work_.notify_all();
    for (auto& w : workers_)
        if (w.joinable()) w.join();
}

void CpuMoePool::worker_loop(int tid) {
    pin_worker_to_physical_core(tid, n_threads_);
    uint64_t seen = 0;
    for (;;) {
        // Hybrid spin-wait (~250 us) to avoid OS futex wake latency between decode layers
        for (int sp = 0; sp < 40000; ++sp) {
            if (gen_.load(std::memory_order_acquire) != seen || stop_.load(std::memory_order_acquire)) break;
            ALMOND_CPU_PAUSE();
        }
        if (gen_.load(std::memory_order_acquire) == seen && !stop_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(mu_);
            sleepers_.fetch_add(1, std::memory_order_seq_cst);
            cv_work_.wait(lk, [&] { return stop_.load(std::memory_order_acquire) || gen_.load(std::memory_order_seq_cst) != seen; });
            sleepers_.fetch_sub(1, std::memory_order_relaxed);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = gen_.load(std::memory_order_acquire);

        run_range(tid);
        if (pending_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
            if (done_waiting_.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }
}

void CpuMoePool::run_range(int tid) {
    const Job& J = *cur_job_;
    const int L = J.latent;
    const int F = J.exp_ff;
    const int nb_L = L / QK;
    const int nb_F = F / QK;
    const int nbk_L = L / 256;
    const int nbk_F = F / 256;
    const size_t up_row_bytes = J.is_iq2xxs ? ((size_t) nbk_L * IQ2XXS_BLOCK_BYTES) : ((size_t) nb_L * MXFP4_BLOCK_BYTES);
    const size_t down_row_bytes = J.is_iq2xxs ? ((size_t) nbk_F * IQ2XXS_BLOCK_BYTES) : ((size_t) nb_F * MXFP4_BLOCK_BYTES);
    const size_t up_exp_bytes = (size_t) F * up_row_bytes;
    const size_t down_exp_bytes = (size_t) L * down_row_bytes;
    const int n_groups = (int) groups_.size();
    if (n_groups == 0) return;

    float* pout = partial_out_.data() + (size_t) tid * (size_t) J.n_tokens * L;
    std::memset(pout, 0, (size_t) J.n_tokens * L * sizeof(float));

    if (mode_ == 0) {
        // Two-phase expert-grouped row-parallel for decode / verify (100% async, lock-free intra-worker barrier!):
        // Phase 0: compute CHUNK=64 up rows for all cnt tokens in a group reading weights ONCE, then
        //          quantize those 64 hidden values directly in L1 cache with AVX-512 (zero hidden_buf_ RAM traffic!).
        constexpr int UP_CHUNK = 64;  // multiple of QK=32 -> 2 Q8 blocks per chunk
        const int up_blocks_per_grp = (F + UP_CHUNK - 1) / UP_CHUNK;
        const int total_up = n_groups * up_blocks_per_grp;
        alignas(64) float h_tmp[8][UP_CHUNK];
        for (;;) {
            const int item = next_item_.fetch_add(1, std::memory_order_relaxed);
            if (item >= total_up) break;
            const int gi = item / up_blocks_per_grp;
            const int r0 = (item % up_blocks_per_grp) * UP_CHUNK;
            const int r1 = std::min(F, r0 + UP_CHUNK);
            const ExpGroup& eg = groups_[gi];
            const int cnt = eg.cnt;
            const uint8_t* w_up = J.up_exps + (size_t) eg.exp * up_exp_bytes;
            const int8_t* xq[8];
            const float* xd[8];
            const int32_t* xsum[8];
            for (int c = 0; c < cnt; ++c) {
                const int tk = tasks_[eg.start + c].tok;
                xq[c] = x_q8_.data() + (size_t) tk * L;
                xd[c] = x_d_.data() + (size_t) tk * nb_L;
                xsum[c] = x_sum_.data() + (size_t) tk * nb_L;
            }
            for (int r = r0; r < r1; ++r) {
                if (r + 2 < r1) prefetch_row(w_up + (size_t) (r + 2) * up_row_bytes, up_row_bytes);
                float v[8];
                if (J.is_iq2xxs) dot8_iq2xxs_q8_avx512(w_up + (size_t) r * up_row_bytes, cnt, xq, xd, nbk_L, v);
                else dot8_mxfp4_q8_avx512(w_up + (size_t) r * up_row_bytes, cnt, xq, xd, xsum, nb_L, v);
                for (int c = 0; c < cnt; ++c) h_tmp[c][r - r0] = clamped_relu2(v[c], J.clamp_scale);
            }
            const int b0 = r0 / QK;
            const int nr = r1 - r0;
            for (int c = 0; c < cnt; ++c) {
                const size_t ti = (size_t) (eg.start + c);
                quantize_f32_to_q8(h_tmp[c], nr,
                                   h_q8_.data() + ti * F + r0,
                                   h_d_.data() + ti * nb_F + b0,
                                   J.is_iq2xxs ? nullptr : (h_sum_.data() + ti * nb_F + b0));
            }
        }

        // Intra-worker spin barrier (~1 us across pinned physical cores, never blocks main thread)
        if (up_rem_.fetch_sub(1, std::memory_order_acq_rel) > 1) {
            while (up_rem_.load(std::memory_order_acquire) > 0) ALMOND_CPU_PAUSE();
        }

        // Phase 1: expert-grouped row-parallel down projection with ReLU^2 exact zero-block skip
        constexpr int DN_CHUNK = 32;
        const int dn_blocks_per_grp = (L + DN_CHUNK - 1) / DN_CHUNK;
        const int total_dn = n_groups * dn_blocks_per_grp;
        for (;;) {
            const int item = next_down_.fetch_add(1, std::memory_order_relaxed);
            if (item >= total_dn) break;
            const int gi = item / dn_blocks_per_grp;
            const int r0 = (item % dn_blocks_per_grp) * DN_CHUNK;
            const int r1 = std::min(L, r0 + DN_CHUNK);
            const ExpGroup& eg = groups_[gi];
            const int cnt = eg.cnt;
            const uint8_t* w_down = J.down_exps + (size_t) eg.exp * down_exp_bytes;
            const int8_t* hq[8];
            const float* hd[8];
            const int32_t* hsum[8];
            for (int c = 0; c < cnt; ++c) {
                const size_t ti = (size_t) (eg.start + c);
                hq[c] = h_q8_.data() + ti * F;
                hd[c] = h_d_.data() + ti * nb_F;
                hsum[c] = h_sum_.data() + ti * nb_F;
            }
            for (int r = r0; r < r1; ++r) {
                if (r + 2 < r1) prefetch_row(w_down + (size_t) (r + 2) * down_row_bytes, down_row_bytes);
                float v[8];
                if (J.is_iq2xxs) dot8_iq2xxs_q8_avx512(w_down + (size_t) r * down_row_bytes, cnt, hq, hd, nbk_F, v);
                else dot8_mxfp4_q8_avx512(w_down + (size_t) r * down_row_bytes, cnt, hq, hd, hsum, nb_F, v);
                for (int c = 0; c < cnt; ++c) {
                    const PairTask& pt = tasks_[eg.start + c];
                    pout[(size_t) pt.tok * L + r] += pt.weight * v[c];
                }
            }
        }
    } else {
        // Grouped-by-expert task-parallel for prefill: holds ALL tokens of expert `e` in one ExpGroup
        // so each expert's w_up and w_down row is read from DDR5 literally ONCE regardless of ubatch (256..8192)!
#if defined(__AVX512F__) && defined(__AVX512BF16__) && defined(__AVX512BW__)
        if (use_bf16_) {
            if (need_par_x_bf16_) {
                const size_t n_tot = (size_t) J.n_tokens * L;
                const size_t n_v32 = n_tot / 32;
                const size_t p0 = ((n_v32 * (size_t) tid) / (size_t) n_threads_) * 32;
                const size_t p1 = (tid + 1 == n_threads_) ? n_tot
                                                          : (((n_v32 * (size_t) (tid + 1)) / (size_t) n_threads_) * 32);
                if (p1 > p0) f32_to_bf16_vec(J.x_latent + p0, x_bf16_.data() + p0, (int) (p1 - p0));
                if (prep_rem_.fetch_sub(1, std::memory_order_acq_rel) > 1) {
                    while (prep_rem_.load(std::memory_order_acquire) > 0) ALMOND_CPU_PAUSE();
                }
            }
            thread_local std::vector<float> h_f32, dn_out;
            thread_local std::vector<uint16_t> h_bf16;
            thread_local AlignedScratch<uint16_t> h_packed;
            thread_local std::vector<const uint16_t*> xp;
            const bool fused_iq2 = cpu_opt_ && J.is_iq2xxs && nbk_L <= 6 && ((F & 31) == 0);
            for (;;) {
                const int gi = next_item_.fetch_add(1, std::memory_order_relaxed);
                if (gi >= n_groups) break;
                const ExpGroup& eg = groups_[gi];
                const int cnt_all = eg.cnt;
                if ((int) dn_out.size() < cnt_all * L) dn_out.resize((size_t) cnt_all * L);
                if ((int) xp.size() < cnt_all) xp.resize((size_t) cnt_all);
                for (int c = 0; c < cnt_all; ++c) {
                    xp[c] = x_bf16_ptr_ + (size_t) tasks_[eg.start + c].tok * L;
                }
                const uint8_t* w_up = J.up_exps + (size_t) eg.exp * up_exp_bytes;
                const uint8_t* w_down = J.down_exps + (size_t) eg.exp * down_exp_bytes;
                if (fused_iq2) {
                    h_packed.resize((size_t) (F / 32) * cnt_all * 32);
                    iq2xxs_bf16_up_to_packed_avx512(w_up, F, nbk_L, cnt_all, xp.data(), h_packed.p, J.clamp_scale);
                    if (ib_tile_opt_ == 14) {
                        iq2xxs_bf16_down_from_packed_avx512<14>(w_down, L, nbk_F, cnt_all, h_packed.p, dn_out.data());
                    } else if (ib_tile_opt_ == 4) {
                        iq2xxs_bf16_down_from_packed_avx512<4>(w_down, L, nbk_F, cnt_all, h_packed.p, dn_out.data());
                    } else {
                        iq2xxs_bf16_down_from_packed_avx512<7>(w_down, L, nbk_F, cnt_all, h_packed.p, dn_out.data());
                    }
                } else {
                    if ((int) h_f32.size() < cnt_all * F) {
                        h_f32.resize((size_t) cnt_all * F);
                        h_bf16.resize((size_t) cnt_all * F);
                    }
                    if (J.is_iq2xxs) {
                        iq2xxs_bf16_gemm_avx512(w_up, F, nbk_L, cnt_all, xp.data(), nullptr, h_f32.data(), true, J.clamp_scale);
                    } else {
                        mxfp4_bf16_gemm_avx512(w_up, F, nb_L, cnt_all, xp.data(), h_f32.data(), true, J.clamp_scale);
                    }
                    f32_to_bf16_vec(h_f32.data(), h_bf16.data(), cnt_all * F);
                    for (int c = 0; c < cnt_all; ++c) xp[c] = h_bf16.data() + (size_t) c * F;
                    if (J.is_iq2xxs) {
                        iq2xxs_bf16_gemm_avx512(w_down, L, nbk_F, cnt_all, xp.data(), nullptr, dn_out.data(), false, J.clamp_scale);
                    } else {
                        mxfp4_bf16_gemm_avx512(w_down, L, nb_F, cnt_all, xp.data(), dn_out.data(), false, J.clamp_scale);
                    }
                }
                for (int c = 0; c < cnt_all; ++c) {
                    const PairTask& pt = tasks_[eg.start + c];
                    const float w = pt.weight;
                    const float* src = dn_out.data() + (size_t) c * L;
                    float* dst = pout + (size_t) pt.tok * L;
                    for (int r = 0; r < L; ++r) dst[r] += w * src[r];
                }
            }
        } else
#endif
        {
        thread_local std::vector<float> h_f32;
        thread_local std::vector<int8_t> h_q8;
        thread_local std::vector<float> h_d;
        thread_local std::vector<int32_t> h_sum;
        for (;;) {
            const int gi = next_item_.fetch_add(1, std::memory_order_relaxed);
            if (gi >= n_groups) break;
            const ExpGroup& eg = groups_[gi];
            const int cnt_all = eg.cnt;
            if ((int) h_f32.size() < cnt_all * F) {
                h_f32.resize((size_t) cnt_all * F);
                h_q8.resize((size_t) cnt_all * F);
                h_d.resize((size_t) cnt_all * nb_F);
                h_sum.resize((size_t) cnt_all * nb_F);
            }
            const uint8_t* w_up = J.up_exps + (size_t) eg.exp * up_exp_bytes;
            const uint8_t* w_down = J.down_exps + (size_t) eg.exp * down_exp_bytes;
            for (int r = 0; r < F; ++r) {
                const uint8_t* row = w_up + (size_t) r * up_row_bytes;
                if (r + 2 < F) prefetch_row(w_up + (size_t) (r + 2) * up_row_bytes, up_row_bytes);
                for (int c0 = 0; c0 < cnt_all; c0 += 8) {
                    const int cnt = std::min(8, cnt_all - c0);
                    const int8_t* xq[8];
                    const float* xd[8];
                    const int32_t* xsum[8];
                    for (int c = 0; c < cnt; ++c) {
                        const int tk = tasks_[eg.start + c0 + c].tok;
                        xq[c] = x_q8_.data() + (size_t) tk * L;
                        xd[c] = x_d_.data() + (size_t) tk * nb_L;
                        xsum[c] = x_sum_.data() + (size_t) tk * nb_L;
                    }
                    float v[8];
                    if (J.is_iq2xxs) dot8_iq2xxs_q8_avx512(row, cnt, xq, xd, nbk_L, v);
                    else dot8_mxfp4_q8_avx512(row, cnt, xq, xd, xsum, nb_L, v);
                    for (int c = 0; c < cnt; ++c) h_f32[(size_t) (c0 + c) * F + r] = clamped_relu2(v[c], J.clamp_scale);
                }
            }
            for (int c = 0; c < cnt_all; ++c) {
                quantize_f32_to_q8(h_f32.data() + (size_t) c * F, F, h_q8.data() + (size_t) c * F,
                                   h_d.data() + (size_t) c * nb_F,
                                   J.is_iq2xxs ? nullptr : (h_sum.data() + (size_t) c * nb_F));
            }
            for (int r = 0; r < L; ++r) {
                const uint8_t* row = w_down + (size_t) r * down_row_bytes;
                if (r + 2 < L) prefetch_row(w_down + (size_t) (r + 2) * down_row_bytes, down_row_bytes);
                for (int c0 = 0; c0 < cnt_all; c0 += 8) {
                    const int cnt = std::min(8, cnt_all - c0);
                    const int8_t* hq[8];
                    const float* hd[8];
                    const int32_t* hsum[8];
                    for (int c = 0; c < cnt; ++c) {
                        hq[c] = h_q8.data() + (size_t) (c0 + c) * F;
                        hd[c] = h_d.data() + (size_t) (c0 + c) * nb_F;
                        hsum[c] = h_sum.data() + (size_t) (c0 + c) * nb_F;
                    }
                    float v[8];
                    if (J.is_iq2xxs) dot8_iq2xxs_q8_avx512(row, cnt, hq, hd, nbk_F, v);
                    else dot8_mxfp4_q8_avx512(row, cnt, hq, hd, hsum, nb_F, v);
                    for (int c = 0; c < cnt; ++c) {
                        const PairTask& pt = tasks_[eg.start + c0 + c];
                        pout[(size_t) pt.tok * L + r] += pt.weight * v[c];
                    }
                }
            }
        }
        }

        // Parallel AVX-512 reduction of partial_out_[0..n_threads_-1][0..n-1] -> J.out_sum / J.out_sum_bf16
        // Eliminates the single-thread 151 MB sum bottleneck inside wait() at ubatch=2048..8192.
        if (up_rem_.fetch_sub(1, std::memory_order_acq_rel) > 1) {
            while (up_rem_.load(std::memory_order_acquire) > 0) ALMOND_CPU_PAUSE();
        }
        const size_t n = (size_t) J.n_tokens * L;
        if (J.out_sum_bf16 != nullptr) {
            const size_t n_vec32 = n / 32;
            const size_t v0 = (n_vec32 * (size_t) tid) / (size_t) n_threads_;
            const size_t v1 = (n_vec32 * (size_t) (tid + 1)) / (size_t) n_threads_;
            const size_t i0 = v0 * 32;
            const size_t i1 = (tid + 1 == n_threads_) ? n : (v1 * 32);
            size_t i = i0;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
            for (; i + 32 <= i1; i += 32) {
                __m512 s0 = _mm512_loadu_ps(partial_out_.data() + i);
                __m512 s1 = _mm512_loadu_ps(partial_out_.data() + i + 16);
                for (int t = 1; t < n_threads_; ++t) {
                    const float* pt = partial_out_.data() + (size_t) t * n + i;
                    s0 = _mm512_add_ps(s0, _mm512_loadu_ps(pt));
                    s1 = _mm512_add_ps(s1, _mm512_loadu_ps(pt + 16));
                }
                _mm512_storeu_si512((void*) (J.out_sum_bf16 + i), (__m512i) _mm512_cvtne2ps_pbh(s1, s0));
            }
#endif
            for (; i < i1; ++i) {
                float s = partial_out_[i];
                for (int t = 1; t < n_threads_; ++t) s += partial_out_[(size_t) t * n + i];
                J.out_sum_bf16[i] = f32_to_bf16_rne(s);
            }
        } else {
            const size_t n_vec = n / 16;
            const size_t v0 = (n_vec * (size_t) tid) / (size_t) n_threads_;
            const size_t v1 = (n_vec * (size_t) (tid + 1)) / (size_t) n_threads_;
            const size_t i0 = v0 * 16;
            const size_t i1 = (tid + 1 == n_threads_) ? n : (v1 * 16);
#if defined(__AVX512F__)
            size_t i = i0;
            for (; i + 16 <= i1; i += 16) {
                __m512 s = _mm512_loadu_ps(partial_out_.data() + i);
                for (int t = 1; t < n_threads_; ++t) {
                    s = _mm512_add_ps(s, _mm512_loadu_ps(partial_out_.data() + (size_t) t * n + i));
                }
                _mm512_storeu_ps(J.out_sum + i, s);
            }
            for (; i < i1; ++i) {
                float s = partial_out_[i];
                for (int t = 1; t < n_threads_; ++t) s += partial_out_[(size_t) t * n + i];
                J.out_sum[i] = s;
            }
#else
            for (size_t i = i0; i < i1; ++i) {
                float s = partial_out_[i];
                for (int t = 1; t < n_threads_; ++t) s += partial_out_[(size_t) t * n + i];
                J.out_sum[i] = s;
            }
#endif
        }
    }
}

void CpuMoePool::launch(Job& job) {
    wait();
    cur_job_ = &job;
    const int T = job.n_tokens;
    const int L = job.latent;
    const int F = job.exp_ff;
    const int nb_L = L / QK;
    const int nb_F = F / QK;

    tasks_.clear();
    groups_.clear();
    if (cpu_opt_ && job.n_experts > 0) {
        const int E_exp = job.n_experts;
        exp_cnt_.assign((size_t) E_exp, 0);
        int n_tasks = 0;
        for (int t = 0; t < T; ++t) {
            const int32_t* ids = job.topk_ids + (size_t) t * job.top_k;
            for (int k = 0; k < job.top_k; ++k) {
                const int e = ids[k];
                if (e >= 0 && e < E_exp && (!job.on_gpu || !job.on_gpu[e])) {
                    exp_cnt_[e]++;
                    ++n_tasks;
                }
            }
        }
        job.cpu_hits = n_tasks;
        if (n_tasks == 0) {
            if (job.out_sum_bf16) std::memset(job.out_sum_bf16, 0, (size_t) T * L * sizeof(uint16_t));
            else if (job.out_sum) std::memset(job.out_sum, 0, (size_t) T * L * sizeof(float));
            return;
        }
        exp_off_.resize((size_t) E_exp + 1);
        int run = 0;
        for (int e = 0; e < E_exp; ++e) {
            exp_off_[e] = run;
            if (exp_cnt_[e] > 0) {
                groups_.push_back({e, run, exp_cnt_[e]});
                run += exp_cnt_[e];
            }
        }
        tasks_.resize((size_t) n_tasks);
        for (int t = 0; t < T; ++t) {
            const int32_t* ids = job.topk_ids + (size_t) t * job.top_k;
            const float* ws = job.topk_w + (size_t) t * job.top_k;
            for (int k = 0; k < job.top_k; ++k) {
                const int e = ids[k];
                if (e >= 0 && e < E_exp && (!job.on_gpu || !job.on_gpu[e])) {
                    tasks_[exp_off_[e]++] = {t, e, ws[k]};
                }
            }
        }
    } else {
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < job.top_k; ++k) {
                const int e = job.topk_ids[t * job.top_k + k];
                if (e >= 0 && (!job.on_gpu || !job.on_gpu[e])) {
                    tasks_.push_back({t, e, job.topk_w[t * job.top_k + k]});
                }
            }
        }
        job.cpu_hits = (int) tasks_.size();
        if (tasks_.empty()) {
            if (job.out_sum_bf16) std::memset(job.out_sum_bf16, 0, (size_t) T * L * sizeof(uint16_t));
            else if (job.out_sum) std::memset(job.out_sum, 0, (size_t) T * L * sizeof(float));
            return;
        }
        // Group tasks by expert id (up to 8 tokens per group) for BOTH decode and prefill:
        // eliminates duplicate DDR5 weight reads whenever speculative verify tokens share a CPU expert!
        if (tasks_.size() > 1) {
            std::sort(tasks_.begin(), tasks_.end(), [](const PairTask& a, const PairTask& b) {
                return a.exp != b.exp ? a.exp < b.exp : a.tok < b.tok;
            });
        }
        const int n_tasks = (int) tasks_.size();
        for (int i = 0; i < n_tasks;) {
            const int exp0 = tasks_[i].exp;
            int cnt = 1;
            while (i + cnt < n_tasks && tasks_[i + cnt].exp == exp0) ++cnt;
            groups_.push_back({exp0, i, cnt});
            i += cnt;
        }
    }

    const int n_tasks = (int) tasks_.size();
    partial_out_.resize((size_t) n_threads_ * T * L);
    use_bf16_ = false;
    need_par_x_bf16_ = false;
    x_bf16_ptr_ = nullptr;
#if defined(__AVX512F__) && defined(__AVX512BF16__) && defined(__AVX512BW__)
    if (T >= 128 && (int) groups_.size() >= 24 &&
        std::getenv("ALMOND_MISTRAL_CPU_NO_BF16") == nullptr) {
        use_bf16_ = true;
        if (job.x_latent_bf16 != nullptr) {
            x_bf16_ptr_ = job.x_latent_bf16;
        } else if (cpu_opt_) {
            x_bf16_.resize((size_t) T * L);
            x_bf16_ptr_ = x_bf16_.data();
            need_par_x_bf16_ = true;
            prep_rem_.store(n_threads_, std::memory_order_relaxed);
        } else {
            x_bf16_.resize((size_t) T * L);
            f32_to_bf16_vec(job.x_latent, x_bf16_.data(), T * L);
            x_bf16_ptr_ = x_bf16_.data();
        }
    }
#endif
    if (!use_bf16_) {
        x_q8_.resize((size_t) T * L);
        x_d_.resize((size_t) T * nb_L);
        x_sum_.resize((size_t) T * nb_L);
        for (int t = 0; t < T; ++t) {
            if (job.x_latent_bf16 != nullptr) {
                quantize_bf16_to_q8(job.x_latent_bf16 + (size_t) t * L, L, x_q8_.data() + (size_t) t * L,
                                    x_d_.data() + (size_t) t * nb_L,
                                    job.is_iq2xxs ? nullptr : (x_sum_.data() + (size_t) t * nb_L));
            } else {
                quantize_f32_to_q8(job.x_latent + (size_t) t * L, L, x_q8_.data() + (size_t) t * L,
                                   x_d_.data() + (size_t) t * nb_L,
                                   job.is_iq2xxs ? nullptr : (x_sum_.data() + (size_t) t * nb_L));
            }
        }
    }
    if ((int) groups_.size() >= 24) {
        if (cpu_opt_) {
            // LPT (Longest Processing Time first): schedule heaviest experts first for tight 12-core balance
            std::sort(groups_.begin(), groups_.end(), [](const ExpGroup& a, const ExpGroup& b) {
                return a.cnt != b.cnt ? a.cnt > b.cnt : a.exp < b.exp;
            });
        } else if (job.out_sum != nullptr) {
            std::memset(job.out_sum, 0, (size_t) T * L * sizeof(float));
        }
        mode_ = 1;
        up_rem_.store(n_threads_, std::memory_order_relaxed);
    } else {
        if (job.out_sum != nullptr) std::memset(job.out_sum, 0, (size_t) T * L * sizeof(float));
        // In mode 0 (decode, < 24 unique experts), split any group > 8 into <= 8 tiles
        // so stack-allocated h_tmp[8][UP_CHUNK] never overflows even for unusual inputs.
        std::vector<ExpGroup> split_grps;
        split_grps.reserve(groups_.size());
        for (const ExpGroup& eg : groups_) {
            for (int c0 = 0; c0 < eg.cnt; c0 += 8) {
                split_grps.push_back({eg.exp, eg.start + c0, std::min(8, eg.cnt - c0)});
            }
        }
        groups_.swap(split_grps);
        mode_ = 0;
        h_q8_.resize((size_t) n_tasks * F);
        h_d_.resize((size_t) n_tasks * nb_F);
        if (!job.is_iq2xxs) h_sum_.resize((size_t) n_tasks * nb_F);
        up_rem_.store(n_threads_, std::memory_order_relaxed);
        next_down_.store(0, std::memory_order_relaxed);
    }

    next_item_.store(0, std::memory_order_relaxed);
    done_waiting_.store(false, std::memory_order_relaxed);
    pending_.store(n_threads_, std::memory_order_release);
    gen_.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        cv_work_.notify_all();
    }
    async_active_ = true;
}

void CpuMoePool::wait() {
    if (!async_active_) return;
    for (int sp = 0; sp < 80000; ++sp) {
        if (pending_.load(std::memory_order_acquire) == 0) break;
        ALMOND_CPU_PAUSE();
    }
    if (pending_.load(std::memory_order_acquire) != 0) {
        std::unique_lock<std::mutex> lk(mu_);
        done_waiting_.store(true, std::memory_order_seq_cst);
        cv_done_.wait(lk, [&] { return pending_.load(std::memory_order_seq_cst) == 0; });
        done_waiting_.store(false, std::memory_order_relaxed);
    }
    async_active_ = false;
    if (mode_ == 1) return;  // already reduced in parallel by worker threads
    const Job& J = *cur_job_;
    const size_t n = (size_t) J.n_tokens * J.latent;
    if (J.out_sum_bf16 != nullptr) {
        for (size_t i = 0; i < n; ++i) {
            float s = 0.0f;
            for (int t = 0; t < n_threads_; ++t) s += partial_out_[(size_t) t * n + i];
            J.out_sum_bf16[i] = f32_to_bf16_rne(s);
        }
    } else {
        for (int t = 0; t < n_threads_; ++t) {
            const float* p = partial_out_.data() + (size_t) t * n;
            for (size_t i = 0; i < n; ++i) J.out_sum[i] += p[i];
        }
    }
}

void CpuMoePool::run(Job& job) {
    launch(job);
    wait();
}

}  // namespace almond::mistral
