#include "mistral_cpu_moe.hpp"

#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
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
        dst_sum[b] = s;
    }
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
inline void dot8_mxfp4_q8_avx512(const uint8_t* row, int cnt,
                                 const int8_t* const xq[8], const float* const xd[8],
                                 const int32_t* const xsum[8], int nb, float out[8]) {
    const __m512i lut = _mm512_load_si512(kLutShift12);
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    for (int c = 0; c < cnt; ++c) out[c] = 0.0f;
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
        for (int c = 0; c < cnt; ++c) {
            const __m512i x_i8 = _mm512_loadu_si512((const __m512i*) (xq[c] + b * QK));
            const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u8, x_i8);
            const __m256i lo256 = _mm512_castsi512_si256(prod);
            const __m256i hi256 = _mm512_extracti64x4_epi64(prod, 1);
            const __m128i lo128 = _mm_add_epi32(_mm256_castsi256_si128(lo256), _mm256_extracti128_si256(lo256, 1));
            const __m128i hi128 = _mm_add_epi32(_mm256_castsi256_si128(hi256), _mm256_extracti128_si256(hi256, 1));
            const __m128i hsum = _mm_hadd_epi32(lo128, hi128);
            const __m128i hsum2 = _mm_hadd_epi32(hsum, hsum);
            const int32_t d0 = _mm_cvtsi128_si32(hsum2) - 12 * xsum[c][b];
            const int32_t d1 = _mm_extract_epi32(hsum2, 1) - 12 * xsum[c][b + 1];
            out[c] += (e0 * xd[c][b]) * (float) d0 + (e1 * xd[c][b + 1]) * (float) d1;
        }
    }
    for (; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * MXFP4_BLOCK_BYTES;
        const float e = e8m0_to_fp32_half(blk[0]);
        for (int c = 0; c < cnt; ++c) {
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
            sleepers_.fetch_add(1, std::memory_order_relaxed);
            cv_work_.wait(lk, [&] { return stop_.load(std::memory_order_acquire) || gen_.load(std::memory_order_acquire) != seen; });
            sleepers_.fetch_sub(1, std::memory_order_relaxed);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = gen_.load(std::memory_order_acquire);

        run_range(tid);
        if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            if (done_waiting_.load(std::memory_order_acquire)) {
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
    const int n_tasks = (int) tasks_.size();

    if (n_tasks == 0) return;

    if (phase_ == 0) {
        // Fine-grained row-parallel for decode (few tasks, split rows of up across all 12 threads)
        constexpr int CHUNK = 64;
        const int blocks_per_task = (F + CHUNK - 1) / CHUNK;
        const int total_items = n_tasks * blocks_per_task;
        for (;;) {
            const int item = next_item_.fetch_add(1, std::memory_order_relaxed);
            if (item >= total_items) break;
            const int ti = item / blocks_per_task;
            const int r0 = (item % blocks_per_task) * CHUNK;
            const int r1 = std::min(F, r0 + CHUNK);
            const PairTask& pt = tasks_[ti];
            const uint8_t* w_up = J.up_exps + (size_t) pt.exp * up_exp_bytes;
            const int8_t* xq = x_q8_.data() + (size_t) pt.tok * L;
            const float* xd = x_d_.data() + (size_t) pt.tok * nb_L;
            const int32_t* xsum = x_sum_.data() + (size_t) pt.tok * nb_L;
            float* h_dst = hidden_buf_.data() + (size_t) ti * F;
            for (int r = r0; r < r1; ++r) {
                if (r + 2 < r1) prefetch_row(w_up + (size_t) (r + 2) * up_row_bytes, up_row_bytes);
                const float v = J.is_iq2xxs
                                    ? dot_iq2xxs_q8_avx512(w_up + (size_t) r * up_row_bytes, xq, xd, nbk_L)
                                    : dot_mxfp4_q8_avx512(w_up + (size_t) r * up_row_bytes, xq, xd, xsum, nb_L);
                h_dst[r] = clamped_relu2(v, J.clamp_scale);
            }
        }
    } else if (phase_ == 1) {
        // Fine-grained row-parallel down projection for decode
        constexpr int CHUNK = 32;
        const int blocks_per_task = (L + CHUNK - 1) / CHUNK;
        const int total_items = n_tasks * blocks_per_task;
        float* pout = partial_out_.data() + (size_t) tid * (size_t) J.n_tokens * L;
        std::memset(pout, 0, (size_t) J.n_tokens * L * sizeof(float));

        // Each task's quantized hidden sits in x_q8_ / x_d_ / x_sum_ resized to [n_tasks, F]
        for (;;) {
            const int item = next_item_.fetch_add(1, std::memory_order_relaxed);
            if (item >= total_items) break;
            const int ti = item / blocks_per_task;
            const int r0 = (item % blocks_per_task) * CHUNK;
            const int r1 = std::min(L, r0 + CHUNK);
            const PairTask& pt = tasks_[ti];
            const uint8_t* w_down = J.down_exps + (size_t) pt.exp * down_exp_bytes;
            const int8_t* hq = x_q8_.data() + (size_t) ti * F;
            const float* hd = x_d_.data() + (size_t) ti * nb_F;
            const int32_t* hsum = x_sum_.data() + (size_t) ti * nb_F;
            float* dst = pout + (size_t) pt.tok * L;
            for (int r = r0; r < r1; ++r) {
                if (r + 2 < r1) prefetch_row(w_down + (size_t) (r + 2) * down_row_bytes, down_row_bytes);
                const float v = J.is_iq2xxs
                                    ? dot_iq2xxs_q8_avx512(w_down + (size_t) r * down_row_bytes, hq, hd, nbk_F)
                                    : dot_mxfp4_q8_avx512(w_down + (size_t) r * down_row_bytes, hq, hd, hsum, nb_F);
                dst[r] += pt.weight * v;
            }
        }
    } else {
        // Grouped-by-expert task-parallel for prefill: reads each expert weight ONCE for up to 8 tokens!
        float* pout = partial_out_.data() + (size_t) tid * (size_t) J.n_tokens * L;
        std::memset(pout, 0, (size_t) J.n_tokens * L * sizeof(float));
        thread_local std::vector<float> h_f32;
        thread_local std::vector<int8_t> h_q8;
        thread_local std::vector<float> h_d;
        thread_local std::vector<int32_t> h_sum;
        if (h_f32.size() < (size_t) (8 * F)) h_f32.resize((size_t) (8 * F));
        if (h_q8.size() < (size_t) (8 * F)) h_q8.resize((size_t) (8 * F));
        if (h_d.size() < (size_t) (8 * nb_F)) h_d.resize((size_t) (8 * nb_F));
        if (h_sum.size() < (size_t) (8 * nb_F)) h_sum.resize((size_t) (8 * nb_F));
        for (;;) {
            // Claim next group of up to 8 tasks with the same expert id
            int t0 = next_item_.load(std::memory_order_relaxed);
            int cnt = 0;
            for (;;) {
                if (t0 >= n_tasks) break;
                const int exp0 = tasks_[t0].exp;
                cnt = 1;
                while (cnt < 8 && t0 + cnt < n_tasks && tasks_[t0 + cnt].exp == exp0) ++cnt;
                if (next_item_.compare_exchange_weak(t0, t0 + cnt, std::memory_order_relaxed)) break;
            }
            if (t0 >= n_tasks) break;

            const int exp = tasks_[t0].exp;
            const uint8_t* w_up = J.up_exps + (size_t) exp * up_exp_bytes;
            const uint8_t* w_down = J.down_exps + (size_t) exp * down_exp_bytes;
            const int8_t* xq[8];
            const float* xd[8];
            const int32_t* xsum[8];
            for (int c = 0; c < cnt; ++c) {
                const int tk = tasks_[t0 + c].tok;
                xq[c] = x_q8_.data() + (size_t) tk * L;
                xd[c] = x_d_.data() + (size_t) tk * nb_L;
                xsum[c] = x_sum_.data() + (size_t) tk * nb_L;
            }
            for (int r = 0; r < F; ++r) {
                if (r + 2 < F) prefetch_row(w_up + (size_t) (r + 2) * up_row_bytes, up_row_bytes);
                float v[8];
                if (J.is_iq2xxs) dot8_iq2xxs_q8_avx512(w_up + (size_t) r * up_row_bytes, cnt, xq, xd, nbk_L, v);
                else dot8_mxfp4_q8_avx512(w_up + (size_t) r * up_row_bytes, cnt, xq, xd, xsum, nb_L, v);
                for (int c = 0; c < cnt; ++c) h_f32[(size_t) c * F + r] = clamped_relu2(v[c], J.clamp_scale);
            }
            const int8_t* hq[8];
            const float* hd[8];
            const int32_t* hsum[8];
            for (int c = 0; c < cnt; ++c) {
                quantize_f32_to_q8(h_f32.data() + (size_t) c * F, F, h_q8.data() + (size_t) c * F,
                                   h_d.data() + (size_t) c * nb_F, h_sum.data() + (size_t) c * nb_F);
                hq[c] = h_q8.data() + (size_t) c * F;
                hd[c] = h_d.data() + (size_t) c * nb_F;
                hsum[c] = h_sum.data() + (size_t) c * nb_F;
            }
            for (int r = 0; r < L; ++r) {
                if (r + 2 < L) prefetch_row(w_down + (size_t) (r + 2) * down_row_bytes, down_row_bytes);
                float v[8];
                if (J.is_iq2xxs) dot8_iq2xxs_q8_avx512(w_down + (size_t) r * down_row_bytes, cnt, hq, hd, nbk_F, v);
                else dot8_mxfp4_q8_avx512(w_down + (size_t) r * down_row_bytes, cnt, hq, hd, hsum, nb_F, v);
                for (int c = 0; c < cnt; ++c) {
                    const PairTask& pt = tasks_[t0 + c];
                    pout[(size_t) pt.tok * L + r] += pt.weight * v[c];
                }
            }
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

    std::memset(job.out_sum, 0, (size_t) T * L * sizeof(float));
    tasks_.clear();
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < job.top_k; ++k) {
            const int e = job.topk_ids[t * job.top_k + k];
            if (e >= 0 && (!job.on_gpu || !job.on_gpu[e])) {
                tasks_.push_back({t, e, job.topk_w[t * job.top_k + k]});
            }
        }
    }
    job.cpu_hits = (int) tasks_.size();
    if (tasks_.empty()) return;

    // Sort tasks by expert id for better L2/L3 cache locality during prefill
    if (tasks_.size() > 16) {
        std::sort(tasks_.begin(), tasks_.end(), [](const PairTask& a, const PairTask& b) {
            return a.exp != b.exp ? a.exp < b.exp : a.tok < b.tok;
        });
    }

    x_q8_.resize((size_t) T * L);
    x_d_.resize((size_t) T * nb_L);
    x_sum_.resize((size_t) T * nb_L);
    for (int t = 0; t < T; ++t) {
        quantize_f32_to_q8(job.x_latent + (size_t) t * L, L, x_q8_.data() + (size_t) t * L,
                           x_d_.data() + (size_t) t * nb_L, x_sum_.data() + (size_t) t * nb_L);
    }

    partial_out_.resize((size_t) n_threads_ * T * L);
    auto dispatch_phase = [&](int ph) {
        phase_ = ph;
        next_item_.store(0, std::memory_order_relaxed);
        done_waiting_.store(false, std::memory_order_relaxed);
        pending_.store(n_threads_, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        if (sleepers_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_work_.notify_all();
        }
    };
    auto sync_phase = [&]() {
        for (int sp = 0; sp < 80000; ++sp) {
            if (pending_.load(std::memory_order_acquire) == 0) return;
            ALMOND_CPU_PAUSE();
        }
        if (pending_.load(std::memory_order_acquire) == 0) return;
        std::unique_lock<std::mutex> lk(mu_);
        done_waiting_.store(true, std::memory_order_release);
        cv_done_.wait(lk, [&] { return pending_.load(std::memory_order_acquire) == 0; });
        done_waiting_.store(false, std::memory_order_relaxed);
    };

    // Single-phase expert-grouped (up+relu2+q8+down with dot8) for prefill / larger batches (>= 24 pairs);
    // for small decode verify batches (< 24 pairs), fine-grained row-parallel keeps all 12 cores balanced!
    if ((int) tasks_.size() >= 24) {
        dispatch_phase(2);
        async_active_ = true;
    } else {
        // Two-phase fine-grained row-parallel (very small T=1 decode: spread rows across all 12 cores)
        hidden_buf_.resize(tasks_.size() * F);
        dispatch_phase(0);
        sync_phase();
        x_q8_.resize(tasks_.size() * F);
        x_d_.resize(tasks_.size() * nb_F);
        x_sum_.resize(tasks_.size() * nb_F);
        for (size_t ti = 0; ti < tasks_.size(); ++ti) {
            quantize_f32_to_q8(hidden_buf_.data() + ti * F, F, x_q8_.data() + ti * F,
                               x_d_.data() + ti * nb_F, x_sum_.data() + ti * nb_F);
        }
        dispatch_phase(1);
        async_active_ = true;
    }
}

void CpuMoePool::wait() {
    if (!async_active_) return;
    for (int sp = 0; sp < 80000; ++sp) {
        if (pending_.load(std::memory_order_acquire) == 0) break;
        ALMOND_CPU_PAUSE();
    }
    if (pending_.load(std::memory_order_acquire) != 0) {
        std::unique_lock<std::mutex> lk(mu_);
        done_waiting_.store(true, std::memory_order_release);
        cv_done_.wait(lk, [&] { return pending_.load(std::memory_order_acquire) == 0; });
        done_waiting_.store(false, std::memory_order_relaxed);
    }
    async_active_ = false;
    const Job& J = *cur_job_;
    const size_t n = (size_t) J.n_tokens * J.latent;
    for (int t = 0; t < n_threads_; ++t) {
        const float* p = partial_out_.data() + (size_t) t * n;
        for (size_t i = 0; i < n; ++i) J.out_sum[i] += p[i];
    }
}

void CpuMoePool::run(Job& job) {
    launch(job);
    wait();
}

}  // namespace almond::mistral
