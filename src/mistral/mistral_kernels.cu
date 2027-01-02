#include "mistral_kernels.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace almond::mistral {

namespace {

constexpr int WARP = 32;

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16));
    v = fmaxf(v, __shfl_xor(v, 8));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 1));
    return v;
}

__device__ __forceinline__ float bf16_f32(uint16_t u) {
    return __uint_as_float((uint32_t) u << 16);
}

__device__ __forceinline__ uint16_t f32_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    // round to nearest even
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float clamped_relu2_f(float x, float scale) {
    if (x <= 0.0f) return 0.0f;
    float t = scale * tanhf(x * (1.0f / scale));
    return t * t;
}

__device__ __forceinline__ float e8m0_half_f32(uint8_t e) {
    uint32_t bits = (e < 2) ? (0x00200000u << e) : ((uint32_t) (e - 1) << 23);
    return __uint_as_float(bits);
}

// Pure-register ALU MXFP4 nibble decode: {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}
// ZERO constant-memory fetches!
__device__ __forceinline__ float mxfp4_nib_f32(uint32_t n) {
    const uint32_t m = n & 7u;
    const uint32_t word = (m & 4u) ? 0x0C080604u : 0x03020100u;
    const float mag = (float) ((word >> ((m & 3u) << 3)) & 0xFFu);
    return (n & 8u) ? -mag : mag;
}

// =========================================================================
// GEMV & Prefill Conversion Kernels
// =========================================================================

// Multi-token exact-T batched BF16 GEMV: reads each W row ONCE for all T tokens!
// 4 warps/block (4 output rows per block), vectorized 8-element BF16 loads (uint4 = 128-bit).
template <int T_EXACT>
__global__ void k_gemv_bf16_exact(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                  float* __restrict__ Y, int K, int N) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const uint16_t* wr = W + (size_t) row * K;
    float acc[T_EXACT];
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) acc[t] = 0.0f;

    const int K8 = K >> 3;
    const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
    for (int i = lane; i < K8; i += WARP) {
        const uint4 wv = wr4[i];
        const float w0 = bf16_f32(wv.x & 0xFFFFu), w1 = bf16_f32(wv.x >> 16);
        const float w2 = bf16_f32(wv.y & 0xFFFFu), w3 = bf16_f32(wv.y >> 16);
        const float w4 = bf16_f32(wv.z & 0xFFFFu), w5 = bf16_f32(wv.z >> 16);
        const float w6 = bf16_f32(wv.w & 0xFFFFu), w7 = bf16_f32(wv.w >> 16);
        #pragma unroll
        for (int t = 0; t < T_EXACT; ++t) {
            const float4* xt4 = reinterpret_cast<const float4*>(X + (size_t) t * K);
            const float4 x0 = xt4[2 * i + 0];
            const float4 x1 = xt4[2 * i + 1];
            acc[t] += w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w +
                      w4 * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w;
        }
    }
    for (int i = (K8 << 3) + lane; i < K; i += WARP) {
        const float w = bf16_f32(wr[i]);
        #pragma unroll
        for (int t = 0; t < T_EXACT; ++t) acc[t] += w * X[(size_t) t * K + i];
    }
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) {
        float v = warp_sum(acc[t]);
        if (lane == 0) Y[(size_t) t * N + row] = v;
    }
}

template <int MAX_T>
__global__ void k_gemv_bf16_batched(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                    float* __restrict__ Y, int K, int N, int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const uint16_t* wr = W + (size_t) row * K;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    const int K8 = K >> 3;
    const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
    for (int i = lane; i < K8; i += WARP) {
        const uint4 wv = wr4[i];
        const float w0 = bf16_f32(wv.x & 0xFFFFu), w1 = bf16_f32(wv.x >> 16);
        const float w2 = bf16_f32(wv.y & 0xFFFFu), w3 = bf16_f32(wv.y >> 16);
        const float w4 = bf16_f32(wv.z & 0xFFFFu), w5 = bf16_f32(wv.z >> 16);
        const float w6 = bf16_f32(wv.w & 0xFFFFu), w7 = bf16_f32(wv.w >> 16);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const float4* xt4 = reinterpret_cast<const float4*>(X + (size_t) t * K);
                const float4 x0 = xt4[2 * i + 0];
                const float4 x1 = xt4[2 * i + 1];
                acc[t] += w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w +
                          w4 * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w;
            }
        }
    }
    for (int i = (K8 << 3) + lane; i < K; i += WARP) {
        const float w = bf16_f32(wr[i]);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t)
            if (t < T) acc[t] += w * X[(size_t) t * K + i];
    }
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float v = warp_sum(acc[t]);
            if (lane == 0) Y[(size_t) t * N + row] = v;
        }
    }
}

template <int MAX_T>
__global__ void k_gemv_f32_batched(const float* __restrict__ W, const float* __restrict__ X,
                                   float* __restrict__ Y, int K, int N, int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const float* wr = W + (size_t) row * K;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    const int K4 = K >> 2;
    const float4* wr4 = reinterpret_cast<const float4*>(wr);
    for (int i = lane; i < K4; i += WARP) {
        const float4 a = wr4[i];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const float4 b = reinterpret_cast<const float4*>(X + (size_t) t * K)[i];
                acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        }
    }
    for (int i = (K4 << 2) + lane; i < K; i += WARP) {
        const float a = wr[i];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t)
            if (t < T) acc[t] += a * X[(size_t) t * K + i];
    }
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float v = warp_sum(acc[t]);
            if (lane == 0) Y[(size_t) t * N + row] = v;
        }
    }
}

// Multi-token exact-T 16B-aligned SoA Q8_0 GEMV: 1 lane = 16 int8 (int4 = 128-bit coalesced!) per iter!
// 4 warps/block (4 output rows/block), reads each W row ONCE for all T tokens!
template <int T_EXACT>
__global__ void k_gemv_q8_0_soa_exact(const int8_t* __restrict__ qs, const __half* __restrict__ d_arr,
                                      const float* __restrict__ X, float* __restrict__ Y, int K, int N) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int nb = K >> 5;          // K / 32
    const int nh = K >> 4;          // K / 16 (2 lanes per 32-element Q8_0 block)
    const int4* wrow = reinterpret_cast<const int4*>(qs + (size_t) row * K);
    const __half* drow = d_arr + (size_t) row * nb;

    float acc[T_EXACT];
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) acc[t] = 0.0f;

    for (int h = lane; h < nh; h += WARP) {
        const int4 wv = wrow[h];
        const float d = __half2float(drow[h >> 1]);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = d * (float) wb[j];
        const int col = h << 4;
        #pragma unroll
        for (int t = 0; t < T_EXACT; ++t) {
            const float4* xf = reinterpret_cast<const float4*>(X + (size_t) t * K + col);
            const float4 x0 = xf[0], x1 = xf[1], x2 = xf[2], x3 = xf[3];
            acc[t] += wf[0] * x0.x + wf[1] * x0.y + wf[2] * x0.z + wf[3] * x0.w +
                      wf[4] * x1.x + wf[5] * x1.y + wf[6] * x1.z + wf[7] * x1.w +
                      wf[8] * x2.x + wf[9] * x2.y + wf[10] * x2.z + wf[11] * x2.w +
                      wf[12] * x3.x + wf[13] * x3.y + wf[14] * x3.z + wf[15] * x3.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) {
        float v = warp_sum(acc[t]);
        if (lane == 0) Y[(size_t) t * N + row] = v;
    }
}

// Opt-in (ALMOND_MISTRAL_Q8_FAST=1) zero-loss exact FP32 X Q8_0 SoA GEMV:
// factors per-block scale d out of the 16-elem dot product (saves 15 fmul/int4) and computes
// R=2 output rows per warp with 8 warps/block (halves X L0/L1 reads & launch count).
// Microbench on RX 7900 XTX (T=3): lm_head 1.171 -> 0.960 ms (730 -> 892 GB/s, -18%), wqkv 0.050 -> 0.041 ms.
template <int T_EXACT, int R = 2, int NW = 8>
__global__ void k_gemv_q8_0_soa_exact_fast(const int8_t* __restrict__ qs, const __half* __restrict__ d_arr,
                                           const float* __restrict__ X, float* __restrict__ Y, int K, int N) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp_id) * R;
    if (row0 >= N) return;

    const int nb = K >> 5;
    const int nh = K >> 4;
    const int4* wrow[R];
    const __half* drow[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = min(row0 + r, N - 1);
        wrow[r] = reinterpret_cast<const int4*>(qs + (size_t) rr * K);
        drow[r] = d_arr + (size_t) rr * nb;
    }

    float acc[R][T_EXACT];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T_EXACT; ++t) acc[r][t] = 0.0f;

    for (int h = lane; h < nh; h += WARP) {
        const int bi = h >> 1;
        const int col = h << 4;
        int4 wv[R];
        float dv[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            wv[r] = wrow[r][h];
            dv[r] = __half2float(drow[r][bi]);
        }
        #pragma unroll
        for (int t = 0; t < T_EXACT; ++t) {
            const float4* xf = reinterpret_cast<const float4*>(X + (size_t) t * K + col);
            const float4 x0 = xf[0], x1 = xf[1], x2 = xf[2], x3 = xf[3];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int8_t* wb = reinterpret_cast<const int8_t*>(&wv[r]);
                float s = (float) wb[0] * x0.x + (float) wb[1] * x0.y + (float) wb[2] * x0.z + (float) wb[3] * x0.w;
                s += (float) wb[4] * x1.x + (float) wb[5] * x1.y + (float) wb[6] * x1.z + (float) wb[7] * x1.w;
                s += (float) wb[8] * x2.x + (float) wb[9] * x2.y + (float) wb[10] * x2.z + (float) wb[11] * x2.w;
                s += (float) wb[12] * x3.x + (float) wb[13] * x3.y + (float) wb[14] * x3.z + (float) wb[15] * x3.w;
                acc[r][t] += dv[r] * s;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r < N) {
            #pragma unroll
            for (int t = 0; t < T_EXACT; ++t) {
                float v = warp_sum(acc[r][t]);
                if (lane == 0) Y[(size_t) t * N + row0 + r] = v;
            }
        }
    }
}

template <int MAX_T>
__global__ void k_gemv_q8_0_soa_batched(const int8_t* __restrict__ qs, const __half* __restrict__ d_arr,
                                        const float* __restrict__ X, float* __restrict__ Y, int K, int N, int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int nb = K >> 5;
    const int nh = K >> 4;
    const int4* wrow = reinterpret_cast<const int4*>(qs + (size_t) row * K);
    const __half* drow = d_arr + (size_t) row * nb;

    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int h = lane; h < nh; h += WARP) {
        const int4 wv = wrow[h];
        const float d = __half2float(drow[h >> 1]);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = d * (float) wb[j];
        const int col = h << 4;
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const float4* xf = reinterpret_cast<const float4*>(X + (size_t) t * K + col);
                const float4 x0 = xf[0], x1 = xf[1], x2 = xf[2], x3 = xf[3];
                acc[t] += wf[0] * x0.x + wf[1] * x0.y + wf[2] * x0.z + wf[3] * x0.w +
                          wf[4] * x1.x + wf[5] * x1.y + wf[6] * x1.z + wf[7] * x1.w +
                          wf[8] * x2.x + wf[9] * x2.y + wf[10] * x2.z + wf[11] * x2.w +
                          wf[12] * x3.x + wf[13] * x3.y + wf[14] * x3.z + wf[15] * x3.w;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float v = warp_sum(acc[t]);
            if (lane == 0) Y[(size_t) t * N + row] = v;
        }
    }
}

__global__ void k_dequant_q8_0_soa_to_bf16(const int8_t* __restrict__ qs, const __half* __restrict__ d_arr,
                                           uint16_t* __restrict__ dst, int n_blocks) {
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const float d = __half2float(d_arr[b]);
    const int8_t q = qs[(size_t) b * 32 + lane];
    dst[(size_t) b * 32 + lane] = f32_bf16(d * (float) q);
}

// Vectorized Q8_0 SoA -> BF16 dequant (1 lane = 8 elems: int2 read + uint4 16B store, 8x fewer blocks!).
// Grid: (ceil(n_blocks / 64)), Block: 256 (4 lanes per 32-elem block = 64 blocks/workgroup).
__global__ void k_dequant_q8_0_soa_to_bf16_vec8(const int8_t* __restrict__ qs, const __half* __restrict__ d_arr,
                                                uint16_t* __restrict__ dst, int n_blocks) {
    const int tid = blockIdx.x * 256 + threadIdx.x;
    const int b = tid >> 2;
    if (b >= n_blocks) return;
    const int sub = tid & 3;
    const float d = __half2float(d_arr[b]);
    const int2 qv = *reinterpret_cast<const int2*>(qs + (size_t) b * 32 + sub * 8);
    const int8_t* q = reinterpret_cast<const int8_t*>(&qv);
    uint4 out_v;
    uint16_t* o = reinterpret_cast<uint16_t*>(&out_v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = f32_bf16(d * (float) q[j]);
    *reinterpret_cast<uint4*>(dst + (size_t) b * 32 + sub * 8) = out_v;
}

// Forward declaration (defined below in the IQ2_XXS section)
__device__ __forceinline__ int fast_sdot4(int a, int b, int c);

// Opt-in (ALMOND_MISTRAL_Q8_SDOT4=1) RDNA3 hardware sudot4 SoA Q8_0 GEMV (4x smaller X reads, ~6x fewer VALU ops).
template <int T_EXACT>
__global__ void k_gemv_q8_0_soa_sudot4_exact(const int8_t* __restrict__ qs, const __half* __restrict__ d_arr,
                                             const int* __restrict__ Xq, const float* __restrict__ Xd,
                                             float* __restrict__ Y, int K, int N) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int nb = K >> 5;
    const int nh = K >> 4;
    const int4* wrow = reinterpret_cast<const int4*>(qs + (size_t) row * K);
    const __half* drow = d_arr + (size_t) row * nb;
    const int4* xq4 = reinterpret_cast<const int4*>(Xq);

    float acc[T_EXACT];
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) acc[t] = 0.0f;

    for (int h = lane; h < nh; h += WARP) {
        const int4 wv = wrow[h];
        const int bi = h >> 1;
        const float dw = __half2float(drow[bi]);
        #pragma unroll
        for (int t = 0; t < T_EXACT; ++t) {
            const int4 xv = xq4[(size_t) t * nh + h];
            int sumi = fast_sdot4(wv.x, xv.x, 0);
            sumi = fast_sdot4(wv.y, xv.y, sumi);
            sumi = fast_sdot4(wv.z, xv.z, sumi);
            sumi = fast_sdot4(wv.w, xv.w, sumi);
            acc[t] += (dw * Xd[(size_t) t * nb + bi]) * (float) sumi;
        }
    }
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) {
        float v = warp_sum(acc[t]);
        if (lane == 0) Y[(size_t) t * N + row] = v;
    }
}

template <int MAX_T>
__global__ void k_gemv_q8_0_soa_sudot4_batched(const int8_t* __restrict__ qs, const __half* __restrict__ d_arr,
                                               const int* __restrict__ Xq, const float* __restrict__ Xd,
                                               float* __restrict__ Y, int K, int N, int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int nb = K >> 5;
    const int nh = K >> 4;
    const int4* wrow = reinterpret_cast<const int4*>(qs + (size_t) row * K);
    const __half* drow = d_arr + (size_t) row * nb;
    const int4* xq4 = reinterpret_cast<const int4*>(Xq);

    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int h = lane; h < nh; h += WARP) {
        const int4 wv = wrow[h];
        const int bi = h >> 1;
        const float dw = __half2float(drow[bi]);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const int4 xv = xq4[(size_t) t * nh + h];
                int sumi = fast_sdot4(wv.x, xv.x, 0);
                sumi = fast_sdot4(wv.y, xv.y, sumi);
                sumi = fast_sdot4(wv.z, xv.z, sumi);
                sumi = fast_sdot4(wv.w, xv.w, sumi);
                acc[t] += (dw * Xd[(size_t) t * nb + bi]) * (float) sumi;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float v = warp_sum(acc[t]);
            if (lane == 0) Y[(size_t) t * N + row] = v;
        }
    }
}

// Multi-token Q8_0 GEMV (AoS fallback): reads each W row ONCE for all T tokens!
template <int MAX_T>
__global__ void k_gemv_q8_0_batched(const uint8_t* __restrict__ W, const float* __restrict__ X,
                                    float* __restrict__ Y, int K, int N, int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int nb = K >> 5;
    const uint8_t* wr = W + (size_t) row * nb * 34;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t) b * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const float w = d * (float) reinterpret_cast<const int8_t*>(blk + 2)[lane];
        const int col = (b << 5) + lane;
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t)
            if (t < T) acc[t] += w * X[(size_t) t * K + col];
    }
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float v = warp_sum(acc[t]);
            if (lane == 0) Y[(size_t) t * N + row] = v;
        }
    }
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_bf16(src[i]);
}

__global__ void k_f32_to_bf16_vec4(const float* __restrict__ src, uint16_t* __restrict__ dst, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    uint2 out_v;
    uint16_t* o = reinterpret_cast<uint16_t*>(&out_v);
    o[0] = f32_bf16(v.x); o[1] = f32_bf16(v.y); o[2] = f32_bf16(v.z); o[3] = f32_bf16(v.w);
    reinterpret_cast<uint2*>(dst)[i] = out_v;
}

__global__ void k_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_f32(src[i]);
}

__global__ void k_bf16_to_f32_vec4(const uint16_t* __restrict__ src, float* __restrict__ dst, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 iv = reinterpret_cast<const uint2*>(src)[i];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&iv);
    float4 o;
    o.x = bf16_f32(h[0]); o.y = bf16_f32(h[1]); o.z = bf16_f32(h[2]); o.w = bf16_f32(h[3]);
    reinterpret_cast<float4*>(dst)[i] = o;
}

static inline bool use_vec_prefill() {
    static const bool v = (std::getenv("ALMOND_MISTRAL_VEC_PREFILL") &&
                           std::getenv("ALMOND_MISTRAL_VEC_PREFILL")[0] == '1');
    return v;
}

static inline void emit_f32_to_bf16(hipStream_t s, const float* src, uint16_t* dst, int n) {
    if (n <= 0) return;
    if (use_vec_prefill() && (n & 3) == 0 && ((((uintptr_t) src | (uintptr_t) dst) & 15u) == 0)) {
        const int n4 = n >> 2;
        hipLaunchKernelGGL(k_f32_to_bf16_vec4, dim3((n4 + 255) / 256), dim3(256), 0, s, src, dst, n4);
    } else {
        hipLaunchKernelGGL(k_f32_to_bf16, dim3((n + 255) / 256), dim3(256), 0, s, src, dst, n);
    }
}

static inline void emit_bf16_to_f32(hipStream_t s, const uint16_t* src, float* dst, int n) {
    if (n <= 0) return;
    if (use_vec_prefill() && (n & 3) == 0 && ((((uintptr_t) src | (uintptr_t) dst) & 15u) == 0)) {
        const int n4 = n >> 2;
        hipLaunchKernelGGL(k_bf16_to_f32_vec4, dim3((n4 + 255) / 256), dim3(256), 0, s, src, dst, n4);
    } else {
        hipLaunchKernelGGL(k_bf16_to_f32, dim3((n + 255) / 256), dim3(256), 0, s, src, dst, n);
    }
}

__global__ void k_dequant_q8_0_to_bf16(const uint8_t* __restrict__ src, uint16_t* __restrict__ dst, int n_blocks) {
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const uint8_t* blk = src + (size_t) b * 34;
    const float d = __half2float(*reinterpret_cast<const __half*>(blk));
    const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[lane];
    dst[(size_t) b * 32 + lane] = f32_bf16(d * (float) q);
}

// =========================================================================
// IQ4_NL (32-val blocks, 18 B) and Q6_K (256-val blocks, 210 B) Dense Linear Kernels
// =========================================================================

__device__ __forceinline__ int fast_sdot4(int a, int b, int c) {
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1200__) || defined(__gfx1201__)) && __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx1030__) && __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const int8_t* sa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* sb = reinterpret_cast<const int8_t*>(&b);
    return c + sa[0] * sb[0] + sa[1] * sb[1] + sa[2] * sb[2] + sa[3] * sb[3];
#endif
}

// Fast coalesced IQ4_NL GEMV using hardware v_dot4_i32_i8 (sdot4) + v_perm_b32 codebook lookup!
// Each lane processes 1 whole 32-value block per iter (reads 4 uint32_t qs + 1 half d) -> zero shfl in inner loop!
// Wait: for maximum VRAM coalescing across lanes, each warp processes 1 output row, quantizing X once into
// sc.bf16_a (int8) + sc.bf16_b (f32 scale) and calling fast_sdot4 on packed int32 weights.
template <int T_MAX>
__global__ void k_gemv_iq4_nl_sdot4(const uint8_t* __restrict__ W, const int* __restrict__ Xq,
                                    const float* __restrict__ Xd, float* __restrict__ Y, int K, int N, int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int nb = K >> 5;  // K / 32
    const uint8_t* wr = W + (size_t) row * nb * 18;
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(kvalues_iq4nl);
    const uint32_t t0 = v32[0], t1 = v32[1], t2 = v32[2], t3 = v32[3];

    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    for (int b = lane; b < nb; b += WARP) {
        const uint8_t* blk = wr + (size_t) b * 18;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
        uint32_t q4[4];
        memcpy(q4, blk + 2, 16);

        int wlo[4], whi[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qe = q4[j];
            const uint32_t qo = qe >> 4;
            const uint32_t el = __builtin_amdgcn_perm(t1, t0, qe & 0x07070707u);
            const uint32_t eh = __builtin_amdgcn_perm(t3, t2, qe & 0x07070707u);
            wlo[j] = (int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((qe & 0x08080808u) >> 1));
            const uint32_t ol = __builtin_amdgcn_perm(t1, t0, qo & 0x07070707u);
            const uint32_t oh = __builtin_amdgcn_perm(t3, t2, qo & 0x07070707u);
            whi[j] = (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((qo & 0x08080808u) >> 1));
        }

        const int xbase = b * 8;
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                const int* xb = Xq + (size_t) t * (nb * 8) + xbase;
                int sumi = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sumi = fast_sdot4(wlo[j], xb[j], sumi);
                    sumi = fast_sdot4(whi[j], xb[j + 4], sumi);
                }
                acc[t] += (d * Xd[(size_t) t * nb + b]) * (float) sumi;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) Y[(size_t) t * N + row] = s;
        }
    }
}

// 16B-aligned SoA IQ4_NL GEMV (zero extra VRAM, single-alloc qs[16B] + d[2B]):
// 16 lanes/row (2 rows/warp, 8 rows/block), coalesced 128-bit uint4 weight loads + int4 q8 activation loads!
// 100% lane utilization for K=5632 (nb=176 = 11*16) and K=2560 (nb=80 = 5*16).
template <int T_EXACT>
__global__ void k_gemv_iq4_nl_soa_u4_exact(const uint4* __restrict__ w_qs4, const uint16_t* __restrict__ w_d,
                                           const int4* __restrict__ Xq4, const float* __restrict__ Xd,
                                           float* __restrict__ Y, int K, int N) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_in_w = lane >> 4;
    const int l16 = lane & 15;
    const int row = (blockIdx.x * 4 + warp_id) * 2 + r_in_w;
    if (row >= N) return;

    const int nb = K >> 5;
    const size_t base = (size_t) row * nb;
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(kvalues_iq4nl);
    const uint32_t t0 = v32[0], t1 = v32[1], t2 = v32[2], t3 = v32[3];

    float acc[T_EXACT];
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) acc[t] = 0.0f;

    for (int b = l16; b < nb; b += 16) {
        const size_t bi = base + b;
        const float d = __half2float(*reinterpret_cast<const __half*>(&w_d[bi]));
        const uint4 wv = w_qs4[bi];
        const uint32_t q4[4] = {wv.x, wv.y, wv.z, wv.w};

        int wlo[4], whi[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qe = q4[j];
            const uint32_t qo = qe >> 4;
            const uint32_t el = __builtin_amdgcn_perm(t1, t0, qe & 0x07070707u);
            const uint32_t eh = __builtin_amdgcn_perm(t3, t2, qe & 0x07070707u);
            wlo[j] = (int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((qe & 0x08080808u) >> 1));
            const uint32_t ol = __builtin_amdgcn_perm(t1, t0, qo & 0x07070707u);
            const uint32_t oh = __builtin_amdgcn_perm(t3, t2, qo & 0x07070707u);
            whi[j] = (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((qo & 0x08080808u) >> 1));
        }

        #pragma unroll
        for (int t = 0; t < T_EXACT; ++t) {
            const int4 xlo = Xq4[(size_t) t * (nb * 2) + b * 2 + 0];
            const int4 xhi = Xq4[(size_t) t * (nb * 2) + b * 2 + 1];
            int sumi = fast_sdot4(wlo[0], xlo.x, 0);
            sumi = fast_sdot4(wlo[1], xlo.y, sumi);
            sumi = fast_sdot4(wlo[2], xlo.z, sumi);
            sumi = fast_sdot4(wlo[3], xlo.w, sumi);
            sumi = fast_sdot4(whi[0], xhi.x, sumi);
            sumi = fast_sdot4(whi[1], xhi.y, sumi);
            sumi = fast_sdot4(whi[2], xhi.z, sumi);
            sumi = fast_sdot4(whi[3], xhi.w, sumi);
            acc[t] += (d * Xd[(size_t) t * nb + b]) * (float) sumi;
        }
    }
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) {
        float s = acc[t];
        s += __shfl_xor(s, 8);
        s += __shfl_xor(s, 4);
        s += __shfl_xor(s, 2);
        s += __shfl_xor(s, 1);
        if (l16 == 0) Y[(size_t) t * N + row] = s;
    }
}

template <int T_MAX>
__global__ void k_gemv_iq4_nl_soa_u4_batched(const uint4* __restrict__ w_qs4, const uint16_t* __restrict__ w_d,
                                             const int4* __restrict__ Xq4, const float* __restrict__ Xd,
                                             float* __restrict__ Y, int K, int N, int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_in_w = lane >> 4;
    const int l16 = lane & 15;
    const int row = (blockIdx.x * 4 + warp_id) * 2 + r_in_w;
    if (row >= N) return;

    const int nb = K >> 5;
    const size_t base = (size_t) row * nb;
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(kvalues_iq4nl);
    const uint32_t t0 = v32[0], t1 = v32[1], t2 = v32[2], t3 = v32[3];

    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    for (int b = l16; b < nb; b += 16) {
        const size_t bi = base + b;
        const float d = __half2float(*reinterpret_cast<const __half*>(&w_d[bi]));
        const uint4 wv = w_qs4[bi];
        const uint32_t q4[4] = {wv.x, wv.y, wv.z, wv.w};

        int wlo[4], whi[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qe = q4[j];
            const uint32_t qo = qe >> 4;
            const uint32_t el = __builtin_amdgcn_perm(t1, t0, qe & 0x07070707u);
            const uint32_t eh = __builtin_amdgcn_perm(t3, t2, qe & 0x07070707u);
            wlo[j] = (int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((qe & 0x08080808u) >> 1));
            const uint32_t ol = __builtin_amdgcn_perm(t1, t0, qo & 0x07070707u);
            const uint32_t oh = __builtin_amdgcn_perm(t3, t2, qo & 0x07070707u);
            whi[j] = (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((qo & 0x08080808u) >> 1));
        }

        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                const int4 xlo = Xq4[(size_t) t * (nb * 2) + b * 2 + 0];
                const int4 xhi = Xq4[(size_t) t * (nb * 2) + b * 2 + 1];
                int sumi = fast_sdot4(wlo[0], xlo.x, 0);
                sumi = fast_sdot4(wlo[1], xlo.y, sumi);
                sumi = fast_sdot4(wlo[2], xlo.z, sumi);
                sumi = fast_sdot4(wlo[3], xlo.w, sumi);
                sumi = fast_sdot4(whi[0], xhi.x, sumi);
                sumi = fast_sdot4(whi[1], xhi.y, sumi);
                sumi = fast_sdot4(whi[2], xhi.z, sumi);
                sumi = fast_sdot4(whi[3], xhi.w, sumi);
                acc[t] += (d * Xd[(size_t) t * nb + b]) * (float) sumi;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            float s = acc[t];
            s += __shfl_xor(s, 8);
            s += __shfl_xor(s, 4);
            s += __shfl_xor(s, 2);
            s += __shfl_xor(s, 1);
            if (l16 == 0) Y[(size_t) t * N + row] = s;
        }
    }
}

__global__ void k_dequant_iq4_nl_soa_to_bf16(const uint8_t* __restrict__ w_qs, const uint16_t* __restrict__ w_d,
                                             uint16_t* __restrict__ dst, int n_blocks) {
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const float d = __half2float(*reinterpret_cast<const __half*>(&w_d[b]));
    const uint8_t byte = w_qs[(size_t) b * 16 + (lane & 15)];
    const int8_t v = (lane < 16) ? kvalues_iq4nl[byte & 0x0F] : kvalues_iq4nl[byte >> 4];
    dst[(size_t) b * 32 + lane] = f32_bf16(d * (float) v);
}

__global__ void k_dequant_iq4_nl_to_bf16(const uint8_t* __restrict__ src, uint16_t* __restrict__ dst, int n_blocks) {
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const uint8_t* blk = src + (size_t) b * 18;
    uint16_t dh;
    memcpy(&dh, blk, 2);
    const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
    const uint8_t byte = blk[2 + (lane & 15)];
    const int8_t v = (lane < 16) ? kvalues_iq4nl[byte & 0x0F] : kvalues_iq4nl[byte >> 4];
    dst[(size_t) b * 32 + lane] = f32_bf16(d * (float) v);
}

__device__ __forceinline__ uint32_t ld_u32_a2(const uint8_t* p) {
    const uint16_t* u = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) u[0] | ((uint32_t) u[1] << 16);
}

// Fast Q6_K GEMV using hardware v_dot4_i32_iu8 (sudot4) against quantized q8 activations!
// 32 lanes per row processing 2 blocks in parallel (16 lanes/block, 8 warps/block);
// each lane uses 2-byte-aligned u16 loads (block_q6_K is 210 B) and reuses ql & qh across
// low nibble (q_half = hs) and high nibble (q_half = hs + 2).
// Cold-VRAM RX 7900 XTX (20x 33.1 MB, K=5632, N=7168, T=4): 0.131 -> 0.079 ms/mat (252.6 -> 419.5 GB/s, 1.66x).
template <int T_MAX>
__global__ void k_gemv_q6_K_sudot4(const uint8_t* __restrict__ W, const int* __restrict__ Xq,
                                   const float* __restrict__ Xd, float* __restrict__ Y, int K, int N, int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    const int l = lane & 15;
    const int j = l & 7;      // 0..7 -> byte offset j*4 within 32-byte chunk
    const int hs = l >> 3;    // 0..1 -> q_half = hs (low nibble) and hs + 2 (high nibble)
    const int b0 = lane >> 4; // 0..1 -> 2 blocks in parallel per warp
    const int nb = K >> 8;    // K / 256
    const int nb32 = K >> 5;  // K / 32
    const block_q6_K* wr = reinterpret_cast<const block_q6_K*>(W) + (size_t) row * nb;
    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    for (int b = b0; b < nb; b += 2) {
        const block_q6_K& blk = wr[b];
        const float d = __half2float(*reinterpret_cast<const __half*>(&blk.d));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t vl = ld_u32_a2(blk.ql + h * 64 + hs * 32 + j * 4);
            const uint32_t vh = ld_u32_a2(blk.qh + h * 32 + j * 4);
            #pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int q_half = hs + hi * 2;
                const uint32_t vil = (hi ? (vl >> 4) : vl) & 0x0F0F0F0Fu;
                const uint32_t vih = ((vh >> (q_half * 2)) << 4) & 0x30303030u;
                const int vi = (int) ((((vil | vih) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);  // exact q6 - 32
                const float dsc = d * (float) blk.scales[h * 8 + q_half * 2 + (j >> 2)];
                const int xi = b * 64 + h * 32 + q_half * 8 + j;
                const int di = b * 8 + h * 4 + q_half;
                #pragma unroll
                for (int t = 0; t < T_MAX; ++t) {
                    if (t < T) {
                        const int xw = Xq[(size_t) t * (nb32 * 8) + xi];
                        acc[t] += (dsc * Xd[(size_t) t * nb32 + di]) * (float) fast_sdot4(vi, xw, 0);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) Y[(size_t) t * N + row] = s;
        }
    }
}

// 16B-aligned SoA Q6_K GEMV (zero extra VRAM, exact 210 B/block split into ql/qh/sc/d):
// Exact-T variant (no T_MAX register waste or runtime branch for T=1..4!)
template <int T_EXACT>
__global__ void k_gemv_q6_K_soa_u4_exact(const uint4* __restrict__ w_ql4, const uint4* __restrict__ w_qh4,
                                         const uint4* __restrict__ w_sc4, const uint16_t* __restrict__ w_d,
                                         const int4* __restrict__ Xq4, const float* __restrict__ Xd,
                                         float* __restrict__ Y, int K, int N) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int j8 = lane & 7;      // 0..7
    const int b0 = lane >> 3;     // 0..3 -> 4 blocks in parallel per warp
    const int h = j8 >> 2;        // 0..1 (128-val half)
    const int hs = (j8 >> 1) & 1; // 0..1 (32-byte chunk)
    const int jp = j8 & 1;        // 0..1 (4-word pair)
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t base = (size_t) row * nb;

    float acc[T_EXACT];
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) acc[t] = 0.0f;

    for (int b = b0; b < nb; b += 4) {
        const size_t bi = base + b;
        const float d = __half2float(*reinterpret_cast<const __half*>(&w_d[bi]));
        const uint4 vl4 = w_ql4[bi * 8 + j8];
        const uint4 vh4 = w_qh4[bi * 4 + h * 2 + jp];
        const uint32_t vl[4] = {vl4.x, vl4.y, vl4.z, vl4.w};
        const uint32_t vh[4] = {vh4.x, vh4.y, vh4.z, vh4.w};
        const uint4 sc4_v = w_sc4[bi];
        const int8_t* sc_b = reinterpret_cast<const int8_t*>(&sc4_v);
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int q_half = hs + hi * 2;
            const float dsc = d * (float) sc_b[h * 8 + q_half * 2 + jp];
            const int xi4 = b * 16 + h * 8 + q_half * 2 + jp;
            const int di = b * 8 + h * 4 + q_half;
            int vi[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t vil = (hi ? (vl[k] >> 4) : vl[k]) & 0x0F0F0F0Fu;
                const uint32_t vih = ((vh[k] >> (q_half * 2)) << 4) & 0x30303030u;
                vi[k] = (int) ((((vil | vih) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            }
            #pragma unroll
            for (int t = 0; t < T_EXACT; ++t) {
                const int4 xv = Xq4[(size_t) t * (nb32 * 2) + xi4];
                int sumi = fast_sdot4(vi[0], xv.x, 0);
                sumi = fast_sdot4(vi[1], xv.y, sumi);
                sumi = fast_sdot4(vi[2], xv.z, sumi);
                sumi = fast_sdot4(vi[3], xv.w, sumi);
                acc[t] += (dsc * Xd[(size_t) t * nb32 + di]) * (float) sumi;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0) Y[(size_t) t * N + row] = s;
    }
}

// Opt-in (ALMOND_MISTRAL_Q6K_FAST=1) zero-loss multi-row exact-T Q6_K SoA GEMV for large N (e.g. 262K lm_head):
// R=2 rows/warp x NW=8 warps/block halves Xq4/Xd L0/L1 loads and launch count while keeping exact fast_sdot4 math.
template <int T_EXACT, int R = 2, int NW = 8>
__global__ void k_gemv_q6_K_soa_u4_fast(const uint4* __restrict__ w_ql4, const uint4* __restrict__ w_qh4,
                                        const uint4* __restrict__ w_sc4, const uint16_t* __restrict__ w_d,
                                        const int4* __restrict__ Xq4, const float* __restrict__ Xd,
                                        float* __restrict__ Y, int K, int N) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp_id) * R;
    if (row0 >= N) return;

    const int j8 = lane & 7;
    const int b0 = lane >> 3;
    const int h = j8 >> 2;
    const int hs = (j8 >> 1) & 1;
    const int jp = j8 & 1;
    const int nb = K >> 8;
    const int nb32 = K >> 5;

    size_t base[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) base[r] = (size_t) min(row0 + r, N - 1) * nb;

    float acc[R][T_EXACT];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < T_EXACT; ++t) acc[r][t] = 0.0f;

    for (int b = b0; b < nb; b += 4) {
        float d[R];
        uint4 vl4[R], vh4[R], sc4_v[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t bi = base[r] + b;
            d[r] = __half2float(*reinterpret_cast<const __half*>(&w_d[bi]));
            vl4[r] = w_ql4[bi * 8 + j8];
            vh4[r] = w_qh4[bi * 4 + h * 2 + jp];
            sc4_v[r] = w_sc4[bi];
        }
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int q_half = hs + hi * 2;
            const int xi4 = b * 16 + h * 8 + q_half * 2 + jp;
            const int di = b * 8 + h * 4 + q_half;
            int vi[R][4];
            float dsc[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t vl[4] = {vl4[r].x, vl4[r].y, vl4[r].z, vl4[r].w};
                const uint32_t vh[4] = {vh4[r].x, vh4[r].y, vh4[r].z, vh4[r].w};
                const int8_t* sc_b = reinterpret_cast<const int8_t*>(&sc4_v[r]);
                dsc[r] = d[r] * (float) sc_b[h * 8 + q_half * 2 + jp];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t vil = (hi ? (vl[k] >> 4) : vl[k]) & 0x0F0F0F0Fu;
                    const uint32_t vih = ((vh[k] >> (q_half * 2)) << 4) & 0x30303030u;
                    vi[r][k] = (int) ((((vil | vih) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                }
            }
            #pragma unroll
            for (int t = 0; t < T_EXACT; ++t) {
                const int4 xv = Xq4[(size_t) t * (nb32 * 2) + xi4];
                const float xd = Xd[(size_t) t * nb32 + di];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int sumi = fast_sdot4(vi[r][0], xv.x, 0);
                    sumi = fast_sdot4(vi[r][1], xv.y, sumi);
                    sumi = fast_sdot4(vi[r][2], xv.z, sumi);
                    sumi = fast_sdot4(vi[r][3], xv.w, sumi);
                    acc[r][t] += (dsc[r] * xd) * (float) sumi;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r < N) {
            #pragma unroll
            for (int t = 0; t < T_EXACT; ++t) {
                const float s = warp_sum(acc[r][t]);
                if (lane == 0) Y[(size_t) t * N + row0 + r] = s;
            }
        }
    }
}

// 16-lane/row SoA Q6_K GEMV (2 blocks in parallel per half-warp, 2 rows/warp, 8 rows/block):
// 100% lane utilization when nb % 4 == 2 (e.g. ffn_latent_up K=1536 -> nb=6 = 3 exact iters!).
template <int T_EXACT>
__global__ void k_gemv_q6_K_soa_u4_16l(const uint4* __restrict__ w_ql4, const uint4* __restrict__ w_qh4,
                                       const uint4* __restrict__ w_sc4, const uint16_t* __restrict__ w_d,
                                       const int4* __restrict__ Xq4, const float* __restrict__ Xd,
                                       float* __restrict__ Y, int K, int N) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_in_w = lane >> 4;
    const int l16 = lane & 15;
    const int row = (blockIdx.x * 4 + warp_id) * 2 + r_in_w;
    if (row >= N) return;

    const int j8 = l16 & 7;       // 0..7
    const int b0 = l16 >> 3;      // 0..1 -> 2 blocks in parallel per half-warp
    const int h = j8 >> 2;
    const int hs = (j8 >> 1) & 1;
    const int jp = j8 & 1;
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t base = (size_t) row * nb;

    float acc[T_EXACT];
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) acc[t] = 0.0f;

    for (int b = b0; b < nb; b += 2) {
        const size_t bi = base + b;
        const float d = __half2float(*reinterpret_cast<const __half*>(&w_d[bi]));
        const uint4 vl4 = w_ql4[bi * 8 + j8];
        const uint4 vh4 = w_qh4[bi * 4 + h * 2 + jp];
        const uint32_t vl[4] = {vl4.x, vl4.y, vl4.z, vl4.w};
        const uint32_t vh[4] = {vh4.x, vh4.y, vh4.z, vh4.w};
        const uint4 sc4_v = w_sc4[bi];
        const int8_t* sc_b = reinterpret_cast<const int8_t*>(&sc4_v);
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int q_half = hs + hi * 2;
            const float dsc = d * (float) sc_b[h * 8 + q_half * 2 + jp];
            const int xi4 = b * 16 + h * 8 + q_half * 2 + jp;
            const int di = b * 8 + h * 4 + q_half;
            int vi[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t vil = (hi ? (vl[k] >> 4) : vl[k]) & 0x0F0F0F0Fu;
                const uint32_t vih = ((vh[k] >> (q_half * 2)) << 4) & 0x30303030u;
                vi[k] = (int) ((((vil | vih) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            }
            #pragma unroll
            for (int t = 0; t < T_EXACT; ++t) {
                const int4 xv = Xq4[(size_t) t * (nb32 * 2) + xi4];
                int sumi = fast_sdot4(vi[0], xv.x, 0);
                sumi = fast_sdot4(vi[1], xv.y, sumi);
                sumi = fast_sdot4(vi[2], xv.z, sumi);
                sumi = fast_sdot4(vi[3], xv.w, sumi);
                acc[t] += (dsc * Xd[(size_t) t * nb32 + di]) * (float) sumi;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) {
        float s = acc[t];
        s += __shfl_xor(s, 8);
        s += __shfl_xor(s, 4);
        s += __shfl_xor(s, 2);
        s += __shfl_xor(s, 1);
        if (l16 == 0) Y[(size_t) t * N + row] = s;
    }
}

template <int T_MAX>
__global__ void k_gemv_q6_K_soa_u4(const uint4* __restrict__ w_ql4, const uint4* __restrict__ w_qh4,
                                   const uint4* __restrict__ w_sc4, const uint16_t* __restrict__ w_d,
                                   const int4* __restrict__ Xq4, const float* __restrict__ Xd,
                                   float* __restrict__ Y, int K, int N, int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int j8 = lane & 7;      // 0..7
    const int b0 = lane >> 3;     // 0..3 -> 4 blocks in parallel per warp
    const int h = j8 >> 2;        // 0..1 (128-val half)
    const int hs = (j8 >> 1) & 1; // 0..1 (32-byte chunk)
    const int jp = j8 & 1;        // 0..1 (4-word pair)
    const int nb = K >> 8;
    const int nb32 = K >> 5;
    const size_t base = (size_t) row * nb;

    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    for (int b = b0; b < nb; b += 4) {
        const size_t bi = base + b;
        const float d = __half2float(*reinterpret_cast<const __half*>(&w_d[bi]));
        const uint4 vl4 = w_ql4[bi * 8 + j8];
        const uint4 vh4 = w_qh4[bi * 4 + h * 2 + jp];
        const uint32_t vl[4] = {vl4.x, vl4.y, vl4.z, vl4.w};
        const uint32_t vh[4] = {vh4.x, vh4.y, vh4.z, vh4.w};
        const uint4 sc4_v = w_sc4[bi];
        const int8_t* sc_b = reinterpret_cast<const int8_t*>(&sc4_v);
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int q_half = hs + hi * 2;
            const float dsc = d * (float) sc_b[h * 8 + q_half * 2 + jp];
            const int xi4 = b * 16 + h * 8 + q_half * 2 + jp;
            const int di = b * 8 + h * 4 + q_half;
            int vi[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t vil = (hi ? (vl[k] >> 4) : vl[k]) & 0x0F0F0F0Fu;
                const uint32_t vih = ((vh[k] >> (q_half * 2)) << 4) & 0x30303030u;
                vi[k] = (int) ((((vil | vih) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            }
            #pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (t < T) {
                    const int4 xv = Xq4[(size_t) t * (nb32 * 2) + xi4];
                    int sumi = fast_sdot4(vi[0], xv.x, 0);
                    sumi = fast_sdot4(vi[1], xv.y, sumi);
                    sumi = fast_sdot4(vi[2], xv.z, sumi);
                    sumi = fast_sdot4(vi[3], xv.w, sumi);
                    acc[t] += (dsc * Xd[(size_t) t * nb32 + di]) * (float) sumi;
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) Y[(size_t) t * N + row] = s;
        }
    }
}

__global__ void k_dequant_q6_K_soa_to_bf16(const uint8_t* __restrict__ w_ql, const uint8_t* __restrict__ w_qh,
                                           const int8_t* __restrict__ w_sc, const uint16_t* __restrict__ w_d,
                                           uint16_t* __restrict__ dst, int n_blocks) {
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const float d = __half2float(*reinterpret_cast<const __half*>(&w_d[b]));
    const int is = lane >> 4;
    uint16_t* out = dst + (size_t) b * 256;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t* ql = w_ql + (size_t) b * 128 + h * 64;
        const uint8_t* qh = w_qh + (size_t) b * 64 + h * 32;
        const int8_t* sc = w_sc + (size_t) b * 16 + h * 8;
        const uint8_t ql0 = ql[lane];
        const uint8_t ql1 = ql[lane + 32];
        const uint8_t qh0 = qh[lane];
        const int q1 = (int) ((ql0 & 0x0F) | (((qh0 >> 0) & 3) << 4)) - 32;
        const int q2 = (int) ((ql1 & 0x0F) | (((qh0 >> 2) & 3) << 4)) - 32;
        const int q3 = (int) ((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)) - 32;
        const int q4 = (int) ((ql1 >> 4) | (((qh0 >> 6) & 3) << 4)) - 32;
        uint16_t* o = out + h * 128 + lane;
        o[0]  = f32_bf16(d * (float) sc[is + 0] * (float) q1);
        o[32] = f32_bf16(d * (float) sc[is + 2] * (float) q2);
        o[64] = f32_bf16(d * (float) sc[is + 4] * (float) q3);
        o[96] = f32_bf16(d * (float) sc[is + 6] * (float) q4);
    }
}

__global__ void k_dequant_q6_K_to_bf16(const uint8_t* __restrict__ src, uint16_t* __restrict__ dst, int n_blocks) {
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const block_q6_K& blk = reinterpret_cast<const block_q6_K*>(src)[b];
    const float d = __half2float(*reinterpret_cast<const __half*>(&blk.d));
    const int is = lane >> 4;
    uint16_t* out = dst + (size_t) b * 256;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t* ql = blk.ql + h * 64;
        const uint8_t* qh = blk.qh + h * 32;
        const int8_t* sc = blk.scales + h * 8;
        const uint8_t ql0 = ql[lane];
        const uint8_t ql1 = ql[lane + 32];
        const uint8_t qh0 = qh[lane];
        const int q1 = (int) ((ql0 & 0x0F) | (((qh0 >> 0) & 3) << 4)) - 32;
        const int q2 = (int) ((ql1 & 0x0F) | (((qh0 >> 2) & 3) << 4)) - 32;
        const int q3 = (int) ((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)) - 32;
        const int q4 = (int) ((ql1 >> 4) | (((qh0 >> 6) & 3) << 4)) - 32;
        uint16_t* o = out + h * 128 + lane;
        o[0]  = f32_bf16(d * (float) sc[is + 0] * (float) q1);
        o[32] = f32_bf16(d * (float) sc[is + 2] * (float) q2);
        o[64] = f32_bf16(d * (float) sc[is + 4] * (float) q3);
        o[96] = f32_bf16(d * (float) sc[is + 6] * (float) q4);
    }
}

// =========================================================================
// HyperConnections & Elementwise Kernels
// =========================================================================

__global__ void k_hc_wide_read_norm(const float* __restrict__ streams, const float* __restrict__ factors,
                                    const float* __restrict__ norm_w, int T, int E, float eps,
                                    float* __restrict__ out) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float f0 = factors[0], f1 = factors[1], f2 = factors[2];
    const float* s0 = streams + (size_t) t * 3 * E;
    const float* s1 = s0 + E;
    const float* s2 = s1 + E;
    float* dst = out + (size_t) t * E;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float v = f0 * s0[i] + f1 * s1[i] + f2 * s2[i];
        dst[i] = v;
        sq += v * v;
    }
    __shared__ float smem[8];
    sq = warp_sum(sq);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) tot += smem[w];
        smem[0] = rsqrtf(tot / (float) E + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        dst[i] = dst[i] * inv * norm_w[i];
    }
}

__global__ void k_hc_wide_write(float* __restrict__ streams, const float* __restrict__ ret,
                                const float* __restrict__ wfac, const float* __restrict__ update, int T, int E) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * E;
    if (idx >= total) return;
    const int t = idx / E;
    const int i = idx - t * E;
    const float u = update[idx];
    float* st = streams + (size_t) t * 3 * E + i;
    st[0] = st[0] * ret[0] + u * wfac[0];
    st[E] = st[E] * ret[1] + u * wfac[1];
    st[2 * E] = st[2 * E] * ret[2] + u * wfac[2];
}

__global__ void k_hc_wide_write_add(float* __restrict__ streams, const float* __restrict__ wfac,
                                    const float* __restrict__ update, int T, int E) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * E;
    if (idx >= total) return;
    const int t = idx / E;
    const int i = idx - t * E;
    const float u = update[idx];
    float* st = streams + (size_t) t * 3 * E + i;
    st[0] += u * wfac[0];
    st[E] += u * wfac[1];
    st[2 * E] += u * wfac[2];
}

__global__ void k_embed_to_streams(const float* __restrict__ emb, int T, int E, float* __restrict__ streams) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * E) return;
    const int t = idx / E;
    const int i = idx - t * E;
    const float v = emb[idx];
    float* st = streams + (size_t) t * 3 * E + i;
    st[0] = v;
    st[E] = v;
    st[2 * E] = v;
}

__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_rms_norm(const float* __restrict__ x, const float* __restrict__ w, int T, int D, float eps,
                           float* __restrict__ out) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* xr = x + (size_t) t * D;
    float* yr = out + (size_t) t * D;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xr[i];
        sq += v * v;
    }
    __shared__ float smem[8];
    sq = warp_sum(sq);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int wi = 0; wi < nw; ++wi) tot += smem[wi];
        smem[0] = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

__global__ void k_layer_norm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                             int T, int D, float eps, float* __restrict__ out) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* xr = x + (size_t) t * D;
    float* yr = out + (size_t) t * D;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += xr[i];
    __shared__ float smem[8];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int wi = 0; wi < (blockDim.x >> 5); ++wi) tot += smem[wi];
        smem[0] = tot / (float) D;
    }
    __syncthreads();
    const float mu = smem[0];
    float sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = xr[i] - mu;
        sq += d * d;
    }
    sq = warp_sum(sq);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int wi = 0; wi < (blockDim.x >> 5); ++wi) tot += smem[wi];
        smem[0] = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = (xr[i] - mu) * inv * w[i] + b[i];
}

__global__ void k_clamped_relu2_inplace(float* __restrict__ x, int n, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = clamped_relu2_f(x[i], scale);
}

// =========================================================================
// GDP Kernels (Conv1d + SiLU, P=3 Householder Recurrence, Gated Group RMSNorm)
// =========================================================================

__global__ void k_gdp_conv1d_silu(float* __restrict__ hist, const float* __restrict__ qkv,
                                  const float* __restrict__ w, int T, int C, float* __restrict__ out,
                                  float* __restrict__ hist_snap) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = w[c * 4 + 0];
    const float w1 = w[c * 4 + 1];
    const float w2 = w[c * 4 + 2];
    const float w3 = w[c * 4 + 3];
    float h0 = hist[0 * C + c];
    float h1 = hist[1 * C + c];
    float h2 = hist[2 * C + c];
    for (int t = 0; t < T; ++t) {
        const float cur = qkv[(size_t) t * C + c];
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        out[(size_t) t * C + c] = silu_f(y);
        h0 = h1;
        h1 = h2;
        h2 = cur;
        if (hist_snap) {
            float* hs = hist_snap + (size_t) t * 3 * C;
            hs[0 * C + c] = h0;
            hs[1 * C + c] = h1;
            hs[2 * C + c] = h2;
        }
    }
    hist[0 * C + c] = h0;
    hist[1 * C + c] = h1;
    hist[2 * C + c] = h2;
}

// GDP P=3 Householder recurrence: H heads (24 Nano, 40 Flash), V=64, K=128.
// Grid: (H heads, 8 blocks/head -> 8 V-rows per block, 8 warps/block = 256 threads).
// Each warp handles 1 V-row (32 lanes x 4 floats = 128 K-dims held 100% in registers!).
// Shared memory holds normalized q[128] and k[3][128] loaded once per token across all 8 warps.
template <int H>
__global__ void k_gdp_recurrence(const float* __restrict__ conv_out, const float* __restrict__ decay_log,
                                 const float* __restrict__ beta_log, const float* __restrict__ ssm_a,
                                 const float* __restrict__ ssm_dt, float* __restrict__ state, int T,
                                 float* __restrict__ out, float* __restrict__ state_snap) {
    constexpr int K = 128;
    constexpr int V = 64;
    constexpr int P = 3;
    constexpr int D_Q = H * K;     // 3072 (Nano) / 5120 (Flash)
    constexpr int D_V = H * V;     // 1536 (Nano) / 2560 (Flash)
    constexpr int C = D_Q + P * D_Q + P * D_V;  // 16896 (Nano) / 28160 (Flash)
    constexpr float INV_SQRT_K = 0.08838834764831845f;  // 1/sqrt(128)

    const int h = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;      // 0..31
    const int r = blockIdx.y * 8 + warp_id; // 0..63
    if (h >= H || r >= V) return;

    float* s_ptr = state + ((size_t) h * V + r) * K + lane * 4;
    float4 sv = *reinterpret_cast<float4*>(s_ptr);

    const float sa = ssm_a[h];
    const float sdt = ssm_dt[h];

    __shared__ float sq[K];
    __shared__ float sk[P][K];
    __shared__ float sbeta[P];
    __shared__ float sdecay;

    for (int t = 0; t < T; ++t) {
        const float* ct = conv_out + (size_t) t * C;
        // Warp 0 loads & L2-normalizes q; Warps 1,2,3 load & L2-normalize k[0], k[1], k[2]
        if (warp_id == 0) {
            const float* qp = ct + h * K + lane * 4;
            float4 qv = *reinterpret_cast<const float4*>(qp);
            float n2 = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
            n2 = warp_sum(n2);
            const float sc = rsqrtf(n2 + 1e-6f) * INV_SQRT_K;
            sq[lane * 4 + 0] = qv.x * sc;
            sq[lane * 4 + 1] = qv.y * sc;
            sq[lane * 4 + 2] = qv.z * sc;
            sq[lane * 4 + 3] = qv.w * sc;
            if (lane == 0) {
                const float g = sa * softplus_f(decay_log[t * H + h] + sdt);
                sdecay = expf(fmaxf(g, -80.0f));
                for (int p = 0; p < P; ++p)
                    sbeta[p] = sigmoid_f(beta_log[t * H * P + p * H + h]);
            }
        } else if (warp_id <= P) {
            const int p = warp_id - 1;
            const float* kp = ct + D_Q + p * D_Q + h * K + lane * 4;
            float4 kv = *reinterpret_cast<const float4*>(kp);
            float n2 = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
            n2 = warp_sum(n2);
            const float sc = rsqrtf(n2 + 1e-6f);
            sk[p][lane * 4 + 0] = kv.x * sc;
            sk[p][lane * 4 + 1] = kv.y * sc;
            sk[p][lane * 4 + 2] = kv.z * sc;
            sk[p][lane * 4 + 3] = kv.w * sc;
        }
        __syncthreads();

        const float dec = sdecay;
        sv.x *= dec; sv.y *= dec; sv.z *= dec; sv.w *= dec;

        // P = 3 Householder updates
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            const float4 kv = *reinterpret_cast<const float4*>(&sk[p][lane * 4]);
            float u = sv.x * kv.x + sv.y * kv.y + sv.z * kv.z + sv.w * kv.w;
            u = warp_sum(u);
            const float vp = ct[D_Q + P * D_Q + p * D_V + h * V + r];
            const float delta = sbeta[p] * (vp - u);
            sv.x += delta * kv.x;
            sv.y += delta * kv.y;
            sv.z += delta * kv.z;
            sv.w += delta * kv.w;
        }

        // Read output with normalized q
        const float4 qv = *reinterpret_cast<const float4*>(&sq[lane * 4]);
        float ov = sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w;
        ov = warp_sum(ov);
        if (lane == 0) out[(size_t) t * D_V + h * V + r] = ov;
        if (state_snap) {
            float* sp = state_snap + (((size_t) t * H + h) * V + r) * K + lane * 4;
            *reinterpret_cast<float4*>(sp) = sv;
        }
        __syncthreads();
    }
    *reinterpret_cast<float4*>(s_ptr) = sv;
}

// Gated RMSNorm with group_size = 64 (1 warp per group = 2 elements/lane)
__global__ void k_rms_norm_gated_g64(const float* __restrict__ o, const float* __restrict__ gate,
                                     const float* __restrict__ w, int T, int n_heads, float eps,
                                     float* __restrict__ out) {
    const int q = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (q >= T * n_heads) return;
    const int t = q / n_heads;
    const int h = q - t * n_heads;
    const int base = h * 64;
    const size_t off = (size_t) t * (n_heads * 64) + base;
    const int i0 = lane, i1 = lane + 32;
    const float v0 = o[off + i0] * silu_f(gate[off + i0]);
    const float v1 = o[off + i1] * silu_f(gate[off + i1]);
    float sq = warp_sum(v0 * v0 + v1 * v1);
    const float inv = rsqrtf(sq * (1.0f / 64.0f) + eps);
    out[off + i0] = v0 * inv * w[base + i0];
    out[off + i1] = v1 * inv * w[base + i1];
}

// Fused BF16-gate-in / BF16-out gated RMSNorm (2D grid eliminates q / n_heads division).
// Grid: (ceil(n_heads / 8), T), Block: 256 (8 warps = 8 heads/block).
__global__ void k_rms_norm_gated_g64_bf16(const float* __restrict__ o, const uint16_t* __restrict__ gate_bf16,
                                          const float* __restrict__ w, int T, int n_heads, float eps,
                                          uint16_t* __restrict__ out_bf16) {
    const int h = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    const int lane = threadIdx.x & 31;
    const int base = h * 64;
    const size_t off = (size_t) t * (n_heads * 64) + base;
    const int i0 = lane, i1 = lane + 32;
    const float v0 = o[off + i0] * silu_f(bf16_f32(gate_bf16[off + i0]));
    const float v1 = o[off + i1] * silu_f(bf16_f32(gate_bf16[off + i1]));
    const float sq = warp_sum(v0 * v0 + v1 * v1);
    const float inv = rsqrtf(sq * (1.0f / 64.0f) + eps);
    out_bf16[off + i0] = f32_bf16(v0 * inv * w[base + i0]);
    out_bf16[off + i1] = f32_bf16(v1 * inv * w[base + i1]);
}

// =========================================================================
// Q8_0 KV Cache, Lightning Indexer, and Sparse MQA FlashAttention
// =========================================================================

__device__ __forceinline__ void quant_block_q8_0(const float* src, uint8_t* dst, int lane) {
    const float v = src[lane];
    const float amax = warp_max(fabsf(v));
    const float d = amax * (1.0f / 127.0f);
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    if (lane == 0) *reinterpret_cast<__half*>(dst) = __float2half(d);
    const int q = max(-127, min(127, __float2int_rn(v * id)));
    reinterpret_cast<int8_t*>(dst + 2)[lane] = (int8_t) q;
}

__global__ void k_kv_append_q8_0(const float* __restrict__ k, const float* __restrict__ v,
                                 const float* __restrict__ k_idx, int T, int64_t pos0,
                                 uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
                                 uint8_t* __restrict__ k_idx_cache, int D, int Id) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int64_t pos = pos0 + t;
    const int nb_d = D >> 5;
    const int nb_i = Id >> 5;
    if (warp_id < nb_d) {
        quant_block_q8_0(k + (size_t) t * D + warp_id * 32,
                         k_cache + ((size_t) pos * nb_d + warp_id) * 34, lane);
    } else if (warp_id < 2 * nb_d) {
        const int b = warp_id - nb_d;
        quant_block_q8_0(v + (size_t) t * D + b * 32,
                         v_cache + ((size_t) pos * nb_d + b) * 34, lane);
    } else if (warp_id < 2 * nb_d + nb_i) {
        const int b = warp_id - 2 * nb_d;
        quant_block_q8_0(k_idx + (size_t) t * Id + b * 32,
                         k_idx_cache + ((size_t) pos * nb_i + b) * 34, lane);
    }
}

// Trivial indices [0..pos] when pos + 1 <= top_k
__global__ void k_topk_trivial(int32_t* __restrict__ topk, int T, int64_t pos0, int top_k) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || j >= top_k) return;
    const int64_t lim = pos0 + t + 1;
    topk[(size_t) t * top_k + j] = (j < lim) ? j : -1;
}

// Lightning indexer score: 1 warp per key position n (Id = 128 -> 4 floats/lane)
// Grid: ((max_n + 7)/8, T), Block: 256 (8 warps = 8 keys per block)
template <int IH>
__global__ void k_indexer_scores(const float* __restrict__ q_idx, const float* __restrict__ w_idx,
                                 const uint8_t* __restrict__ k_idx_cache, int T, int64_t pos0,
                                 int max_n, float* __restrict__ scores) {
    constexpr int ID = 128;
    const float W_SCALE = 1.0f / sqrtf((float) (ID * IH));  // 1/(16*sqrt(2)) for IH=4, 1/32 for IH=8

    const int t = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp_id;
    if (t >= T || n >= max_n) return;
    const int64_t lim = pos0 + t;
    if (n > lim) {
        if (lane == 0) scores[(size_t) t * max_n + n] = -INFINITY;
        return;
    }

    // Load k_idx[n] (4 blocks of Q8_0 = 128 elements -> 4 floats per lane)
    const uint8_t* kb = k_idx_cache + (size_t) n * 4 * 34;
    float kv[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint8_t* blk = kb + b * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        kv[b] = d * (float) reinterpret_cast<const int8_t*>(blk + 2)[lane];
    }

    float total = 0.0f;
    const float* qt = q_idx + (size_t) t * (IH * ID);
    const float* wt = w_idx + (size_t) t * IH;
    #pragma unroll
    for (int h = 0; h < IH; ++h) {
        const float* qh = qt + h * ID;
        float dot = qh[0 * 32 + lane] * kv[0] + qh[1 * 32 + lane] * kv[1] +
                    qh[2 * 32 + lane] * kv[2] + qh[3 * 32 + lane] * kv[3];
        dot = warp_sum(dot);
        if (lane == 0 && dot > 0.0f) total += (wt[h] * W_SCALE) * dot;
    }
    if (lane == 0) scores[(size_t) t * max_n + n] = total;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Exact O(N) radix top-K (K = 2048) per token via 4-byte MSB histogram (32-bit exact threshold)
// Phase A: histogram of byte `shift` (24, 16, 8, 0) for keys matching `prefix`
__global__ void k_radix_hist(const float* __restrict__ scores, int T, int64_t pos0, int max_n, int shift,
                             const uint32_t* __restrict__ meta, uint32_t* __restrict__ hist) {
    const int t = blockIdx.y;
    const int lim = (int) (pos0 + t + 1);
    const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
    const uint32_t pref = meta[t * 8 + 0];

    __shared__ uint32_t sh[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sh[i] = 0;
    __syncthreads();

    const float* row = scores + (size_t) t * max_n;
    for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < lim; n += gridDim.x * blockDim.x) {
        const uint32_t u = float_to_ordered_u32(row[n]);
        if ((u & mask) == pref) {
            const uint32_t bin = (u >> shift) & 0xFFu;
            atomicAdd(&sh[bin], 1u);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        if (sh[i]) atomicAdd(&hist[(size_t) t * 256 + i], sh[i]);
    }
}

__global__ void k_radix_pick_bin(uint32_t* __restrict__ hist, uint32_t* __restrict__ meta, int T, int shift) {
    const int t = blockIdx.x;
    if (t >= T || threadIdx.x != 0) return;
    uint32_t* h = hist + (size_t) t * 256;
    uint32_t pref = meta[t * 8 + 0];
    uint32_t rem = meta[t * 8 + 1];
    uint32_t picked = 0;
    for (int b = 255; b >= 0; --b) {
        const uint32_t c = h[b];
        if (c >= rem) {
            picked = (uint32_t) b;
            break;
        }
        rem -= c;
    }
    meta[t * 8 + 0] = pref | (picked << shift);
    meta[t * 8 + 1] = rem;
    // Clear hist for next pass
    for (int b = 0; b < 256; ++b) h[b] = 0;
}

__global__ void k_radix_init(uint32_t* __restrict__ meta, uint32_t* __restrict__ hist, int T, int64_t pos0, int top_k) {
    const int t = blockIdx.x;
    if (t >= T) return;
    if (threadIdx.x == 0) {
        const uint32_t lim = (uint32_t) (pos0 + t + 1);
        meta[t * 8 + 0] = 0;                                  // prefix
        meta[t * 8 + 1] = lim < (uint32_t) top_k ? lim : (uint32_t) top_k;  // remaining needed
        meta[t * 8 + 2] = 0;                                  // write cursor for strictly-greater
        meta[t * 8 + 3] = 0;                                  // write cursor for ties
    }
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[(size_t) t * 256 + i] = 0;
}

// Collect strictly-greater elements first, then tie elements in ascending order
__global__ void k_radix_collect_gt(const float* __restrict__ scores, int T, int64_t pos0, int max_n, int top_k,
                                   uint32_t* __restrict__ meta, int32_t* __restrict__ topk) {
    const int t = blockIdx.y;
    const int lim = (int) (pos0 + t + 1);
    const uint32_t thr = meta[t * 8 + 0];
    const float* row = scores + (size_t) t * max_n;
    int32_t* dst = topk + (size_t) t * top_k;
    for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < lim; n += gridDim.x * blockDim.x) {
        const uint32_t u = float_to_ordered_u32(row[n]);
        if (u > thr) {
            const uint32_t idx = atomicAdd(&meta[t * 8 + 2], 1u);
            if ((int) idx < top_k) dst[idx] = n;
        }
    }
}

__global__ void k_radix_collect_eq(const float* __restrict__ scores, int T, int64_t pos0, int max_n, int top_k,
                                   uint32_t* __restrict__ meta, int32_t* __restrict__ topk) {
    const int t = blockIdx.x;
    if (t >= T) return;
    if (meta[t * 8 + 2] >= (uint32_t) top_k) return;
    const int lim = (int) (pos0 + t + 1);
    const uint32_t thr = meta[t * 8 + 0];
    const float* row = scores + (size_t) t * max_n;
    int32_t* dst = topk + (size_t) t * top_k;
    for (int n = threadIdx.x; n < lim; n += blockDim.x) {
        if (meta[t * 8 + 2] >= (uint32_t) top_k) break;
        if (float_to_ordered_u32(row[n]) == thr) {
            const uint32_t idx = atomicAdd(&meta[t * 8 + 2], 1u);
            if ((int) idx < top_k) dst[idx] = n;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t cur = meta[t * 8 + 2];
        while ((int) cur < top_k) dst[cur++] = -1;
    }
}

// Split-K Sparse MQA FlashAttention: 16/32 Q heads, 1 KV head, D = 256 (8 floats/lane in wave32!)
// 4 warps/block (4 Q heads share 1 KV load via LDS -> 4x less KV VRAM bandwidth!).
// Grid: (n_splits, (n_head + 3) / 4, T), Block: 128 threads (4 warps)
__global__ void k_sparse_mqa_splitk(const float* __restrict__ q, const uint8_t* __restrict__ k_cache,
                                    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ topk,
                                    int T, int64_t pos0, int n_head, int top_k, int n_splits,
                                    float* __restrict__ partial) {
    constexpr int D = 256;
    constexpr int NB = 8;  // 256 / 32
    constexpr float SCALE = 0.0625f;  // 1 / sqrt(256)

    const int sp = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.y * 4 + warp_id;
    const int t = blockIdx.z;
    if (t >= T) return;
    const bool valid_h = (h < n_head);

    const int n_valid = (int) min<int64_t>(pos0 + t + 1, top_k);
    const int chunk = (n_valid + n_splits - 1) / n_splits;
    const int j0 = sp * chunk;
    const int j1 = min(n_valid, j0 + chunk);

    float qv[NB];
    float acc[NB];
    if (valid_h) {
        const float* qh = q + ((size_t) t * n_head + h) * D;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            qv[b] = qh[b * 32 + lane] * SCALE;
            acc[b] = 0.0f;
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    const int32_t* tk = topk + (size_t) t * top_k;
    __shared__ float sk[D];
    __shared__ float sv[D];

    for (int j = j0; j < j1; ++j) {
        const int pos = tk[j];
        if (pos < 0) continue;
        // All 4 warps cooperatively load & dequant 8 Q8_0 blocks of K (warps 0..1) and V (warps 2..3) once!
        {
            const int b0 = (warp_id & 1) * 4;
            const uint8_t* src = (warp_id < 2 ? k_cache : v_cache) + (size_t) pos * NB * 34;
            float* dst = (warp_id < 2) ? sk : sv;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int b = b0 + k;
                const uint8_t* blk = src + b * 34;
                const float d = __half2float(*reinterpret_cast<const __half*>(blk));
                dst[b * 32 + lane] = d * (float) reinterpret_cast<const int8_t*>(blk + 2)[lane];
            }
        }
        __syncthreads();

        if (valid_h) {
            float dot = 0.0f;
            #pragma unroll
            for (int b = 0; b < NB; ++b) dot += sk[b * 32 + lane] * qv[b];
            dot = warp_sum(dot);
            const float m_new = fmaxf(m_i, dot);
            const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
            const float p = expf(dot - m_new);
            l_i = l_i * alpha + p;
            #pragma unroll
            for (int b = 0; b < NB; ++b) acc[b] = acc[b] * alpha + p * sv[b * 32 + lane];
            m_i = m_new;
        }
        __syncthreads();
    }

    if (valid_h) {
        float* out_p = partial + (((size_t) t * n_head + h) * n_splits + sp) * (D + 2);
        #pragma unroll
        for (int b = 0; b < NB; ++b) out_p[b * 32 + lane] = acc[b];
        if (lane == 0) {
            out_p[D + 0] = m_i;
            out_p[D + 1] = l_i;
        }
    }
}

__global__ void k_sparse_mqa_reduce(const float* __restrict__ partial, int T, int n_head, int n_splits,
                                    float* __restrict__ out) {
    constexpr int D = 256;
    constexpr int NB = 8;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    if (h >= n_head || t >= T) return;

    const float* base = partial + ((size_t) t * n_head + h) * n_splits * (D + 2);
    float m_max = -INFINITY;
    for (int sp = 0; sp < n_splits; ++sp) m_max = fmaxf(m_max, base[sp * (D + 2) + D]);

    float acc[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
    float l_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float* p = base + sp * (D + 2);
        const float ms = p[D + 0];
        const float ls = p[D + 1];
        if (ls <= 0.0f || ms == -INFINITY) continue;
        const float sc = expf(ms - m_max);
        l_tot += ls * sc;
        #pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] += p[b * 32 + lane] * sc;
    }
    const float inv = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;
    float* dst = out + ((size_t) t * n_head + h) * D;
    #pragma unroll
    for (int b = 0; b < NB; ++b) dst[b * 32 + lane] = acc[b] * inv;
}

// =========================================================================
// MoE Router & VRAM MXFP4 Expert Kernels
// =========================================================================

// 1 warp (32 lanes) per token; E = 512 experts -> 16 experts/lane in registers (ZERO LDS, ZERO syncs, 32x faster!)
__global__ void k_moe_router_topk(const float* __restrict__ logits, const float* __restrict__ bias, int T, int E,
                                  int top_k, float routed_scale, int bias_score_space, int32_t* __restrict__ topk_ids,
                                  float* __restrict__ topk_w) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int lane = threadIdx.x;

    const float* lt = logits + (size_t) t * E;
    float keys[16];
    float scores[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = i * 32 + lane;
        if (e < E) {
            const float l = lt[e];
            const float sc = sigmoid_f(l);
            const float b = bias ? bias[e] : 0.0f;
            float k = bias_score_space ? (sc + b) : (l + b);
            if (isnan(k)) k = INFINITY;
            keys[i] = k;
            scores[i] = sc;
        } else {
            keys[i] = -INFINITY;
            scores[i] = 0.0f;
        }
    }

    int32_t ids[16];
    float w[16];
    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        // Local best over this lane's 16 experts (lower id wins ties)
        float bk = -INFINITY;
        int be = 1000000;
        int bi = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int e = i * 32 + lane;
            if (keys[i] > bk || (keys[i] == bk && e < be)) {
                bk = keys[i];
                be = e;
                bi = i;
            }
        }
        float bs = scores[bi];
        // Warp-wide argmax with lower-id tie-break
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ok = __shfl_xor(bk, off);
            const int oe = __shfl_xor(be, off);
            const float os = __shfl_xor(bs, off);
            if (ok > bk || (ok == bk && oe < be)) {
                bk = ok;
                be = oe;
                bs = os;
            }
        }
        // Mask out winning expert on the lane that owns it
        if ((be & 31) == lane) {
            keys[be >> 5] = -INFINITY;
        }
        ids[k] = be;
        w[k] = bs;
        wsum += bs;
    }

    if (lane == 0) {
        const float inv = wsum > 0.0f ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < top_k; ++k) {
            topk_ids[(size_t) t * top_k + k] = ids[k];
            topk_w[(size_t) t * top_k + k] = w[k] * inv;
        }
    }
}

// =========================================================================
// Coalesced 4-Lanes-Per-Block SoA MXFP4 Kernels (Zero LDS, Zero ds_bpermute,
// Zero Bank Conflicts, Pure-VALU IEEE-754 bit decode, multi-row VGPR reuse!)
// =========================================================================

// Zero-CVT, zero-ds_bpermute IEEE-754 direct E2M1 -> float (returns 2*E2M1 * 2^-127).
// Fold 2^127 into the block's E8M0 scale with e8m0_scale_x127() — exact for ALL e in [0..254]!
__device__ __forceinline__ float mxfp4_nib_raw(uint32_t n) {
    return __uint_as_float(((n & 7u) << 22) | ((n & 8u) << 28));
}

__device__ __forceinline__ float scale_e8m0_x127(float dot, uint8_t e) {
    if (__builtin_expect(e <= 128u, 1)) {
        return dot * __uint_as_float(((uint32_t) e + 126u) << 23);
    }
    const float s = dot * __uint_as_float((128u + 126u) << 23);
    return s * __uint_as_float(((uint32_t) (e - 128u) + 127u) << 23);
}

// Decode one uint32_t (4 bytes = 8 MXFP4 nibbles) scaled by e8m0 (0 ds_bpermute, 0 v_cvt_f32!)
__device__ __forceinline__ void decode_mxfp4_valu(uint32_t u, uint8_t e,
                                                  float& l0, float& l1, float& l2, float& l3,
                                                  float& h0, float& h1, float& h2, float& h3) {
    const uint32_t b0 = u & 0xFFu;
    const uint32_t b1 = (u >> 8) & 0xFFu;
    const uint32_t b2 = (u >> 16) & 0xFFu;
    const uint32_t b3 = u >> 24;
    if (__builtin_expect(e <= 128u, 1)) {
        const float d = __uint_as_float(((uint32_t) e + 126u) << 23);
        l0 = mxfp4_nib_raw(b0 & 0x0Fu) * d; h0 = mxfp4_nib_raw(b0 >> 4) * d;
        l1 = mxfp4_nib_raw(b1 & 0x0Fu) * d; h1 = mxfp4_nib_raw(b1 >> 4) * d;
        l2 = mxfp4_nib_raw(b2 & 0x0Fu) * d; h2 = mxfp4_nib_raw(b2 >> 4) * d;
        l3 = mxfp4_nib_raw(b3 & 0x0Fu) * d; h3 = mxfp4_nib_raw(b3 >> 4) * d;
    } else {
        const float d1 = __uint_as_float((128u + 126u) << 23);
        const float d2 = __uint_as_float(((uint32_t) (e - 128u) + 127u) << 23);
        l0 = mxfp4_nib_raw(b0 & 0x0Fu) * d1 * d2; h0 = mxfp4_nib_raw(b0 >> 4) * d1 * d2;
        l1 = mxfp4_nib_raw(b1 & 0x0Fu) * d1 * d2; h1 = mxfp4_nib_raw(b1 >> 4) * d1 * d2;
        l2 = mxfp4_nib_raw(b2 & 0x0Fu) * d1 * d2; h2 = mxfp4_nib_raw(b2 >> 4) * d1 * d2;
        l3 = mxfp4_nib_raw(b3 & 0x0Fu) * d1 * d2; h3 = mxfp4_nib_raw(b3 >> 4) * d1 * d2;
    }
}

// Fast 4-byte dot product of 8 MXFP4 nibbles against (xlo, xhi) with 0 ds_bpermute AND 0 v_cvt_f32!
__device__ __forceinline__ float dot_mxfp4_u32_valu(uint32_t u, const float4 xlo, const float4 xhi) {
    const uint32_t b0 = u & 0xFFu, b1 = (u >> 8) & 0xFFu, b2 = (u >> 16) & 0xFFu, b3 = u >> 24;
    return mxfp4_nib_raw(b0 & 0x0Fu) * xlo.x + mxfp4_nib_raw(b0 >> 4) * xhi.x +
           mxfp4_nib_raw(b1 & 0x0Fu) * xlo.y + mxfp4_nib_raw(b1 >> 4) * xhi.y +
           mxfp4_nib_raw(b2 & 0x0Fu) * xlo.z + mxfp4_nib_raw(b2 >> 4) * xhi.z +
           mxfp4_nib_raw(b3 & 0x0Fu) * xlo.w + mxfp4_nib_raw(b3 >> 4) * xhi.w;
}

// Coalesced 4-lanes/block SoA MXFP4 up projection + clamped_relu2 (decode / small T)
// Each warp holds x_latent[24 blocks] in VGPRs ONCE and computes 4 consecutive output rows!
// Grid: ((exp_ff + 15) / 16, T * top_k), Block: 128 (4 warps * 4 rows = 16 rows/block)
__global__ void k_mxfp4_up_soa(const uint4* __restrict__ gpu_up_qs, const uint8_t* __restrict__ gpu_up_e,
                               const int32_t* __restrict__ exp_vram_idx, const float* __restrict__ x_latent,
                               const int32_t* __restrict__ topk_ids, int T, int top_k, int latent, int exp_ff,
                               float clamp_scale, float* __restrict__ hid) {
    const int pair = blockIdx.y;
    const int tok = pair / top_k;
    if (tok >= T) return;
    const int exp = topk_ids[pair];
    const int slot = exp_vram_idx[exp];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * 4;
    if (row0 >= exp_ff) return;

    const int sub = lane & 3;
    const int blk0 = lane >> 2;
    const int nb = latent >> 5;  // 24 (Nano) or 48 (Flash MTP)
    const float4* xf = reinterpret_cast<const float4*>(x_latent + (size_t) tok * latent);

    if (nb == 24) {
        // Load all 3 iterations of x_latent ONCE into VGPRs and reuse across 4 rows!
        const float4 xlo0 = xf[(blk0 + 0) * 8 + sub],  xhi0 = xf[(blk0 + 0) * 8 + 4 + sub];
        const float4 xlo1 = xf[(blk0 + 8) * 8 + sub],  xhi1 = xf[(blk0 + 8) * 8 + 4 + sub];
        const float4 xlo2 = xf[(blk0 + 16) * 8 + sub], xhi2 = xf[(blk0 + 16) * 8 + 4 + sub];

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row0 + r;
            if (row >= exp_ff) break;
            const size_t row_off = ((size_t) slot * exp_ff + row) * 24;
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(gpu_up_qs + row_off);
            const uint8_t* we = gpu_up_e + row_off;

            float acc = 0.0f;
            acc += scale_e8m0_x127(dot_mxfp4_u32_valu(w32[(blk0 + 0) * 4 + sub], xlo0, xhi0), we[blk0 + 0]);
            acc += scale_e8m0_x127(dot_mxfp4_u32_valu(w32[(blk0 + 8) * 4 + sub], xlo1, xhi1), we[blk0 + 8]);
            acc += scale_e8m0_x127(dot_mxfp4_u32_valu(w32[(blk0 + 16) * 4 + sub], xlo2, xhi2), we[blk0 + 16]);
            acc = warp_sum(acc);
            if (lane == 0) hid[(size_t) pair * exp_ff + row] = clamped_relu2_f(acc, clamp_scale);
        }
    } else {
        const uint32_t* w32[4];
        const uint8_t* we[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int rr = min(row0 + r, exp_ff - 1);
            const size_t off = ((size_t) slot * exp_ff + rr) * nb;
            w32[r] = reinterpret_cast<const uint32_t*>(gpu_up_qs + off);
            we[r] = gpu_up_e + off;
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = blk0; b < nb; b += 8) {
            const float4 xlo = xf[b * 8 + sub];
            const float4 xhi = xf[b * 8 + 4 + sub];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[r] += scale_e8m0_x127(dot_mxfp4_u32_valu(w32[r][b * 4 + sub], xlo, xhi), we[r][b]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (row0 + r < exp_ff) {
                const float v = warp_sum(acc[r]);
                if (lane == 0) hid[(size_t) pair * exp_ff + row0 + r] = clamped_relu2_f(v, clamp_scale);
            }
        }
    }
}

__device__ __forceinline__ float mxfp4_scale_nib_e8m0(uint32_t nib, uint8_t e) {
    const float raw = __uint_as_float(((nib & 7u) << 22) | ((nib & 8u) << 28));
    if (__builtin_expect(e <= 128u, 1)) {
        return raw * __uint_as_float(((uint32_t) e + 126u) << 23);
    }
    const float s = raw * __uint_as_float((128u + 126u) << 23);
    return s * __uint_as_float(((uint32_t) (e - 128u) + 127u) << 23);
}

// Column-major zero-skipping MXFP4 down projection (ReLU^2 ~84% exact zeros -> ~4.8x less VRAM traffic!).
// qs_col: [slot, exp_ff, latent/2] bytes (2 consecutive rows packed per byte: low=2p, high=2p+1)
// e_col:  [slot, exp_ff/32, latent] bytes (exact original E8M0 scale byte per (32-col block, row))
// Grid: (ceil(latent / 768), T * top_k, exp_ff / 512), Block: 96 (3 wave32 warps * 256 rows/warp)
__global__ void k_mxfp4_down_col_soa(const uint4* __restrict__ gpu_down_qs, const uint8_t* __restrict__ gpu_down_e,
                                     const int32_t* __restrict__ exp_vram_idx, const float* __restrict__ hid,
                                     const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_w,
                                     int T, int top_k, int latent, int exp_ff, float* __restrict__ out_sum) {
    const int pair = blockIdx.y;
    const int tok = pair / top_k;
    if (tok >= T) return;
    const int exp = topk_ids[pair];
    const int slot = exp_vram_idx[exp];
    if (slot < 0) return;

    const int chunk = blockIdx.z;  // 512 columns = 16 scale blocks per chunk
    const int g0 = chunk * 16;
    const int c0 = chunk * 512;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_r8 = latent >> 3;
    const int r8 = (blockIdx.x * n_warps + warp_id) * 32 + lane;

    __shared__ float s_raw[512];
    __shared__ uint32_t s_mask[16];
    const float* h_ptr = hid + (size_t) pair * exp_ff + c0;
    for (int g = warp_id; g < 16; g += n_warps) {
        const float v = h_ptr[g * 32 + lane];
        s_raw[g * 32 + lane] = v;
        const uint32_t m = (uint32_t) __ballot(v != 0.0f);
        if (lane == 0) s_mask[g] = m;
    }
    __syncthreads();
    if (r8 >= n_r8) return;

    const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(gpu_down_qs) + (size_t) slot * exp_ff * n_r8;
    const uint2* e_u2 = reinterpret_cast<const uint2*>(gpu_down_e) + (size_t) slot * (exp_ff >> 5) * n_r8;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = 0; g < 16; ++g) {
        uint32_t m = s_mask[g];
        if (!m) continue;
        const uint2 eu = e_u2[(size_t) (g0 + g) * n_r8 + r8];
        const uint8_t* eb = reinterpret_cast<const uint8_t*>(&eu);
        const int c_base = (g0 + g) * 32;
        const int s_base = g * 32;
        while (m) {
            const int j = __ffs(m) - 1;
            m &= m - 1;
            const float hv = s_raw[s_base + j];
            const uint32_t u = qs_u32[(size_t) (c_base + j) * n_r8 + r8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] += hv * mxfp4_scale_nib_e8m0((u >> (4 * k)) & 0x0Fu, eb[k]);
            }
        }
    }
    const float w_pair = topk_w[pair];
    const int r_base = r8 << 3;
    float* dst = out_sum + (size_t) tok * latent + r_base;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (acc[k] != 0.0f) atomicAdd(&dst[k], w_pair * acc[k]);
    }
}

// Grouped variant of column-major zero-skipping MXFP4 down projection (T = 2..511).
// Templated on MAX_C (4 for speculative verify T<=4, 8 otherwise) to halve VGPR & LDS pressure!
// Grid: (ceil(latent / 768), n_groups, exp_ff / 512), Block: 96
template <int MAX_C>
__global__ void k_mxfp4_down_col_soa_grouped(const uint4* __restrict__ gpu_down_qs, const uint8_t* __restrict__ gpu_down_e,
                                             const int32_t* __restrict__ grp_slot, const int32_t* __restrict__ grp_toks,
                                             const int32_t* __restrict__ grp_pairs, const float* __restrict__ grp_w,
                                             const int32_t* __restrict__ grp_cnt, const float* __restrict__ hid,
                                             int n_groups, int latent, int exp_ff, float* __restrict__ out_sum) {
    const int grp = blockIdx.y;
    if (grp >= n_groups) return;
    const int slot = grp_slot[grp];
    const int cnt = grp_cnt[grp];
    const int chunk = blockIdx.z;
    const int g0 = chunk * 16;
    const int c0 = chunk * 512;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_r8 = latent >> 3;
    const int r8 = (blockIdx.x * n_warps + warp_id) * 32 + lane;

    __shared__ float s_raw[MAX_C][512];
    __shared__ uint32_t s_mask[16];
    for (int g = warp_id; g < 16; g += n_warps) {
        uint32_t m = 0u;
        for (int c = 0; c < cnt; ++c) {
            const int pr = grp_pairs[grp * 8 + c];
            const float v = hid[(size_t) pr * exp_ff + c0 + g * 32 + lane];
            s_raw[c][g * 32 + lane] = v;
            m |= (uint32_t) __ballot(v != 0.0f);
        }
        if (lane == 0) s_mask[g] = m;
    }
    __syncthreads();
    if (r8 >= n_r8) return;

    const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(gpu_down_qs) + (size_t) slot * exp_ff * n_r8;
    const uint2* e_u2 = reinterpret_cast<const uint2*>(gpu_down_e) + (size_t) slot * (exp_ff >> 5) * n_r8;

    float acc[MAX_C][8];
    #pragma unroll
    for (int ci = 0; ci < MAX_C; ++ci)
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[ci][k] = 0.0f;

    for (int g = 0; g < 16; ++g) {
        uint32_t m = s_mask[g];
        if (!m) continue;
        const uint2 eu = e_u2[(size_t) (g0 + g) * n_r8 + r8];
        const uint8_t* eb = reinterpret_cast<const uint8_t*>(&eu);
        const int c_base = (g0 + g) * 32;
        const int s_base = g * 32;
        while (m) {
            const int j = __ffs(m) - 1;
            m &= m - 1;
            const uint32_t u = qs_u32[(size_t) (c_base + j) * n_r8 + r8];
            float wf[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) wf[k] = mxfp4_scale_nib_e8m0((u >> (4 * k)) & 0x0Fu, eb[k]);
            for (int ci = 0; ci < cnt; ++ci) {
                const float hv = s_raw[ci][s_base + j];
                if (hv == 0.0f) continue;
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[ci][k] += hv * wf[k];
            }
        }
    }
    const int r_base = r8 << 3;
    for (int ci = 0; ci < cnt; ++ci) {
        const float w_pair = grp_w[grp * 8 + ci];
        float* dst = out_sum + (size_t) grp_toks[grp * 8 + ci] * latent + r_base;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (acc[ci][k] != 0.0f) atomicAdd(&dst[k], w_pair * acc[ci][k]);
        }
    }
}

// Coalesced 4-lanes/block SoA MXFP4 down projection + weighted atomicAdd (decode / small T)
// Each warp computes 4 consecutive output rows per pass, cutting hid L0 reads by 4x!
// Grid: ((latent + 15) / 16, T * top_k), Block: 128 (4 warps * 4 rows = 16 rows/block)
__global__ void k_mxfp4_down_soa(const uint4* __restrict__ gpu_down_qs, const uint8_t* __restrict__ gpu_down_e,
                                 const int32_t* __restrict__ exp_vram_idx, const float* __restrict__ hid,
                                 const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_w,
                                 int T, int top_k, int latent, int exp_ff, float* __restrict__ out_sum) {
    const int pair = blockIdx.y;
    const int tok = pair / top_k;
    if (tok >= T) return;
    const int exp = topk_ids[pair];
    const int slot = exp_vram_idx[exp];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * 4;
    if (row0 >= latent) return;

    const int sub = lane & 3;
    const int blk0 = lane >> 2;
    const int nb = exp_ff >> 5;  // 128
    const uint32_t* w32[4];
    const uint8_t* we[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = min(row0 + r, latent - 1);
        const size_t off = ((size_t) slot * latent + rr) * nb;
        w32[r] = reinterpret_cast<const uint32_t*>(gpu_down_qs + off);
        we[r] = gpu_down_e + off;
    }
    const float4* hf = reinterpret_cast<const float4*>(hid + (size_t) pair * exp_ff);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = blk0; b < nb; b += 8) {
        const float4 hlo = hf[b * 8 + sub];
        const float4 hhi = hf[b * 8 + 4 + sub];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc[r] += scale_e8m0_x127(dot_mxfp4_u32_valu(w32[r][b * 4 + sub], hlo, hhi), we[r][b]);
        }
    }
    const float w_pair = topk_w[pair];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (row0 + r < latent) {
            const float v = warp_sum(acc[r]);
            if (lane == 0) atomicAdd(&out_sum[(size_t) tok * latent + row0 + r], w_pair * v);
        }
    }
}

// Grouped 8-token coalesced 4-lanes/block SoA MXFP4 up projection (prefill: reads & decodes weights ONCE for up to 8 tokens!)
__global__ void k_mxfp4_up_soa_grouped8(const uint4* __restrict__ gpu_up_qs, const uint8_t* __restrict__ gpu_up_e,
                                        const int32_t* __restrict__ grp_slot, const int32_t* __restrict__ grp_toks,
                                        const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_cnt,
                                        const float* __restrict__ x_latent, int n_groups, int latent, int exp_ff,
                                        float clamp_scale, float* __restrict__ hid) {
    const int g = blockIdx.y;
    if (g >= n_groups) return;
    const int slot = grp_slot[g];
    const int cnt = grp_cnt[g];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= exp_ff) return;

    const int sub = lane & 3;
    const int blk0 = lane >> 2;
    const int nb = latent >> 5;  // 24
    const size_t row_off = ((size_t) slot * exp_ff + row) * nb;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(gpu_up_qs + row_off);
    const uint8_t* we = gpu_up_e + row_off;

    const float4* xp[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int tk = (c < cnt) ? grp_toks[g * 8 + c] : grp_toks[g * 8 + 0];
        xp[c] = reinterpret_cast<const float4*>(x_latent + (size_t) tk * latent);
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = blk0; b < nb; b += 8) {
        float l0, l1, l2, l3, h0, h1, h2, h3;
        decode_mxfp4_valu(w32[b * 4 + sub], we[b], l0, l1, l2, l3, h0, h1, h2, h3);
        const int idx_lo = b * 8 + sub;
        const int idx_hi = idx_lo + 4;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < cnt) {
                const float4 lo = xp[c][idx_lo], hi = xp[c][idx_hi];
                acc[c] += l0 * lo.x + l1 * lo.y + l2 * lo.z + l3 * lo.w + h0 * hi.x + h1 * hi.y + h2 * hi.z + h3 * hi.w;
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < cnt) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) hid[(size_t) grp_pairs[g * 8 + c] * exp_ff + row] = clamped_relu2_f(v, clamp_scale);
        }
    }
}

// Grouped 8-token coalesced 4-lanes/block SoA MXFP4 down projection (prefill: reads & decodes weights ONCE for up to 8 tokens!)
__global__ void k_mxfp4_down_soa_grouped8(const uint4* __restrict__ gpu_down_qs, const uint8_t* __restrict__ gpu_down_e,
                                          const int32_t* __restrict__ grp_slot, const int32_t* __restrict__ grp_toks,
                                          const int32_t* __restrict__ grp_pairs, const float* __restrict__ grp_w,
                                          const int32_t* __restrict__ grp_cnt, const float* __restrict__ hid,
                                          int n_groups, int latent, int exp_ff, float* __restrict__ out_sum) {
    const int g = blockIdx.y;
    if (g >= n_groups) return;
    const int slot = grp_slot[g];
    const int cnt = grp_cnt[g];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= latent) return;

    const int sub = lane & 3;
    const int blk0 = lane >> 2;
    const int nb = exp_ff >> 5;  // 128
    const size_t row_off = ((size_t) slot * latent + row) * nb;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(gpu_down_qs + row_off);
    const uint8_t* we = gpu_down_e + row_off;

    const float4* hp[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int pr = (c < cnt) ? grp_pairs[g * 8 + c] : grp_pairs[g * 8 + 0];
        hp[c] = reinterpret_cast<const float4*>(hid + (size_t) pr * exp_ff);
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = blk0; b < nb; b += 8) {
        float l0, l1, l2, l3, w0, w1, w2, w3;
        decode_mxfp4_valu(w32[b * 4 + sub], we[b], l0, l1, l2, l3, w0, w1, w2, w3);
        const int idx_lo = b * 8 + sub;
        const int idx_hi = idx_lo + 4;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < cnt) {
                const float4 lo = hp[c][idx_lo], hi = hp[c][idx_hi];
                acc[c] += l0 * lo.x + l1 * lo.y + l2 * lo.z + l3 * lo.w + w0 * hi.x + w1 * hi.y + w2 * hi.z + w3 * hi.w;
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < cnt) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) atomicAdd(&out_sum[(size_t) grp_toks[g * 8 + c] * latent + row], grp_w[g * 8 + c] * v);
        }
    }
}

// =========================================================================
// Fast Branchless sdot4 (v_dot4_i32_i8) IQ2_XXS VRAM Expert Kernels
// - ZERO __shared__ table copies, ZERO __syncthreads(), ZERO v_cvt_f32!
// - Exact 5-instruction branchless signed_grid_pair() from iq_kernels.cu
// - Quantizes activations to q8_0 blocks (32 int8 + f32 scale) once per layer
// =========================================================================

__device__ __forceinline__ uint2 iq2xxs_signed_pair(uint32_t gx, uint32_t gy, uint32_t b7) {
    uint32_t b = b7 & 127u;
    b |= (__popc(b) & 1u) << 7;
    const uint32_t lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    const uint32_t hi = ((((b >> 4) & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return make_uint2((gx ^ (lo * 255u)) + lo, (gy ^ (hi * 255u)) + hi);
}

// 1 warp per 32-element block: quantize f32 -> int8[-127..127] + f32 scale
__global__ void k_quant_f32_to_q8_soa(const float* __restrict__ src, int8_t* __restrict__ dst_q,
                                      float* __restrict__ dst_d, int n_blocks) {
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const float v = src[(size_t) b * 32 + lane];
    float amax = warp_max(fabsf(v));
    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * id)));
    dst_q[(size_t) b * 32 + lane] = (int8_t) q;
    if (lane == 0) dst_d[b] = d;
}

__device__ __forceinline__ float dot_iq2xxs_sub32_sdot4_tab(uint2 aux, float d, const int* __restrict__ xq_i32,
                                                            const float* __restrict__ xd, int xblk32,
                                                            const uint2* __restrict__ gtab) {
    const uint32_t a0 = aux.x;
    const uint32_t a1 = aux.y;
    const int* xb = xq_i32 + xblk32 * 8;
    int sumi = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 gp = gtab[(a0 >> (8 * l)) & 0xFFu];
        const uint2 sg = iq2xxs_signed_pair(gp.x, gp.y, a1 >> (7 * l));
        sumi = fast_sdot4((int) sg.x, xb[l * 2 + 0], sumi);
        sumi = fast_sdot4((int) sg.y, xb[l * 2 + 1], sumi);
    }
    const int ls = (int) ((a1 >> 27) | 1u);
    return (d * 0.125f * xd[xblk32]) * (float) (sumi * ls);
}

// Grid: ((exp_ff + 7) / 8, T * top_k), Block: 128 (4 warps * 2 rows/warp = 8 rows/block)
// 16 lanes per row (sub = lane & 7, half = (lane >> 3) & 1): 100% lane utilization for nb=6 (latent=1536) + 2 KB LDS grid!
__global__ void k_iq2xxs_up_soa(const uint2* __restrict__ gpu_up_qs, const uint16_t* __restrict__ gpu_up_d,
                                const int32_t* __restrict__ exp_vram_idx, const int* __restrict__ xq_i32,
                                const float* __restrict__ xd, const int32_t* __restrict__ topk_ids,
                                int T, int top_k, int latent, int exp_ff, float clamp_scale,
                                float* __restrict__ hid) {
    __shared__ uint2 s_grid[256];
    const uint2* g_src = reinterpret_cast<const uint2*>(iq2xxs_grid);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_grid[i] = g_src[i];
    __syncthreads();

    const int pair = blockIdx.y;
    const int tok = pair / top_k;
    if (tok >= T) return;
    const int exp = topk_ids[pair];
    const int slot = exp_vram_idx[exp];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_in_w = lane >> 4;
    const int row = (blockIdx.x * 4 + warp_id) * 2 + r_in_w;
    if (row >= exp_ff) return;

    const int sub = lane & 7;            // ib32 in 0..7
    const int half = (lane >> 3) & 1;    // 0..1
    const int nb = latent >> 8;          // 6 for Flash
    const int nb32 = latent >> 5;
    const int* xqt = xq_i32 + (size_t) tok * (nb32 * 8);
    const float* xdt = xd + (size_t) tok * nb32;

    const size_t off = ((size_t) slot * exp_ff + row) * nb;
    const uint2* wq = gpu_up_qs + off * 8;
    const uint16_t* wd = gpu_up_d + off;

    float acc = 0.0f;
    for (int b = half; b < nb; b += 2) {
        const float d = __half2float(*reinterpret_cast<const __half*>(&wd[b]));
        acc += dot_iq2xxs_sub32_sdot4_tab(wq[b * 8 + sub], d, xqt, xdt, b * 8 + sub, s_grid);
    }
    acc += __shfl_xor(acc, 8);
    acc += __shfl_xor(acc, 4);
    acc += __shfl_xor(acc, 2);
    acc += __shfl_xor(acc, 1);
    if ((lane & 15) == 0) hid[(size_t) pair * exp_ff + row] = clamped_relu2_f(acc, clamp_scale);
}

// Grid: ((latent + 15) / 16, T * top_k), Block: 128 (4 warps * 4 rows/warp = 16 rows/block)
// Uses 2 KB __shared__ s_grid[256] for 32-bank parallel lookups on nb=28 (exp_ff=7168).
__global__ void k_iq2xxs_down_soa(const uint2* __restrict__ gpu_down_qs, const uint16_t* __restrict__ gpu_down_d,
                                  const int32_t* __restrict__ exp_vram_idx, const int* __restrict__ hq_i32,
                                  const float* __restrict__ hd, const int32_t* __restrict__ topk_ids,
                                  const float* __restrict__ topk_w, int T, int top_k, int latent, int exp_ff,
                                  float* __restrict__ out_sum) {
    __shared__ uint2 s_grid[256];
    const uint2* g_src = reinterpret_cast<const uint2*>(iq2xxs_grid);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_grid[i] = g_src[i];
    __syncthreads();

    const int pair = blockIdx.y;
    const int tok = pair / top_k;
    if (tok >= T) return;
    const int exp = topk_ids[pair];
    const int slot = exp_vram_idx[exp];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * 4;
    if (row0 >= latent) return;

    const int sub = lane & 7;
    const int blk0 = lane >> 3;
    const int nb = exp_ff >> 8;
    const int nb32 = exp_ff >> 5;
    const int* hqp = hq_i32 + (size_t) pair * (nb32 * 8);
    const float* hdp = hd + (size_t) pair * nb32;

    const uint2* wq[4];
    const uint16_t* wd[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = min(row0 + r, latent - 1);
        const size_t off = ((size_t) slot * latent + rr) * nb;
        wq[r] = gpu_down_qs + off * 8;
        wd[r] = gpu_down_d + off;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = blk0; b < nb; b += 4) {
        const int xblk32 = b * 8 + sub;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float d = __half2float(*reinterpret_cast<const __half*>(&wd[r][b]));
            acc[r] += dot_iq2xxs_sub32_sdot4_tab(wq[r][b * 8 + sub], d, hqp, hdp, xblk32, s_grid);
        }
    }
    const float w_pair = topk_w[pair];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (row0 + r < latent) {
            const float v = warp_sum(acc[r]);
            if (lane == 0) atomicAdd(&out_sum[(size_t) tok * latent + row0 + r], w_pair * v);
        }
    }
}

// Grouped MAX_C-token sdot4 IQ2_XXS up projection:
// 16 lanes per row (2 rows/warp, 8 warps/block = 16 rows/block) + 2 KB LDS grid + 128-bit int4 activation loads!
template <int MAX_C>
__global__ void k_iq2xxs_up_soa_grouped_c(const uint2* __restrict__ gpu_up_qs, const uint16_t* __restrict__ gpu_up_d,
                                          const int32_t* __restrict__ grp_slot, const int32_t* __restrict__ grp_toks,
                                          const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_cnt,
                                          const int4* __restrict__ xq_i4, const float* __restrict__ xd,
                                          int n_groups, int latent, int exp_ff, float clamp_scale,
                                          float* __restrict__ hid) {
    __shared__ uint2 s_grid[256];
    const uint2* g_src = reinterpret_cast<const uint2*>(iq2xxs_grid);
    s_grid[threadIdx.x] = g_src[threadIdx.x];
    __syncthreads();

    const int g = blockIdx.y;
    if (g >= n_groups) return;
    const int slot = grp_slot[g];
    const int cnt = grp_cnt[g];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_in_w = lane >> 4;
    const int row = (blockIdx.x * 8 + warp_id) * 2 + r_in_w;
    if (row >= exp_ff) return;

    const int sub = lane & 7;
    const int half = (lane >> 3) & 1;
    const int nb = latent >> 8;
    const int nb32 = latent >> 5;
    const size_t off = ((size_t) slot * exp_ff + row) * nb;
    const uint2* wq = gpu_up_qs + off * 8;
    const uint16_t* wd = gpu_up_d + off;

    const int4* xqp[MAX_C];
    const float* xdp[MAX_C];
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        const int tk = (c < cnt) ? grp_toks[g * 8 + c] : grp_toks[g * 8 + 0];
        xqp[c] = xq_i4 + (size_t) tk * (nb32 * 2);
        xdp[c] = xd + (size_t) tk * nb32;
    }

    float acc[MAX_C];
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) acc[c] = 0.0f;
    for (int b = half; b < nb; b += 2) {
        const uint2 aux = wq[b * 8 + sub];
        const uint32_t a0 = aux.x, a1 = aux.y;
        const float dls = __half2float(*reinterpret_cast<const __half*>(&wd[b])) * 0.125f * (float) ((a1 >> 27) | 1u);
        int gvec[8];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 gp = s_grid[(a0 >> (8 * l)) & 0xFFu];
            const uint2 sg = iq2xxs_signed_pair(gp.x, gp.y, a1 >> (7 * l));
            gvec[l * 2 + 0] = (int) sg.x;
            gvec[l * 2 + 1] = (int) sg.y;
        }
        const int xblk32 = b * 8 + sub;
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (c < cnt) {
                const int4 x0 = xqp[c][xblk32 * 2 + 0];
                const int4 x1 = xqp[c][xblk32 * 2 + 1];
                int sumi = fast_sdot4(gvec[0], x0.x, 0);
                sumi = fast_sdot4(gvec[1], x0.y, sumi);
                sumi = fast_sdot4(gvec[2], x0.z, sumi);
                sumi = fast_sdot4(gvec[3], x0.w, sumi);
                sumi = fast_sdot4(gvec[4], x1.x, sumi);
                sumi = fast_sdot4(gvec[5], x1.y, sumi);
                sumi = fast_sdot4(gvec[6], x1.z, sumi);
                sumi = fast_sdot4(gvec[7], x1.w, sumi);
                acc[c] += (dls * xdp[c][xblk32]) * (float) sumi;
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        if (c < cnt) {
            float v = acc[c];
            v += __shfl_xor(v, 8);
            v += __shfl_xor(v, 4);
            v += __shfl_xor(v, 2);
            v += __shfl_xor(v, 1);
            if ((lane & 15) == 0) hid[(size_t) grp_pairs[g * 8 + c] * exp_ff + row] = clamped_relu2_f(v, clamp_scale);
        }
    }
}

// Grouped MAX_C-token sdot4 IQ2_XXS down projection (8 warps/block + 2 KB __shared__ s_grid[256] + 128-bit int4 loads)
template <int MAX_C>
__global__ void k_iq2xxs_down_soa_grouped_c(const uint2* __restrict__ gpu_down_qs,
                                            const uint16_t* __restrict__ gpu_down_d,
                                            const int32_t* __restrict__ grp_slot, const int32_t* __restrict__ grp_toks,
                                            const int32_t* __restrict__ grp_pairs, const float* __restrict__ grp_w,
                                            const int32_t* __restrict__ grp_cnt, const int4* __restrict__ hq_i4,
                                            const float* __restrict__ hd, int n_groups, int latent, int exp_ff,
                                            float* __restrict__ out_sum) {
    __shared__ uint2 s_grid[256];
    const uint2* g_src = reinterpret_cast<const uint2*>(iq2xxs_grid);
    s_grid[threadIdx.x] = g_src[threadIdx.x];
    __syncthreads();

    const int g = blockIdx.y;
    if (g >= n_groups) return;
    const int slot = grp_slot[g];
    const int cnt = grp_cnt[g];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= latent) return;

    const int sub = lane & 7;
    const int blk0 = lane >> 3;
    const int nb = exp_ff >> 8;
    const int nb32 = exp_ff >> 5;
    const size_t off = ((size_t) slot * latent + row) * nb;
    const uint2* wq = gpu_down_qs + off * 8;
    const uint16_t* wd = gpu_down_d + off;

    const int4* hqp[MAX_C];
    const float* hdp[MAX_C];
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        const int pr = (c < cnt) ? grp_pairs[g * 8 + c] : grp_pairs[g * 8 + 0];
        hqp[c] = hq_i4 + (size_t) pr * (nb32 * 2);
        hdp[c] = hd + (size_t) pr * nb32;
    }

    float acc[MAX_C];
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) acc[c] = 0.0f;
    for (int b = blk0; b < nb; b += 4) {
        const uint2 aux = wq[b * 8 + sub];
        const uint32_t a0 = aux.x, a1 = aux.y;
        const float dls = __half2float(*reinterpret_cast<const __half*>(&wd[b])) * 0.125f * (float) ((a1 >> 27) | 1u);
        int gvec[8];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 gp = s_grid[(a0 >> (8 * l)) & 0xFFu];
            const uint2 sg = iq2xxs_signed_pair(gp.x, gp.y, a1 >> (7 * l));
            gvec[l * 2 + 0] = (int) sg.x;
            gvec[l * 2 + 1] = (int) sg.y;
        }
        const int xblk32 = b * 8 + sub;
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            if (c < cnt) {
                const int4 x0 = hqp[c][xblk32 * 2 + 0];
                const int4 x1 = hqp[c][xblk32 * 2 + 1];
                int sumi = fast_sdot4(gvec[0], x0.x, 0);
                sumi = fast_sdot4(gvec[1], x0.y, sumi);
                sumi = fast_sdot4(gvec[2], x0.z, sumi);
                sumi = fast_sdot4(gvec[3], x0.w, sumi);
                sumi = fast_sdot4(gvec[4], x1.x, sumi);
                sumi = fast_sdot4(gvec[5], x1.y, sumi);
                sumi = fast_sdot4(gvec[6], x1.z, sumi);
                sumi = fast_sdot4(gvec[7], x1.w, sumi);
                acc[c] += (dls * hdp[c][xblk32]) * (float) sumi;
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        if (c < cnt) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) atomicAdd(&out_sum[(size_t) grp_toks[g * 8 + c] * latent + row], grp_w[g * 8 + c] * v);
        }
    }
}

__global__ void k_concat_2e(const float* __restrict__ a, const float* __restrict__ b, int T, int E,
                            float* __restrict__ out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * E) return;
    const int t = idx / E;
    const int i = idx - t * E;
    out[(size_t) t * 2 * E + i] = a[idx];
    out[(size_t) t * 2 * E + E + i] = b[idx];
}

__global__ void k_argmax_rows(const float* __restrict__ logits, int T, int V, int32_t* __restrict__ out) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* row = logits + (size_t) t * V;
    float best_v = -INFINITY;
    int best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off);
        const int oi = __shfl_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if ((threadIdx.x & 31) == 0) {
        sv[threadIdx.x >> 5] = best_v;
        si[threadIdx.x >> 5] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0];
        int bi = si[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        }
        out[t] = bi;
    }
}

}  // namespace

// =========================================================================
// Host Launchers
// =========================================================================

void launch_linear(hipStream_t s, hipblasHandle_t blas, GpuScratch& sc, const DevMat& W, const float* X, int T,
                   float* Y) {
    const int K = W.n_in;
    const int N = W.n_out;
    if (T <= 0 || N <= 0) return;

    if (W.type == GGML_TYPE_BF16) {
        if (T <= 8) {
            dim3 grid((N + 3) / 4);
            if (T == 1) {
                hipLaunchKernelGGL((k_gemv_bf16_exact<1>), grid, dim3(128), 0, s,
                                   reinterpret_cast<const uint16_t*>(W.ptr), X, Y, K, N);
            } else if (T == 2) {
                hipLaunchKernelGGL((k_gemv_bf16_exact<2>), grid, dim3(128), 0, s,
                                   reinterpret_cast<const uint16_t*>(W.ptr), X, Y, K, N);
            } else if (T == 3) {
                hipLaunchKernelGGL((k_gemv_bf16_exact<3>), grid, dim3(128), 0, s,
                                   reinterpret_cast<const uint16_t*>(W.ptr), X, Y, K, N);
            } else if (T == 4) {
                hipLaunchKernelGGL((k_gemv_bf16_exact<4>), grid, dim3(128), 0, s,
                                   reinterpret_cast<const uint16_t*>(W.ptr), X, Y, K, N);
            } else {
                hipLaunchKernelGGL((k_gemv_bf16_batched<8>), grid, dim3(128), 0, s,
                                   reinterpret_cast<const uint16_t*>(W.ptr), X, Y, K, N, T);
            }
        } else {
            // Convert X -> BF16, run hipblasGemmEx BF16->BF16 with FP32 compute (hits RDNA3 WMMA!), convert Y -> F32
            // Chunk T so both bf16_a (T*K*2) and bf16_b (T*N*2) always stay strictly within scratch bounds.
            const int max_ta = std::max<int>(1, (int) (sc.bf16_a_bytes / ((size_t) K * 2)));
            const int max_tb = std::max<int>(1, (int) (sc.bf16_b_bytes / ((size_t) N * 2)));
            const int step_t = std::max(1, std::min(max_ta, max_tb));
            uint16_t* x_bf16 = reinterpret_cast<uint16_t*>(sc.bf16_a);
            uint16_t* y_bf16 = reinterpret_cast<uint16_t*>(sc.bf16_b);
            const float alpha = 1.0f, beta = 0.0f;
            hipblasSetStream(blas, s);
            for (int off = 0; off < T; off += step_t) {
                const int ct = std::min(step_t, T - off);
                const int n_x = ct * K;
                const int n_y = ct * N;
                emit_f32_to_bf16(s, X + (size_t) off * K, x_bf16, n_x);
                hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, N, ct, K, &alpha,
                              W.ptr, HIP_R_16BF, K,
                              x_bf16, HIP_R_16BF, K,
                              &beta, y_bf16, HIP_R_16BF, N,
                              HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                emit_bf16_to_f32(s, y_bf16, Y + (size_t) off * N, n_y);
            }
        }
    } else if (W.type == GGML_TYPE_Q8_0) {
        if (T <= 8 || (size_t) N * K * 2 > sc.q8_deq_bytes) {
            dim3 grid((N + 3) / 4);
            if (W.q8_d && (K & 31) == 0) {
                const int8_t* qs = reinterpret_cast<const int8_t*>(W.ptr);
                const __half* da = reinterpret_cast<const __half*>(W.q8_d);
                static const bool use_q8_sdot4 = (std::getenv("ALMOND_MISTRAL_Q8_SDOT4") &&
                                                  std::getenv("ALMOND_MISTRAL_Q8_SDOT4")[0] == '1');
                static const bool use_q8_fast = (std::getenv("ALMOND_MISTRAL_Q8_FAST") &&
                                                 std::getenv("ALMOND_MISTRAL_Q8_FAST")[0] == '1');
                if (use_q8_sdot4) {
                    int8_t* x_q = reinterpret_cast<int8_t*>(sc.bf16_a);
                    float* x_d = reinterpret_cast<float*>(sc.bf16_b);
                    for (int off = 0; off < T; off += 8) {
                        const int ct = std::min(8, T - off);
                        const int n_xblk = (ct * K) >> 5;
                        hipLaunchKernelGGL(k_quant_f32_to_q8_soa, dim3((n_xblk + 7) / 8), dim3(256), 0, s,
                                           X + (size_t) off * K, x_q, x_d, n_xblk);
                        const int* xqi = reinterpret_cast<const int*>(x_q);
                        float* y_out = Y + (size_t) off * N;
                        if (ct == 1) {
                            hipLaunchKernelGGL((k_gemv_q8_0_soa_sudot4_exact<1>), grid, dim3(128), 0, s,
                                               qs, da, xqi, x_d, y_out, K, N);
                        } else if (ct == 2) {
                            hipLaunchKernelGGL((k_gemv_q8_0_soa_sudot4_exact<2>), grid, dim3(128), 0, s,
                                               qs, da, xqi, x_d, y_out, K, N);
                        } else if (ct == 3) {
                            hipLaunchKernelGGL((k_gemv_q8_0_soa_sudot4_exact<3>), grid, dim3(128), 0, s,
                                               qs, da, xqi, x_d, y_out, K, N);
                        } else if (ct == 4) {
                            hipLaunchKernelGGL((k_gemv_q8_0_soa_sudot4_exact<4>), grid, dim3(128), 0, s,
                                               qs, da, xqi, x_d, y_out, K, N);
                        } else {
                            hipLaunchKernelGGL((k_gemv_q8_0_soa_sudot4_batched<8>), grid, dim3(128), 0, s,
                                               qs, da, xqi, x_d, y_out, K, N, ct);
                        }
                    }
                } else if (use_q8_fast && T >= 1 && T <= 4) {
                    // Use R=2 NW=8 only when N is large enough to saturate all 96 CUs (e.g. 262K lm_head);
                    // for smaller matrices, use R=1 NW=4 with factored d to keep 4x higher block count.
                    if (N >= 32768) {
                        dim3 gf((N + 15) / 16);
                        if (T == 1) {
                            hipLaunchKernelGGL((k_gemv_q8_0_soa_exact_fast<1, 2, 8>), gf, dim3(256), 0, s, qs, da, X, Y, K, N);
                        } else if (T == 2) {
                            hipLaunchKernelGGL((k_gemv_q8_0_soa_exact_fast<2, 2, 8>), gf, dim3(256), 0, s, qs, da, X, Y, K, N);
                        } else if (T == 3) {
                            hipLaunchKernelGGL((k_gemv_q8_0_soa_exact_fast<3, 2, 8>), gf, dim3(256), 0, s, qs, da, X, Y, K, N);
                        } else {
                            hipLaunchKernelGGL((k_gemv_q8_0_soa_exact_fast<4, 2, 8>), gf, dim3(256), 0, s, qs, da, X, Y, K, N);
                        }
                    } else {
                        if (T == 1) {
                            hipLaunchKernelGGL((k_gemv_q8_0_soa_exact_fast<1, 1, 4>), grid, dim3(128), 0, s, qs, da, X, Y, K, N);
                        } else if (T == 2) {
                            hipLaunchKernelGGL((k_gemv_q8_0_soa_exact_fast<2, 1, 4>), grid, dim3(128), 0, s, qs, da, X, Y, K, N);
                        } else if (T == 3) {
                            hipLaunchKernelGGL((k_gemv_q8_0_soa_exact_fast<3, 1, 4>), grid, dim3(128), 0, s, qs, da, X, Y, K, N);
                        } else {
                            hipLaunchKernelGGL((k_gemv_q8_0_soa_exact_fast<4, 1, 4>), grid, dim3(128), 0, s, qs, da, X, Y, K, N);
                        }
                    }
                } else if (T == 1) {
                    hipLaunchKernelGGL((k_gemv_q8_0_soa_exact<1>), grid, dim3(128), 0, s, qs, da, X, Y, K, N);
                } else if (T == 2) {
                    hipLaunchKernelGGL((k_gemv_q8_0_soa_exact<2>), grid, dim3(128), 0, s, qs, da, X, Y, K, N);
                } else if (T == 3) {
                    hipLaunchKernelGGL((k_gemv_q8_0_soa_exact<3>), grid, dim3(128), 0, s, qs, da, X, Y, K, N);
                } else if (T == 4) {
                    hipLaunchKernelGGL((k_gemv_q8_0_soa_exact<4>), grid, dim3(128), 0, s, qs, da, X, Y, K, N);
                } else {
                    // Chunk any T > 8 (e.g. large lm_head) in steps of <= 8 rows cleanly
                    for (int off = 0; off < T; off += 8) {
                        const int ct = std::min(8, T - off);
                        hipLaunchKernelGGL((k_gemv_q8_0_soa_batched<8>), grid, dim3(128), 0, s,
                                           qs, da, X + (size_t) off * K, Y + (size_t) off * N, K, N, ct);
                    }
                }
            } else if (T == 1) {
                hipLaunchKernelGGL((k_gemv_q8_0_batched<1>), grid, dim3(128), 0, s,
                                   reinterpret_cast<const uint8_t*>(W.ptr), X, Y, K, N, 1);
            } else if (T <= 4) {
                hipLaunchKernelGGL((k_gemv_q8_0_batched<4>), grid, dim3(128), 0, s,
                                   reinterpret_cast<const uint8_t*>(W.ptr), X, Y, K, N, T);
            } else {
                hipLaunchKernelGGL((k_gemv_q8_0_batched<8>), grid, dim3(128), 0, s,
                                   reinterpret_cast<const uint8_t*>(W.ptr), X, Y, K, N, T);
            }
        } else {
            const int n_blocks = (N * K) / 32;
            uint16_t* w_bf16 = reinterpret_cast<uint16_t*>(sc.q8_deq);
            if (W.q8_d) {
                if (use_vec_prefill() && ((((uintptr_t) W.ptr & 7u) | ((uintptr_t) w_bf16 & 15u)) == 0)) {
                    hipLaunchKernelGGL(k_dequant_q8_0_soa_to_bf16_vec8, dim3((n_blocks + 63) / 64), dim3(256), 0, s,
                                       reinterpret_cast<const int8_t*>(W.ptr), reinterpret_cast<const __half*>(W.q8_d),
                                       w_bf16, n_blocks);
                } else {
                    hipLaunchKernelGGL(k_dequant_q8_0_soa_to_bf16, dim3((n_blocks + 7) / 8), dim3(256), 0, s,
                                       reinterpret_cast<const int8_t*>(W.ptr), reinterpret_cast<const __half*>(W.q8_d),
                                       w_bf16, n_blocks);
                }
            } else {
                hipLaunchKernelGGL(k_dequant_q8_0_to_bf16, dim3((n_blocks + 7) / 8), dim3(256), 0, s,
                                   reinterpret_cast<const uint8_t*>(W.ptr), w_bf16, n_blocks);
            }
            DevMat tmp = W;
            tmp.ptr = w_bf16;
            tmp.q8_d = nullptr;
            tmp.type = GGML_TYPE_BF16;
            launch_linear(s, blas, sc, tmp, X, T, Y);
        }
    } else if (W.type == GGML_TYPE_IQ4_NL) {
        if (T <= 8 || (size_t) N * K * 2 > sc.q8_deq_bytes) {
            int8_t* x_q = reinterpret_cast<int8_t*>(sc.bf16_a);
            float* x_d = reinterpret_cast<float*>(sc.bf16_b);
            for (int off = 0; off < T; off += 8) {
                const int ct = std::min(8, T - off);
                const int n_xblk = (ct * K) >> 5;
                hipLaunchKernelGGL(k_quant_f32_to_q8_soa, dim3((n_xblk + 7) / 8), dim3(256), 0, s,
                                   X + (size_t) off * K, x_q, x_d, n_xblk);
                if (W.q8_d != nullptr) {
                    dim3 grid((N + 7) / 8);
                    const uint4* w_qs4 = reinterpret_cast<const uint4*>(W.ptr);
                    const uint16_t* w_d = reinterpret_cast<const uint16_t*>(W.q8_d);
                    const int4* xq4 = reinterpret_cast<const int4*>(x_q);
                    if (ct == 1) {
                        hipLaunchKernelGGL((k_gemv_iq4_nl_soa_u4_exact<1>), grid, dim3(128), 0, s,
                                           w_qs4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                    } else if (ct == 2) {
                        hipLaunchKernelGGL((k_gemv_iq4_nl_soa_u4_exact<2>), grid, dim3(128), 0, s,
                                           w_qs4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                    } else if (ct == 3) {
                        hipLaunchKernelGGL((k_gemv_iq4_nl_soa_u4_exact<3>), grid, dim3(128), 0, s,
                                           w_qs4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                    } else if (ct == 4) {
                        hipLaunchKernelGGL((k_gemv_iq4_nl_soa_u4_exact<4>), grid, dim3(128), 0, s,
                                           w_qs4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                    } else {
                        hipLaunchKernelGGL((k_gemv_iq4_nl_soa_u4_batched<8>), grid, dim3(128), 0, s,
                                           w_qs4, w_d, xq4, x_d, Y + (size_t) off * N, K, N, ct);
                    }
                } else {
                    dim3 grid((N + 3) / 4);
                    if (ct == 1) {
                        hipLaunchKernelGGL((k_gemv_iq4_nl_sdot4<1>), grid, dim3(128), 0, s,
                                           reinterpret_cast<const uint8_t*>(W.ptr), reinterpret_cast<const int*>(x_q),
                                           x_d, Y + (size_t) off * N, K, N, 1);
                    } else if (ct <= 4) {
                        hipLaunchKernelGGL((k_gemv_iq4_nl_sdot4<4>), grid, dim3(128), 0, s,
                                           reinterpret_cast<const uint8_t*>(W.ptr), reinterpret_cast<const int*>(x_q),
                                           x_d, Y + (size_t) off * N, K, N, ct);
                    } else {
                        hipLaunchKernelGGL((k_gemv_iq4_nl_sdot4<8>), grid, dim3(128), 0, s,
                                           reinterpret_cast<const uint8_t*>(W.ptr), reinterpret_cast<const int*>(x_q),
                                           x_d, Y + (size_t) off * N, K, N, ct);
                    }
                }
            }
        } else {
            const int n_blocks = (int) (((size_t) N * K) / 32);
            uint16_t* w_bf16 = reinterpret_cast<uint16_t*>(sc.q8_deq);
            if (W.q8_d != nullptr) {
                hipLaunchKernelGGL(k_dequant_iq4_nl_soa_to_bf16, dim3((n_blocks + 7) / 8), dim3(256), 0, s,
                                   reinterpret_cast<const uint8_t*>(W.ptr),
                                   reinterpret_cast<const uint16_t*>(W.q8_d), w_bf16, n_blocks);
            } else {
                hipLaunchKernelGGL(k_dequant_iq4_nl_to_bf16, dim3((n_blocks + 7) / 8), dim3(256), 0, s,
                                   reinterpret_cast<const uint8_t*>(W.ptr), w_bf16, n_blocks);
            }
            DevMat tmp = W;
            tmp.ptr = w_bf16;
            tmp.q8_d = nullptr;
            tmp.type = GGML_TYPE_BF16;
            launch_linear(s, blas, sc, tmp, X, T, Y);
        }
    } else if (W.type == GGML_TYPE_Q6_K) {
        if (T <= 8 || (size_t) N * K * 2 > sc.q8_deq_bytes) {
            int8_t* x_q = reinterpret_cast<int8_t*>(sc.bf16_a);
            float* x_d = reinterpret_cast<float*>(sc.bf16_b);
            const int nb = K >> 8;
            const bool use_16l = ((nb & 3) == 2 && nb <= 14);  // e.g. K=1536 (nb=6) -> 100% lane utilization
            for (int off = 0; off < T; off += 8) {
                const int ct = std::min(8, T - off);
                const int n_xblk = (ct * K) >> 5;
                hipLaunchKernelGGL(k_quant_f32_to_q8_soa, dim3((n_xblk + 7) / 8), dim3(256), 0, s,
                                   X + (size_t) off * K, x_q, x_d, n_xblk);
                if (W.q6_qh != nullptr) {
                    const uint4* w_ql4 = reinterpret_cast<const uint4*>(W.ptr);
                    const uint4* w_qh4 = reinterpret_cast<const uint4*>(W.q6_qh);
                    const uint4* w_sc4 = reinterpret_cast<const uint4*>(W.q6_sc);
                    const uint16_t* w_d = reinterpret_cast<const uint16_t*>(W.q6_d);
                    const int4* xq4 = reinterpret_cast<const int4*>(x_q);
                    static const bool use_q6k_fast = (std::getenv("ALMOND_MISTRAL_Q6K_FAST") &&
                                                      std::getenv("ALMOND_MISTRAL_Q6K_FAST")[0] == '1');
                    if (use_q6k_fast && N >= 32768 && ct <= 4) {
                        dim3 gf((N + 15) / 16);
                        if (ct == 1) {
                            hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_fast<1, 2, 8>), gf, dim3(256), 0, s,
                                               w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                        } else if (ct == 2) {
                            hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_fast<2, 2, 8>), gf, dim3(256), 0, s,
                                               w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                        } else if (ct == 3) {
                            hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_fast<3, 2, 8>), gf, dim3(256), 0, s,
                                               w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                        } else {
                            hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_fast<4, 2, 8>), gf, dim3(256), 0, s,
                                               w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                        }
                    } else if (use_16l && ct <= 4) {
                        dim3 grid((N + 7) / 8);
                        if (ct == 1) {
                            hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_16l<1>), grid, dim3(128), 0, s,
                                               w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                        } else if (ct == 2) {
                            hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_16l<2>), grid, dim3(128), 0, s,
                                               w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                        } else if (ct == 3) {
                            hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_16l<3>), grid, dim3(128), 0, s,
                                               w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                        } else {
                            hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_16l<4>), grid, dim3(128), 0, s,
                                               w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                        }
                    } else {
                        dim3 grid((N + 3) / 4);
                        if (ct == 1) {
                            hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_exact<1>), grid, dim3(128), 0, s,
                                               w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                        } else if (ct == 2) {
                            hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_exact<2>), grid, dim3(128), 0, s,
                                               w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                        } else if (ct == 3) {
                            hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_exact<3>), grid, dim3(128), 0, s,
                                               w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                        } else if (ct == 4) {
                            hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_exact<4>), grid, dim3(128), 0, s,
                                               w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N);
                        } else {
                            hipLaunchKernelGGL((k_gemv_q6_K_soa_u4<8>), grid, dim3(128), 0, s,
                                               w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N, ct);
                        }
                    }
                } else {
                    dim3 grid((N + 7) / 8);
                    if (ct == 1) {
                        hipLaunchKernelGGL((k_gemv_q6_K_sudot4<1>), grid, dim3(256), 0, s,
                                           reinterpret_cast<const uint8_t*>(W.ptr), reinterpret_cast<const int*>(x_q),
                                           x_d, Y + (size_t) off * N, K, N, 1);
                    } else if (ct <= 4) {
                        hipLaunchKernelGGL((k_gemv_q6_K_sudot4<4>), grid, dim3(256), 0, s,
                                           reinterpret_cast<const uint8_t*>(W.ptr), reinterpret_cast<const int*>(x_q),
                                           x_d, Y + (size_t) off * N, K, N, ct);
                    } else {
                        hipLaunchKernelGGL((k_gemv_q6_K_sudot4<8>), grid, dim3(256), 0, s,
                                           reinterpret_cast<const uint8_t*>(W.ptr), reinterpret_cast<const int*>(x_q),
                                           x_d, Y + (size_t) off * N, K, N, ct);
                    }
                }
            }
        } else {
            const int n_blocks = (int) (((size_t) N * K) / 256);
            uint16_t* w_bf16 = reinterpret_cast<uint16_t*>(sc.q8_deq);
            if (W.q6_qh != nullptr) {
                hipLaunchKernelGGL(k_dequant_q6_K_soa_to_bf16, dim3((n_blocks + 7) / 8), dim3(256), 0, s,
                                   reinterpret_cast<const uint8_t*>(W.ptr),
                                   reinterpret_cast<const uint8_t*>(W.q6_qh),
                                   reinterpret_cast<const int8_t*>(W.q6_sc),
                                   reinterpret_cast<const uint16_t*>(W.q6_d), w_bf16, n_blocks);
            } else {
                hipLaunchKernelGGL(k_dequant_q6_K_to_bf16, dim3((n_blocks + 7) / 8), dim3(256), 0, s,
                                   reinterpret_cast<const uint8_t*>(W.ptr), w_bf16, n_blocks);
            }
            DevMat tmp = W;
            tmp.ptr = w_bf16;
            tmp.q8_d = nullptr;
            tmp.q6_qh = tmp.q6_sc = tmp.q6_d = nullptr;
            tmp.type = GGML_TYPE_BF16;
            launch_linear(s, blas, sc, tmp, X, T, Y);
        }
    } else {
        // F32 weights
        if (T <= 8) {
            dim3 grid((N + 3) / 4);
            if (T == 1) {
                hipLaunchKernelGGL((k_gemv_f32_batched<1>), grid, dim3(128), 0, s,
                                   reinterpret_cast<const float*>(W.ptr), X, Y, K, N, 1);
            } else if (T <= 4) {
                hipLaunchKernelGGL((k_gemv_f32_batched<4>), grid, dim3(128), 0, s,
                                   reinterpret_cast<const float*>(W.ptr), X, Y, K, N, T);
            } else {
                hipLaunchKernelGGL((k_gemv_f32_batched<8>), grid, dim3(128), 0, s,
                                   reinterpret_cast<const float*>(W.ptr), X, Y, K, N, T);
            }
        } else {
            const float alpha = 1.0f, beta = 0.0f;
            hipblasSetStream(blas, s);
            hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, N, T, K, &alpha,
                         reinterpret_cast<const float*>(W.ptr), K,
                         X, K, &beta, Y, N);
        }
    }
}

void launch_hc_wide_read_norm(hipStream_t s, const float* streams, const float* factors, const float* norm_w, int T,
                              int E, float eps, float* out) {
    hipLaunchKernelGGL(k_hc_wide_read_norm, dim3(T), dim3(256), 0, s, streams, factors, norm_w, T, E, eps, out);
}

void launch_hc_wide_write(hipStream_t s, float* streams, const float* ret, const float* wfac, const float* update,
                          int T, int E) {
    const int n = T * E;
    hipLaunchKernelGGL(k_hc_wide_write, dim3((n + 255) / 256), dim3(256), 0, s, streams, ret, wfac, update, T, E);
}

void launch_hc_wide_write_add(hipStream_t s, float* streams, const float* wfac, const float* update, int T, int E) {
    const int n = T * E;
    hipLaunchKernelGGL(k_hc_wide_write_add, dim3((n + 255) / 256), dim3(256), 0, s, streams, wfac, update, T, E);
}

void launch_embed_to_streams(hipStream_t s, const float* emb, int T, int E, float* streams) {
    const int n = T * E;
    hipLaunchKernelGGL(k_embed_to_streams, dim3((n + 255) / 256), dim3(256), 0, s, emb, T, E, streams);
}

__global__ void k_add_bf16_to_f32_inplace(float* __restrict__ dst, const uint16_t* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += bf16_f32(src[i]);
}

__global__ void k_add_bf16_to_f32_inplace_vec8(float* __restrict__ dst, const uint16_t* __restrict__ src, int n8) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const uint4 sv = reinterpret_cast<const uint4*>(src)[i];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&sv);
    float4* d4 = reinterpret_cast<float4*>(dst) + (size_t) i * 2;
    float4 a = d4[0];
    float4 b = d4[1];
    a.x += bf16_f32(h[0]); a.y += bf16_f32(h[1]); a.z += bf16_f32(h[2]); a.w += bf16_f32(h[3]);
    b.x += bf16_f32(h[4]); b.y += bf16_f32(h[5]); b.z += bf16_f32(h[6]); b.w += bf16_f32(h[7]);
    d4[0] = a;
    d4[1] = b;
}

void launch_add_inplace(hipStream_t s, float* dst, const float* src, int n) {
    hipLaunchKernelGGL(k_add_inplace, dim3((n + 255) / 256), dim3(256), 0, s, dst, src, n);
}

void launch_add_bf16_to_f32_inplace(hipStream_t s, float* dst, const uint16_t* src_bf16, int n) {
    if (n <= 0) return;
    if ((n & 7) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(src_bf16) & 15u) == 0) {
        const int n8 = n >> 3;
        hipLaunchKernelGGL(k_add_bf16_to_f32_inplace_vec8, dim3((n8 + 255) / 256), dim3(256), 0, s, dst, src_bf16, n8);
    } else {
        hipLaunchKernelGGL(k_add_bf16_to_f32_inplace, dim3((n + 255) / 256), dim3(256), 0, s, dst, src_bf16, n);
    }
}

void launch_rms_norm(hipStream_t s, const float* x, const float* w, int T, int D, float eps, float* out) {
    hipLaunchKernelGGL(k_rms_norm, dim3(T), dim3(256), 0, s, x, w, T, D, eps, out);
}

void launch_layer_norm(hipStream_t s, const float* x, const float* w, const float* b, int T, int D, float eps,
                       float* out) {
    const int blk = D <= 128 ? 128 : 256;
    hipLaunchKernelGGL(k_layer_norm, dim3(T), dim3(blk), 0, s, x, w, b, T, D, eps, out);
}

void launch_clamped_relu2_inplace(hipStream_t s, float* x, int n, float scale) {
    hipLaunchKernelGGL(k_clamped_relu2_inplace, dim3((n + 255) / 256), dim3(256), 0, s, x, n, scale);
}

void launch_gdp_conv1d_silu(hipStream_t s, float* hist, const float* qkv, const float* w, int T, int C, float* out,
                            float* hist_snap) {
    hipLaunchKernelGGL(k_gdp_conv1d_silu, dim3((C + 255) / 256), dim3(256), 0, s, hist, qkv, w, T, C, out, hist_snap);
}

void launch_gdp_recurrence(hipStream_t s, const float* conv_out, const float* decay_log, const float* beta_log,
                           const float* ssm_a, const float* ssm_dt, float* state, int T, int n_heads, float* out,
                           float* state_snap) {
    if (n_heads == 40) {
        hipLaunchKernelGGL((k_gdp_recurrence<40>), dim3(40, 8), dim3(256), 0, s,
                           conv_out, decay_log, beta_log, ssm_a, ssm_dt, state, T, out, state_snap);
    } else {
        hipLaunchKernelGGL((k_gdp_recurrence<24>), dim3(24, 8), dim3(256), 0, s,
                           conv_out, decay_log, beta_log, ssm_a, ssm_dt, state, T, out, state_snap);
    }
}

void launch_rms_norm_gated_g64(hipStream_t s, const float* o, const float* gate, const float* w, int T, int n_heads,
                               float eps, float* out) {
    const int n_groups = T * n_heads;
    hipLaunchKernelGGL(k_rms_norm_gated_g64, dim3((n_groups + 7) / 8), dim3(256), 0, s,
                       o, gate, w, T, n_heads, eps, out);
}

void launch_rms_norm_gated_g64_bf16(hipStream_t s, const float* o, const uint16_t* gate_bf16, const float* w,
                                    int T, int n_heads, float eps, uint16_t* out_bf16) {
    hipLaunchKernelGGL(k_rms_norm_gated_g64_bf16, dim3((n_heads + 7) / 8, T), dim3(256), 0, s,
                       o, gate_bf16, w, T, n_heads, eps, out_bf16);
}

void launch_kv_append_q8_0(hipStream_t s, const float* k, const float* v, const float* k_idx, int T, int64_t pos0,
                           uint8_t* k_cache, uint8_t* v_cache, uint8_t* k_idx_cache, int D, int Id) {
    const int total_warps = 2 * (D >> 5) + (Id >> 5);  // 2*8 + 4 = 20 warps = 640 threads
    hipLaunchKernelGGL(k_kv_append_q8_0, dim3(T), dim3(total_warps * 32), 0, s,
                       k, v, k_idx, T, pos0, k_cache, v_cache, k_idx_cache, D, Id);
}

void launch_indexer_topk(hipStream_t s, GpuScratch& sc, const float* q_idx, const float* w_idx,
                         const uint8_t* k_idx_cache, int T, int64_t pos0, int idx_heads, int, int top_k) {
    const int max_n = (int) (pos0 + T);
    if (max_n <= top_k) {
        hipLaunchKernelGGL(k_topk_trivial, dim3((top_k + 255) / 256, T), dim3(256), 0, s,
                           sc.idx_topk, T, pos0, top_k);
        return;
    }
    // 1. Score all causal positions
    if (idx_heads == 8) {
        hipLaunchKernelGGL((k_indexer_scores<8>), dim3((max_n + 7) / 8, T), dim3(256), 0, s,
                           q_idx, w_idx, k_idx_cache, T, pos0, max_n, sc.idx_scores);
    } else {
        hipLaunchKernelGGL((k_indexer_scores<4>), dim3((max_n + 7) / 8, T), dim3(256), 0, s,
                           q_idx, w_idx, k_idx_cache, T, pos0, max_n, sc.idx_scores);
    }
    // 2. Exact 4-pass MSB radix top-K
    hipLaunchKernelGGL(k_radix_init, dim3(T), dim3(256), 0, s, sc.idx_meta, sc.idx_hist, T, pos0, top_k);
    const int nblk = std::min(256, (max_n + 255) / 256);
    for (int shift = 24; shift >= 0; shift -= 8) {
        hipLaunchKernelGGL(k_radix_hist, dim3(nblk, T), dim3(256), 0, s,
                           sc.idx_scores, T, pos0, max_n, shift, sc.idx_meta, sc.idx_hist);
        hipLaunchKernelGGL(k_radix_pick_bin, dim3(T), dim3(1), 0, s, sc.idx_hist, sc.idx_meta, T, shift);
    }
    hipLaunchKernelGGL(k_radix_collect_gt, dim3(nblk, T), dim3(256), 0, s,
                       sc.idx_scores, T, pos0, max_n, top_k, sc.idx_meta, sc.idx_topk);
    hipLaunchKernelGGL(k_radix_collect_eq, dim3(T), dim3(256), 0, s,
                       sc.idx_scores, T, pos0, max_n, top_k, sc.idx_meta, sc.idx_topk);
}

void launch_sparse_mqa_attn(hipStream_t s, GpuScratch& sc, const float* q, const uint8_t* k_cache,
                            const uint8_t* v_cache, const int32_t* topk, int T, int64_t pos0, int n_head, int,
                            int top_k, float* out) {
    const int n_splits = (T <= 4 && pos0 >= 512) ? 32 : (T <= 8 && pos0 >= 256 ? 16 : (T <= 16 && pos0 >= 512 ? 4 : 1));
    hipLaunchKernelGGL(k_sparse_mqa_splitk, dim3(n_splits, (n_head + 3) / 4, T), dim3(128), 0, s,
                       q, k_cache, v_cache, topk, T, pos0, n_head, top_k, n_splits, sc.attn_partial);
    hipLaunchKernelGGL(k_sparse_mqa_reduce, dim3(n_head, T), dim3(32), 0, s,
                       sc.attn_partial, T, n_head, n_splits, out);
}

void launch_moe_router_topk(hipStream_t s, const float* logits, const float* bias, int T, int n_experts, int top_k,
                            float routed_scale, bool bias_score_space, int32_t* topk_ids, float* topk_w) {
    hipLaunchKernelGGL(k_moe_router_topk, dim3(T), dim3(32), 0, s,
                       logits, bias, T, n_experts, top_k, routed_scale, bias_score_space ? 1 : 0, topk_ids, topk_w);
}

void launch_mxfp4_moe_vram_soa(hipStream_t s, GpuScratch& sc,
                               const uint4* gpu_up_qs, const uint8_t* gpu_up_e,
                               const uint4* gpu_down_qs, const uint8_t* gpu_down_e,
                               const int32_t* exp_vram_idx, const float* x_latent, const int32_t* topk_ids,
                               const float* topk_w, int T, int top_k, int latent, int exp_ff, float clamp_scale,
                               float* out_sum, bool col_down) {
    (void) hipMemsetAsync(out_sum, 0, (size_t) T * latent * sizeof(float), s);
    if (!gpu_up_qs || !gpu_down_qs) return;
    const int n_pairs = T * top_k;
    hipLaunchKernelGGL(k_mxfp4_up_soa, dim3((exp_ff + 15) / 16, n_pairs), dim3(128), 0, s,
                       gpu_up_qs, gpu_up_e, exp_vram_idx, x_latent, topk_ids, T, top_k, latent, exp_ff, clamp_scale,
                       sc.moe_hid);
    if (col_down && (latent % 256 == 0) && (exp_ff % 512 == 0)) {
        hipLaunchKernelGGL(k_mxfp4_down_col_soa, dim3((latent + 767) / 768, n_pairs, exp_ff / 512), dim3(96), 0, s,
                           gpu_down_qs, gpu_down_e, exp_vram_idx, sc.moe_hid, topk_ids, topk_w, T, top_k, latent,
                           exp_ff, out_sum);
    } else {
        hipLaunchKernelGGL(k_mxfp4_down_soa, dim3((latent + 15) / 16, n_pairs), dim3(128), 0, s,
                           gpu_down_qs, gpu_down_e, exp_vram_idx, sc.moe_hid, topk_ids, topk_w, T, top_k, latent,
                           exp_ff, out_sum);
    }
}

void launch_mxfp4_moe_vram_soa_grouped(hipStream_t s, GpuScratch& sc,
                                       const uint4* gpu_up_qs, const uint8_t* gpu_up_e,
                                       const uint4* gpu_down_qs, const uint8_t* gpu_down_e,
                                       const int32_t* d_grp_slot, const int32_t* d_grp_toks, const int32_t* d_grp_pairs,
                                       const float* d_grp_w, const int32_t* d_grp_cnt, int n_groups,
                                       const float* x_latent, int T, int latent, int exp_ff, float clamp_scale,
                                       float* out_sum, bool zero_out, bool col_down) {
    if (zero_out) (void) hipMemsetAsync(out_sum, 0, (size_t) T * latent * sizeof(float), s);
    if (!gpu_up_qs || !gpu_down_qs || n_groups <= 0) return;
    hipLaunchKernelGGL(k_mxfp4_up_soa_grouped8, dim3((exp_ff + 3) / 4, n_groups), dim3(128), 0, s,
                       gpu_up_qs, gpu_up_e, d_grp_slot, d_grp_toks, d_grp_pairs, d_grp_cnt, x_latent,
                       n_groups, latent, exp_ff, clamp_scale, sc.moe_hid);
    if (col_down && (latent % 256 == 0) && (exp_ff % 512 == 0)) {
        dim3 g((latent + 767) / 768, n_groups, exp_ff / 512);
        if (T <= 4) {
            hipLaunchKernelGGL((k_mxfp4_down_col_soa_grouped<4>), g, dim3(96), 0, s,
                               gpu_down_qs, gpu_down_e, d_grp_slot, d_grp_toks, d_grp_pairs, d_grp_w, d_grp_cnt,
                               sc.moe_hid, n_groups, latent, exp_ff, out_sum);
        } else {
            hipLaunchKernelGGL((k_mxfp4_down_col_soa_grouped<8>), g, dim3(96), 0, s,
                               gpu_down_qs, gpu_down_e, d_grp_slot, d_grp_toks, d_grp_pairs, d_grp_w, d_grp_cnt,
                               sc.moe_hid, n_groups, latent, exp_ff, out_sum);
        }
    } else {
        hipLaunchKernelGGL(k_mxfp4_down_soa_grouped8, dim3((latent + 3) / 4, n_groups), dim3(128), 0, s,
                           gpu_down_qs, gpu_down_e, d_grp_slot, d_grp_toks, d_grp_pairs, d_grp_w, d_grp_cnt, sc.moe_hid,
                           n_groups, latent, exp_ff, out_sum);
    }
}

void launch_iq2xxs_moe_vram_soa(hipStream_t s, GpuScratch& sc,
                                const uint2* gpu_up_qs, const uint16_t* gpu_up_d,
                                const uint2* gpu_down_qs, const uint16_t* gpu_down_d,
                                const int32_t* exp_vram_idx, const float* x_latent, const int32_t* topk_ids,
                                const float* topk_w, int T, int top_k, int latent, int exp_ff, float clamp_scale,
                                float* out_sum) {
    (void) hipMemsetAsync(out_sum, 0, (size_t) T * latent * sizeof(float), s);
    if (!gpu_up_qs || !gpu_down_qs) return;
    const int n_pairs = T * top_k;
    // Quantize x_latent [T, latent] into bf16_a (int8) + bf16_b (f32 scale)
    const int n_xblk = (T * latent) >> 5;
    int8_t* x_q = reinterpret_cast<int8_t*>(sc.bf16_a);
    float* x_d = reinterpret_cast<float*>(sc.bf16_b);
    hipLaunchKernelGGL(k_quant_f32_to_q8_soa, dim3((n_xblk + 7) / 8), dim3(256), 0, s,
                       x_latent, x_q, x_d, n_xblk);
    hipLaunchKernelGGL(k_iq2xxs_up_soa, dim3((exp_ff + 7) / 8, n_pairs), dim3(128), 0, s,
                       gpu_up_qs, gpu_up_d, exp_vram_idx, reinterpret_cast<const int*>(x_q), x_d,
                       topk_ids, T, top_k, latent, exp_ff, clamp_scale, sc.moe_hid);
    const int n_hblk = (n_pairs * exp_ff) >> 5;
    hipLaunchKernelGGL(k_quant_f32_to_q8_soa, dim3((n_hblk + 7) / 8), dim3(256), 0, s,
                       sc.moe_hid, sc.moe_q8, sc.moe_d8, n_hblk);
    hipLaunchKernelGGL(k_iq2xxs_down_soa, dim3((latent + 15) / 16, n_pairs), dim3(128), 0, s,
                       gpu_down_qs, gpu_down_d, exp_vram_idx, reinterpret_cast<const int*>(sc.moe_q8), sc.moe_d8,
                       topk_ids, topk_w, T, top_k, latent, exp_ff, out_sum);
}

void launch_iq2xxs_moe_vram_soa_grouped(hipStream_t s, GpuScratch& sc,
                                        const uint2* gpu_up_qs, const uint16_t* gpu_up_d,
                                        const uint2* gpu_down_qs, const uint16_t* gpu_down_d,
                                        const int32_t* d_grp_slot, const int32_t* d_grp_toks,
                                        const int32_t* d_grp_pairs, const float* d_grp_w, const int32_t* d_grp_cnt,
                                        int n_groups, int n_vram_pairs, int max_c,
                                        const float* x_latent, int T, int latent, int exp_ff,
                                        float clamp_scale, float* out_sum, bool zero_out) {
    if (zero_out) (void) hipMemsetAsync(out_sum, 0, (size_t) T * latent * sizeof(float), s);
    if (!gpu_up_qs || !gpu_down_qs || n_groups <= 0 || n_vram_pairs <= 0) return;
    int8_t* x_q = reinterpret_cast<int8_t*>(sc.bf16_a);
    float* x_d = reinterpret_cast<float*>(sc.bf16_b);
    if (zero_out) {
        const int n_xblk = (T * latent) >> 5;
        hipLaunchKernelGGL(k_quant_f32_to_q8_soa, dim3((n_xblk + 7) / 8), dim3(256), 0, s,
                           x_latent, x_q, x_d, n_xblk);
    }
    if (max_c <= 2) {
        hipLaunchKernelGGL((k_iq2xxs_up_soa_grouped_c<2>), dim3((exp_ff + 15) / 16, n_groups), dim3(256), 0, s,
                           gpu_up_qs, gpu_up_d, d_grp_slot, d_grp_toks, d_grp_pairs, d_grp_cnt,
                           reinterpret_cast<const int4*>(x_q), x_d, n_groups, latent, exp_ff, clamp_scale, sc.moe_hid);
    } else if (max_c <= 4) {
        hipLaunchKernelGGL((k_iq2xxs_up_soa_grouped_c<4>), dim3((exp_ff + 15) / 16, n_groups), dim3(256), 0, s,
                           gpu_up_qs, gpu_up_d, d_grp_slot, d_grp_toks, d_grp_pairs, d_grp_cnt,
                           reinterpret_cast<const int4*>(x_q), x_d, n_groups, latent, exp_ff, clamp_scale, sc.moe_hid);
    } else {
        hipLaunchKernelGGL((k_iq2xxs_up_soa_grouped_c<8>), dim3((exp_ff + 15) / 16, n_groups), dim3(256), 0, s,
                           gpu_up_qs, gpu_up_d, d_grp_slot, d_grp_toks, d_grp_pairs, d_grp_cnt,
                           reinterpret_cast<const int4*>(x_q), x_d, n_groups, latent, exp_ff, clamp_scale, sc.moe_hid);
    }
    const int n_hblk = (n_vram_pairs * exp_ff) >> 5;
    hipLaunchKernelGGL(k_quant_f32_to_q8_soa, dim3((n_hblk + 7) / 8), dim3(256), 0, s,
                       sc.moe_hid, sc.moe_q8, sc.moe_d8, n_hblk);
    if (max_c <= 2) {
        hipLaunchKernelGGL((k_iq2xxs_down_soa_grouped_c<2>), dim3((latent + 7) / 8, n_groups), dim3(256), 0, s,
                           gpu_down_qs, gpu_down_d, d_grp_slot, d_grp_toks, d_grp_pairs, d_grp_w, d_grp_cnt,
                           reinterpret_cast<const int4*>(sc.moe_q8), sc.moe_d8, n_groups, latent, exp_ff, out_sum);
    } else if (max_c <= 4) {
        hipLaunchKernelGGL((k_iq2xxs_down_soa_grouped_c<4>), dim3((latent + 7) / 8, n_groups), dim3(256), 0, s,
                           gpu_down_qs, gpu_down_d, d_grp_slot, d_grp_toks, d_grp_pairs, d_grp_w, d_grp_cnt,
                           reinterpret_cast<const int4*>(sc.moe_q8), sc.moe_d8, n_groups, latent, exp_ff, out_sum);
    } else {
        hipLaunchKernelGGL((k_iq2xxs_down_soa_grouped_c<8>), dim3((latent + 7) / 8, n_groups), dim3(256), 0, s,
                           gpu_down_qs, gpu_down_d, d_grp_slot, d_grp_toks, d_grp_pairs, d_grp_w, d_grp_cnt,
                           reinterpret_cast<const int4*>(sc.moe_q8), sc.moe_d8, n_groups, latent, exp_ff, out_sum);
    }
}

// 1 warp per 256-val IQ2_XXS block -> 8 signed int8 weights/lane written as coalesced uint4 (8 BF16 values)
__global__ void k_dequant_iq2xxs_soa_to_bf16(const uint2* __restrict__ qs, const uint16_t* __restrict__ d_arr,
                                             uint16_t* __restrict__ dst, int n_blocks) {
    __shared__ uint2 s_grid[256];
    const uint2* g_src = reinterpret_cast<const uint2*>(iq2xxs_grid);
    s_grid[threadIdx.x] = g_src[threadIdx.x];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp_id;
    if (b >= n_blocks) return;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint2 aux = qs[(size_t) b * 8 + ib32];
    const float dls = __half2float(*reinterpret_cast<const __half*>(&d_arr[b])) * 0.125f *
                      (float) ((aux.y >> 27) | 1u);
    const uint2 gp = s_grid[(aux.x >> (8 * l)) & 0xFFu];
    const uint2 sg = iq2xxs_signed_pair(gp.x, gp.y, aux.y >> (7 * l));
    const int8_t* w = reinterpret_cast<const int8_t*>(&sg);
    uint4 out_v;
    uint16_t* o = reinterpret_cast<uint16_t*>(&out_v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = f32_bf16(dls * (float) w[j]);
    *reinterpret_cast<uint4*>(dst + (size_t) b * 256 + ib32 * 32 + l * 8) = out_v;
}

__global__ void k_gather_bf16(const uint16_t* __restrict__ src, const int32_t* __restrict__ tok_idx,
                              uint16_t* __restrict__ dst, int C, int L) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * L) return;
    const int c = i / L;
    const int k = i - c * L;
    dst[i] = src[(size_t) tok_idx[c] * L + k];
}

__global__ void k_clamped_relu2_bf16_inplace(uint16_t* __restrict__ x, int n, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = f32_bf16(clamped_relu2_f(bf16_f32(x[i]), scale));
}

// Vectorized 8x BF16 clamped ReLU^2 with bit-exact negative/zero sign-bit short-circuit (~84% skipped!).
__global__ void k_clamped_relu2_bf16_inplace_vec8(uint16_t* __restrict__ x, int n8, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint4 v = reinterpret_cast<uint4*>(x)[i];
    uint16_t* h = reinterpret_cast<uint16_t*>(&v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t raw = h[j];
        if ((raw & 0x7FFFu) > 0x7F80u) {
            continue;  // preserve NaN identically to scalar clamped_relu2_f
        }
        if ((raw & 0x8000u) || (raw & 0x7FFFu) == 0u) {
            h[j] = 0u;
        } else {
            h[j] = f32_bf16(clamped_relu2_f(bf16_f32(raw), scale));
        }
    }
    reinterpret_cast<uint4*>(x)[i] = v;
}

__global__ void k_scatter_add_bf16_to_f32(const uint16_t* __restrict__ y, const int32_t* __restrict__ tok_idx,
                                          const float* __restrict__ wt, float* __restrict__ out_sum, int C, int L) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * L) return;
    const int c = i / L;
    const int k = i - c * L;
    atomicAdd(&out_sum[(size_t) tok_idx[c] * L + k], wt[c] * bf16_f32(y[i]));
}

// 3D-grid strided gather/scatter for hipblasGemmStridedBatchedEx (zero integer division, zero padding corruption).
__global__ void k_gather_bf16_strided(const uint16_t* __restrict__ src, const int32_t* __restrict__ tok_flat,
                                      const int32_t* __restrict__ b_off, const int32_t* __restrict__ b_cnt,
                                      uint16_t* __restrict__ dst, int max_cc, int L) {
    const int k = blockIdx.x * 256 + threadIdx.x;
    if (k >= L) return;
    const int j = blockIdx.y;
    const int b = blockIdx.z;
    const int cnt = b_cnt[b];
    uint16_t* d = dst + ((size_t) b * max_cc + j) * L;
    if (j < cnt) d[k] = src[(size_t) tok_flat[b_off[b] + j] * L + k];
    else d[k] = 0;
}

__global__ void k_gather_bf16_strided_vec8(const uint16_t* __restrict__ src, const int32_t* __restrict__ tok_flat,
                                           const int32_t* __restrict__ b_off, const int32_t* __restrict__ b_cnt,
                                           uint16_t* __restrict__ dst, int max_cc, int L8) {
    const int k8 = blockIdx.x * 128 + threadIdx.x;
    if (k8 >= L8) return;
    const int j = blockIdx.y;
    const int b = blockIdx.z;
    const int cnt = b_cnt[b];
    uint4* d8 = reinterpret_cast<uint4*>(dst) + ((size_t) b * max_cc + j) * L8;
    if (j < cnt) {
        const uint4* s8 = reinterpret_cast<const uint4*>(src) + (size_t) tok_flat[b_off[b] + j] * L8;
        d8[k8] = s8[k8];
    } else {
        d8[k8] = make_uint4(0u, 0u, 0u, 0u);
    }
}

__global__ void k_scatter_add_bf16_strided(const uint16_t* __restrict__ y, const int32_t* __restrict__ tok_flat,
                                           const float* __restrict__ wt_flat, const int32_t* __restrict__ b_off,
                                           const int32_t* __restrict__ b_cnt, float* __restrict__ out_sum,
                                           int max_cc, int L) {
    const int k = blockIdx.x * 256 + threadIdx.x;
    const int j = blockIdx.y;
    const int b = blockIdx.z;
    if (k >= L || j >= b_cnt[b]) return;
    const int p = b_off[b] + j;
    atomicAdd(&out_sum[(size_t) tok_flat[p] * L + k], wt_flat[p] * bf16_f32(y[((size_t) b * max_cc + j) * L + k]));
}

__global__ void k_scatter_add_bf16_strided_vec8(const uint16_t* __restrict__ y, const int32_t* __restrict__ tok_flat,
                                                const float* __restrict__ wt_flat, const int32_t* __restrict__ b_off,
                                                const int32_t* __restrict__ b_cnt, float* __restrict__ out_sum,
                                                int max_cc, int L8) {
    const int k8 = blockIdx.x * 128 + threadIdx.x;
    const int j = blockIdx.y;
    const int b = blockIdx.z;
    if (k8 >= L8 || j >= b_cnt[b]) return;
    const int p = b_off[b] + j;
    const float w = wt_flat[p];
    const uint4 yv = reinterpret_cast<const uint4*>(y)[((size_t) b * max_cc + j) * L8 + k8];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&yv);
    float* dst = out_sum + ((size_t) tok_flat[p] * L8 + k8) * 8;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float v = bf16_f32(h[t]);
        if (v != 0.0f) atomicAdd(&dst[t], w * v);
    }
}

__global__ void k_dequant_iq2xxs_soa_batch_to_bf16(const uint2* __restrict__ qs_all,
                                                   const uint16_t* __restrict__ d_all,
                                                   const int32_t* __restrict__ slots,
                                                   uint16_t* __restrict__ dst_all,
                                                   int n_blocks) {
    __shared__ uint2 s_grid[256];
    const uint2* g_src = reinterpret_cast<const uint2*>(iq2xxs_grid);
    s_grid[threadIdx.x] = g_src[threadIdx.x];
    __syncthreads();

    const int bi = blockIdx.y;
    const int slot = slots[bi];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp_id;
    if (b >= n_blocks) return;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint2* qs = qs_all + (size_t) slot * n_blocks * 8;
    const uint16_t* d_arr = d_all + (size_t) slot * n_blocks;
    uint16_t* dst = dst_all + (size_t) bi * n_blocks * 256;
    const uint2 aux = qs[(size_t) b * 8 + ib32];
    const float dls = __half2float(*reinterpret_cast<const __half*>(&d_arr[b])) * 0.125f *
                      (float) ((aux.y >> 27) | 1u);
    const uint2 gp = s_grid[(aux.x >> (8 * l)) & 0xFFu];
    const uint2 sg = iq2xxs_signed_pair(gp.x, gp.y, aux.y >> (7 * l));
    const int8_t* w = reinterpret_cast<const int8_t*>(&sg);
    uint4 out_v;
    uint16_t* o = reinterpret_cast<uint16_t*>(&out_v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = f32_bf16(dls * (float) w[j]);
    *reinterpret_cast<uint4*>(dst + (size_t) b * 256 + ib32 * 32 + l * 8) = out_v;
}

void launch_iq2xxs_moe_vram_soa_wmma(hipStream_t s, hipblasHandle_t blas, GpuScratch& sc,
                                     const uint2* gpu_up_qs, const uint16_t* gpu_up_d,
                                     const uint2* gpu_down_qs, const uint16_t* gpu_down_d,
                                     const int32_t* h_slot, const int32_t* h_off, const int32_t* h_cnt, int n_exps,
                                     const int32_t* d_slot_flat,
                                     const int32_t* d_tok_flat, const float* d_w_flat,
                                     const float* x_latent, int T, int latent, int exp_ff, float clamp_scale,
                                     float* out_sum,
                                     const int32_t* d_off_flat, const int32_t* d_cnt_flat,
                                     bool strided_batched) {
    (void) hipMemsetAsync(out_sum, 0, (size_t) T * latent * sizeof(float), s);
    if (!gpu_up_qs || !gpu_down_qs || n_exps <= 0) return;

    const size_t n_blk_up = (size_t) exp_ff * (size_t) (latent >> 8);
    const size_t n_blk_dn = (size_t) latent * (size_t) (exp_ff >> 8);
    const size_t w_elems = std::max(n_blk_up, n_blk_dn) * 256;
    const size_t w_bytes = w_elems * sizeof(uint16_t);
    auto a256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };

    const size_t x_all_bytes = a256((size_t) T * latent * sizeof(uint16_t));
    // Reserve room for batch activation buffers (up to MAX_BATCH_TOK tokens) and fill remaining
    // sc.q8_deq with up to MAX_B dequantized experts (0 extra VRAM, ~14x fewer kernel launches!).
    constexpr int MAX_BATCH_TOK = 2048;
    constexpr int MAX_B = 10;
    const size_t act_per_tok = (size_t) (latent * 2 + exp_ff) * sizeof(uint16_t);
    const size_t max_b_cap = (sc.q8_deq_bytes > x_all_bytes + a256(act_per_tok * 128) + 1024)
        ? (sc.q8_deq_bytes - x_all_bytes - a256(act_per_tok * 128) - 1024) / a256(w_bytes)
        : 1;
    const bool use_batch = (d_slot_flat != nullptr && max_b_cap >= 2 &&
                            std::getenv("ALMOND_MISTRAL_NO_BATCH_WMMA") == nullptr);
    const int batch_b = use_batch ? (int) std::min<size_t>(MAX_B, max_b_cap) : 1;
    const size_t rem_bytes = sc.q8_deq_bytes - x_all_bytes - a256((size_t) batch_b * w_bytes) - 1024;
    const int max_batch_tok = use_batch
        ? (int) std::min<size_t>(MAX_BATCH_TOK, std::max<size_t>(128, rem_bytes / act_per_tok))
        : 128;

    uint8_t* base = reinterpret_cast<uint8_t*>(sc.q8_deq);
    uint16_t* w_bf16 = reinterpret_cast<uint16_t*>(base);
    size_t cur = a256((size_t) batch_b * w_bytes);
    uint16_t* x_all = reinterpret_cast<uint16_t*>(base + cur);
    cur += x_all_bytes;
    uint16_t* x_g = reinterpret_cast<uint16_t*>(base + cur);
    cur += a256((size_t) max_batch_tok * latent * sizeof(uint16_t));
    uint16_t* h_bf = reinterpret_cast<uint16_t*>(base + cur);
    cur += a256((size_t) max_batch_tok * exp_ff * sizeof(uint16_t));
    uint16_t* y_bf = reinterpret_cast<uint16_t*>(base + cur);

    const int nx = T * latent;
    emit_f32_to_bf16(s, x_latent, x_all, nx);
    const float alpha = 1.0f, beta = 0.0f;
    hipblasSetStream(blas, s);

    if (use_batch) {
        const bool use_strided = strided_batched && d_off_flat && d_cnt_flat;
        int i = 0;
        while (i < n_exps) {
            const int i0 = i;
            const int off0 = h_off[i0];
            int total_cc = 0;
            int max_cc = 0;
            while (i < n_exps && (i - i0) < batch_b) {
                const int cc = h_cnt[i];
                if (cc <= 0) { ++i; continue; }
                const int new_nb = (i - i0) + 1;
                const int new_max_cc = std::max(max_cc, cc);
                const int need = use_strided ? (new_nb * new_max_cc) : (total_cc + cc);
                if (i > i0 && need > max_batch_tok) break;
                if (h_off[i] != off0 + total_cc) break;
                total_cc += cc;
                max_cc = new_max_cc;
                ++i;
            }
            const int nb = i - i0;
            if (total_cc <= 0 || nb <= 0) continue;
            if (total_cc > max_batch_tok && nb == 1) {
                // Single expert exceeds max_batch_tok: slice it into max_batch_tok chunks
                const int slot = h_slot[i0];
                hipLaunchKernelGGL(k_dequant_iq2xxs_soa_to_bf16, dim3((n_blk_up + 7) / 8), dim3(256), 0, s,
                                   gpu_up_qs + (size_t) slot * n_blk_up * 8, gpu_up_d + (size_t) slot * n_blk_up,
                                   w_bf16, (int) n_blk_up);
                for (int c0 = 0; c0 < total_cc; c0 += max_batch_tok) {
                    const int cc = std::min(max_batch_tok, total_cc - c0);
                    hipLaunchKernelGGL(k_gather_bf16, dim3((cc * latent + 255) / 256), dim3(256), 0, s,
                                       x_all, d_tok_flat + off0 + c0, x_g, cc, latent);
                    hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, exp_ff, cc, latent, &alpha,
                                  w_bf16, HIP_R_16BF, latent, x_g, HIP_R_16BF, latent,
                                  &beta, h_bf, HIP_R_16BF, exp_ff, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                    hipLaunchKernelGGL(k_clamped_relu2_bf16_inplace, dim3((cc * exp_ff + 255) / 256), dim3(256), 0, s,
                                       h_bf, cc * exp_ff, clamp_scale);
                    hipLaunchKernelGGL(k_dequant_iq2xxs_soa_to_bf16, dim3((n_blk_dn + 7) / 8), dim3(256), 0, s,
                                       gpu_down_qs + (size_t) slot * n_blk_dn * 8, gpu_down_d + (size_t) slot * n_blk_dn,
                                       w_bf16 + w_elems, (int) n_blk_dn);
                    hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, latent, cc, exp_ff, &alpha,
                                  w_bf16 + w_elems, HIP_R_16BF, exp_ff, h_bf, HIP_R_16BF, exp_ff,
                                  &beta, y_bf, HIP_R_16BF, latent, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                    hipLaunchKernelGGL(k_scatter_add_bf16_to_f32, dim3((cc * latent + 255) / 256), dim3(256), 0, s,
                                       y_bf, d_tok_flat + off0 + c0, d_w_flat + off0 + c0, out_sum, cc, latent);
                }
                continue;
            }
            if (use_strided && nb > 1 && (size_t) nb * max_cc <= (size_t) max_batch_tok) {
                const int pad_cc = nb * max_cc;
                const int n_xf_pad = pad_cc * exp_ff;
                const bool vp = use_vec_prefill() && ((latent & 7) == 0);
                if (vp) {
                    const int L8 = latent >> 3;
                    hipLaunchKernelGGL(k_gather_bf16_strided_vec8, dim3((L8 + 127) / 128, max_cc, nb), dim3(128), 0, s,
                                       x_all, d_tok_flat, d_off_flat + i0, d_cnt_flat + i0, x_g, max_cc, L8);
                } else {
                    hipLaunchKernelGGL(k_gather_bf16_strided, dim3((latent + 255) / 256, max_cc, nb), dim3(256), 0, s,
                                       x_all, d_tok_flat, d_off_flat + i0, d_cnt_flat + i0, x_g, max_cc, latent);
                }
                hipLaunchKernelGGL(k_dequant_iq2xxs_soa_batch_to_bf16, dim3((n_blk_up + 7) / 8, nb), dim3(256), 0, s,
                                   gpu_up_qs, gpu_up_d, d_slot_flat + i0, w_bf16, (int) n_blk_up);
                hipblasGemmStridedBatchedEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, exp_ff, max_cc, latent, &alpha,
                                            w_bf16, HIP_R_16BF, latent, (long long) (n_blk_up * 256),
                                            x_g, HIP_R_16BF, latent, (long long) ((size_t) max_cc * latent),
                                            &beta, h_bf, HIP_R_16BF, exp_ff, (long long) ((size_t) max_cc * exp_ff),
                                            nb, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                if (use_vec_prefill() && ((n_xf_pad & 7) == 0)) {
                    const int n8 = n_xf_pad >> 3;
                    hipLaunchKernelGGL(k_clamped_relu2_bf16_inplace_vec8, dim3((n8 + 255) / 256), dim3(256), 0, s,
                                       h_bf, n8, clamp_scale);
                } else {
                    hipLaunchKernelGGL(k_clamped_relu2_bf16_inplace, dim3((n_xf_pad + 255) / 256), dim3(256), 0, s,
                                       h_bf, n_xf_pad, clamp_scale);
                }
                hipLaunchKernelGGL(k_dequant_iq2xxs_soa_batch_to_bf16, dim3((n_blk_dn + 7) / 8, nb), dim3(256), 0, s,
                                   gpu_down_qs, gpu_down_d, d_slot_flat + i0, w_bf16, (int) n_blk_dn);
                hipblasGemmStridedBatchedEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, latent, max_cc, exp_ff, &alpha,
                                            w_bf16, HIP_R_16BF, exp_ff, (long long) (n_blk_dn * 256),
                                            h_bf, HIP_R_16BF, exp_ff, (long long) ((size_t) max_cc * exp_ff),
                                            &beta, y_bf, HIP_R_16BF, latent, (long long) ((size_t) max_cc * latent),
                                            nb, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                if (vp) {
                    const int L8 = latent >> 3;
                    hipLaunchKernelGGL(k_scatter_add_bf16_strided_vec8, dim3((L8 + 127) / 128, max_cc, nb), dim3(128), 0, s,
                                       y_bf, d_tok_flat, d_w_flat, d_off_flat + i0, d_cnt_flat + i0, out_sum, max_cc, L8);
                } else {
                    hipLaunchKernelGGL(k_scatter_add_bf16_strided, dim3((latent + 255) / 256, max_cc, nb), dim3(256), 0, s,
                                       y_bf, d_tok_flat, d_w_flat, d_off_flat + i0, d_cnt_flat + i0, out_sum, max_cc, latent);
                }
                continue;
            }
            const int n_xl = total_cc * latent;
            const int n_xf = total_cc * exp_ff;
            hipLaunchKernelGGL(k_gather_bf16, dim3((n_xl + 255) / 256), dim3(256), 0, s,
                               x_all, d_tok_flat + off0, x_g, total_cc, latent);
            hipLaunchKernelGGL(k_dequant_iq2xxs_soa_batch_to_bf16, dim3((n_blk_up + 7) / 8, nb), dim3(256), 0, s,
                               gpu_up_qs, gpu_up_d, d_slot_flat + i0, w_bf16, (int) n_blk_up);
            int cur_c = 0;
            for (int b = 0; b < nb; ++b) {
                const int cc = h_cnt[i0 + b];
                if (cc <= 0) continue;
                hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, exp_ff, cc, latent, &alpha,
                              w_bf16 + (size_t) b * n_blk_up * 256, HIP_R_16BF, latent,
                              x_g + (size_t) cur_c * latent, HIP_R_16BF, latent,
                              &beta, h_bf + (size_t) cur_c * exp_ff, HIP_R_16BF, exp_ff,
                              HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                cur_c += cc;
            }
            if (use_vec_prefill() && ((n_xf & 7) == 0)) {
                const int n8 = n_xf >> 3;
                hipLaunchKernelGGL(k_clamped_relu2_bf16_inplace_vec8, dim3((n8 + 255) / 256), dim3(256), 0, s,
                                   h_bf, n8, clamp_scale);
            } else {
                hipLaunchKernelGGL(k_clamped_relu2_bf16_inplace, dim3((n_xf + 255) / 256), dim3(256), 0, s,
                                   h_bf, n_xf, clamp_scale);
            }
            hipLaunchKernelGGL(k_dequant_iq2xxs_soa_batch_to_bf16, dim3((n_blk_dn + 7) / 8, nb), dim3(256), 0, s,
                               gpu_down_qs, gpu_down_d, d_slot_flat + i0, w_bf16, (int) n_blk_dn);
            cur_c = 0;
            for (int b = 0; b < nb; ++b) {
                const int cc = h_cnt[i0 + b];
                if (cc <= 0) continue;
                hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, latent, cc, exp_ff, &alpha,
                              w_bf16 + (size_t) b * n_blk_dn * 256, HIP_R_16BF, exp_ff,
                              h_bf + (size_t) cur_c * exp_ff, HIP_R_16BF, exp_ff,
                              &beta, y_bf + (size_t) cur_c * latent, HIP_R_16BF, latent,
                              HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                cur_c += cc;
            }
            hipLaunchKernelGGL(k_scatter_add_bf16_to_f32, dim3((n_xl + 255) / 256), dim3(256), 0, s,
                               y_bf, d_tok_flat + off0, d_w_flat + off0, out_sum, total_cc, latent);
        }
        return;
    }

    for (int i = 0; i < n_exps; ++i) {
        const int slot = h_slot[i];
        const int off = h_off[i];
        const int cnt_all = h_cnt[i];
        if (cnt_all <= 0) continue;
        for (int c0 = 0; c0 < cnt_all; c0 += 128) {
            const int cc = std::min(128, cnt_all - c0);
            const int32_t* t_ptr = d_tok_flat + off + c0;
            const float* w_ptr = d_w_flat + off + c0;
            const int n_xl = cc * latent;
            const int n_xf = cc * exp_ff;

            hipLaunchKernelGGL(k_gather_bf16, dim3((n_xl + 255) / 256), dim3(256), 0, s, x_all, t_ptr, x_g, cc, latent);
            hipLaunchKernelGGL(k_dequant_iq2xxs_soa_to_bf16, dim3((n_blk_up + 7) / 8), dim3(256), 0, s,
                               gpu_up_qs + (size_t) slot * n_blk_up * 8, gpu_up_d + (size_t) slot * n_blk_up,
                               w_bf16, (int) n_blk_up);
            hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, exp_ff, cc, latent, &alpha,
                          w_bf16, HIP_R_16BF, latent,
                          x_g, HIP_R_16BF, latent,
                          &beta, h_bf, HIP_R_16BF, exp_ff,
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            hipLaunchKernelGGL(k_clamped_relu2_bf16_inplace, dim3((n_xf + 255) / 256), dim3(256), 0, s,
                               h_bf, n_xf, clamp_scale);
            hipLaunchKernelGGL(k_dequant_iq2xxs_soa_to_bf16, dim3((n_blk_dn + 7) / 8), dim3(256), 0, s,
                               gpu_down_qs + (size_t) slot * n_blk_dn * 8, gpu_down_d + (size_t) slot * n_blk_dn,
                               w_bf16, (int) n_blk_dn);
            hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, latent, cc, exp_ff, &alpha,
                          w_bf16, HIP_R_16BF, exp_ff,
                          h_bf, HIP_R_16BF, exp_ff,
                          &beta, y_bf, HIP_R_16BF, latent,
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            hipLaunchKernelGGL(k_scatter_add_bf16_to_f32, dim3((n_xl + 255) / 256), dim3(256), 0, s,
                               y_bf, t_ptr, w_ptr, out_sum, cc, latent);
        }
    }
}

// Direct AoS (66-byte GGUF block) IQ2_XXS -> BF16 GPU dequantizer (bit-exact with k_dequant_iq2xxs_soa_to_bf16).
// Allows streaming raw CPU experts over PCIe with ZERO host AoS->SoA repacking!
__global__ void k_dequant_iq2xxs_aos_to_bf16(const uint8_t* __restrict__ aos, uint16_t* __restrict__ dst,
                                             int n_blocks) {
    __shared__ uint2 s_grid[256];
    const uint2* g_src = reinterpret_cast<const uint2*>(iq2xxs_grid);
    s_grid[threadIdx.x] = g_src[threadIdx.x];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp_id;
    if (b >= n_blocks) return;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* blk = aos + (size_t) b * 66u;
    const uint16_t dh = *reinterpret_cast<const uint16_t*>(blk);
    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + ib32 * 8);
    const uint32_t a0 = (uint32_t) q16[0] | ((uint32_t) q16[1] << 16);
    const uint32_t a1 = (uint32_t) q16[2] | ((uint32_t) q16[3] << 16);
    const float dls = __half2float(*reinterpret_cast<const __half*>(&dh)) * 0.125f *
                      (float) ((a1 >> 27) | 1u);
    const uint2 gp = s_grid[(a0 >> (8 * l)) & 0xFFu];
    const uint2 sg = iq2xxs_signed_pair(gp.x, gp.y, a1 >> (7 * l));
    const int8_t* w = reinterpret_cast<const int8_t*>(&sg);
    uint4 out_v;
    uint16_t* o = reinterpret_cast<uint16_t*>(&out_v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = f32_bf16(dls * (float) w[j]);
    *reinterpret_cast<uint4*>(dst + (size_t) b * 256 + ib32 * 32 + l * 8) = out_v;
}

void launch_iq2xxs_moe_streamed_wmma(hipStream_t s, hipStream_t copy_s, hipblasHandle_t blas, GpuScratch& sc,
                                     const uint8_t* host_up_exps, const uint8_t* host_down_exps,
                                     uint8_t* h_pin[2], hipEvent_t ev_start,
                                     hipEvent_t ev_h2d[2], hipEvent_t ev_deq[2], bool h2d_used[2],
                                     const int32_t* h_exp, const int32_t* h_off, const int32_t* h_cnt, int n_exps,
                                     const int32_t* d_tok_flat, const float* d_w_flat,
                                     const float* x_latent, int T, int latent, int exp_ff, float clamp_scale,
                                     float* out_sum) {
    if (!host_up_exps || !host_down_exps || n_exps <= 0) return;

    const size_t n_blk_up = (size_t) exp_ff * (size_t) (latent >> 8);
    const size_t n_blk_dn = (size_t) latent * (size_t) (exp_ff >> 8);
    const size_t aos_up_bytes = n_blk_up * 66u;
    const size_t aos_dn_bytes = n_blk_dn * 66u;
    const size_t one_aos_bytes = aos_up_bytes + aos_dn_bytes;
    auto a256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };

    const size_t aos_stride = a256(one_aos_bytes);
    const size_t w_elems = std::max(n_blk_up, n_blk_dn) * 256;
    const size_t w_bytes = a256(w_elems * sizeof(uint16_t));
    const size_t x_all_bytes = a256((size_t) T * latent * sizeof(uint16_t));
    const size_t act_per_tok = (size_t) (latent * 2 + exp_ff) * sizeof(uint16_t);
    const size_t fixed_bytes = 2 * aos_stride + w_bytes + x_all_bytes + 1024;
    if (sc.q8_deq_bytes <= fixed_bytes + a256(act_per_tok * 64)) return;

    const size_t rem_bytes = sc.q8_deq_bytes - fixed_bytes;
    const int max_tok = (int) std::min<size_t>(2048, std::max<size_t>(64, rem_bytes / act_per_tok));

    uint8_t* base = reinterpret_cast<uint8_t*>(sc.q8_deq);
    uint8_t* d_aos[2] = {base, base + aos_stride};
    size_t cur = 2 * aos_stride;
    uint16_t* w_bf16 = reinterpret_cast<uint16_t*>(base + cur);
    cur += w_bytes;
    uint16_t* x_all = reinterpret_cast<uint16_t*>(base + cur);
    cur += x_all_bytes;
    uint16_t* x_g = reinterpret_cast<uint16_t*>(base + cur);
    cur += a256((size_t) max_tok * latent * sizeof(uint16_t));
    uint16_t* h_bf = reinterpret_cast<uint16_t*>(base + cur);
    cur += a256((size_t) max_tok * exp_ff * sizeof(uint16_t));
    uint16_t* y_bf = reinterpret_cast<uint16_t*>(base + cur);

    // Ensure any prior VRAM WMMA work using sc.q8_deq completes on `s` before `copy_s` writes d_aos[0/1].
    emit_f32_to_bf16(s, x_latent, x_all, T * latent);
    (void) hipEventRecord(ev_start, s);
    (void) hipStreamWaitEvent(copy_s, ev_start, 0);

    const float alpha = 1.0f, beta = 0.0f;
    hipblasSetStream(blas, s);
    const bool vp = use_vec_prefill();
    bool deq_used[2] = {false, false};

    for (int i = 0; i < n_exps; ++i) {
        const int cc_all = h_cnt[i];
        if (cc_all <= 0) continue;
        const int exp = h_exp[i];
        const int off = h_off[i];
        const int p = i & 1;

        // Wait only until copy_s finished reading h_pin[p] (never stalls on GPU compute)
        if (h2d_used[p]) (void) hipEventSynchronize(ev_h2d[p]);
        std::memcpy(h_pin[p], host_up_exps + (size_t) exp * aos_up_bytes, aos_up_bytes);
        std::memcpy(h_pin[p] + aos_up_bytes, host_down_exps + (size_t) exp * aos_dn_bytes, aos_dn_bytes);

        // GPU-side wait on copy_s until `s` finished dequanting d_aos[p] from i - 2
        if (deq_used[p]) (void) hipStreamWaitEvent(copy_s, ev_deq[p], 0);
        (void) hipMemcpyAsync(d_aos[p], h_pin[p], one_aos_bytes, hipMemcpyHostToDevice, copy_s);
        (void) hipEventRecord(ev_h2d[p], copy_s);
        h2d_used[p] = true;

        (void) hipStreamWaitEvent(s, ev_h2d[p], 0);
        if (cc_all <= max_tok) {
            const int n_xl = cc_all * latent;
            const int n_xf = cc_all * exp_ff;
            hipLaunchKernelGGL(k_dequant_iq2xxs_aos_to_bf16, dim3((n_blk_up + 7) / 8), dim3(256), 0, s,
                               d_aos[p], w_bf16, (int) n_blk_up);
            hipLaunchKernelGGL(k_gather_bf16, dim3((n_xl + 255) / 256), dim3(256), 0, s,
                               x_all, d_tok_flat + off, x_g, cc_all, latent);
            hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, exp_ff, cc_all, latent, &alpha,
                          w_bf16, HIP_R_16BF, latent, x_g, HIP_R_16BF, latent,
                          &beta, h_bf, HIP_R_16BF, exp_ff, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            if (vp && ((n_xf & 7) == 0)) {
                const int n8 = n_xf >> 3;
                hipLaunchKernelGGL(k_clamped_relu2_bf16_inplace_vec8, dim3((n8 + 255) / 256), dim3(256), 0, s,
                                   h_bf, n8, clamp_scale);
            } else {
                hipLaunchKernelGGL(k_clamped_relu2_bf16_inplace, dim3((n_xf + 255) / 256), dim3(256), 0, s,
                                   h_bf, n_xf, clamp_scale);
            }
            hipLaunchKernelGGL(k_dequant_iq2xxs_aos_to_bf16, dim3((n_blk_dn + 7) / 8), dim3(256), 0, s,
                               d_aos[p] + aos_up_bytes, w_bf16, (int) n_blk_dn);
            // Release d_aos[p] as soon as down dequant completes (before down GEMM + scatter!)
            (void) hipEventRecord(ev_deq[p], s);
            deq_used[p] = true;
            hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, latent, cc_all, exp_ff, &alpha,
                          w_bf16, HIP_R_16BF, exp_ff, h_bf, HIP_R_16BF, exp_ff,
                          &beta, y_bf, HIP_R_16BF, latent, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            hipLaunchKernelGGL(k_scatter_add_bf16_to_f32, dim3((n_xl + 255) / 256), dim3(256), 0, s,
                               y_bf, d_tok_flat + off, d_w_flat + off, out_sum, cc_all, latent);
        } else {
            for (int c0 = 0; c0 < cc_all; c0 += max_tok) {
                const int cc = std::min(max_tok, cc_all - c0);
                const int n_xl = cc * latent;
                const int n_xf = cc * exp_ff;
                hipLaunchKernelGGL(k_dequant_iq2xxs_aos_to_bf16, dim3((n_blk_up + 7) / 8), dim3(256), 0, s,
                                   d_aos[p], w_bf16, (int) n_blk_up);
                hipLaunchKernelGGL(k_gather_bf16, dim3((n_xl + 255) / 256), dim3(256), 0, s,
                                   x_all, d_tok_flat + off + c0, x_g, cc, latent);
                hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, exp_ff, cc, latent, &alpha,
                              w_bf16, HIP_R_16BF, latent, x_g, HIP_R_16BF, latent,
                              &beta, h_bf, HIP_R_16BF, exp_ff, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                if (vp && ((n_xf & 7) == 0)) {
                    const int n8 = n_xf >> 3;
                    hipLaunchKernelGGL(k_clamped_relu2_bf16_inplace_vec8, dim3((n8 + 255) / 256), dim3(256), 0, s,
                                       h_bf, n8, clamp_scale);
                } else {
                    hipLaunchKernelGGL(k_clamped_relu2_bf16_inplace, dim3((n_xf + 255) / 256), dim3(256), 0, s,
                                       h_bf, n_xf, clamp_scale);
                }
                hipLaunchKernelGGL(k_dequant_iq2xxs_aos_to_bf16, dim3((n_blk_dn + 7) / 8), dim3(256), 0, s,
                                   d_aos[p] + aos_up_bytes, w_bf16, (int) n_blk_dn);
                hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, latent, cc, exp_ff, &alpha,
                              w_bf16, HIP_R_16BF, exp_ff, h_bf, HIP_R_16BF, exp_ff,
                              &beta, y_bf, HIP_R_16BF, latent, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                hipLaunchKernelGGL(k_scatter_add_bf16_to_f32, dim3((n_xl + 255) / 256), dim3(256), 0, s,
                                   y_bf, d_tok_flat + off + c0, d_w_flat + off + c0, out_sum, cc, latent);
            }
            (void) hipEventRecord(ev_deq[p], s);
            deq_used[p] = true;
        }
    }
}

// Fast batched MXFP4 SoA -> BF16 dequantization (4 lanes per 32-elem block, E2M1 exact in BF16!).
// Block: 256 (64 blocks/CTA), Grid: (ceil(n_blocks / 64), nb_experts).
__global__ void k_dequant_mxfp4_soa_batch_to_bf16(const uint4* __restrict__ qs_all,
                                                  const uint8_t* __restrict__ e_all,
                                                  const int32_t* __restrict__ slots,
                                                  uint16_t* __restrict__ dst_all,
                                                  int n_blocks) {
    const int bi = blockIdx.y;
    const int slot = slots[bi];
    const int tid = blockIdx.x * 256 + threadIdx.x;
    const int b = tid >> 2;
    if (b >= n_blocks) return;
    const int sub = tid & 3;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(qs_all + (size_t) slot * n_blocks);
    const uint8_t e = e_all[(size_t) slot * n_blocks + b];
    float l0, l1, l2, l3, h0, h1, h2, h3;
    decode_mxfp4_valu(w32[(size_t) b * 4 + sub], e, l0, l1, l2, l3, h0, h1, h2, h3);
    uint16_t* dst = dst_all + ((size_t) bi * n_blocks + b) * 32;
    uint2 lo_v, hi_v;
    uint16_t* lo = reinterpret_cast<uint16_t*>(&lo_v);
    uint16_t* hi = reinterpret_cast<uint16_t*>(&hi_v);
    lo[0] = f32_bf16(l0); lo[1] = f32_bf16(l1); lo[2] = f32_bf16(l2); lo[3] = f32_bf16(l3);
    hi[0] = f32_bf16(h0); hi[1] = f32_bf16(h1); hi[2] = f32_bf16(h2); hi[3] = f32_bf16(h3);
    *reinterpret_cast<uint2*>(dst + sub * 4) = lo_v;
    *reinterpret_cast<uint2*>(dst + 16 + sub * 4) = hi_v;
}

// Column-major MXFP4 -> BF16 dequantization directly in HIPBLAS_OP_N layout [latent, exp_ff].
// 2D grid avoids integer division/modulo by n_r8 while keeping 100% coalesced uint4 writes.
// Grid: (ceil((latent/8) / 32), ceil(exp_ff / 8), nb_experts), Block: (32, 8)
__global__ void k_dequant_mxfp4_col_batch_to_bf16(const uint4* __restrict__ qs_col_all,
                                                  const uint8_t* __restrict__ e_col_all,
                                                  const int32_t* __restrict__ slots,
                                                  uint16_t* __restrict__ dst_all,
                                                  int latent, int exp_ff) {
    const int bi = blockIdx.z;
    const int slot = slots[bi];
    const int n_r8 = latent >> 3;
    const int r8 = blockIdx.x * 32 + threadIdx.x;
    const int c = blockIdx.y * 8 + threadIdx.y;
    if (r8 >= n_r8 || c >= exp_ff) return;
    const int nb = exp_ff >> 5;
    const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(qs_col_all) + (size_t) slot * exp_ff * n_r8;
    const uint2* e_u2 = reinterpret_cast<const uint2*>(e_col_all) + (size_t) slot * nb * n_r8;
    const uint32_t u = qs_u32[(size_t) c * n_r8 + r8];
    const uint2 eu = e_u2[(size_t) (c >> 5) * n_r8 + r8];
    const uint8_t* eb = reinterpret_cast<const uint8_t*>(&eu);
    uint16_t out[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        out[k] = f32_bf16(mxfp4_scale_nib_e8m0((u >> (4 * k)) & 0x0Fu, eb[k]));
    }
    uint16_t* dst = dst_all + ((size_t) bi * exp_ff + c) * latent + (r8 << 3);
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(out);
}

void launch_mxfp4_moe_vram_soa_wmma(hipStream_t s, hipblasHandle_t blas, GpuScratch& sc,
                                    const uint4* gpu_up_qs, const uint8_t* gpu_up_e,
                                    const uint4* gpu_down_qs, const uint8_t* gpu_down_e,
                                    const int32_t* h_slot, const int32_t* h_off, const int32_t* h_cnt, int n_exps,
                                    const int32_t* d_slot_flat,
                                    const int32_t* d_tok_flat, const float* d_w_flat,
                                    const float* x_latent, int T, int latent, int exp_ff, float clamp_scale,
                                    float* out_sum, bool col_down,
                                    const int32_t* d_off_flat, const int32_t* d_cnt_flat,
                                    bool strided_batched) {
    (void) hipMemsetAsync(out_sum, 0, (size_t) T * latent * sizeof(float), s);
    if (!gpu_up_qs || !gpu_down_qs || !d_slot_flat || n_exps <= 0) return;

    const size_t n_blk_up = (size_t) exp_ff * (size_t) (latent >> 5);
    const size_t n_blk_dn = (size_t) latent * (size_t) (exp_ff >> 5);
    const size_t w_elems = std::max(n_blk_up, n_blk_dn) * 32;
    const size_t w_bytes = w_elems * sizeof(uint16_t);
    auto a256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };

    const size_t x_all_bytes = a256((size_t) T * latent * sizeof(uint16_t));
    constexpr int MAX_BATCH_TOK = 2048;
    constexpr int MAX_B = 16;
    const size_t act_per_tok = (size_t) (latent * 2 + exp_ff) * sizeof(uint16_t);
    const size_t max_b_cap = (sc.q8_deq_bytes > x_all_bytes + a256(act_per_tok * 128) + 1024)
        ? (sc.q8_deq_bytes - x_all_bytes - a256(act_per_tok * 128) - 1024) / a256(w_bytes)
        : 1;
    const int batch_b = (int) std::max<size_t>(1, std::min<size_t>(MAX_B, max_b_cap));
    const size_t rem_bytes = sc.q8_deq_bytes - x_all_bytes - a256((size_t) batch_b * w_bytes) - 1024;
    const int max_batch_tok = (int) std::min<size_t>(MAX_BATCH_TOK, std::max<size_t>(128, rem_bytes / act_per_tok));

    uint8_t* base = reinterpret_cast<uint8_t*>(sc.q8_deq);
    uint16_t* w_bf16 = reinterpret_cast<uint16_t*>(base);
    size_t cur = a256((size_t) batch_b * w_bytes);
    uint16_t* x_all = reinterpret_cast<uint16_t*>(base + cur);
    cur += x_all_bytes;
    uint16_t* x_g = reinterpret_cast<uint16_t*>(base + cur);
    cur += a256((size_t) max_batch_tok * latent * sizeof(uint16_t));
    uint16_t* h_bf = reinterpret_cast<uint16_t*>(base + cur);
    cur += a256((size_t) max_batch_tok * exp_ff * sizeof(uint16_t));
    uint16_t* y_bf = reinterpret_cast<uint16_t*>(base + cur);

    const int nx = T * latent;
    emit_f32_to_bf16(s, x_latent, x_all, nx);
    const float alpha = 1.0f, beta = 0.0f;
    hipblasSetStream(blas, s);

    int i = 0;
    while (i < n_exps) {
        const int i0 = i;
        const int off0 = h_off[i0];
        const bool use_strided = strided_batched && d_off_flat && d_cnt_flat;
        int total_cc = 0;
        int max_cc = 0;
        while (i < n_exps && (i - i0) < batch_b) {
            const int cc = h_cnt[i];
            if (cc <= 0) { ++i; continue; }
            const int new_nb = (i - i0) + 1;
            const int new_max_cc = std::max(max_cc, cc);
            if (i > i0) {
                const int need = use_strided ? (new_nb * new_max_cc) : (total_cc + cc);
                if (need > max_batch_tok) break;
            }
            if (h_off[i] != off0 + total_cc) break;
            total_cc += cc;
            max_cc = new_max_cc;
            ++i;
        }
        const int nb = i - i0;
        if (total_cc <= 0 || nb <= 0) continue;
        if (total_cc > max_batch_tok) {
            hipLaunchKernelGGL(k_dequant_mxfp4_soa_batch_to_bf16, dim3((n_blk_up + 63) / 64, 1), dim3(256), 0, s,
                               gpu_up_qs, gpu_up_e, d_slot_flat + i0, w_bf16, (int) n_blk_up);
            for (int c0 = 0; c0 < total_cc; c0 += max_batch_tok) {
                const int cc = std::min(max_batch_tok, total_cc - c0);
                hipLaunchKernelGGL(k_gather_bf16, dim3((cc * latent + 255) / 256), dim3(256), 0, s,
                                   x_all, d_tok_flat + off0 + c0, x_g, cc, latent);
                hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, exp_ff, cc, latent, &alpha,
                              w_bf16, HIP_R_16BF, latent, x_g, HIP_R_16BF, latent,
                              &beta, h_bf, HIP_R_16BF, exp_ff, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                hipLaunchKernelGGL(k_clamped_relu2_bf16_inplace, dim3((cc * exp_ff + 255) / 256), dim3(256), 0, s,
                                   h_bf, cc * exp_ff, clamp_scale);
                if (col_down && (latent % 8 == 0)) {
                    const int n_r8 = latent >> 3;
                    hipLaunchKernelGGL(k_dequant_mxfp4_col_batch_to_bf16,
                                       dim3((n_r8 + 31) / 32, (exp_ff + 7) / 8, 1), dim3(32, 8), 0, s,
                                       gpu_down_qs, gpu_down_e, d_slot_flat + i0, w_bf16 + w_elems, latent, exp_ff);
                } else {
                    hipLaunchKernelGGL(k_dequant_mxfp4_soa_batch_to_bf16, dim3((n_blk_dn + 63) / 64, 1), dim3(256), 0, s,
                                       gpu_down_qs, gpu_down_e, d_slot_flat + i0, w_bf16 + w_elems, (int) n_blk_dn);
                }
                hipblasGemmEx(blas, col_down ? HIPBLAS_OP_N : HIPBLAS_OP_T, HIPBLAS_OP_N, latent, cc, exp_ff, &alpha,
                              w_bf16 + w_elems, HIP_R_16BF, col_down ? latent : exp_ff, h_bf, HIP_R_16BF, exp_ff,
                              &beta, y_bf, HIP_R_16BF, latent, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                hipLaunchKernelGGL(k_scatter_add_bf16_to_f32, dim3((cc * latent + 255) / 256), dim3(256), 0, s,
                                   y_bf, d_tok_flat + off0 + c0, d_w_flat + off0 + c0, out_sum, cc, latent);
            }
            continue;
        }
        if (use_strided && nb > 1 && (size_t) nb * max_cc <= (size_t) max_batch_tok) {
            const int pad_cc = nb * max_cc;
            const int n_xf_pad = pad_cc * exp_ff;
            const bool vp = use_vec_prefill() && ((latent & 7) == 0);
            if (vp) {
                const int L8 = latent >> 3;
                hipLaunchKernelGGL(k_gather_bf16_strided_vec8, dim3((L8 + 127) / 128, max_cc, nb), dim3(128), 0, s,
                                   x_all, d_tok_flat, d_off_flat + i0, d_cnt_flat + i0, x_g, max_cc, L8);
            } else {
                hipLaunchKernelGGL(k_gather_bf16_strided, dim3((latent + 255) / 256, max_cc, nb), dim3(256), 0, s,
                                   x_all, d_tok_flat, d_off_flat + i0, d_cnt_flat + i0, x_g, max_cc, latent);
            }
            hipLaunchKernelGGL(k_dequant_mxfp4_soa_batch_to_bf16, dim3((n_blk_up + 63) / 64, nb), dim3(256), 0, s,
                               gpu_up_qs, gpu_up_e, d_slot_flat + i0, w_bf16, (int) n_blk_up);
            hipblasGemmStridedBatchedEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, exp_ff, max_cc, latent, &alpha,
                                        w_bf16, HIP_R_16BF, latent, (long long) (n_blk_up * 32),
                                        x_g, HIP_R_16BF, latent, (long long) ((size_t) max_cc * latent),
                                        &beta, h_bf, HIP_R_16BF, exp_ff, (long long) ((size_t) max_cc * exp_ff),
                                        nb, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            if (use_vec_prefill() && ((n_xf_pad & 7) == 0)) {
                const int n8 = n_xf_pad >> 3;
                hipLaunchKernelGGL(k_clamped_relu2_bf16_inplace_vec8, dim3((n8 + 255) / 256), dim3(256), 0, s,
                                   h_bf, n8, clamp_scale);
            } else {
                hipLaunchKernelGGL(k_clamped_relu2_bf16_inplace, dim3((n_xf_pad + 255) / 256), dim3(256), 0, s,
                                   h_bf, n_xf_pad, clamp_scale);
            }
            if (col_down && (latent % 8 == 0)) {
                const int n_r8 = latent >> 3;
                hipLaunchKernelGGL(k_dequant_mxfp4_col_batch_to_bf16,
                                   dim3((n_r8 + 31) / 32, (exp_ff + 7) / 8, nb), dim3(32, 8), 0, s,
                                   gpu_down_qs, gpu_down_e, d_slot_flat + i0, w_bf16, latent, exp_ff);
            } else {
                hipLaunchKernelGGL(k_dequant_mxfp4_soa_batch_to_bf16, dim3((n_blk_dn + 63) / 64, nb), dim3(256), 0, s,
                                   gpu_down_qs, gpu_down_e, d_slot_flat + i0, w_bf16, (int) n_blk_dn);
            }
            hipblasGemmStridedBatchedEx(blas, col_down ? HIPBLAS_OP_N : HIPBLAS_OP_T, HIPBLAS_OP_N,
                                        latent, max_cc, exp_ff, &alpha,
                                        w_bf16, HIP_R_16BF, col_down ? latent : exp_ff, (long long) (n_blk_dn * 32),
                                        h_bf, HIP_R_16BF, exp_ff, (long long) ((size_t) max_cc * exp_ff),
                                        &beta, y_bf, HIP_R_16BF, latent, (long long) ((size_t) max_cc * latent),
                                        nb, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            if (vp) {
                const int L8 = latent >> 3;
                hipLaunchKernelGGL(k_scatter_add_bf16_strided_vec8, dim3((L8 + 127) / 128, max_cc, nb), dim3(128), 0, s,
                                   y_bf, d_tok_flat, d_w_flat, d_off_flat + i0, d_cnt_flat + i0, out_sum, max_cc, L8);
            } else {
                hipLaunchKernelGGL(k_scatter_add_bf16_strided, dim3((latent + 255) / 256, max_cc, nb), dim3(256), 0, s,
                                   y_bf, d_tok_flat, d_w_flat, d_off_flat + i0, d_cnt_flat + i0, out_sum, max_cc, latent);
            }
            continue;
        }
        const int n_xl = total_cc * latent;
        const int n_xf = total_cc * exp_ff;
        hipLaunchKernelGGL(k_gather_bf16, dim3((n_xl + 255) / 256), dim3(256), 0, s,
                           x_all, d_tok_flat + off0, x_g, total_cc, latent);
        hipLaunchKernelGGL(k_dequant_mxfp4_soa_batch_to_bf16, dim3((n_blk_up + 63) / 64, nb), dim3(256), 0, s,
                           gpu_up_qs, gpu_up_e, d_slot_flat + i0, w_bf16, (int) n_blk_up);
        int cur_c = 0;
        for (int b = 0; b < nb; ++b) {
            const int cc = h_cnt[i0 + b];
            if (cc <= 0) continue;
            hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, exp_ff, cc, latent, &alpha,
                          w_bf16 + (size_t) b * n_blk_up * 32, HIP_R_16BF, latent,
                          x_g + (size_t) cur_c * latent, HIP_R_16BF, latent,
                          &beta, h_bf + (size_t) cur_c * exp_ff, HIP_R_16BF, exp_ff,
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            cur_c += cc;
        }
        hipLaunchKernelGGL(k_clamped_relu2_bf16_inplace, dim3((n_xf + 255) / 256), dim3(256), 0, s,
                           h_bf, n_xf, clamp_scale);
        if (col_down && (latent % 8 == 0)) {
            const int n_r8 = latent >> 3;
            hipLaunchKernelGGL(k_dequant_mxfp4_col_batch_to_bf16,
                               dim3((n_r8 + 31) / 32, (exp_ff + 7) / 8, nb), dim3(32, 8), 0, s,
                               gpu_down_qs, gpu_down_e, d_slot_flat + i0, w_bf16, latent, exp_ff);
        } else {
            hipLaunchKernelGGL(k_dequant_mxfp4_soa_batch_to_bf16, dim3((n_blk_dn + 63) / 64, nb), dim3(256), 0, s,
                               gpu_down_qs, gpu_down_e, d_slot_flat + i0, w_bf16, (int) n_blk_dn);
        }
        cur_c = 0;
        for (int b = 0; b < nb; ++b) {
            const int cc = h_cnt[i0 + b];
            if (cc <= 0) continue;
            hipblasGemmEx(blas, col_down ? HIPBLAS_OP_N : HIPBLAS_OP_T, HIPBLAS_OP_N, latent, cc, exp_ff, &alpha,
                          w_bf16 + (size_t) b * n_blk_dn * 32, HIP_R_16BF, col_down ? latent : exp_ff,
                          h_bf + (size_t) cur_c * exp_ff, HIP_R_16BF, exp_ff,
                          &beta, y_bf + (size_t) cur_c * latent, HIP_R_16BF, latent,
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            cur_c += cc;
        }
        hipLaunchKernelGGL(k_scatter_add_bf16_to_f32, dim3((n_xl + 255) / 256), dim3(256), 0, s,
                           y_bf, d_tok_flat + off0, d_w_flat + off0, out_sum, total_cc, latent);
    }
}

DevMat launch_dequant_to_bf16(hipStream_t s, const DevMat& W, void* dst_bf16, size_t dst_bytes) {
    const int K = W.n_in, N = W.n_out;
    if (W.type == GGML_TYPE_BF16 || !dst_bf16 || (size_t) N * K * 2 > dst_bytes) return W;
    uint16_t* w_bf16 = reinterpret_cast<uint16_t*>(dst_bf16);
    if (W.type == GGML_TYPE_IQ4_NL) {
        const int n_blocks = (int) (((size_t) N * K) / 32);
        if (W.q8_d) {
            hipLaunchKernelGGL(k_dequant_iq4_nl_soa_to_bf16, dim3((n_blocks + 7) / 8), dim3(256), 0, s,
                               reinterpret_cast<const uint8_t*>(W.ptr), reinterpret_cast<const uint16_t*>(W.q8_d),
                               w_bf16, n_blocks);
        } else {
            hipLaunchKernelGGL(k_dequant_iq4_nl_to_bf16, dim3((n_blocks + 7) / 8), dim3(256), 0, s,
                               reinterpret_cast<const uint8_t*>(W.ptr), w_bf16, n_blocks);
        }
    } else if (W.type == GGML_TYPE_Q6_K) {
        const int n_blocks = (int) (((size_t) N * K) / 256);
        if (W.q6_qh) {
            hipLaunchKernelGGL(k_dequant_q6_K_soa_to_bf16, dim3((n_blocks + 7) / 8), dim3(256), 0, s,
                               reinterpret_cast<const uint8_t*>(W.ptr), reinterpret_cast<const uint8_t*>(W.q6_qh),
                               reinterpret_cast<const int8_t*>(W.q6_sc), reinterpret_cast<const uint16_t*>(W.q6_d),
                               w_bf16, n_blocks);
        } else {
            hipLaunchKernelGGL(k_dequant_q6_K_to_bf16, dim3((n_blocks + 7) / 8), dim3(256), 0, s,
                               reinterpret_cast<const uint8_t*>(W.ptr), w_bf16, n_blocks);
        }
    } else if (W.type == GGML_TYPE_Q8_0) {
        const int n_blocks = (int) (((size_t) N * K) / 32);
        if (W.q8_d) {
            if (use_vec_prefill() && ((((uintptr_t) W.ptr & 7u) | ((uintptr_t) w_bf16 & 15u)) == 0)) {
                hipLaunchKernelGGL(k_dequant_q8_0_soa_to_bf16_vec8, dim3((n_blocks + 63) / 64), dim3(256), 0, s,
                                   reinterpret_cast<const int8_t*>(W.ptr), reinterpret_cast<const __half*>(W.q8_d),
                                   w_bf16, n_blocks);
            } else {
                hipLaunchKernelGGL(k_dequant_q8_0_soa_to_bf16, dim3((n_blocks + 7) / 8), dim3(256), 0, s,
                                   reinterpret_cast<const int8_t*>(W.ptr), reinterpret_cast<const __half*>(W.q8_d),
                                   w_bf16, n_blocks);
            }
        } else {
            hipLaunchKernelGGL(k_dequant_q8_0_to_bf16, dim3((n_blocks + 7) / 8), dim3(256), 0, s,
                               reinterpret_cast<const uint8_t*>(W.ptr), w_bf16, n_blocks);
        }
    } else {
        return W;
    }
    DevMat tmp = W;
    tmp.ptr = w_bf16;
    tmp.q8_d = nullptr;
    tmp.q6_qh = tmp.q6_sc = tmp.q6_d = nullptr;
    tmp.type = GGML_TYPE_BF16;
    return tmp;
}

void launch_f32_to_bf16(hipStream_t s, const float* src, uint16_t* dst, int n) {
    emit_f32_to_bf16(s, src, dst, n);
}

void launch_bf16_to_f32(hipStream_t s, const uint16_t* src, float* dst, int n) {
    emit_bf16_to_f32(s, src, dst, n);
}

bool launch_linear_f32_to_bf16_out(hipStream_t s, hipblasHandle_t blas, GpuScratch& sc, const DevMat& W,
                                   const float* X, int T, uint16_t* Y_bf16) {
    if (W.type != GGML_TYPE_BF16 || T <= 0 || !W.ptr) return false;
    const int K = W.n_in, N = W.n_out;
    if ((size_t) T * K * 2 > sc.bf16_a_bytes) return false;
    uint16_t* x_bf16 = reinterpret_cast<uint16_t*>(sc.bf16_a);
    emit_f32_to_bf16(s, X, x_bf16, T * K);
    const float alpha = 1.0f, beta = 0.0f;
    hipblasSetStream(blas, s);
    hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, N, T, K, &alpha,
                  W.ptr, HIP_R_16BF, K,
                  x_bf16, HIP_R_16BF, K,
                  &beta, Y_bf16, HIP_R_16BF, N,
                  HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    return true;
}

bool launch_linear_bf16_in_f32_out(hipStream_t s, hipblasHandle_t blas, GpuScratch& sc, const DevMat& W,
                                   const uint16_t* X_bf16, int T, float* Y) {
    if (W.type != GGML_TYPE_BF16 || T <= 0 || !W.ptr) return false;
    const int K = W.n_in, N = W.n_out;
    if ((size_t) T * N * 2 > sc.bf16_b_bytes) return false;
    uint16_t* y_bf16 = reinterpret_cast<uint16_t*>(sc.bf16_b);
    const float alpha = 1.0f, beta = 0.0f;
    hipblasSetStream(blas, s);
    hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, N, T, K, &alpha,
                  W.ptr, HIP_R_16BF, K,
                  X_bf16, HIP_R_16BF, K,
                  &beta, y_bf16, HIP_R_16BF, N,
                  HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    emit_bf16_to_f32(s, y_bf16, Y, T * N);
    return true;
}

void launch_concat_2e(hipStream_t s, const float* a, const float* b, int T, int E, float* out) {
    const int n = T * E;
    hipLaunchKernelGGL(k_concat_2e, dim3((n + 255) / 256), dim3(256), 0, s, a, b, T, E, out);
}

__global__ void k_topk_cand_rows(const float* __restrict__ logits, int T, int V, int want_k, float max_delta,
                                 float* __restrict__ out_vals, int32_t* __restrict__ out_ids,
                                 int32_t* __restrict__ out_cnt) {
    constexpr int CAP = 256;
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* row = logits + (size_t) t * V;
    const int tid = threadIdx.x;

    // Pass 1: find exact row maximum
    float lmax = -INFINITY;
    for (int i = tid; i < V; i += blockDim.x) {
        const float v = row[i];
        if (v > lmax) lmax = v;
    }
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    __shared__ float smax[8];
    __shared__ float s_thr;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_cnt;
    if ((tid & 31) == 0) smax[tid >> 5] = lmax;
    if (want_k > 0) s_hist[tid] = 0;
    __syncthreads();
    if (tid == 0) {
        float m = smax[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, smax[w]);
        smax[0] = m;
    }
    __syncthreads();
    const float gmax = smax[0];

    if (want_k > 0) {
        // Pass 2: 256-bin histogram in [0, 31.875] below gmax (step 0.125)
        for (int i = tid; i < V; i += blockDim.x) {
            const float d = gmax - row[i];
            if (d < 31.875f) {
                const int bin = max(0, min(254, (int) (d * 8.0f)));
                atomicAdd(&s_hist[bin], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0;
            int bcut = 255;
            for (int b = 0; b < 255; ++b) {
                acc += s_hist[b];
                if (acc >= (uint32_t) want_k) {
                    bcut = b;
                    break;
                }
            }
            s_thr = (bcut < 255) ? (gmax - (float) (bcut + 1) * 0.125f - 1e-4f) : -INFINITY;
            s_cnt = (acc > (uint32_t) CAP) ? (uint32_t) (CAP + 1) : 0u;
        }
    } else if (tid == 0) {
        s_thr = gmax - max_delta;
        s_cnt = 0u;
    }
    __syncthreads();
    const float thr = s_thr;
    if (s_cnt > (uint32_t) CAP) {
        if (tid == 0) out_cnt[t] = -1;
        return;
    }

    // Pass 3: collect all exact candidates >= thr
    float* dv = out_vals + (size_t) t * CAP;
    int32_t* di = out_ids + (size_t) t * CAP;
    for (int i = tid; i < V; i += blockDim.x) {
        const float v = row[i];
        if (v >= thr) {
            const uint32_t idx = atomicAdd(&s_cnt, 1u);
            if (idx < (uint32_t) CAP) {
                dv[idx] = v;
                di[idx] = i;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        out_cnt[t] = (s_cnt <= (uint32_t) CAP) ? (int32_t) s_cnt : -1;
    }
}

void launch_argmax_rows(hipStream_t s, const float* logits, int T, int V, int32_t* out) {
    hipLaunchKernelGGL(k_argmax_rows, dim3(T), dim3(256), 0, s, logits, T, V, out);
}

void launch_topk_cand_rows(hipStream_t s, const float* logits, int T, int V, int want_k, float max_delta,
                           float* out_vals, int32_t* out_ids, int32_t* out_cnt) {
    hipLaunchKernelGGL(k_topk_cand_rows, dim3(T), dim3(256), 0, s,
                       logits, T, V, want_k, max_delta, out_vals, out_ids, out_cnt);
}

// =========================================================================
// Opt-in (ALMOND_MISTRAL_FUSE=1) Zero-Loss Launch Fusions (T = 1..4)
// Exact FP32 X, factored per-block scale d, eliminates 145 launches/step!
// =========================================================================

template <int T_EXACT>
__device__ __forceinline__ void dot_q8_soa_row_exact(const int8_t* __restrict__ qs, const __half* __restrict__ d_arr,
                                                     const float* __restrict__ X, int K, int row, int N,
                                                     float* __restrict__ Y, float clamp_scale = 0.0f) {
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int nh = K >> 4;
    const int4* wrow = reinterpret_cast<const int4*>(qs + (size_t) row * K);
    const __half* drow = d_arr + (size_t) row * nb;
    float acc[T_EXACT];
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) acc[t] = 0.0f;
    for (int h = lane; h < nh; h += WARP) {
        const int4 wv = wrow[h];
        const float d = __half2float(drow[h >> 1]);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        const int col = h << 4;
        #pragma unroll
        for (int t = 0; t < T_EXACT; ++t) {
            const float4* xf = reinterpret_cast<const float4*>(X + (size_t) t * K + col);
            const float4 x0 = xf[0], x1 = xf[1], x2 = xf[2], x3 = xf[3];
            float s = (float) wb[0] * x0.x + (float) wb[1] * x0.y + (float) wb[2] * x0.z + (float) wb[3] * x0.w;
            s += (float) wb[4] * x1.x + (float) wb[5] * x1.y + (float) wb[6] * x1.z + (float) wb[7] * x1.w;
            s += (float) wb[8] * x2.x + (float) wb[9] * x2.y + (float) wb[10] * x2.z + (float) wb[11] * x2.w;
            s += (float) wb[12] * x3.x + (float) wb[13] * x3.y + (float) wb[14] * x3.z + (float) wb[15] * x3.w;
            acc[t] += d * s;
        }
    }
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) {
        float v = warp_sum(acc[t]);
        if (lane == 0) {
            if (clamp_scale > 0.0f) v = clamped_relu2_f(v, clamp_scale);
            Y[(size_t) t * N + row] = v;
        }
    }
}

template <int T_EXACT>
__device__ __forceinline__ void dot_bf16_row_exact(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                                   int K, int row, int N, float* __restrict__ Y) {
    const int lane = threadIdx.x & 31;
    const uint16_t* wrow = W + (size_t) row * K;
    float acc[T_EXACT];
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) acc[t] = 0.0f;
    for (int k = lane * 4; k < K; k += WARP * 4) {
        const uint2 wv = *reinterpret_cast<const uint2*>(wrow + k);
        const uint16_t* wh = reinterpret_cast<const uint16_t*>(&wv);
        const float w0 = bf16_f32(wh[0]), w1 = bf16_f32(wh[1]), w2 = bf16_f32(wh[2]), w3 = bf16_f32(wh[3]);
        #pragma unroll
        for (int t = 0; t < T_EXACT; ++t) {
            const float4 xv = *reinterpret_cast<const float4*>(X + (size_t) t * K + k);
            acc[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) {
        float v = warp_sum(acc[t]);
        if (lane == 0) Y[(size_t) t * N + row] = v;
    }
}

template <int T_EXACT>
__global__ void k_gdp_proj_q8_bf16_exact(const int8_t* __restrict__ qkv_qs, const __half* __restrict__ qkv_d, int n_qkv,
                                         const int8_t* __restrict__ g_qs, const __half* __restrict__ g_d, int n_g,
                                         const uint16_t* __restrict__ a_w, int n_a,
                                         const uint16_t* __restrict__ b_w, int n_b,
                                         const float* __restrict__ X, int K,
                                         float* __restrict__ y_qkv, float* __restrict__ y_g,
                                         float* __restrict__ y_a, float* __restrict__ y_b) {
    const int gr = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (gr < n_qkv) {
        dot_q8_soa_row_exact<T_EXACT>(qkv_qs, qkv_d, X, K, gr, n_qkv, y_qkv);
    } else if (gr < n_qkv + n_g) {
        dot_q8_soa_row_exact<T_EXACT>(g_qs, g_d, X, K, gr - n_qkv, n_g, y_g);
    } else if (gr < n_qkv + n_g + n_a) {
        dot_bf16_row_exact<T_EXACT>(a_w, X, K, gr - (n_qkv + n_g), n_a, y_a);
    } else if (gr < n_qkv + n_g + n_a + n_b) {
        dot_bf16_row_exact<T_EXACT>(b_w, X, K, gr - (n_qkv + n_g + n_a), n_b, y_b);
    }
}

template <int T_EXACT>
__global__ void k_qkv_q8_0_exact(const int8_t* __restrict__ q_qs, const __half* __restrict__ q_d, int n_q,
                                 const int8_t* __restrict__ k_qs, const __half* __restrict__ k_d, int n_k,
                                 const int8_t* __restrict__ v_qs, const __half* __restrict__ v_d, int n_v,
                                 const float* __restrict__ X, int K,
                                 float* __restrict__ y_q, float* __restrict__ y_k, float* __restrict__ y_v) {
    const int gr = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (gr < n_q) {
        dot_q8_soa_row_exact<T_EXACT>(q_qs, q_d, X, K, gr, n_q, y_q);
    } else if (gr < n_q + n_k) {
        dot_q8_soa_row_exact<T_EXACT>(k_qs, k_d, X, K, gr - n_q, n_k, y_k);
    } else if (gr < n_q + n_k + n_v) {
        dot_q8_soa_row_exact<T_EXACT>(v_qs, v_d, X, K, gr - (n_q + n_k), n_v, y_v);
    }
}

template <int T_EXACT>
__global__ void k_gemv_q8_0_soa_exact_relu2(const int8_t* __restrict__ qs, const __half* __restrict__ d_arr,
                                            const float* __restrict__ X, float* __restrict__ Y,
                                            int K, int N, float clamp_scale) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    dot_q8_soa_row_exact<T_EXACT>(qs, d_arr, X, K, row, N, Y, clamp_scale);
}

template <int T_EXACT>
__device__ __forceinline__ void dot_iq4_nl_row_16l(const uint4* __restrict__ w_qs4, const uint16_t* __restrict__ w_d,
                                                   const int4* __restrict__ Xq4, const float* __restrict__ Xd,
                                                   int K, int row, int N, float* __restrict__ Y) {
    const int l16 = threadIdx.x & 15;
    const int nb = K >> 5;
    const size_t base = (size_t) row * nb;
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(kvalues_iq4nl);
    const uint32_t t0 = v32[0], t1 = v32[1], t2 = v32[2], t3 = v32[3];
    float acc[T_EXACT];
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) acc[t] = 0.0f;
    for (int b = l16; b < nb; b += 16) {
        const size_t bi = base + b;
        const float d = __half2float(*reinterpret_cast<const __half*>(&w_d[bi]));
        const uint4 wv = w_qs4[bi];
        const uint32_t q4[4] = {wv.x, wv.y, wv.z, wv.w};
        int wlo[4], whi[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qe = q4[j];
            const uint32_t qo = qe >> 4;
            const uint32_t el = __builtin_amdgcn_perm(t1, t0, qe & 0x07070707u);
            const uint32_t eh = __builtin_amdgcn_perm(t3, t2, qe & 0x07070707u);
            wlo[j] = (int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((qe & 0x08080808u) >> 1));
            const uint32_t ol = __builtin_amdgcn_perm(t1, t0, qo & 0x07070707u);
            const uint32_t oh = __builtin_amdgcn_perm(t3, t2, qo & 0x07070707u);
            whi[j] = (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((qo & 0x08080808u) >> 1));
        }
        #pragma unroll
        for (int t = 0; t < T_EXACT; ++t) {
            const int4 xlo = Xq4[(size_t) t * (nb * 2) + b * 2 + 0];
            const int4 xhi = Xq4[(size_t) t * (nb * 2) + b * 2 + 1];
            int sumi = fast_sdot4(wlo[0], xlo.x, 0);
            sumi = fast_sdot4(wlo[1], xlo.y, sumi);
            sumi = fast_sdot4(wlo[2], xlo.z, sumi);
            sumi = fast_sdot4(wlo[3], xlo.w, sumi);
            sumi = fast_sdot4(whi[0], xhi.x, sumi);
            sumi = fast_sdot4(whi[1], xhi.y, sumi);
            sumi = fast_sdot4(whi[2], xhi.z, sumi);
            sumi = fast_sdot4(whi[3], xhi.w, sumi);
            acc[t] += (d * Xd[(size_t) t * nb + b]) * (float) sumi;
        }
    }
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) {
        float s = acc[t];
        s += __shfl_xor(s, 8);
        s += __shfl_xor(s, 4);
        s += __shfl_xor(s, 2);
        s += __shfl_xor(s, 1);
        if (l16 == 0) Y[(size_t) t * N + row] = s;
    }
}

template <int T_EXACT>
__device__ __forceinline__ void dot_bf16_row_exact_16l(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                                       int K, int row, int N, float* __restrict__ Y) {
    const int l16 = threadIdx.x & 15;
    const uint16_t* wrow = W + (size_t) row * K;
    float acc[T_EXACT];
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) acc[t] = 0.0f;
    for (int k = l16 * 4; k < K; k += 64) {
        const uint2 wv = *reinterpret_cast<const uint2*>(wrow + k);
        const uint16_t* wh = reinterpret_cast<const uint16_t*>(&wv);
        const float w0 = bf16_f32(wh[0]), w1 = bf16_f32(wh[1]), w2 = bf16_f32(wh[2]), w3 = bf16_f32(wh[3]);
        #pragma unroll
        for (int t = 0; t < T_EXACT; ++t) {
            const float4 xv = *reinterpret_cast<const float4*>(X + (size_t) t * K + k);
            acc[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) {
        float s = acc[t];
        s += __shfl_xor(s, 8);
        s += __shfl_xor(s, 4);
        s += __shfl_xor(s, 2);
        s += __shfl_xor(s, 1);
        if (l16 == 0) Y[(size_t) t * N + row] = s;
    }
}

template <int T_EXACT>
__global__ void k_gdp_proj_iq4_bf16_exact(const uint4* __restrict__ qkv_q, const uint16_t* __restrict__ qkv_d, int n_qkv,
                                          const uint4* __restrict__ g_q, const uint16_t* __restrict__ g_d, int n_g,
                                          const uint16_t* __restrict__ a_w, int n_a,
                                          const uint16_t* __restrict__ b_w, int n_b,
                                          const int4* __restrict__ Xq4, const float* __restrict__ Xd,
                                          const float* __restrict__ X, int K,
                                          float* __restrict__ y_qkv, float* __restrict__ y_g,
                                          float* __restrict__ y_a, float* __restrict__ y_b) {
    const int warp_id = threadIdx.x >> 5;
    const int r_in_w = (threadIdx.x & 31) >> 4;
    const int gr = (blockIdx.x * 4 + warp_id) * 2 + r_in_w;
    if (gr < n_qkv) {
        dot_iq4_nl_row_16l<T_EXACT>(qkv_q, qkv_d, Xq4, Xd, K, gr, n_qkv, y_qkv);
    } else if (gr < n_qkv + n_g) {
        dot_iq4_nl_row_16l<T_EXACT>(g_q, g_d, Xq4, Xd, K, gr - n_qkv, n_g, y_g);
    } else if (gr < n_qkv + n_g + n_a) {
        dot_bf16_row_exact_16l<T_EXACT>(a_w, X, K, gr - (n_qkv + n_g), n_a, y_a);
    } else if (gr < n_qkv + n_g + n_a + n_b) {
        dot_bf16_row_exact_16l<T_EXACT>(b_w, X, K, gr - (n_qkv + n_g + n_a), n_b, y_b);
    }
}

template <int T_EXACT>
__global__ void k_gemv_q6_K_soa_u4_exact_relu2(const uint4* __restrict__ w_ql4, const uint4* __restrict__ w_qh4,
                                               const uint4* __restrict__ w_sc4, const uint16_t* __restrict__ w_d,
                                               const int4* __restrict__ Xq4, const float* __restrict__ Xd,
                                               float* __restrict__ Y, int K, int N, float clamp_scale) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;
    const int j8 = lane & 7, b0 = lane >> 3, h = j8 >> 2, hs = (j8 >> 1) & 1, jp = j8 & 1;
    const int nb = K >> 8, nb32 = K >> 5;
    const size_t base = (size_t) row * nb;
    float acc[T_EXACT];
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) acc[t] = 0.0f;
    for (int b = b0; b < nb; b += 4) {
        const size_t bi = base + b;
        const float d = __half2float(*reinterpret_cast<const __half*>(&w_d[bi]));
        const uint4 vl4 = w_ql4[bi * 8 + j8];
        const uint4 vh4 = w_qh4[bi * 4 + h * 2 + jp];
        const uint32_t vl[4] = {vl4.x, vl4.y, vl4.z, vl4.w};
        const uint32_t vh[4] = {vh4.x, vh4.y, vh4.z, vh4.w};
        const uint4 sc4_v = w_sc4[bi];
        const int8_t* sc_b = reinterpret_cast<const int8_t*>(&sc4_v);
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int q_half = hs + hi * 2;
            const float dsc = d * (float) sc_b[h * 8 + q_half * 2 + jp];
            const int xi4 = b * 16 + h * 8 + q_half * 2 + jp;
            const int di = b * 8 + h * 4 + q_half;
            int vi[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t vil = (hi ? (vl[k] >> 4) : vl[k]) & 0x0F0F0F0Fu;
                const uint32_t vih = ((vh[k] >> (q_half * 2)) << 4) & 0x30303030u;
                vi[k] = (int) ((((vil | vih) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            }
            #pragma unroll
            for (int t = 0; t < T_EXACT; ++t) {
                const int4 xv = Xq4[(size_t) t * (nb32 * 2) + xi4];
                int sumi = fast_sdot4(vi[0], xv.x, 0);
                sumi = fast_sdot4(vi[1], xv.y, sumi);
                sumi = fast_sdot4(vi[2], xv.z, sumi);
                sumi = fast_sdot4(vi[3], xv.w, sumi);
                acc[t] += (dsc * Xd[(size_t) t * nb32 + di]) * (float) sumi;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0) Y[(size_t) t * N + row] = clamped_relu2_f(s, clamp_scale);
    }
}

template <int T_EXACT>
__global__ void k_gemv_q6_K_soa_u4_16l_relu2(const uint4* __restrict__ w_ql4, const uint4* __restrict__ w_qh4,
                                             const uint4* __restrict__ w_sc4, const uint16_t* __restrict__ w_d,
                                             const int4* __restrict__ Xq4, const float* __restrict__ Xd,
                                             float* __restrict__ Y, int K, int N, float clamp_scale) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_in_w = lane >> 4, l16 = lane & 15;
    const int row = (blockIdx.x * 4 + warp_id) * 2 + r_in_w;
    if (row >= N) return;
    const int j8 = l16 & 7, b0 = l16 >> 3, h = j8 >> 2, hs = (j8 >> 1) & 1, jp = j8 & 1;
    const int nb = K >> 8, nb32 = K >> 5;
    const size_t base = (size_t) row * nb;
    float acc[T_EXACT];
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) acc[t] = 0.0f;
    for (int b = b0; b < nb; b += 2) {
        const size_t bi = base + b;
        const float d = __half2float(*reinterpret_cast<const __half*>(&w_d[bi]));
        const uint4 vl4 = w_ql4[bi * 8 + j8];
        const uint4 vh4 = w_qh4[bi * 4 + h * 2 + jp];
        const uint32_t vl[4] = {vl4.x, vl4.y, vl4.z, vl4.w};
        const uint32_t vh[4] = {vh4.x, vh4.y, vh4.z, vh4.w};
        const uint4 sc4_v = w_sc4[bi];
        const int8_t* sc_b = reinterpret_cast<const int8_t*>(&sc4_v);
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int q_half = hs + hi * 2;
            const float dsc = d * (float) sc_b[h * 8 + q_half * 2 + jp];
            const int xi4 = b * 16 + h * 8 + q_half * 2 + jp;
            const int di = b * 8 + h * 4 + q_half;
            int vi[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t vil = (hi ? (vl[k] >> 4) : vl[k]) & 0x0F0F0F0Fu;
                const uint32_t vih = ((vh[k] >> (q_half * 2)) << 4) & 0x30303030u;
                vi[k] = (int) ((((vil | vih) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            }
            #pragma unroll
            for (int t = 0; t < T_EXACT; ++t) {
                const int4 xv = Xq4[(size_t) t * (nb32 * 2) + xi4];
                int sumi = fast_sdot4(vi[0], xv.x, 0);
                sumi = fast_sdot4(vi[1], xv.y, sumi);
                sumi = fast_sdot4(vi[2], xv.z, sumi);
                sumi = fast_sdot4(vi[3], xv.w, sumi);
                acc[t] += (dsc * Xd[(size_t) t * nb32 + di]) * (float) sumi;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) {
        float s = acc[t];
        s += __shfl_xor(s, 8);
        s += __shfl_xor(s, 4);
        s += __shfl_xor(s, 2);
        s += __shfl_xor(s, 1);
        if (l16 == 0) Y[(size_t) t * N + row] = clamped_relu2_f(s, clamp_scale);
    }
}

bool launch_gdp_proj_fused(hipStream_t s, GpuScratch& sc, const DevMat& wqkv, const DevMat& wgate,
                           const DevMat& walpha, const DevMat& wbeta,
                           const float* X, int T,
                           float* y_qkv, float* y_gate, float* y_alpha, float* y_beta) {
    if (T < 1 || T > 4) return false;
    const int K = wqkv.n_in;
    if (walpha.type != GGML_TYPE_BF16 || wbeta.type != GGML_TYPE_BF16 ||
        wgate.n_in != K || walpha.n_in != K || wbeta.n_in != K || (K & 31) != 0) {
        return false;
    }
    const auto* aw = reinterpret_cast<const uint16_t*>(walpha.ptr);
    const auto* bw = reinterpret_cast<const uint16_t*>(wbeta.ptr);
    if (wqkv.type == GGML_TYPE_Q8_0 && wqkv.q8_d && wgate.type == GGML_TYPE_Q8_0 && wgate.q8_d) {
        const int total = wqkv.n_out + wgate.n_out + walpha.n_out + wbeta.n_out;
        const dim3 g((total + 3) / 4);
        const auto* qq = reinterpret_cast<const int8_t*>(wqkv.ptr);
        const auto* qd = reinterpret_cast<const __half*>(wqkv.q8_d);
        const auto* gq = reinterpret_cast<const int8_t*>(wgate.ptr);
        const auto* gd = reinterpret_cast<const __half*>(wgate.q8_d);
        if (T == 1)      hipLaunchKernelGGL((k_gdp_proj_q8_bf16_exact<1>), g, dim3(128), 0, s, qq, qd, wqkv.n_out, gq, gd, wgate.n_out, aw, walpha.n_out, bw, wbeta.n_out, X, K, y_qkv, y_gate, y_alpha, y_beta);
        else if (T == 2) hipLaunchKernelGGL((k_gdp_proj_q8_bf16_exact<2>), g, dim3(128), 0, s, qq, qd, wqkv.n_out, gq, gd, wgate.n_out, aw, walpha.n_out, bw, wbeta.n_out, X, K, y_qkv, y_gate, y_alpha, y_beta);
        else if (T == 3) hipLaunchKernelGGL((k_gdp_proj_q8_bf16_exact<3>), g, dim3(128), 0, s, qq, qd, wqkv.n_out, gq, gd, wgate.n_out, aw, walpha.n_out, bw, wbeta.n_out, X, K, y_qkv, y_gate, y_alpha, y_beta);
        else             hipLaunchKernelGGL((k_gdp_proj_q8_bf16_exact<4>), g, dim3(128), 0, s, qq, qd, wqkv.n_out, gq, gd, wgate.n_out, aw, walpha.n_out, bw, wbeta.n_out, X, K, y_qkv, y_gate, y_alpha, y_beta);
        return true;
    }
    if (wqkv.type == GGML_TYPE_IQ4_NL && wqkv.q8_d && wgate.type == GGML_TYPE_IQ4_NL && wgate.q8_d) {
        const int n_xblk = (T * K) >> 5;
        if ((size_t) T * K > sc.bf16_a_bytes || (size_t) n_xblk * sizeof(float) > sc.bf16_b_bytes) return false;
        int8_t* x_q = reinterpret_cast<int8_t*>(sc.bf16_a);
        float* x_d = reinterpret_cast<float*>(sc.bf16_b);
        hipLaunchKernelGGL(k_quant_f32_to_q8_soa, dim3((n_xblk + 7) / 8), dim3(256), 0, s, X, x_q, x_d, n_xblk);
        const int total = wqkv.n_out + wgate.n_out + walpha.n_out + wbeta.n_out;
        const dim3 g((total + 7) / 8);
        const auto* qq = reinterpret_cast<const uint4*>(wqkv.ptr);
        const auto* qd = reinterpret_cast<const uint16_t*>(wqkv.q8_d);
        const auto* gq = reinterpret_cast<const uint4*>(wgate.ptr);
        const auto* gd = reinterpret_cast<const uint16_t*>(wgate.q8_d);
        const auto* xq4 = reinterpret_cast<const int4*>(x_q);
        if (T == 1)      hipLaunchKernelGGL((k_gdp_proj_iq4_bf16_exact<1>), g, dim3(128), 0, s, qq, qd, wqkv.n_out, gq, gd, wgate.n_out, aw, walpha.n_out, bw, wbeta.n_out, xq4, x_d, X, K, y_qkv, y_gate, y_alpha, y_beta);
        else if (T == 2) hipLaunchKernelGGL((k_gdp_proj_iq4_bf16_exact<2>), g, dim3(128), 0, s, qq, qd, wqkv.n_out, gq, gd, wgate.n_out, aw, walpha.n_out, bw, wbeta.n_out, xq4, x_d, X, K, y_qkv, y_gate, y_alpha, y_beta);
        else if (T == 3) hipLaunchKernelGGL((k_gdp_proj_iq4_bf16_exact<3>), g, dim3(128), 0, s, qq, qd, wqkv.n_out, gq, gd, wgate.n_out, aw, walpha.n_out, bw, wbeta.n_out, xq4, x_d, X, K, y_qkv, y_gate, y_alpha, y_beta);
        else             hipLaunchKernelGGL((k_gdp_proj_iq4_bf16_exact<4>), g, dim3(128), 0, s, qq, qd, wqkv.n_out, gq, gd, wgate.n_out, aw, walpha.n_out, bw, wbeta.n_out, xq4, x_d, X, K, y_qkv, y_gate, y_alpha, y_beta);
        return true;
    }
    return false;
}

bool launch_qkv_fused(hipStream_t s, const DevMat& wq, const DevMat& wk, const DevMat& wv,
                      const float* X, int T, float* y_q, float* y_k, float* y_v) {
    if (T < 1 || T > 4) return false;
    const int K = wq.n_in;
    if (wq.type != GGML_TYPE_Q8_0 || !wq.q8_d ||
        wk.type != GGML_TYPE_Q8_0 || !wk.q8_d ||
        wv.type != GGML_TYPE_Q8_0 || !wv.q8_d ||
        wk.n_in != K || wv.n_in != K || (K & 31) != 0) {
        return false;
    }
    const int total = wq.n_out + wk.n_out + wv.n_out;
    const dim3 g((total + 3) / 4);
    const auto* qq = reinterpret_cast<const int8_t*>(wq.ptr);
    const auto* qd = reinterpret_cast<const __half*>(wq.q8_d);
    const auto* kq = reinterpret_cast<const int8_t*>(wk.ptr);
    const auto* kd = reinterpret_cast<const __half*>(wk.q8_d);
    const auto* vq = reinterpret_cast<const int8_t*>(wv.ptr);
    const auto* vd = reinterpret_cast<const __half*>(wv.q8_d);
    if (T == 1)      hipLaunchKernelGGL((k_qkv_q8_0_exact<1>), g, dim3(128), 0, s, qq, qd, wq.n_out, kq, kd, wk.n_out, vq, vd, wv.n_out, X, K, y_q, y_k, y_v);
    else if (T == 2) hipLaunchKernelGGL((k_qkv_q8_0_exact<2>), g, dim3(128), 0, s, qq, qd, wq.n_out, kq, kd, wk.n_out, vq, vd, wv.n_out, X, K, y_q, y_k, y_v);
    else if (T == 3) hipLaunchKernelGGL((k_qkv_q8_0_exact<3>), g, dim3(128), 0, s, qq, qd, wq.n_out, kq, kd, wk.n_out, vq, vd, wv.n_out, X, K, y_q, y_k, y_v);
    else             hipLaunchKernelGGL((k_qkv_q8_0_exact<4>), g, dim3(128), 0, s, qq, qd, wq.n_out, kq, kd, wk.n_out, vq, vd, wv.n_out, X, K, y_q, y_k, y_v);
    return true;
}

bool launch_linear_relu2_fused(hipStream_t s, GpuScratch& sc, const DevMat& W, const float* X, int T,
                               float clamp_scale, float* Y) {
    if (T < 1 || T > 4) return false;
    if (W.type == GGML_TYPE_Q8_0 && W.q8_d && (W.n_in & 31) == 0) {
        const dim3 g((W.n_out + 3) / 4);
        const auto* qs = reinterpret_cast<const int8_t*>(W.ptr);
        const auto* da = reinterpret_cast<const __half*>(W.q8_d);
        if (T == 1)      hipLaunchKernelGGL((k_gemv_q8_0_soa_exact_relu2<1>), g, dim3(128), 0, s, qs, da, X, Y, W.n_in, W.n_out, clamp_scale);
        else if (T == 2) hipLaunchKernelGGL((k_gemv_q8_0_soa_exact_relu2<2>), g, dim3(128), 0, s, qs, da, X, Y, W.n_in, W.n_out, clamp_scale);
        else if (T == 3) hipLaunchKernelGGL((k_gemv_q8_0_soa_exact_relu2<3>), g, dim3(128), 0, s, qs, da, X, Y, W.n_in, W.n_out, clamp_scale);
        else             hipLaunchKernelGGL((k_gemv_q8_0_soa_exact_relu2<4>), g, dim3(128), 0, s, qs, da, X, Y, W.n_in, W.n_out, clamp_scale);
        return true;
    }
    if (W.type == GGML_TYPE_Q6_K && W.q6_qh && (W.n_in & 255) == 0) {
        const int K = W.n_in, N = W.n_out;
        const int n_xblk = (T * K) >> 5;
        if ((size_t) T * K > sc.bf16_a_bytes || (size_t) n_xblk * sizeof(float) > sc.bf16_b_bytes) return false;
        int8_t* x_q = reinterpret_cast<int8_t*>(sc.bf16_a);
        float* x_d = reinterpret_cast<float*>(sc.bf16_b);
        hipLaunchKernelGGL(k_quant_f32_to_q8_soa, dim3((n_xblk + 7) / 8), dim3(256), 0, s, X, x_q, x_d, n_xblk);
        const auto* w_ql4 = reinterpret_cast<const uint4*>(W.ptr);
        const auto* w_qh4 = reinterpret_cast<const uint4*>(W.q6_qh);
        const auto* w_sc4 = reinterpret_cast<const uint4*>(W.q6_sc);
        const auto* w_d = reinterpret_cast<const uint16_t*>(W.q6_d);
        const auto* xq4 = reinterpret_cast<const int4*>(x_q);
        const int nb = K >> 8;
        const bool use_16l = ((nb & 3) == 2 && nb <= 14);
        if (use_16l) {
            const dim3 g((N + 7) / 8);
            if (T == 1)      hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_16l_relu2<1>), g, dim3(128), 0, s, w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y, K, N, clamp_scale);
            else if (T == 2) hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_16l_relu2<2>), g, dim3(128), 0, s, w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y, K, N, clamp_scale);
            else if (T == 3) hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_16l_relu2<3>), g, dim3(128), 0, s, w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y, K, N, clamp_scale);
            else             hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_16l_relu2<4>), g, dim3(128), 0, s, w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y, K, N, clamp_scale);
        } else {
            const dim3 g((N + 3) / 4);
            if (T == 1)      hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_exact_relu2<1>), g, dim3(128), 0, s, w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y, K, N, clamp_scale);
            else if (T == 2) hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_exact_relu2<2>), g, dim3(128), 0, s, w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y, K, N, clamp_scale);
            else if (T == 3) hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_exact_relu2<3>), g, dim3(128), 0, s, w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y, K, N, clamp_scale);
            else             hipLaunchKernelGGL((k_gemv_q6_K_soa_u4_exact_relu2<4>), g, dim3(128), 0, s, w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y, K, N, clamp_scale);
        }
        return true;
    }
    return false;
}

// =========================================================================
// Opt-in (ALMOND_MISTRAL_VISION_GPU=1) Pixtral ViT GPU Kernels
// Reuses existing Card 0 scratch buffers (dc.streams + dc.sc.q8_deq): 0 extra VRAM!
// =========================================================================

__global__ void k_rms_norm_f32_to_bf16(const float* __restrict__ x, const float* __restrict__ w,
                                       int T, int D, float eps, uint16_t* __restrict__ out) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* xr = x + (size_t) t * D;
    uint16_t* yr = out + (size_t) t * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < (int) (blockDim.x >> 5); ++k) tot += sm[k];
        sm[0] = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = f32_bf16(xr[i] * inv * w[i]);
    }
}

void launch_rms_norm_f32_to_bf16(hipStream_t s, const float* x, const float* w, int T, int D, float eps,
                                 uint16_t* out_bf16) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(k_rms_norm_f32_to_bf16, dim3(T), dim3(256), 0, s, x, w, T, D, eps, out_bf16);
}

// Pixtral 2D interleaved RoPE in-place on [N, H, D] BF16 (matches ggml_rope_ext mode=0 in mistral_vision.cpp).
__global__ void k_pixtral_rope_2d_bf16(uint16_t* __restrict__ x, const int32_t* __restrict__ pos_h,
                                       const int32_t* __restrict__ pos_w, int N, int H, int D,
                                       float theta, float odd_scale) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int p = threadIdx.x;
    const int half = D >> 1;
    const int q_half = half >> 1;
    if (t >= N || h >= H || p >= half) return;
    uint16_t* row = x + ((size_t) t * H + h) * D;
    int idx0;
    float angle;
    if (p < q_half) {
        const int k = p;
        idx0 = k * 2;
        angle = (float) pos_h[t] * powf(theta, -2.0f * (float) k / (float) half);
    } else {
        const int k = p - q_half;
        idx0 = half + k * 2;
        angle = (float) pos_w[t] * odd_scale * powf(theta, -2.0f * (float) k / (float) half);
    }
    float sn, cs;
    sincosf(angle, &sn, &cs);
    const float v0 = bf16_f32(row[idx0]);
    const float v1 = bf16_f32(row[idx0 + 1]);
    row[idx0]     = f32_bf16(v0 * cs - v1 * sn);
    row[idx0 + 1] = f32_bf16(v0 * sn + v1 * cs);
}

void launch_pixtral_rope_2d_bf16(hipStream_t s, uint16_t* x, const int32_t* pos_h, const int32_t* pos_w,
                                 int N, int H, int D, float theta) {
    if (N <= 0 || H <= 0 || D <= 0) return;
    const float odd_scale = std::pow(theta, -2.0f / (float) D);
    hipLaunchKernelGGL(k_pixtral_rope_2d_bf16, dim3(N, H), dim3(D / 2), 0, s,
                       x, pos_h, pos_w, N, H, D, theta, odd_scale);
}

// Bidirectional tiled FlashAttention for Pixtral ViT: Q, K, V, O in [N, H, D] BF16, FP32 online softmax.
// 4 warps/block (4 queries/block), BK=32 cooperative 128-bit LDS tiles -> 0 extra N*N VRAM!
template <int D>
__global__ void k_vit_flash_attn_bf16(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K,
                                      const uint16_t* __restrict__ V, uint16_t* __restrict__ O,
                                      int N, int H, float scale) {
    constexpr int ELEMS = D / 32;
    constexpr int BK = 32;
    constexpr int U4_PER_ROW = D / 8;

    const int h = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_idx = blockIdx.x * 4 + warp_id;

    float qv[ELEMS];
    float acc[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) acc[e] = 0.0f;
    if (q_idx < N) {
        const uint16_t* qp = Q + ((size_t) q_idx * H + h) * D + lane * ELEMS;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) qv[e] = bf16_f32(qp[e]);
    } else {
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) qv[e] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    __shared__ uint16_t sK[BK][D];
    __shared__ uint16_t sV[BK][D];
    const uint4* K4 = reinterpret_cast<const uint4*>(K);
    const uint4* V4 = reinterpret_cast<const uint4*>(V);
    uint4* sK4 = reinterpret_cast<uint4*>(sK);
    uint4* sV4 = reinterpret_cast<uint4*>(sV);

    for (int k0 = 0; k0 < N; k0 += BK) {
        for (int idx = threadIdx.x; idx < BK * U4_PER_ROW; idx += 128) {
            const int kr = idx / U4_PER_ROW;
            const int kc = idx - kr * U4_PER_ROW;
            const int gk = k0 + kr;
            if (gk < N) {
                const size_t goff = ((size_t) gk * H + h) * U4_PER_ROW + kc;
                sK4[idx] = K4[goff];
                sV4[idx] = V4[goff];
            } else {
                sK4[idx] = make_uint4(0u, 0u, 0u, 0u);
                sV4[idx] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (q_idx < N) {
            const int kend = min(BK, N - k0);
            for (int j = 0; j < kend; ++j) {
                const uint16_t* kj = &sK[j][lane * ELEMS];
                float dot = 0.0f;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) dot += qv[e] * bf16_f32(kj[e]);
                dot = warp_sum(dot) * scale;
                const float m_new = fmaxf(m_i, dot);
                const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
                const float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                const uint16_t* vj = &sV[j][lane * ELEMS];
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) acc[e] = acc[e] * alpha + p * bf16_f32(vj[e]);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_idx < N) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        uint16_t* op = O + ((size_t) q_idx * H + h) * D + lane * ELEMS;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) op[e] = f32_bf16(acc[e] * inv_l);
    }
}

bool launch_vit_flash_attn_bf16(hipStream_t s, const uint16_t* Q, const uint16_t* K, const uint16_t* V,
                                uint16_t* O, int N, int H, int D, float scale) {
    if (N <= 0 || H <= 0) return true;
    const dim3 g((N + 3) / 4, H);
    if (D == 128) {
        hipLaunchKernelGGL((k_vit_flash_attn_bf16<128>), g, dim3(128), 0, s, Q, K, V, O, N, H, scale);
        return true;
    }
    if (D == 64) {
        hipLaunchKernelGGL((k_vit_flash_attn_bf16<64>), g, dim3(128), 0, s, Q, K, V, O, N, H, scale);
        return true;
    }
    return false;
}

__global__ void k_swiglu_bf16_inplace(uint16_t* __restrict__ h1, const uint16_t* __restrict__ h3, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    h1[i] = f32_bf16(silu_f(bf16_f32(h1[i])) * bf16_f32(h3[i]));
}

void launch_swiglu_bf16_inplace(hipStream_t s, uint16_t* h1, const uint16_t* h3, int n) {
    if (n <= 0) return;
    hipLaunchKernelGGL(k_swiglu_bf16_inplace, dim3((n + 255) / 256), dim3(256), 0, s, h1, h3, n);
}

__global__ void k_vit_patch_merge_bf16(const float* __restrict__ x_f32, const int32_t* __restrict__ merge_idx,
                                       uint16_t* __restrict__ out_bf16, int N_m, int m2, int D) {
    const size_t total = (size_t) N_m * (size_t) D * (size_t) m2;
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t dm2 = (size_t) D * (size_t) m2;
    const int m = (int) (i / dm2);
    const int rem = (int) (i - (size_t) m * dm2);
    const int d = rem / m2;
    const int s = rem - d * m2;
    const int src_tok = merge_idx[(size_t) m * m2 + s];
    out_bf16[i] = f32_bf16(x_f32[(size_t) src_tok * D + d]);
}

void launch_vit_patch_merge_bf16(hipStream_t s, const float* x_f32, const int32_t* merge_idx,
                                 uint16_t* out_bf16, int N_m, int m2, int D) {
    const size_t total = (size_t) N_m * (size_t) D * (size_t) m2;
    if (total == 0) return;
    hipLaunchKernelGGL(k_vit_patch_merge_bf16, dim3((unsigned int) ((total + 255) / 256)), dim3(256), 0, s,
                       x_f32, merge_idx, out_bf16, N_m, m2, D);
}

__global__ void k_add_bias_gelu_bf16_inplace(uint16_t* __restrict__ x, const float* __restrict__ bias,
                                             int T, int D, bool gelu_tanh) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    float v = bf16_f32(x[i]);
    if (bias) v += bias[i % D];
    if (gelu_tanh) {
        v = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    } else {
        v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
    x[i] = f32_bf16(v);
}

void launch_add_bias_gelu_bf16_inplace(hipStream_t s, uint16_t* x, const float* bias, int T, int D, bool gelu_tanh) {
    const int n = T * D;
    if (n <= 0) return;
    hipLaunchKernelGGL(k_add_bias_gelu_bf16_inplace, dim3((n + 255) / 256), dim3(256), 0, s, x, bias, T, D, gelu_tanh);
}

__global__ void k_add_bias_f32_inplace(float* __restrict__ x, const float* __restrict__ bias, int T, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    x[i] += bias[i % D];
}

void launch_add_bias_f32_inplace(hipStream_t s, float* x, const float* bias, int T, int D) {
    const int n = T * D;
    if (n <= 0 || !bias) return;
    hipLaunchKernelGGL(k_add_bias_f32_inplace, dim3((n + 255) / 256), dim3(256), 0, s, x, bias, T, D);
}

}  // namespace almond::mistral
