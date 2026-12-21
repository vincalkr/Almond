#include "mistral_kernels.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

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

__global__ void k_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_f32(src[i]);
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
// 32 lanes/row processing 4 blocks in parallel with coalesced uint4 loads on weights and int4 on q8 X.
// Cold-VRAM RX 7900 XTX (20x 33.1 MB, K=5632, N=7168, T=4): 0.089 -> 0.043 ms/mat (371 -> 764 GB/s, 2.07x vs AoS 2b, 3.05x vs original).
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

// Split-K Sparse MQA FlashAttention: 16 Q heads, 1 KV head, D = 256 (8 floats/lane in wave32!)
// Grid: (n_splits, n_head, T), Block: 32 threads (1 warp per split-head-token)
__global__ void k_sparse_mqa_splitk(const float* __restrict__ q, const uint8_t* __restrict__ k_cache,
                                    const uint8_t* __restrict__ v_cache, const int32_t* __restrict__ topk,
                                    int T, int64_t pos0, int n_head, int top_k, int n_splits,
                                    float* __restrict__ partial) {
    constexpr int D = 256;
    constexpr int NB = 8;  // 256 / 32
    constexpr float SCALE = 0.0625f;  // 1 / sqrt(256)

    const int sp = blockIdx.x;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    const int lane = threadIdx.x;
    if (h >= n_head || t >= T) return;

    const int n_valid = (int) min<int64_t>(pos0 + t + 1, top_k);
    const int chunk = (n_valid + n_splits - 1) / n_splits;
    const int j0 = sp * chunk;
    const int j1 = min(n_valid, j0 + chunk);

    const float* qh = q + ((size_t) t * n_head + h) * D;
    float qv[NB];
    float acc[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        qv[b] = qh[b * 32 + lane] * SCALE;
        acc[b] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    const int32_t* tk = topk + (size_t) t * top_k;

    for (int j = j0; j < j1; ++j) {
        const int pos = tk[j];
        if (pos < 0) continue;
        const uint8_t* kr = k_cache + (size_t) pos * NB * 34;
        float dot = 0.0f;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const uint8_t* blk = kr + b * 34;
            const float d = __half2float(*reinterpret_cast<const __half*>(blk));
            dot += (d * (float) reinterpret_cast<const int8_t*>(blk + 2)[lane]) * qv[b];
        }
        dot = warp_sum(dot);
        const float m_new = fmaxf(m_i, dot);
        const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        const float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        const uint8_t* vr = v_cache + (size_t) pos * NB * 34;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const uint8_t* blk = vr + b * 34;
            const float d = __half2float(*reinterpret_cast<const __half*>(blk));
            acc[b] = acc[b] * alpha + p * (d * (float) reinterpret_cast<const int8_t*>(blk + 2)[lane]);
        }
        m_i = m_new;
    }

    float* out_p = partial + (((size_t) t * n_head + h) * n_splits + sp) * (D + 2);
    #pragma unroll
    for (int b = 0; b < NB; ++b) out_p[b * 32 + lane] = acc[b];
    if (lane == 0) {
        out_p[D + 0] = m_i;
        out_p[D + 1] = l_i;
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
// 16 lanes per row (sub = lane & 7, half = (lane >> 3) & 1): 100% lane utilization for nb=6 (latent=1536)!
__global__ void k_iq2xxs_up_soa(const uint2* __restrict__ gpu_up_qs, const uint16_t* __restrict__ gpu_up_d,
                                const int32_t* __restrict__ exp_vram_idx, const int* __restrict__ xq_i32,
                                const float* __restrict__ xd, const int32_t* __restrict__ topk_ids,
                                int T, int top_k, int latent, int exp_ff, float clamp_scale,
                                float* __restrict__ hid) {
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
    const uint2* gtab = reinterpret_cast<const uint2*>(iq2xxs_grid);

    const size_t off = ((size_t) slot * exp_ff + row) * nb;
    const uint2* wq = gpu_up_qs + off * 8;
    const uint16_t* wd = gpu_up_d + off;

    float acc = 0.0f;
    for (int b = half; b < nb; b += 2) {
        const float d = __half2float(*reinterpret_cast<const __half*>(&wd[b]));
        acc += dot_iq2xxs_sub32_sdot4_tab(wq[b * 8 + sub], d, xqt, xdt, b * 8 + sub, gtab);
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

// Grouped 8-token sdot4 IQ2_XXS up projection:
// 16 lanes per row (2 rows/warp, 8 rows/block) -> 100% lane utilization for nb=6 (latent=1536)!
__global__ void k_iq2xxs_up_soa_grouped8(const uint2* __restrict__ gpu_up_qs, const uint16_t* __restrict__ gpu_up_d,
                                         const int32_t* __restrict__ grp_slot, const int32_t* __restrict__ grp_toks,
                                         const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_cnt,
                                         const int* __restrict__ xq_i32, const float* __restrict__ xd,
                                         int n_groups, int latent, int exp_ff, float clamp_scale,
                                         float* __restrict__ hid) {
    const int g = blockIdx.y;
    if (g >= n_groups) return;
    const int slot = grp_slot[g];
    const int cnt = grp_cnt[g];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_in_w = lane >> 4;
    const int row = (blockIdx.x * 4 + warp_id) * 2 + r_in_w;
    if (row >= exp_ff) return;

    const int sub = lane & 7;
    const int half = (lane >> 3) & 1;
    const int nb = latent >> 8;
    const int nb32 = latent >> 5;
    const size_t off = ((size_t) slot * exp_ff + row) * nb;
    const uint2* wq = gpu_up_qs + off * 8;
    const uint16_t* wd = gpu_up_d + off;
    const uint2* gtab = reinterpret_cast<const uint2*>(iq2xxs_grid);

    const int* xqp[8];
    const float* xdp[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int tk = (c < cnt) ? grp_toks[g * 8 + c] : grp_toks[g * 8 + 0];
        xqp[c] = xq_i32 + (size_t) tk * (nb32 * 8);
        xdp[c] = xd + (size_t) tk * nb32;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = half; b < nb; b += 2) {
        const uint2 aux = wq[b * 8 + sub];
        const uint32_t a0 = aux.x, a1 = aux.y;
        const float dls = __half2float(*reinterpret_cast<const __half*>(&wd[b])) * 0.125f * (float) ((a1 >> 27) | 1u);
        int gvec[8];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 gp = gtab[(a0 >> (8 * l)) & 0xFFu];
            const uint2 sg = iq2xxs_signed_pair(gp.x, gp.y, a1 >> (7 * l));
            gvec[l * 2 + 0] = (int) sg.x;
            gvec[l * 2 + 1] = (int) sg.y;
        }
        const int xblk32 = b * 8 + sub;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < cnt) {
                const int* xb = xqp[c] + xblk32 * 8;
                int sumi = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) sumi = fast_sdot4(gvec[k], xb[k], sumi);
                acc[c] += (dls * xdp[c][xblk32]) * (float) sumi;
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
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

// Grouped 8-token sdot4 IQ2_XXS down projection (8 warps/block + 2 KB __shared__ s_grid[256])
__global__ void k_iq2xxs_down_soa_grouped8(const uint2* __restrict__ gpu_down_qs,
                                           const uint16_t* __restrict__ gpu_down_d,
                                           const int32_t* __restrict__ grp_slot, const int32_t* __restrict__ grp_toks,
                                           const int32_t* __restrict__ grp_pairs, const float* __restrict__ grp_w,
                                           const int32_t* __restrict__ grp_cnt, const int* __restrict__ hq_i32,
                                           const float* __restrict__ hd, int n_groups, int latent, int exp_ff,
                                           float* __restrict__ out_sum) {
    __shared__ uint2 s_grid[256];
    const uint2* g_src = reinterpret_cast<const uint2*>(iq2xxs_grid);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_grid[i] = g_src[i];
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

    const int* hqp[8];
    const float* hdp[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int pr = (c < cnt) ? grp_pairs[g * 8 + c] : grp_pairs[g * 8 + 0];
        hqp[c] = hq_i32 + (size_t) pr * (nb32 * 8);
        hdp[c] = hd + (size_t) pr * nb32;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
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
        for (int c = 0; c < 8; ++c) {
            if (c < cnt) {
                const int* xb = hqp[c] + xblk32 * 8;
                int sumi = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) sumi = fast_sdot4(gvec[k], xb[k], sumi);
                acc[c] += (dls * hdp[c][xblk32]) * (float) sumi;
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
                hipLaunchKernelGGL(k_f32_to_bf16, dim3((n_x + 255) / 256), dim3(256), 0, s,
                                   X + (size_t) off * K, x_bf16, n_x);
                hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, N, ct, K, &alpha,
                              W.ptr, HIP_R_16BF, K,
                              x_bf16, HIP_R_16BF, K,
                              &beta, y_bf16, HIP_R_16BF, N,
                              HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                hipLaunchKernelGGL(k_bf16_to_f32, dim3((n_y + 255) / 256), dim3(256), 0, s,
                                   y_bf16, Y + (size_t) off * N, n_y);
            }
        }
    } else if (W.type == GGML_TYPE_Q8_0) {
        if (T <= 8 || (size_t) N * K * 2 > sc.q8_deq_bytes) {
            dim3 grid((N + 3) / 4);
            if (W.q8_d && (K & 31) == 0) {
                const int8_t* qs = reinterpret_cast<const int8_t*>(W.ptr);
                const __half* da = reinterpret_cast<const __half*>(W.q8_d);
                if (T == 1) {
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
                hipLaunchKernelGGL(k_dequant_q8_0_soa_to_bf16, dim3((n_blocks + 7) / 8), dim3(256), 0, s,
                                   reinterpret_cast<const int8_t*>(W.ptr), reinterpret_cast<const __half*>(W.q8_d),
                                   w_bf16, n_blocks);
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
            dim3 grid((N + 3) / 4);
            int8_t* x_q = reinterpret_cast<int8_t*>(sc.bf16_a);
            float* x_d = reinterpret_cast<float*>(sc.bf16_b);
            for (int off = 0; off < T; off += 8) {
                const int ct = std::min(8, T - off);
                const int n_xblk = (ct * K) >> 5;
                hipLaunchKernelGGL(k_quant_f32_to_q8_soa, dim3((n_xblk + 7) / 8), dim3(256), 0, s,
                                   X + (size_t) off * K, x_q, x_d, n_xblk);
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
        } else {
            const int n_blocks = (int) (((size_t) N * K) / 32);
            uint16_t* w_bf16 = reinterpret_cast<uint16_t*>(sc.q8_deq);
            hipLaunchKernelGGL(k_dequant_iq4_nl_to_bf16, dim3((n_blocks + 7) / 8), dim3(256), 0, s,
                               reinterpret_cast<const uint8_t*>(W.ptr), w_bf16, n_blocks);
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
            for (int off = 0; off < T; off += 8) {
                const int ct = std::min(8, T - off);
                const int n_xblk = (ct * K) >> 5;
                hipLaunchKernelGGL(k_quant_f32_to_q8_soa, dim3((n_xblk + 7) / 8), dim3(256), 0, s,
                                   X + (size_t) off * K, x_q, x_d, n_xblk);
                if (W.q6_qh != nullptr) {
                    dim3 grid((N + 3) / 4);
                    const uint4* w_ql4 = reinterpret_cast<const uint4*>(W.ptr);
                    const uint4* w_qh4 = reinterpret_cast<const uint4*>(W.q6_qh);
                    const uint4* w_sc4 = reinterpret_cast<const uint4*>(W.q6_sc);
                    const uint16_t* w_d = reinterpret_cast<const uint16_t*>(W.q6_d);
                    const int4* xq4 = reinterpret_cast<const int4*>(x_q);
                    if (ct == 1) {
                        hipLaunchKernelGGL((k_gemv_q6_K_soa_u4<1>), grid, dim3(128), 0, s,
                                           w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N, 1);
                    } else if (ct <= 4) {
                        hipLaunchKernelGGL((k_gemv_q6_K_soa_u4<4>), grid, dim3(128), 0, s,
                                           w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N, ct);
                    } else {
                        hipLaunchKernelGGL((k_gemv_q6_K_soa_u4<8>), grid, dim3(128), 0, s,
                                           w_ql4, w_qh4, w_sc4, w_d, xq4, x_d, Y + (size_t) off * N, K, N, ct);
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

void launch_embed_to_streams(hipStream_t s, const float* emb, int T, int E, float* streams) {
    const int n = T * E;
    hipLaunchKernelGGL(k_embed_to_streams, dim3((n + 255) / 256), dim3(256), 0, s, emb, T, E, streams);
}

void launch_add_inplace(hipStream_t s, float* dst, const float* src, int n) {
    hipLaunchKernelGGL(k_add_inplace, dim3((n + 255) / 256), dim3(256), 0, s, dst, src, n);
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
    hipLaunchKernelGGL(k_sparse_mqa_splitk, dim3(n_splits, n_head, T), dim3(32), 0, s,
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
                               float* out_sum) {
    (void) hipMemsetAsync(out_sum, 0, (size_t) T * latent * sizeof(float), s);
    if (!gpu_up_qs || !gpu_down_qs) return;
    const int n_pairs = T * top_k;
    hipLaunchKernelGGL(k_mxfp4_up_soa, dim3((exp_ff + 15) / 16, n_pairs), dim3(128), 0, s,
                       gpu_up_qs, gpu_up_e, exp_vram_idx, x_latent, topk_ids, T, top_k, latent, exp_ff, clamp_scale,
                       sc.moe_hid);
    hipLaunchKernelGGL(k_mxfp4_down_soa, dim3((latent + 15) / 16, n_pairs), dim3(128), 0, s,
                       gpu_down_qs, gpu_down_e, exp_vram_idx, sc.moe_hid, topk_ids, topk_w, T, top_k, latent, exp_ff,
                       out_sum);
}

void launch_mxfp4_moe_vram_soa_grouped(hipStream_t s, GpuScratch& sc,
                                       const uint4* gpu_up_qs, const uint8_t* gpu_up_e,
                                       const uint4* gpu_down_qs, const uint8_t* gpu_down_e,
                                       const int32_t* d_grp_slot, const int32_t* d_grp_toks, const int32_t* d_grp_pairs,
                                       const float* d_grp_w, const int32_t* d_grp_cnt, int n_groups,
                                       const float* x_latent, int T, int latent, int exp_ff, float clamp_scale,
                                       float* out_sum) {
    (void) hipMemsetAsync(out_sum, 0, (size_t) T * latent * sizeof(float), s);
    if (!gpu_up_qs || !gpu_down_qs || n_groups <= 0) return;
    hipLaunchKernelGGL(k_mxfp4_up_soa_grouped8, dim3((exp_ff + 3) / 4, n_groups), dim3(128), 0, s,
                       gpu_up_qs, gpu_up_e, d_grp_slot, d_grp_toks, d_grp_pairs, d_grp_cnt, x_latent,
                       n_groups, latent, exp_ff, clamp_scale, sc.moe_hid);
    hipLaunchKernelGGL(k_mxfp4_down_soa_grouped8, dim3((latent + 3) / 4, n_groups), dim3(128), 0, s,
                       gpu_down_qs, gpu_down_e, d_grp_slot, d_grp_toks, d_grp_pairs, d_grp_w, d_grp_cnt, sc.moe_hid,
                       n_groups, latent, exp_ff, out_sum);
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
                                        int n_groups, const float* x_latent, int T, int latent, int exp_ff,
                                        float clamp_scale, float* out_sum) {
    (void) hipMemsetAsync(out_sum, 0, (size_t) T * latent * sizeof(float), s);
    if (!gpu_up_qs || !gpu_down_qs || n_groups <= 0) return;
    const int n_xblk = (T * latent) >> 5;
    int8_t* x_q = reinterpret_cast<int8_t*>(sc.bf16_a);
    float* x_d = reinterpret_cast<float*>(sc.bf16_b);
    hipLaunchKernelGGL(k_quant_f32_to_q8_soa, dim3((n_xblk + 7) / 8), dim3(256), 0, s,
                       x_latent, x_q, x_d, n_xblk);
    hipLaunchKernelGGL(k_iq2xxs_up_soa_grouped8, dim3((exp_ff + 7) / 8, n_groups), dim3(128), 0, s,
                       gpu_up_qs, gpu_up_d, d_grp_slot, d_grp_toks, d_grp_pairs, d_grp_cnt,
                       reinterpret_cast<const int*>(x_q), x_d, n_groups, latent, exp_ff, clamp_scale, sc.moe_hid);
    const int n_hblk = (T * 10 * exp_ff) >> 5;
    hipLaunchKernelGGL(k_quant_f32_to_q8_soa, dim3((n_hblk + 7) / 8), dim3(256), 0, s,
                       sc.moe_hid, sc.moe_q8, sc.moe_d8, n_hblk);
    hipLaunchKernelGGL(k_iq2xxs_down_soa_grouped8, dim3((latent + 7) / 8, n_groups), dim3(256), 0, s,
                       gpu_down_qs, gpu_down_d, d_grp_slot, d_grp_toks, d_grp_pairs, d_grp_w, d_grp_cnt,
                       reinterpret_cast<const int*>(sc.moe_q8), sc.moe_d8, n_groups, latent, exp_ff, out_sum);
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

}  // namespace almond::mistral
