// src/hy4/hy4_exl3.cu - Hy4-flash routed experts from an EXL3 pack through the EXL3 kernels in src/exl3 (see the header).
//
// One call per MoE layer and step (ggml_ext_moe, on the layer's card and stream): the routes come to the host (the
// EXL3 entries take host descriptors in route order), x goes to F16, then
//   - up to kSmallRoutes routes (decode, the MTP verify): exl3_moe_rows_indexed, all routes in one call, then the
//     router-weighted sum per token;
//   - more (a prompt step): grouped by expert, each expert's rows through exl3_moe_group_wmma (the matrix cores;
//     exl3_moe_group_gemm when it declines), each group's rows weighted and added into their tokens.
// Every route's FFN is the pack's own arithmetic; only the order of the weighted sum differs from the GGUF path.
#include "almond/core/expert_map.hpp"
#include "hy4_exl3.hpp"

#if defined(ALMOND_HY4_EXL3)

#include "almond/exl3/artifact/exl3_model.hpp"
#include "almond/exl3/core/exl3_cache_policy.hpp"
#include "almond/exl3/kernels/cpu/exl3_moe.hpp"
#include "almond/exl3/kernels/exl3.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <map>
#include <memory>
#include <array>
#include <type_traits>
#include <vector>

// ---- ported from nasone32/Strata-EXL3-fork src/program/hy4_exl3_hip.hip (MIT, Niko1221 and the Strata contributors):
// the gfx11 K3 mul1 grouped expert chain for the 1536-wide Hy4 routed experts, the code unchanged
namespace k3 {
__device__ __forceinline__ float hy4_shfl_xor(float v, int mask) {
#if (defined(__GFX11__) || defined(__GFX12__)) && !defined(ALMOND_HIP_NO_DPP)
    if (__builtin_constant_p(mask)) {
        int b = __builtin_bit_cast(int, v);
        if (mask == 16) return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(b, b, 0x76543210, 0xfedcba98, false, false));
        if (mask == 8)  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, b, 0x168, 0xf, 0xf, false));
        if (mask == 4)  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, b, 0x164, 0xf, 0xf, false));
        if (mask == 2)  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, b, 0x162, 0xf, 0xf, false));
        if (mask == 1)  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, b, 0x161, 0xf, 0xf, false));
    }
#endif
    return __shfl_xor(v, mask, 32);
}
constexpr int HAD = 128; constexpr float Unit = 0.08838834764831845f;
constexpr int Dim = 1536, MaxRoutes = 128;
constexpr int kK3Tiles = Dim / 16; constexpr int kK3Parts = 6;
struct Mat { const uint16_t* trellis; const uint16_t* suh; const uint16_t* svh; int ki, nj, words; };
struct GroupDesc {
    Mat gate, up, down;
    int32_t first;
    int32_t rows;
};


__device__ __forceinline__ float dev_h2f(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// The 128-point Hadamard in place, exl3.cu's butterfly.
__device__ __forceinline__ void hadamard(float* b, int t) {
    for (int step = 1; step < HAD; step <<= 1) {
        if ((t & step) == 0) {
            const float a = b[t], d = b[t | step];
            b[t] = a + d;
            b[t | step] = a - d;
        }
        __syncthreads();
    }
}

// Hy4's routed SwiGLU, the CPU tier's: with a positive clamp silu(min(clamp, g)) * clamp(u, -clamp,
// clamp); otherwise silu(g) * u.
__device__ __forceinline__ float swiglu(float g, float u, float clamp) {
    if (!(clamp > 0.f)) return g / (1.f + expf(-g)) * u;
    const float gv = fminf(clamp, g), uv = fminf(clamp, fmaxf(-clamp, u));
    return gv / (1.f + expf(-gv)) * uv;
}

using HalfPair = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float rdna_dot2(uint32_t a, uint32_t b, float c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(HalfPair, a),
                                  __builtin_bit_cast(HalfPair, b), c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint32_t rdna_raw_pair_mul1(uint32_t w0, uint32_t w1) {
#if defined(__GFX11__)
    const uint32_t ha = (w0 & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t hb = (w1 & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t s = __builtin_amdgcn_sad_u8(ha, 0u, 0x64006400u);
    return __builtin_amdgcn_sad_hi_u8(hb, 0u, s);
#else
    (void)w0; (void)w1;
    return 0;
#endif
}

__device__ __forceinline__ uint32_t rdna_alignbit(uint32_t a, uint32_t b, uint32_t s) {
#if defined(__GFX11__)
    return __builtin_amdgcn_alignbit(a, b, s);
#else
    (void)a; (void)b; (void)s;
    return 0;
#endif
}

__device__ __forceinline__ void rdna_sched_barrier() {
#if defined(__GFX11__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

// RDNA3 native grouped K3 mul1 GEMV:
// - When FUSED_PRE is true (gate|up), gridDim.z = 2 * num_groups (0..G-1 = gate, G..2G-1 = up),
//   and each active warp (0..rows-1) runs the 2-block H128 register-shuffle prologue directly on
//   x_dev[rows_dev[first + r]] * m.suh before packing slices[r] into LDS (saving a kernel launch
//   and global xh write/read).
// - When FUSED_PRE is false (down), gridDim.z = num_groups and slices[r] come from mid_pairs.
// - Decodes each 16x16 K3 mul1 trellis tile ONCE in registers with 4-tile prefetch + v_alignbit_b32
//   + v_sad_u8/hi_u8, and dots it against all live rows (1..MAX_ROWS) in the group via v_dot2_f32_f16.
template <int MAX_ROWS, bool FUSED_PRE, bool BAND8>
__global__ __launch_bounds__(256) void rdna_k3_grouped_kernel(
        const float* __restrict__ x_dev, size_t x_stride, const int32_t* __restrict__ rows_dev,
        const uint32_t* __restrict__ xh_pairs, const float* __restrict__ xh_scale,
        const GroupDesc* __restrict__ groups, int num_groups,
        float* __restrict__ z) {
    constexpr int kWords = 24;               // 256 * 3 / 32 dwords per 16x16 K3 tile
    constexpr int kPartTiles = kK3Tiles / kK3Parts; // 16 k-tiles = 256 elements = 128 half2 pairs
    __shared__ uint32_t slices[MAX_ROWS][kPartTiles * 8];
    __shared__ float sh_scale[MAX_ROWS];

    const int tid = int(threadIdx.x);
    const int bz = int(blockIdx.z);
    const int g = (!FUSED_PRE || bz < num_groups) ? bz : (bz - num_groups);
    const GroupDesc gd = groups[g];
    if (gd.rows <= 0) return;            // Almond: the decode step's grid is sized for one group a route; the rest are empty
    const Mat m = !FUSED_PRE ? gd.down : (bz >= num_groups ? gd.up : gd.gate);
    const int first = gd.first;
    const int rows = gd.rows < MAX_ROWS ? gd.rows : MAX_ROWS;

    const int lane = tid & 31, wave = tid >> 5;
    const int part = int(blockIdx.y);
    const int kt0 = part * kPartTiles, kt1 = kt0 + kPartTiles;
    const int nt = int(blockIdx.x) * 8 + wave;

    if constexpr (FUSED_PRE) {
        (void)xh_pairs;
        (void)xh_scale;
        if (wave < rows) {
            const float* xrow = x_dev + size_t(rows_dev[first + wave]) * x_stride + kt0 * 16;
            const uint16_t* suh = m.suh + kt0 * 16;
            float raw[2][4];
            float amax = 0.f;
            #pragma unroll
            for (int rd = 0; rd < 2; ++rd) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int pos = rd * 128 + lane + 32 * i;
                    float v = xrow[pos] * dev_h2f(suh[pos]);
                    #pragma unroll
                    for (int s = 1; s < 32; s <<= 1) {
                        const float d = hy4_shfl_xor(v, s);
                        v = (lane & s) ? (d - v) : (v + d);
                    }
                    raw[rd][i] = v;
                }
                const float a0 = raw[rd][0], a1 = raw[rd][1], a2 = raw[rd][2], a3 = raw[rd][3];
                raw[rd][0] = a0 + a1;
                raw[rd][1] = a0 - a1;
                raw[rd][2] = a2 + a3;
                raw[rd][3] = a2 - a3;
                const float c0 = raw[rd][0], c1 = raw[rd][1], c2 = raw[rd][2], c3 = raw[rd][3];
                raw[rd][0] = (c0 + c2) * Unit;
                raw[rd][1] = (c1 + c3) * Unit;
                raw[rd][2] = (c0 - c2) * Unit;
                raw[rd][3] = (c1 - c3) * Unit;
                #pragma unroll
                for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(raw[rd][i]));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, hy4_shfl_xor(amax, o));
            const float sc = (amax > 0.f) ? (amax * (1.f / 32.f)) : 1.f;
            const float inv = (amax > 0.f) ? (32.f / amax) : 0.f;
            if (lane == 0) sh_scale[wave] = sc;
            #pragma unroll
            for (int rd = 0; rd < 2; ++rd) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = raw[rd][i] * inv;
                    const float nx = __shfl_down(v, 1, 32);
                    if ((lane & 1) == 0) {
                        const uint16_t lo = __half_as_ushort(__float2half_rn(v));
                        const uint16_t hi = __half_as_ushort(__float2half_rn(nx));
                        slices[wave][rd * 64 + (lane >> 1) + 16 * i] = uint32_t(lo) | (uint32_t(hi) << 16);
                    }
                }
            }
        }
    } else {
        (void)x_dev;
        (void)x_stride;
        (void)rows_dev;
        // Stage the group's live rows for this K-partition into LDS (128 uint32 half2 pairs per row).
        for (int mm = 0; mm < rows; ++mm) {
            const uint32_t* src = xh_pairs + size_t(first + mm) * (Dim / 2) + kt0 * 8;
            if (tid < kPartTiles * 8) slices[mm][tid] = src[tid];
        }
        if (tid < rows) sh_scale[tid] = xh_scale[first + tid];
    }
    __syncthreads();

    const uint32_t* tr = reinterpret_cast<const uint32_t*>(m.trellis);
    const int bf0 = 3 * (8 * lane + 1) - 16 + kWords * 32;
    const int bf1 = bf0 + 12;
    const int w0a = (bf0 >> 5) % kWords, w0b = ((bf0 + 24) >> 5) % kWords;
    const int w1a = (bf1 >> 5) % kWords, w1b = ((bf1 + 24) >> 5) % kWords;
    const uint32_t sh0 = uint32_t(32 * ((bf0 + 24) >> 5) + 7 - bf0);
    const uint32_t sh1 = uint32_t(32 * ((bf1 + 24) >> 5) + 7 - bf1);

    uint32_t pf0[4], pf1[4], pf2[4], pf3[4];
    auto load = [&](int kt, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
        a = b = c = d = 0;
        if (kt >= kt1 || nt >= kK3Tiles) return;
        const uint32_t* tw = BAND8
                                 ? (tr + (size_t(blockIdx.x) * kK3Tiles * 8 + size_t(kt) * 8 + size_t(wave)) * kWords)
                                 : (tr + (size_t(kt) * kK3Tiles + size_t(nt)) * kWords);
        a = tw[w0a]; b = tw[w0b];
        c = tw[w1a]; d = tw[w1b];
    };
    #pragma unroll
    for (int p = 0; p < 4; ++p) load(kt0 + p, pf0[p], pf1[p], pf2[p], pf3[p]);

    float acc0[MAX_ROWS], acc1[MAX_ROWS], xsum[MAX_ROWS];
    #pragma unroll
    for (int mm = 0; mm < MAX_ROWS; ++mm) acc0[mm] = acc1[mm] = xsum[mm] = 0.f;

    const int lane_pair = lane & 3;
    for (int kt = kt0; kt < kt1; ++kt) {
        const int at = (kt - kt0) & 3;
        const uint32_t a = pf0[at], b = pf1[at], c = pf2[at], d = pf3[at];
        load(kt + 4, pf0[at], pf1[at], pf2[at], pf3[at]);
        rdna_sched_barrier();

        const uint32_t run0 = rdna_alignbit(a, b, sh0);
        const uint32_t run1 = rdna_alignbit(c, d, sh1);
        const uint32_t w0 = rdna_raw_pair_mul1(run0 >> 9, run0 >> 6);
        const uint32_t w1 = rdna_raw_pair_mul1(run0 >> 3, run0);
        const uint32_t w2 = rdna_raw_pair_mul1(run1 >> 9, run1 >> 6);
        const uint32_t w3 = rdna_raw_pair_mul1(run1 >> 3, run1);

        const int p0 = (kt - kt0) * 8 + lane_pair;
        const int p1 = p0 + 4;
        #pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            const uint32_t x0 = slices[mm][p0];
            const uint32_t x1 = slices[mm][p1];
            acc0[mm] = rdna_dot2(w0, x0, acc0[mm]);
            acc0[mm] = rdna_dot2(w1, x1, acc0[mm]);
            acc1[mm] = rdna_dot2(w2, x0, acc1[mm]);
            acc1[mm] = rdna_dot2(w3, x1, acc1[mm]);
            xsum[mm] += dev_h2f(uint16_t(x0)) + dev_h2f(uint16_t(x0 >> 16)) +
                        dev_h2f(uint16_t(x1)) + dev_h2f(uint16_t(x1 >> 16));
        }
    }

    #pragma unroll
    for (int delta = 1; delta <= 2; delta <<= 1) {
        #pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            acc0[mm] += hy4_shfl_xor(acc0[mm], delta);
            acc1[mm] += hy4_shfl_xor(acc1[mm], delta);
            xsum[mm] += hy4_shfl_xor(xsum[mm], delta);
        }
    }

    if ((lane & 3) == 0 && nt < kK3Tiles) {
        const int col = nt * 16 + (lane >> 2);
        const int route_offset = (FUSED_PRE && bz >= num_groups) ? MaxRoutes : 0;
        #pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            const int r_idx = route_offset + first + mm;
            const float sc = sh_scale[mm];
            float* dst = z + (size_t(r_idx) * kK3Parts + part) * Dim + col;
            dst[0] = fmaf(acc0[mm], 0.00676727294921875f, xsum[mm] * -10.3828125f) * sc;
            dst[8] = fmaf(acc1[mm], 0.00676727294921875f, xsum[mm] * -10.3828125f) * sc;
        }
    }
}

template <bool FUSED_PRE>
void launch_rdna_k3_grouped(int max_grows, bool band8, dim3 grid, hipStream_t st,
                            const float* x_dev, size_t x_stride, const int32_t* rows_dev,
                            const uint32_t* xp, const float* xs, const GroupDesc* groups_dev,
                            int num_groups, float* z_out) {
    auto go = [&](auto mr, auto b8) {
        rdna_k3_grouped_kernel<decltype(mr)::value, FUSED_PRE, decltype(b8)::value><<<grid, 256, 0, st>>>(
            x_dev, x_stride, rows_dev, xp, xs, groups_dev, num_groups, z_out);
    };
    auto by_rows = [&](auto b8) {
        if (max_grows <= 1) go(std::integral_constant<int, 1>{}, b8);
        else if (max_grows <= 2) go(std::integral_constant<int, 2>{}, b8);
        else if (max_grows <= 4) go(std::integral_constant<int, 4>{}, b8);
        else go(std::integral_constant<int, 8>{}, b8);
    };
    if (band8) by_rows(std::true_type{});
    else by_rows(std::false_type{});
}


// One 256-thread block per sorted route r: reduces gate and up partitions, runs H128 + svh on both,
// applies Hy4's clamped SwiGLU, scales by down.suh, runs H128, and packs normalized FP16 pairs for down.
__global__ __launch_bounds__(256) void middle_grouped_f16_kernel(
        const float* __restrict__ zg, const float* __restrict__ zu,
        const Mat* __restrict__ mats, float clamp,
        uint32_t* __restrict__ mid_pairs, float* __restrict__ mid_scale) {
    __shared__ float bfly[2][HAD];
    __shared__ float smax[256];
    const int tid = int(threadIdx.x);
    const int r = int(blockIdx.x);
    const int half = tid >> 7, t = tid & 127;
    const uint16_t* g_svh = mats[3 * r].svh;
    const uint16_t* u_svh = mats[3 * r + 1].svh;
    const uint16_t* d_suh = mats[3 * r + 2].suh;

    if (!g_svh) return;
    float vals[6];
    float local_max = 0.f;
    #pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * HAD + t;
        float g = zg[size_t(r) * kK3Parts * Dim + idx];
        float u = zu[size_t(r) * kK3Parts * Dim + idx];
        #pragma unroll
        for (int k = 1; k < kK3Parts; ++k) {
            g += zg[(size_t(r) * kK3Parts + k) * Dim + idx];
            u += zu[(size_t(r) * kK3Parts + k) * Dim + idx];
        }
        #pragma unroll
        for (int step = 1; step < HAD; step <<= 1) {
            __syncthreads();
            bfly[half][t] = g;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            g = (t & step) ? (d - g) : (d + g);
        }
        const float gate = g * Unit * dev_h2f(g_svh[idx]);

        #pragma unroll
        for (int step = 1; step < HAD; step <<= 1) {
            __syncthreads();
            bfly[half][t] = u;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            u = (t & step) ? (d - u) : (d + u);
        }
        const float up = u * Unit * dev_h2f(u_svh[idx]);

        float m = swiglu(gate, up, clamp) * dev_h2f(d_suh[idx]);
        #pragma unroll
        for (int step = 1; step < HAD; step <<= 1) {
            __syncthreads();
            bfly[half][t] = m;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            m = (t & step) ? (d - m) : (d + m);
        }
        m *= Unit;
        vals[p] = m;
        local_max = fmaxf(local_max, fabsf(m));
    }
    smax[tid] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
        __syncthreads();
    }
    const float amax = smax[0];
    const float scale = (amax > 0.f) ? (amax * (1.f / 32.f)) : 1.f;
    const float inv_scale = (amax > 0.f) ? (32.f / amax) : 0.f;
    if (tid == 0) mid_scale[r] = scale;

    uint16_t* dst16 = reinterpret_cast<uint16_t*>(mid_pairs + size_t(r) * (Dim / 2));
    #pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * HAD + t;
        dst16[idx] = __half_as_ushort(__float2half_rn(vals[p] * inv_scale));
    }
}


// Device-resident postscale: reduces down partitions, applies H128 + down.svh, and scatters FP32
// directly into `parts_dev + dst_slots[r] * Dim` in VRAM (matching the FP16-rounded chain arithmetic).
__global__ __launch_bounds__(256) void postscale_scatter_f32_kernel(
        const float* __restrict__ z_down, const Mat* __restrict__ mats,
        const int32_t* __restrict__ dst_slots, float* __restrict__ parts_dev) {
    __shared__ float bfly[2][HAD];
    const int tid = int(threadIdx.x);
    const int r = int(blockIdx.x);
    const int dst_r = dst_slots[r];
    if (dst_r < 0) return;
    const int half = tid >> 7, t = tid & 127;
    const uint16_t* svh = mats[3 * r + 2].svh;
    float* dst = parts_dev + size_t(dst_r) * Dim;

    #pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * HAD + t;
        float v = z_down[size_t(r) * kK3Parts * Dim + idx];
        #pragma unroll
        for (int k = 1; k < kK3Parts; ++k) v += z_down[(size_t(r) * kK3Parts + k) * Dim + idx];
        #pragma unroll
        for (int step = 1; step < HAD; step <<= 1) {
            __syncthreads();
            bfly[half][t] = v;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            v = (t & step) ? (d - v) : (d + v);
        }
        dst[idx] = v * Unit * dev_h2f(svh[idx]);
    }
}
}  // namespace k3

// ---- ported from nasone32/Strata-EXL3-fork src/program/hy4_prefill_moe.cuh and hy4_prefill_dense.cuh (MIT, Niko1221
// and the Strata contributors): the batched WMMA K3 mul1 MoE of the prompt path, the code unchanged
namespace pf {
constexpr int F = 1536; constexpr int kHad = 128; constexpr float kUnit = 0.08838834764831845f;
constexpr int kWmmaBatchCap = 4096;
using h16_vec = _Float16 __attribute__((ext_vector_type(16)));
using f8_vec = float __attribute__((ext_vector_type(8)));
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float dh2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint16_t f16b(float f) { return __half_as_ushort(__float2half_rn(f)); }
__device__ __forceinline__ int wmma_row(int e, int hi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return 8 * hi + e;
#else
    return 2 * e + hi;
#endif
}

__device__ __forceinline__ f8_vec wmma_f16(h16_vec a, h16_vec b, f8_vec c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using h8_vec = _Float16 __attribute__((ext_vector_type(8)));
    const int hi = (int(threadIdx.x) >> 4) & 1;
    uint32_t au[8], bu[8];
    __builtin_memcpy(au, &a, sizeof(au));
    __builtin_memcpy(bu, &b, sizeof(bu));
    const uint32_t a4[4] = {hi ? au[4] : au[0], hi ? au[5] : au[1], hi ? au[6] : au[2], hi ? au[7] : au[3]};
    const uint32_t b4[4] = {hi ? bu[4] : bu[0], hi ? bu[5] : bu[1], hi ? bu[6] : bu[2], hi ? bu[7] : bu[3]};
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
        __builtin_bit_cast(h8_vec, a4), __builtin_bit_cast(h8_vec, b4), c);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}
struct PfMat {
    const uint16_t* trellis;
    const uint16_t* suh;
    const uint16_t* svh;
    int32_t ki;
    int32_t nj;
    int32_t words;
};

struct PfGroup {
    PfMat gate;
    PfMat up;
    PfMat down;
    int32_t first;
    int32_t rows;
};
__device__ __forceinline__ float pf_clamped_swiglu(float g, float u, float clamp) {
    if (!(clamp > 0.0f)) return (g / (1.0f + expf(-g))) * u;
    const float gv = fminf(clamp, g);
    const float uv = fminf(clamp, fmaxf(-clamp, u));
    return (gv / (1.0f + expf(-gv))) * uv;
}

__global__ void pf_clamped_swiglu_f16_kernel(
        const uint16_t* __restrict__ g, const uint16_t* __restrict__ u,
        uint16_t* __restrict__ h_out, float clamp, int64_t total_elems) {
    const int64_t i = int64_t(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= total_elems) return;
    h_out[i] = f16b(pf_clamped_swiglu(dh2f(g[i]), dh2f(u[i]), clamp));
}

// =====================================================================================================
//  Self-contained K3 mul1 WMMA MoE (stg_slots = 9, K = 32 paired MMA, Band-8 + Native)
// =====================================================================================================

__device__ __forceinline__ uint32_t pf_funnel(uint32_t lo, uint32_t hi, int shift) {
    return uint32_t(((uint64_t(hi) << 32) | uint64_t(lo)) >> shift);
}

__device__ __forceinline__ uint32_t pf_bytesum(uint32_t x, uint32_t add) {
#if defined(__GFX11__) && __has_builtin(__builtin_amdgcn_sudot4)
    return uint32_t(__builtin_amdgcn_sudot4(false, x, false, 0x01010101u, add, false));
#else
    return (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24) + add;
#endif
}

__device__ __forceinline__ __half2 pf_mul1_h2(uint32_t x0, uint32_t x1) {
    x0 *= 0x83DCD12Du;
    x1 *= 0x83DCD12Du;
    const uint16_t s0 = uint16_t(pf_bytesum(x0, 0x6400u));
    const uint16_t s1 = uint16_t(pf_bytesum(x1, 0x6400u));
    return __hfma2(__halves2half2(__ushort_as_half(s0), __ushort_as_half(s1)),
                   __half2half2(__ushort_as_half(uint16_t(0x1eeeu))),
                   __half2half2(__ushort_as_half(uint16_t(0xc931u))));
}

struct PfFrag {
    __half2 v[2];
};

__device__ __forceinline__ void pf_decode_k3_mul1(const uint32_t* ptr, int offset, PfFrag& f0, PfFrag& f1) {
    const int b1 = (offset + 257) * 3;
    const int b0 = b1 - 16;
    const int b2 = b1 + 3 * 7;
    const int i0 = b0 / 32, i2 = (b2 - 1) / 32;
    const int shift = (i2 + 1) * 32 - b2;
    const uint32_t lo = ptr[i2 % 24], hi = ptr[i0 % 24];
    const uint32_t w7 = pf_funnel(lo, hi, shift);
    const uint32_t w6 = w7 >> 3, w5 = w6 >> 3, w4 = w5 >> 3;
    const uint32_t w3 = pf_funnel(lo, hi, shift + 12);
    const uint32_t w2 = w3 >> 3, w1 = w2 >> 3, w0 = w1 >> 3;
    f0.v[0] = pf_mul1_h2(w0 & 0xffffu, w1 & 0xffffu);
    f0.v[1] = pf_mul1_h2(w2 & 0xffffu, w3 & 0xffffu);
    f1.v[0] = pf_mul1_h2(w4 & 0xffffu, w5 & 0xffffu);
    f1.v[1] = pf_mul1_h2(w6 & 0xffffu, w7 & 0xffffu);
}

// Gather input rows, fold suh and 128-point Hadamard via warp shuffles, emit FP16.
// Note: pass input_rows = nullptr for `down` (projection == 2) since wmma_h is already route-major!
template <bool BATCHED>
__global__ void pf_gather_h128_f16_kernel(
        const uint16_t* __restrict__ x, const int32_t* __restrict__ input_rows,
        const uint16_t* __restrict__ suh, uint16_t* __restrict__ out, int in_features,
        const PfGroup* __restrict__ groups, int projection) {
    int route = int(blockIdx.y);
    if constexpr (BATCHED) {
        const PfGroup group = groups[blockIdx.z];
        if (route >= group.rows) return;
        route += group.first;
        suh = (projection == 0 ? group.gate : (projection == 1 ? group.up : group.down)).suh;
    }
    const int lane = int(threadIdx.x);
    const uint16_t* src = x + size_t(input_rows ? input_rows[route] : route) * in_features;
    uint16_t* dst = out + size_t(route) * in_features;
    const int base = int(blockIdx.x) * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = dh2f(src[base + i]) * dh2f(suh[base + i]);
    float h0 = v[0] + v[1], h1 = v[0] - v[1], h2 = v[2] + v[3], h3 = v[2] - v[3];
    const float s0 = h0 + h2, d0 = h1 + h3, s1 = h0 - h2, d1 = h1 - h3;
    h0 = s0; h1 = d0; h2 = s1; h3 = d1;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float p0 = k3::hy4_shfl_xor(h0, mask);
        const float p1 = k3::hy4_shfl_xor(h1, mask);
        const float p2 = k3::hy4_shfl_xor(h2, mask);
        const float p3 = k3::hy4_shfl_xor(h3, mask);
        h0 = (lane & mask ? -h0 : h0) + p0;
        h1 = (lane & mask ? -h1 : h1) + p1;
        h2 = (lane & mask ? -h2 : h2) + p2;
        h3 = (lane & mask ? -h3 : h3) + p3;
    }
    dst[base + 0] = f16b(h0 * kUnit);
    dst[base + 1] = f16b(h1 * kUnit);
    dst[base + 2] = f16b(h2 * kUnit);
    dst[base + 3] = f16b(h3 * kUnit);
}

template <int ROW_TILES, bool BATCHED, int STG_SLOTS, bool BAND8>
__global__ void __launch_bounds__(512) pf_routed_wmma_k3_kernel(
        const uint16_t* __restrict__ input16, const uint16_t* __restrict__ trellis,
        float* __restrict__ output, int rows, int in_features, int out_features,
        const PfGroup* __restrict__ groups, int projection) {
    if constexpr (BATCHED) {
        const PfGroup group = groups[blockIdx.z];
        const PfMat m = projection == 0 ? group.gate : (projection == 1 ? group.up : group.down);
        input16 += size_t(group.first) * in_features;
        output += size_t(group.first) * out_features;
        trellis = m.trellis;
        rows = group.rows;
    }

    constexpr int kWarps = 16;
    constexpr int kChunk = 16;
    constexpr int kWords16 = 48; // 16 * 3 uint16 words per K3 tile
    // STG_SLOTS 12 (the default; HY4_PF_RMTILE=0 the 9 of before): rows 48 bytes apart, so a lane reads its eight pairs as two 16-byte loads
    alignas(16) __shared__ __half2 sh_a[kChunk][16 * ROW_TILES][STG_SLOTS];

    const int lane = int(threadIdx.x) & 31, wave = int(threadIdx.x) >> 5;
    const int lo = lane & 15, hi = lane >> 4;
    const int rows_total = in_features >> 4;
    const int subtile = int(blockIdx.y) * kWarps + wave;
    const bool active = subtile * 16 < out_features;

    for (int base_m = int(blockIdx.x) * 16 * ROW_TILES; base_m < rows; base_m += int(gridDim.x) * 16 * ROW_TILES) {
        const int match_count = min(16 * ROW_TILES, rows - base_m);
        f8_vec acc[ROW_TILES];
#pragma unroll
        for (int rt = 0; rt < ROW_TILES; ++rt) acc[rt] = f8_vec{0, 0, 0, 0, 0, 0, 0, 0};

        for (int kc = 0; kc < rows_total; kc += kChunk) {
            const int kct = min(kChunk, rows_total - kc);
            const __half2 zero2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            for (int i = int(threadIdx.x); i < kct * 16 * ROW_TILES * 8; i += 512) {
                const int p = i & 7;
                const int m = (i >> 3) % (16 * ROW_TILES);
                const int k = i / (16 * ROW_TILES * 8);
                const int m_idx = m < match_count ? (base_m + m) : -1;
                sh_a[k][m][p] = m_idx < 0 ? zero2
                                          : *reinterpret_cast<const __half2*>(
                                                input16 + size_t(m_idx) * in_features + (kc + k) * 16 + p * 2);
            }
            __syncthreads();

            int k = 0;
            for (; k + 1 < kct; k += 2) { // K = 32 paired MMA
                uint32_t d00[2] = {0, 0}, d01[2] = {0, 0}, d10[2] = {0, 0}, d11[2] = {0, 0};
                if (active) {
#pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        const uint32_t* packed;
                        if constexpr (BAND8) {
                            packed = reinterpret_cast<const uint32_t*>(
                                trellis + ((size_t(subtile >> 3) * rows_total * 8 +
                                            size_t(kc + k + step) * 8 + size_t(subtile & 7)) * kWords16));
                        } else {
                            packed = reinterpret_cast<const uint32_t*>(
                                trellis + (size_t(kc + k + step) * (out_features >> 4) + size_t(subtile)) * kWords16);
                        }
                        PfFrag f0, f1;
                        pf_decode_k3_mul1(packed, lane * 8, f0, f1);
                        d00[step] = __builtin_bit_cast(uint32_t, f0.v[0]);
                        d01[step] = __builtin_bit_cast(uint32_t, f0.v[1]);
                        d10[step] = __builtin_bit_cast(uint32_t, f1.v[0]);
                        d11[step] = __builtin_bit_cast(uint32_t, f1.v[1]);
                    }
                }
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    uint32_t bw[8];
#pragma unroll
                    for (int group = 0; group < 4; ++group) {
                        const int src_lane = 4 * (lo & 7) + group;
                        const uint32_t v00 = __shfl(d00[step], src_lane, 32);
                        const uint32_t v01 = __shfl(d01[step], src_lane, 32);
                        const uint32_t v10 = __shfl(d10[step], src_lane, 32);
                        const uint32_t v11 = __shfl(d11[step], src_lane, 32);
                        bw[group] = lo < 8 ? v00 : v10;
                        bw[4 + group] = lo < 8 ? v01 : v11;
                    }
                    const h16_vec b = __builtin_bit_cast(h16_vec, bw);
#pragma unroll
                    for (int rt = 0; rt < ROW_TILES; ++rt) {
                        uint32_t aw[8];
                        const int m = rt * 16 + lo;
                        if constexpr (STG_SLOTS % 4 == 0) {
                            const uint4 q0 = *reinterpret_cast<const uint4*>(&sh_a[k + step][m][0]);
                            const uint4 q1 = *reinterpret_cast<const uint4*>(&sh_a[k + step][m][4]);
                            aw[0] = q0.x; aw[1] = q0.y; aw[2] = q0.z; aw[3] = q0.w;
                            aw[4] = q1.x; aw[5] = q1.y; aw[6] = q1.z; aw[7] = q1.w;
                        } else {
#pragma unroll
                            for (int pair = 0; pair < 8; ++pair)
                                aw[pair] = __builtin_bit_cast(uint32_t, sh_a[k + step][m][pair]);
                        }
                        const h16_vec a = __builtin_bit_cast(h16_vec, aw);
                        if constexpr (STG_SLOTS % 4 == 0) {
                            // the matrix op at a higher wave priority (the order of the sums does not change)
                            __builtin_amdgcn_s_setprio(1);
                            acc[rt] = wmma_f16(a, b, acc[rt]);
                            __builtin_amdgcn_s_setprio(0);
                            __builtin_amdgcn_sched_barrier(0);
                        } else {
                            acc[rt] = wmma_f16(a, b, acc[rt]);
                        }
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int rt = 0; rt < ROW_TILES; ++rt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rel = rt * 16 + wmma_row(e, hi);
                if (active && rel < match_count) {
                    output[size_t(base_m + rel) * out_features + subtile * 16 + lo] = acc[rt][e];
                }
            }
        }
    }
}

template <bool BATCHED>
__global__ void pf_postscale_rows_f16_kernel(
        const float* __restrict__ z, const uint16_t* __restrict__ svh, uint16_t* __restrict__ y,
        int n, const PfGroup* __restrict__ groups, int projection) {
    __shared__ float b[kHad];
    int r = int(blockIdx.y);
    if constexpr (BATCHED) {
        const PfGroup group = groups[blockIdx.z];
        if (r >= group.rows) return;
        r += group.first;
        svh = (projection == 0 ? group.gate : group.up).svh;
    }
    const int t = int(threadIdx.x), idx = int(blockIdx.x) * kHad + t;
    b[t] = z[size_t(r) * n + idx];
    __syncthreads();
    for (int step = 1; step < kHad; step <<= 1) {
        if ((t & step) == 0) {
            const float a = b[t], d = b[t | step];
            b[t] = a + d;
            b[t | step] = a - d;
        }
        __syncthreads();
    }
    y[size_t(r) * n + idx] = f16b(b[t] * kUnit * dh2f(svh[idx]));
}

// Output-side Hadamard + down.svh, scattering either FP32 (Main GPU 0 -> parts_d) or
// normalized FP16 + scale (Peer GPU 1 -> peer_rows16 + peer_scales).
template <bool BATCHED, bool SCALED_F16>
__global__ void __launch_bounds__(256) pf_postscale_rows_scatter_kernel(
        const float* __restrict__ z, const uint16_t* __restrict__ svh,
        const PfGroup* __restrict__ groups, const int32_t* __restrict__ destinations,
        float* __restrict__ out_f32, uint16_t* __restrict__ out_f16, float* __restrict__ out_scales) {
    __shared__ float bfly[2][kHad];
    __shared__ float smax[256];

    int r = int(blockIdx.x);
    if constexpr (BATCHED) {
        const PfGroup group = groups[blockIdx.y];
        if (r >= group.rows) return;
        r += group.first;
        svh = group.down.svh;
    }
    const int dst = destinations ? destinations[r] : r;
    const int tid = int(threadIdx.x);
    const int half = tid >> 7, t = tid & 127;

    float vals[6];
    float local_max = 0.0f;
#pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * kHad + t;
        float v = z[size_t(r) * F + idx];
#pragma unroll
        for (int step = 1; step < kHad; step <<= 1) {
            __syncthreads();
            bfly[half][t] = v;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            v = (t & step) ? (d - v) : (d + v);
        }
        v = v * kUnit * dh2f(svh[idx]);
        vals[p] = v;
        if constexpr (SCALED_F16) local_max = fmaxf(local_max, fabsf(v));
    }

    if constexpr (SCALED_F16) {
        smax[tid] = local_max;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
            __syncthreads();
        }
        const float amax = smax[0];
        const float scale = (amax > 0.0f) ? (amax * (1.0f / 32.0f)) : 1.0f;
        const float inv = (amax > 0.0f) ? (32.0f / amax) : 0.0f;
        if (tid == 0) out_scales[dst] = scale;
        uint16_t* dst16 = out_f16 + size_t(dst) * F;
#pragma unroll
        for (int p = 0; p < 6; ++p) {
            const int idx = (2 * p + half) * kHad + t;
            dst16[idx] = f16b(vals[p] * inv);
        }
    } else {
        float* dst32 = out_f32 + size_t(dst) * F;
#pragma unroll
        for (int p = 0; p < 6; ++p) {
            const int idx = (2 * p + half) * kHad + t;
            dst32[idx] = vals[p];
        }
    }
}

// =====================================================================================================
//  Multi-group RDNA3 K3 mul1 fdot2 for 1..15 row tail groups (supports MAX_ROWS = 1, 2, 4, 8, 16)
// =====================================================================================================

__device__ __forceinline__ float pf_rdna_dot2(uint32_t a, uint32_t b, float c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(HalfPair, a), __builtin_bit_cast(HalfPair, b), c, false);
#else
    return (c + dh2f(uint16_t(a)) * dh2f(uint16_t(b))) + dh2f(uint16_t(a >> 16)) * dh2f(uint16_t(b >> 16));
#endif
}

__device__ __forceinline__ uint32_t pf_rdna_raw_pair_mul1(uint32_t w0, uint32_t w1) {
#if defined(__GFX11__)
    const uint32_t ha = (w0 & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t hb = (w1 & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t s = __builtin_amdgcn_sad_u8(ha, 0u, 0x64006400u);
    return __builtin_amdgcn_sad_hi_u8(hb, 0u, s);
#else
    auto bytes = [](uint32_t u) { return (u & 0xFFu) + ((u >> 8) & 0xFFu) + ((u >> 16) & 0xFFu) + (u >> 24); };
    const uint32_t ha = (w0 & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t hb = (w1 & 0xFFFFu) * 0x83DCD12Du;
    return ((0x6400u + bytes(hb)) << 16) | (0x6400u + bytes(ha));
#endif
}

__device__ __forceinline__ uint32_t pf_rdna_alignbit(uint32_t a, uint32_t b, uint32_t s) {
#if defined(__GFX11__)
    return __builtin_amdgcn_alignbit(a, b, s);
#else
    return uint32_t(((uint64_t(a) << 32) | uint64_t(b)) >> (s & 31u));
#endif
}

struct MoePassScratch {
    uint16_t* wmma_x = nullptr;  // [kWmmaBatchCap, F]
    float* group_y = nullptr;    // [kWmmaBatchCap, F] (aliased with rdna z [2 * kSmallRoutesCap * 6 * F])
    uint16_t* wmma_g = nullptr;  // [kWmmaBatchCap, F]
    uint16_t* wmma_u = nullptr;  // [kWmmaBatchCap, F]
    uint16_t* wmma_h = nullptr;  // [kWmmaBatchCap, F]
    float* z_small = nullptr;    // [2 * kSmallRoutesCap * kK3Parts * F]
    float* z_down = nullptr;     // [kSmallRoutesCap * kK3Parts * F]
    uint32_t* mid_pairs = nullptr; // [kSmallRoutesCap * (F / 2)]
    float* mid_scale = nullptr;  // [kSmallRoutesCap]
};

template <bool SCALED_F16>
inline void launch_wmma_moe_batch(
        const PfGroup* groups_dev, int batch_count, int total_rows, int max_rows,
        bool band8, float clamp, const uint16_t* x16_dev,
        const int32_t* tok_rows_dev, const int32_t* dst_slots_dev,
        const MoePassScratch& sc, float* out_f32, uint16_t* out_f16, float* out_scales,
        hipStream_t st) {
    const int rt = max_rows >= 48 ? 4 : (max_rows >= 24 ? 2 : 1);
    const int mb = min((max_rows + 16 * rt - 1) / (16 * rt), 32);
    const dim3 wmma_grid(unsigned(mb), unsigned(F / 256), unsigned(batch_count));

    auto run_proj = [&](int proj, const uint16_t* in_ptr, const int32_t* r_ptr, uint16_t* h_out) {
        pf_gather_h128_f16_kernel<true><<<dim3(unsigned(F / 128), unsigned(max_rows), unsigned(batch_count)), 32, 0, st>>>(
            in_ptr, r_ptr, nullptr, sc.wmma_x, F, groups_dev, proj);
        static const bool rmtile = [] { const char * e = std::getenv("HY4_PF_RMTILE"); return !(e && *e == '0'); }();
        if (band8 && rmtile) {
            if (rt == 1)
                pf_routed_wmma_k3_kernel<1, true, 12, true><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
            else if (rt == 2)
                pf_routed_wmma_k3_kernel<2, true, 12, true><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
            else
                pf_routed_wmma_k3_kernel<4, true, 12, true><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
        } else if (band8) {
            if (rt == 1)
                pf_routed_wmma_k3_kernel<1, true, 9, true><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
            else if (rt == 2)
                pf_routed_wmma_k3_kernel<2, true, 9, true><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
            else
                pf_routed_wmma_k3_kernel<4, true, 9, true><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
        } else {
            if (rt == 1)
                pf_routed_wmma_k3_kernel<1, true, 9, false><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
            else if (rt == 2)
                pf_routed_wmma_k3_kernel<2, true, 9, false><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
            else
                pf_routed_wmma_k3_kernel<4, true, 9, false><<<wmma_grid, 512, 0, st>>>(
                    sc.wmma_x, nullptr, sc.group_y, 0, F, F, groups_dev, proj);
        }
        if (h_out) {
            pf_postscale_rows_f16_kernel<true><<<dim3(unsigned(F / kHad), unsigned(max_rows), unsigned(batch_count)), kHad, 0, st>>>(
                sc.group_y, nullptr, h_out, F, groups_dev, proj);
        } else {
            pf_postscale_rows_scatter_kernel<true, SCALED_F16>
                <<<dim3(unsigned(max_rows), unsigned(batch_count), 1), 256, 0, st>>>(
                    sc.group_y, nullptr, groups_dev, dst_slots_dev, out_f32, out_f16, out_scales);
        }
    };

    run_proj(0, x16_dev, tok_rows_dev, sc.wmma_g);
    run_proj(1, x16_dev, tok_rows_dev, sc.wmma_u);
    const int64_t hidden = int64_t(total_rows) * F;
    pf_clamped_swiglu_f16_kernel<<<unsigned((hidden + 255) / 256), 256, 0, st>>>(
        sc.wmma_g, sc.wmma_u, sc.wmma_h, clamp, hidden);
    // CRITICAL: wmma_h is route-major -> pass input_rows = nullptr on down!
    run_proj(2, sc.wmma_h, nullptr, nullptr);
}

}  // namespace pf

namespace hy4x {

using almond::exl3::kernels::Exl3Mat;
using almond::exl3::kernels::Exl3MoeWorkspace;

namespace {

constexpr int kSmallRoutes = 128;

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

// per route: the expert's three descriptors from the layer's device table, and its token
__global__ void gather_routes(const Exl3Mat * __restrict__ table, const int32_t * __restrict__ ids, int routes, int k,
                              Exl3Mat * gate, Exl3Mat * up, Exl3Mat * down, int * input_rows) {
    for (int r = threadIdx.x; r < routes; r += blockDim.x) {
        const int e = ids[r];
        const bool ok = e >= 0 && e < 512;
        gate[r] = ok ? table[e] : Exl3Mat{};
        up[r] = ok ? table[512 + e] : Exl3Mat{};
        down[r] = ok ? table[1024 + e] : Exl3Mat{};
        input_rows[r] = r / k;
    }
}

// the K3 chain's per-route inputs: mats [3 per route], one group per route (rows 1), its token, its output slot
__global__ void gather_k3(const k3::Mat * __restrict__ table, const int32_t * __restrict__ ids, int routes, int k,
                          k3::Mat * mats, k3::GroupDesc * groups, int32_t * rows, int32_t * dst) {
    for (int r = threadIdx.x; r < routes; r += blockDim.x) {
        const int e = ids[r];
        const k3::Mat g = table[e], u = table[512 + e], d = table[1024 + e];
        mats[3 * r] = g; mats[3 * r + 1] = u; mats[3 * r + 2] = d;
        groups[r] = { g, u, d, r, 1 };
        rows[r] = r / k;
        dst[r] = r;
    }
}

// out[t][j] = sum_i w[t*k+i] * parts[t*k+i][j], F32 rows
__global__ void weighted_sum_f32(const float * __restrict__ parts, const float * __restrict__ w, int k, int n,
                                 float * __restrict__ out) {
    const int t = blockIdx.y;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
        float s = 0.0f;
        for (int i = 0; i < k; ++i) s += w[t * k + i] * parts[(size_t) (t * k + i) * n + j];
        out[(size_t) t * n + j] = s;
    }
}

__global__ void f32_to_f16_vec(const float * __restrict__ x, __half * __restrict__ y, long n) {
    for (long i = (long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x)
        y[i] = __float2half(x[i]);
}

__global__ void add_f16_to_f32(float * __restrict__ out, const __half * __restrict__ add, long n) {
    for (long i = (long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x)
        out[i] += __half2float(add[i]);
}

__global__ void add_f32_to_f32(float * __restrict__ out, const float * __restrict__ add, long n) {
    for (long i = (long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x)
        out[i] += add[i];
}

__global__ void weighted_scatter_add_f32(const float * __restrict__ rows, const int32_t * __restrict__ tok,
                                         const float * __restrict__ w, int n_routes, int n_out, float * __restrict__ out) {
    const int r = (int) blockIdx.y;
    if (r >= n_routes) return;
    const int t = tok[r];
    const float wr = w[r];
    float * dst = out + (size_t) t * n_out;
    const float * src = rows + (size_t) r * n_out;
    for (int j = (int) blockIdx.x * blockDim.x + threadIdx.x; j < n_out; j += (int) gridDim.x * blockDim.x)
        atomicAdd(dst + j, wr * src[j]);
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
    std::unique_ptr<Exl3MoeWorkspace> wsd;    // the device-descriptor (capturable) decode path's own
    DevBuf<Exl3Mat> dg, du, dd;               // per route descriptors, kSmallRoutes
    DevBuf<int> drows;
    DevBuf<__half> dx16;
    // the K3 chain (the EXL3 K3 kernels): its descriptors and partial sums
    DevBuf<k3::Mat> kmats;
    DevBuf<k3::GroupDesc> kgroups;
    DevBuf<int32_t> krows, kdst;
    // HY4_EXL3_PIN_META=1 (opt-in): pack kgroups + krows + kdst + kmats into one contiguous pinned host / device
    // buffer so card_loop() sends all 4 tables in one pinned H2D copy with zero per-layer heap allocations.
    uint8_t * h_kmeta = nullptr;
    uint8_t * d_kmeta = nullptr;
    size_t kmeta_off_rows = 0, kmeta_off_dst = 0, kmeta_off_mats = 0, kmeta_bytes = 0;
    bool pin_meta = false;
    std::vector<int> ord_tmp;
    std::vector<k3::Mat> sm_tmp;
    DevBuf<float> kz, kzd, kmid_scale, kparts;
    DevBuf<uint32_t> kmid;
    // the batched WMMA prompt path (the EXL3 prefill MoE)
    DevBuf<uint16_t> px16, pwx, pwg, pwu, pwh;
    DevBuf<float> pgy, prows;
    DevBuf<pf::PfGroup> pgroups;
    DevBuf<int32_t> ptok, pdst;
    DevBuf<__half> x16, rows16;
    DevBuf<float> rows32, wdev;
    DevBuf<int> idev;
};

struct Layer {
    int kind = 0;
    int layer = -1, device = -1;
    std::vector<Exl3Mat> gate, up, down;
    std::vector<void *> allocs;
    Card * card = nullptr;
    Exl3Mat * table = nullptr;                // device: gate[512], up[512], down[512]
    k3::Mat * ktable = nullptr;               // the same for the K3 chain, when every expert is K3 mul1 at 1536
    std::vector<k3::Mat> khost;               // its host copy (the prompt path builds its groups from it)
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
    std::unique_ptr<almond::exl3::Exl3Model> model;
    std::map<int, std::unique_ptr<Layer>> layers;
    std::map<int, std::unique_ptr<Card>> cards;
    long decode_calls = 0, batch_calls = 0, wmma_groups = 0, gemm_groups = 0;
    double batch_us = 0;
    std::vector<std::unique_ptr<struct CCard>> ccards;
    std::vector<std::unique_ptr<struct CLayer>> clayers;
    std::vector<uint8_t *> arenas;
    bool band8 = false;
    int first_moe = 0;
    std::string profile_save;
    // HY4_EXL3_CPU_PREFILL=1 (opt-in): compute non-resident prefill experts on CPU (AVX-512 VNNI/VBMI)
    // in parallel with GPU 0 (resident) and optional peer GPU 1, avoiding PCIe weight staging copies.
    std::unique_ptr<almond::exl3::kernels::cpu::Exl3CpuMoe> cpu_moe;
    bool cpu_pf = false;
    int cpu_pf_max_rows = 0;  // HY4_EXL3_CPU_MAX_ROWS: 0 = all missing experts, N > 0 = only experts with <= N rows
    ~Exl3Experts();
};

static void run_cached(void * user, void * stream, int, const float * x, const int32_t * ids, const float * w, float * out,
                       int64_t n_in, int64_t k, int64_t nt, int64_t n_out);

static void run(void * user, void * stream, int dev, const float * x, const int32_t * ids, const float * w, float * out,
                int64_t n_in, int64_t k, int64_t nt, int64_t n_out) {
    if (*(const int *) user == 1) { run_cached(user, stream, dev, x, ids, w, out, n_in, k, nt, n_out); return; }
    auto * L = (Layer *) user;
    Card * C = L->card;
    hipStream_t st = (hipStream_t) stream;
    const int64_t routes = k * nt;
    if (routes <= kSmallRoutes) {
        // no host round trip: the descriptors are gathered on the card and the masked FFN reads them there, so the
        // step can be captured as a graph
        L->owner->decode_calls++;
        if (L->ktable && n_in == k3::Dim && n_out == k3::Dim) {
            using namespace k3;
            const int R = (int) routes;
            gather_k3<<<1, 64, 0, st>>>(L->ktable, ids, R, (int) k, C->kmats.p, C->kgroups.p, C->krows.p, C->kdst.p);
            launch_rdna_k3_grouped<true>(1, L->owner->band8, dim3(kK3Tiles / 8, kK3Parts, unsigned(2 * R)), st, x, (size_t) n_in,
                                         C->krows.p, nullptr, nullptr, C->kgroups.p, R, C->kz.p);
            middle_grouped_f16_kernel<<<dim3((unsigned) R), 256, 0, st>>>(C->kz.p, C->kz.p + (size_t) MaxRoutes * kK3Parts * Dim,
                                                                          C->kmats.p, 0.0f, C->kmid.p, C->kmid_scale.p);
            launch_rdna_k3_grouped<false>(1, L->owner->band8, dim3(kK3Tiles / 8, kK3Parts, unsigned(R)), st, nullptr, 0, nullptr,
                                          C->kmid.p, C->kmid_scale.p, C->kgroups.p, R, C->kzd.p);
            postscale_scatter_f32_kernel<<<dim3((unsigned) R), 256, 0, st>>>(C->kzd.p, C->kmats.p, C->kdst.p, C->kparts.p);
            dim3 grid((unsigned) ((n_out + 255) / 256), (unsigned) nt);
            weighted_sum_f32<<<grid, 256, 0, st>>>(C->kparts.p, w, (int) k, (int) n_out, out);
            return;
        }
        f32_to_f16<<<(unsigned) std::min<int64_t>(1024, (n_in * nt + 255) / 256), 256, 0, st>>>(x, C->dx16.p, n_in * nt);
        gather_routes<<<1, 64, 0, st>>>(L->table, ids, (int) routes, (int) k, C->dg.p, C->du.p, C->dd.p, C->drows.p);
        const uint16_t * rows = almond::exl3::kernels::exl3_moe_rows_masked(C->dg.p, C->du.p, C->dd.p, (int) routes, (int) n_in,
            L->gate[0].nj * 16, (int) n_out, (const uint16_t *) C->dx16.p, C->drows.p, st, *C->wsd, 0);
        dim3 grid((unsigned) ((n_out + 255) / 256), (unsigned) nt);
        weighted_sum_tokens<<<grid, 256, 0, st>>>((const __half *) rows, w, (int) k, (int) n_out, out);
        return;
    }
    // a prompt step: the routes come to the host and are grouped by expert
    L->ids.resize((size_t) routes);
    L->w.resize((size_t) routes);
    (void) hipMemcpyAsync(L->ids.data(), ids, (size_t) routes * 4, hipMemcpyDeviceToHost, st);
    (void) hipMemcpyAsync(L->w.data(), w, (size_t) routes * 4, hipMemcpyDeviceToHost, st);
    C->x16.need((size_t) (n_in * nt));
    f32_to_f16<<<(unsigned) std::min<int64_t>(1024, (n_in * nt + 255) / 256), 256, 0, st>>>(x, C->x16.p, n_in * nt);
    (void) hipStreamSynchronize(st);
    L->owner->batch_calls++;
    if (L->ktable && n_in == pf::F && n_out == pf::F && !std::getenv("HY4_EXL3_NO_PFWMMA")) {
        // the batched WMMA MoE: the routes grouped by expert on the host, then for each slice of at most
        // kWmmaBatchCap routes one launch per projection over all its experts; each route's row lands in its own
        // slot (its token-major index), then the router-weighted sum per token
        L->ids.resize((size_t) routes);
        (void) hipMemcpyAsync(L->ids.data(), ids, (size_t) routes * 4, hipMemcpyDeviceToHost, st);
        C->px16.need((size_t) (n_in * nt));
        f32_to_f16<<<(unsigned) std::min<int64_t>(1024, (n_in * nt + 255) / 256), 256, 0, st>>>(x, (__half *) C->px16.p, n_in * nt);
        const hipError_t syn = hipStreamSynchronize(st);
        if (syn != hipSuccess) {
            std::fprintf(stderr, "hy4: exl3 run: hipStreamSynchronize failed (%s)\n", hipGetErrorString(syn));
            return;
        }
        const int NE = 512;
        std::vector<int> cnt(NE + 1, 0);
        for (int64_t r = 0; r < routes; ++r) {
            const int32_t e = L->ids[(size_t) r];
            if (e < 0 || e >= NE) {
                std::fprintf(stderr, "hy4: exl3 run: invalid expert id %d at route %lld (check GPU clock/undervolt)\n",
                             (int) e, (long long) r);
                return;
            }
            cnt[(size_t) e + 1]++;
        }
        for (int e = 0; e < NE; ++e) cnt[(size_t) e + 1] += cnt[(size_t) e];
        std::vector<int> at(cnt.begin(), cnt.end() - 1);
        std::vector<int32_t> tok((size_t) routes), dst((size_t) routes);
        for (int64_t r = 0; r < routes; ++r) {
            const int p = at[(size_t) L->ids[(size_t) r]]++;
            tok[(size_t) p] = (int32_t) (r / k);
            dst[(size_t) p] = (int32_t) r;
        }
        C->ptok.need((size_t) routes); C->pdst.need((size_t) routes);
        C->prows.need((size_t) (routes * n_out));
        (void) hipMemcpyAsync(C->ptok.p, tok.data(), (size_t) routes * 4, hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(C->pdst.p, dst.data(), (size_t) routes * 4, hipMemcpyHostToDevice, st);
        const size_t cap = pf::kWmmaBatchCap;
        C->pwx.need(cap * pf::F); C->pwg.need(cap * pf::F); C->pwu.need(cap * pf::F); C->pwh.need(cap * pf::F);
        C->pgy.need(cap * pf::F);
        C->pgroups.need(NE);
        pf::MoePassScratch sc;
        sc.wmma_x = C->pwx.p; sc.group_y = C->pgy.p; sc.wmma_g = C->pwg.p; sc.wmma_u = C->pwu.p; sc.wmma_h = C->pwh.p;
        // slices of whole experts, at most cap routes each (an expert with more rows than cap goes alone, cut)
        std::vector<pf::PfGroup> gs;
        std::vector<std::vector<pf::PfGroup>> slices;
        std::vector<int> slice_first, slice_rows, slice_max;
        auto pm = [&](const k3::Mat & m) { return pf::PfMat{ m.trellis, m.suh, m.svh, m.ki, m.nj, m.words }; };
        int first = 0, rows_in = 0, maxr = 0;
        std::vector<k3::Mat> kt(3 * 512);
        (void) kt;
        for (int e = 0; e < NE; ++e) {
            int f = cnt[(size_t) e], n = cnt[(size_t) e + 1] - f;
            while (n > 0) {
                const int take = std::min<int>(n, (int) cap);
                if (rows_in + take > (int) cap) {
                    slices.push_back(gs); slice_first.push_back(first); slice_rows.push_back(rows_in); slice_max.push_back(maxr);
                    gs.clear(); first = f; rows_in = 0; maxr = 0;
                }
                const auto & H = L->khost;
                gs.push_back({ pm(H[(size_t) e]), pm(H[(size_t) 512 + e]), pm(H[(size_t) 1024 + e]), f - first, take });
                rows_in += take; maxr = std::max(maxr, take);
                f += take; n -= take;
            }
        }
        if (!gs.empty()) { slices.push_back(gs); slice_first.push_back(first); slice_rows.push_back(rows_in); slice_max.push_back(maxr); }
        for (size_t i = 0; i < slices.size(); ++i) {
            const auto & g = slices[i];
            const size_t base = (size_t) C->pgroups.cap / 2 >= g.size() ? 0 : 0;
            (void) base;
            C->pgroups.need(g.size());
            (void) hipMemcpyAsync(C->pgroups.p, g.data(), g.size() * sizeof(pf::PfGroup), hipMemcpyHostToDevice, st);
            pf::launch_wmma_moe_batch<false>(C->pgroups.p, (int) g.size(), slice_rows[i], slice_max[i], false, 0.0f,
                                             C->px16.p, C->ptok.p + slice_first[i], C->pdst.p + slice_first[i], sc,
                                             C->prows.p, nullptr, nullptr, st);
            (void) hipStreamSynchronize(st);   // the groups' host vector and device copy are reused by the next slice
        }
        dim3 grid((unsigned) ((n_out + 255) / 256), (unsigned) nt);
        weighted_sum_f32<<<grid, 256, 0, st>>>(C->prows.p, w, (int) k, (int) n_out, out);
        (void) hipStreamSynchronize(st);
        L->owner->batch_us += 0;
        return;
    }
    const auto bt0 = std::chrono::steady_clock::now();
    // group the routes by expert: rows (token indices) and their weights, expert by expert
    const int NE = (int) L->gate.size();
    std::vector<int> count((size_t) NE + 1, 0);
    for (int64_t r = 0; r < routes; ++r) {
        const int32_t e = L->ids[(size_t) r];
        if (e < 0 || e >= NE) {
            std::fprintf(stderr, "hy4: exl3 run: invalid expert id %d at route %lld (check GPU clock/undervolt)\n",
                         (int) e, (long long) r);
            return;
        }
        count[(size_t) e + 1]++;
    }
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
        if (almond::exl3::kernels::exl3_moe_group_wmma(G, U, D, n, (const uint16_t *) C->x16.p, C->idev.p + f, C->rows32.p, st, *C->ws))
            L->owner->wmma_groups++;
        else if (++L->owner->gemm_groups, true)
            almond::exl3::kernels::exl3_moe_group_gemm(G, U, D, n, (const uint16_t *) C->x16.p, C->idev.p + f, C->rows32.p, st, *C->ws);
        dim3 grid((unsigned) ((n_out + 255) / 256), (unsigned) n);
        scatter_add_rows<<<grid, 256, 0, st>>>(C->rows32.p, C->idev.p + f, C->wdev.p + f, n, (int) n_out, out);
    }
    (void) hipStreamSynchronize(st);
    L->owner->batch_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - bt0).count();
}


// ================================ --exl3-experts with a per-expert VRAM cache ================================
// Every MoE layer from the pack. Each layer's 512 experts live in pinned host RAM (the arena, one record per expert:
// gate, up, down, each trellis + suh + svh); on the layer's card the most-used experts of the layer (a usage
// profile) sit in resident slots. A step's routes are published to mapped memory, the card's host thread copies the
// experts that are not resident into miss slots and uploads the step's descriptors, the stream waits on a mapped flag
// (no return to the launch loop, so the step stays one captured graph), then the K3 chain runs.


constexpr size_t kTr = (size_t) 96 * 96 * 48 * 2, kSc = 1536 * 2;          // a K3 1536x1536 trellis, a scale vector
constexpr size_t kProj = kTr + 2 * kSc, kRec = 3 * kProj;                   // one projection, one expert record
constexpr int kMissSlots = 128;                                             // decode and the drafter's check: one per route
constexpr int kPfSlots = 96;                                                // the prompt path's staging slots

k3::Mat rec_mat(const uint8_t * rec, int p) {
    const uint8_t * b = rec + (size_t) p * kProj;
    return { (const uint16_t *) b, (const uint16_t *) (b + kTr), (const uint16_t *) (b + kTr + kSc), 96, 96, 48 };
}

struct HBell {                    // mapped host memory, read and written by the card and the host thread
    volatile uint32_t seq;        // the card: a step published
    volatile uint32_t done;       // the host: its descriptors are on the card
    int32_t layer, routes, k, nt;
    int32_t has_peer;
    int32_t has_cpu;
    int32_t ids[kMissSlots];
    float w[kMissSlots];
    float x[8 * 3072];            // populated when peer_on or cpu_dec_on is active (nt <= 8, n_in == 3072)
};

__global__ void bell_publish(HBell * b, const int32_t * __restrict__ ids, const float * __restrict__ x,
                             const float * __restrict__ w, int routes, int k, int nt, int n_in, int layer,
                             bool copy_xw) {
    for (int i = threadIdx.x; i < routes; i += blockDim.x) b->ids[i] = ids[i];
    if (copy_xw) {
        for (int i = threadIdx.x; i < routes; i += blockDim.x) b->w[i] = w[i];
        const int nx = nt * n_in;
        for (int i = threadIdx.x; i < nx; i += blockDim.x) b->x[i] = x[i];
    }
    if (threadIdx.x == 0) { b->layer = layer; b->routes = routes; b->k = k; b->nt = nt; b->has_peer = 0; b->has_cpu = 0; }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { b->seq = b->seq + 1u; __threadfence_system(); }
}

__global__ void bell_wait(const HBell * b) {
    const uint32_t want = b->seq;
    while (b->done != want) __builtin_amdgcn_s_sleep(2);
    __threadfence_system();
}

__global__ void add_peer_out_f32(float * __restrict__ out, const float * __restrict__ peer_out,
                                 const HBell * __restrict__ b, int n) {
    if (!b->has_peer) return;
    for (int i = (int) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int) gridDim.x * blockDim.x)
        out[i] += peer_out[i];
}

__global__ void add_cpu_dec_out_f32(float * __restrict__ out, const float * __restrict__ cpu_out,
                                    const HBell * __restrict__ b, int n) {
    if (!b->has_cpu) return;
    for (int i = (int) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int) gridDim.x * blockDim.x)
        out[i] += cpu_out[i];
}

// the step's descriptors (uploaded by the host) -> the K3 chain's groups, tokens and slots
__global__ void routes_to_groups(const k3::Mat * __restrict__ mats, int routes, int k, k3::GroupDesc * groups,
                                 int32_t * rows, int32_t * dst) {
    for (int r = threadIdx.x; r < routes; r += blockDim.x) {
        groups[r] = { mats[3 * r], mats[3 * r + 1], mats[3 * r + 2], r, 1 };
        rows[r] = r / k;
        dst[r] = r;
    }
}

struct CLayer;

struct CCard {
    int device = -1;
    // --kv-lend: resident slots in the tail rows of this card's KV caches that the context has not reached; a slot
    // whose first row the context reaches is given back (zeroed), and taken again when the context is shorter
    struct BSlot { struct CLayer * L; int idx; int64_t first_row; bool alive; };
    std::vector<BSlot> bslots;
    hipStream_t copy = nullptr;
    HBell * bell = nullptr;
    uint8_t * miss = nullptr;                 // kMissSlots records (decode)
    uint8_t * pfst = nullptr;                 // kPfSlots records (prompt staging)
    std::vector<uint8_t *> slot_blocks;
    std::vector<CLayer *> by_layer;           // layer -> its cache entry
    DevBuf<k3::Mat> kmats;
    DevBuf<k3::GroupDesc> kgroups;
    DevBuf<int32_t> krows, kdst;
    // HY4_EXL3_PIN_META=1 (opt-in): pack kgroups + krows + kdst + kmats into one contiguous pinned host / device
    // buffer so card_loop() sends all 4 tables in one pinned H2D copy with zero per-layer heap allocations.
    uint8_t * h_kmeta = nullptr;
    uint8_t * d_kmeta = nullptr;
    size_t kmeta_off_rows = 0, kmeta_off_dst = 0, kmeta_off_mats = 0, kmeta_bytes = 0;
    bool pin_meta = false;
    std::vector<int> ord_tmp;
    std::vector<k3::Mat> sm_tmp;
    DevBuf<float> kz, kzd, kmid_scale, kparts;
    DevBuf<uint32_t> kmid;
    std::vector<k3::Mat> hmats;               // host side of kmats
    std::vector<k3::GroupDesc> hgr;           // the step's groups (routes sorted by expert), rows and destinations
    std::vector<int32_t> hrows, hdst2;
    bool group = true;                        // HY4_EXL3_NO_GROUP=1: one group a route, as before 2026-12-03
    // the prompt path's host tables, kept until the next call (whose first wait covers this call's copies)
    std::vector<int32_t> hid, htok, hdst;
    std::vector<pf::PfGroup> hgroups, hup;
    hipEvent_t ev_copy[2] = { nullptr, nullptr }, ev_free[2] = { nullptr, nullptr };
    // a fresh event per slice (re-recording one event while a wait on it is pending gave NaN on ROCm, 2026-11-30)
    static constexpr int kEv = 64;
    hipEvent_t evc[kEv] = {}, evf[kEv] = {};
    int ev_next = 0, free_of_half[2] = { -1, -1 };
    // prompt path
    DevBuf<uint16_t> px16, pwx, pwg, pwu, pwh;
    DevBuf<float> pgy, prows;
    DevBuf<pf::PfGroup> pgroups;
    DevBuf<int32_t> ptok, pdst;
    std::thread th;
    std::atomic<bool> stop{false};
    long steps = 0, misses = 0, pf_calls = 0;
    double pf_us = 0, pf_stage_us = 0;
    uint64_t tick = 0;
    bool adapt = true;
    bool adapt_lfu = false;
    double host_us = 0;
    // --exl3-prefetch: two buffers that hold every non-resident expert of one layer; a prompt call copies the next
    // layer's (on this card) into the other buffer while it computes, so its own copies were done during the layer before
    uint8_t * pre[2] = { nullptr, nullptr };
    int pre_cap = 0;                          // records a buffer holds
    int pre_layer[2] = { -1, -1 };
    uint64_t pre_tick[2] = { 0, 0 };          // C->tick when filled: a decode step in between may have moved slots
    std::vector<int> pre_pos[2];              // expert -> record in the buffer, or -1
    int pre_done[2] = { -1, -1 }, pre_free[2] = { -1, -1 };   // indices into evc / evf (a fresh event each record)
    bool pre_freed[2] = { false, false };
    std::vector<int> layers;                  // this card's layers, in order
    double pf_wait_us = 0;
    // HY4_EXL3_PEER=1 (opt-in): cross-GPU per-expert cache. A peer card holds static resident experts
    // donated from another card's cold tail and executes those routes in parallel (no PCIe weight copy).
    bool peer_on = false;
    CCard * peer_card = nullptr;
    std::mutex peer_mu;
    hipStream_t peer_st = nullptr;
    DevBuf<float> d_peer_out;                 // decode: peer partial sum returned to primary card
    DevBuf<uint16_t> d_peer_pout16;           // prefill: peer partial sum (F16) returned to primary card
    DevBuf<float> peer_x, peer_w, peer_out, peer_kparts, peer_pout32;
    DevBuf<uint16_t> peer_pout16;
    DevBuf<k3::Mat> peer_kmats;
    DevBuf<k3::GroupDesc> peer_kgroups;
    DevBuf<int32_t> peer_krows, peer_kdst;
    std::vector<float> h_pf_w;
    std::vector<float> h_peer_out;
    std::vector<uint16_t> h_peer_pout16;
    long peer_dec_routes = 0, peer_pf_routes = 0;
    double peer_pf_us = 0;
    // HY4_EXL3_CPU_PREFILL=1 scratch buffers (per card, single-threaded prefill path).
    // HY4_EXL3_SPLIT_ALL=1 also enables cpu_dec_on on card 1 (PCIe x2): misses go to CPU AVX-512 with 0 x2 copies.
    bool cpu_dec_on = false;
    DevBuf<float> d_cpu_out, d_cpu_dec_out;
    std::vector<float> h_pf_x, h_cpu_rows, h_cpu_sum, h_cpu_dec_out, c_w;
    std::vector<int32_t> c_ids, c_tok, c_dst;
    long cpu_pf_routes = 0, cpu_dec_routes = 0;
    double cpu_pf_join_us = 0, cpu_dec_us = 0;
};

struct CLayer {
    int kind = 1;                             // first, as Layer's: run() tells the two apart
    int layer = -1;
    CCard * card = nullptr;
    const uint8_t * arena = nullptr;          // 512 records, pinned host
    std::vector<int> slot_of;                 // expert -> resident slot, or -1
    std::vector<uint8_t *> slot_ptr;          // resident slot -> device record
    std::vector<int> slot_e;                  // resident slot -> its expert
    std::vector<uint64_t> slot_used;          // resident slot -> the last step that read it (--exl3-cache adapts)
    long swaps = 0;
    long declined = 0;
    almond::exl3::cache::FrequencyCache lfu;
    std::vector<long> prof_hits;
    struct Exl3Experts * owner = nullptr;
    long hits = 0, misses = 0, pf_misses = 0;
    // ALMOND_EXPERT_MAP: the routes each expert took from a resident VRAM slot / copied from pinned RAM (empty without
    // it); read by exl3_expert_map while the card thread adds to them (a count off by one in a snapshot is fine)
    std::vector<uint32_t> n_vram, n_ram;
    // Static peer-resident experts stored on another GPU (HY4_EXL3_PEER=1).
    CCard * peer_card = nullptr;
    std::vector<int> peer_slot_of;            // expert -> index in peer_slot_ptr, or -1
    std::vector<uint8_t *> peer_slot_ptr;
};

static const bool g_expert_map = almond::expert_map_path() != nullptr;

// the card's host thread: one published step at a time
void card_loop(CCard * C) {
    (void) hipSetDevice(C->device);
    const char * gv = std::getenv("HY4_EXL3_GUARD");
    const uint64_t guard = gv ? (uint64_t) std::atoll(gv) : 0;
    uint32_t served = 0;
    std::vector<int> miss_e;
    while (!C->stop.load(std::memory_order_relaxed)) {
        const uint32_t s = C->bell->seq;
        if (s == served) { __builtin_ia32_pause(); continue; }
        std::atomic_thread_fence(std::memory_order_acquire);
        const auto t0 = std::chrono::steady_clock::now();
        CLayer * L = C->by_layer[(size_t) C->bell->layer];
        const int R = C->bell->routes;
        const int K = C->bell->k > 0 ? C->bell->k : 1;
        const int NT = C->bell->nt > 0 ? C->bell->nt : (R + K - 1) / K;
        ++C->tick;
        if (C->adapt_lfu) L->lfu.on_step();
        const bool track_prof = !L->prof_hits.empty();
        const bool use_peer = C->peer_on && L->peer_card && !L->peer_slot_of.empty();
        const bool use_cpu_dec = C->cpu_dec_on && L->owner->cpu_moe && L->arena != nullptr;
        miss_e.clear();
        std::vector<int> loc_r, peer_r;
        std::vector<k3::Mat> loc_m, peer_m;
        loc_r.reserve((size_t) R); loc_m.reserve((size_t) 3 * R);
        if (use_peer) { peer_r.reserve((size_t) R); peer_m.reserve((size_t) 3 * R); }
        if (use_cpu_dec) { C->c_ids.clear(); C->c_tok.clear(); C->c_dst.clear(); C->c_w.clear(); }
        for (int r = 0; r < R; ++r) {
            int e = C->bell->ids[r];
            if (e < 0 || e >= 512) {
                static std::atomic<int> bad_warned{0};
                if (bad_warned.fetch_add(1) < 4)
                    std::fprintf(stderr, "hy4: exl3 card_loop: invalid expert id %d at layer %d route %d (check GPU clock/undervolt)\n",
                                 e, L->layer, r);
                e = 0;
            }
            if (C->adapt_lfu) L->lfu.record(e);
            if (track_prof) L->prof_hits[(size_t) e]++;
            const int sl = L->slot_of[(size_t) e];
            const int psl = (use_peer && sl < 0) ? L->peer_slot_of[(size_t) e] : -1;
            if (g_expert_map) ((sl >= 0 || psl >= 0) ? L->n_vram : L->n_ram)[(size_t) e]++;
            if (psl >= 0) {
                const uint8_t * prec = L->peer_slot_ptr[(size_t) psl];
                peer_r.push_back(r);
                for (int p = 0; p < 3; ++p) peer_m.push_back(rec_mat(prec, p));
                L->hits++;
                C->peer_dec_routes++;
                continue;
            }
            if (use_cpu_dec && sl < 0) {
                C->c_ids.push_back(e);
                C->c_tok.push_back(r / K);
                C->c_dst.push_back((int32_t) C->c_dst.size());
                C->c_w.push_back(C->bell->w[r]);
                L->misses++;
                C->cpu_dec_routes++;
                continue;
            }
            const uint8_t * rec;
            if (sl >= 0) { rec = L->slot_ptr[(size_t) sl]; L->hits++; L->slot_used[(size_t) sl] = C->tick; }
            else if (C->adapt && !L->slot_ptr.empty()) {
                // LRU by default; with HY4_EXL3_ADAPT_LFU=1, decayed-frequency victim selection with admission & stale guards.
                int v_sel = -1;
                if (C->adapt_lfu) {
                    v_sel = L->lfu.pick_victim(e, L->slot_e, L->slot_used, C->tick, guard);
                    if (v_sel < 0) { L->declined++; goto miss_slot; }
                } else {
                    size_t v = 0;
                    uint64_t best = UINT64_MAX;
                    for (size_t q = 0; q < L->slot_used.size(); ++q)
                        if (L->slot_used[q] < best && L->slot_used[q] + guard < C->tick) { best = L->slot_used[q]; v = q; }
                    if (best == UINT64_MAX) goto miss_slot;   // every slot read too recently: a miss slot this time
                    v_sel = (int) v;
                }
                const size_t v = (size_t) v_sel;
                if (L->slot_e[v] >= 0) L->slot_of[(size_t) L->slot_e[v]] = -1;
                L->slot_of[(size_t) e] = (int) v;
                L->slot_e[v] = e;
                L->slot_used[v] = C->tick;
                (void) hipMemcpyAsync(L->slot_ptr[v], L->arena + (size_t) e * kRec, kRec, hipMemcpyHostToDevice, C->copy);
                rec = L->slot_ptr[v];
                L->misses++; L->swaps++;
                miss_e.push_back(e);
            } else {
            miss_slot:
                int m = -1;
                for (size_t j = 0; j < miss_e.size(); ++j) if (miss_e[j] == e) m = (int) j;
                if (m < 0) {
                    m = (int) miss_e.size();
                    miss_e.push_back(e);
                    (void) hipMemcpyAsync(C->miss + (size_t) m * kRec, L->arena + (size_t) e * kRec, kRec,
                                          hipMemcpyHostToDevice, C->copy);
                }
                rec = C->miss + (size_t) m * kRec;
                L->misses++;
            }
            loc_r.push_back(r);
            for (int p = 0; p < 3; ++p) loc_m.push_back(rec_mat(rec, p));
        }
        const int n_loc = (int) loc_r.size();
        const int n_peer = (int) peer_r.size();
        const int n_cpu = use_cpu_dec ? (int) C->c_ids.size() : 0;
        if (n_peer > 0 || n_cpu > 0) (void) hipMemsetAsync(C->kparts.p, 0, (size_t) R * k3::Dim * 4, C->copy);
        if (n_cpu > 0) {
            C->h_cpu_rows.resize((size_t) n_cpu * k3::Dim);
            L->owner->cpu_moe->run_rows_bg(L->layer, C->bell->x, k3::Dim,
                                           C->c_ids.data(), C->c_tok.data(), C->c_dst.data(),
                                           n_cpu, C->h_cpu_rows.data(), k3::Dim);
        }

        // Launch peer card execution asynchronously BEFORE waiting on primary card's PCIe H2D expert copies.
        CCard * P = n_peer > 0 ? L->peer_card : nullptr;
        std::unique_lock<std::mutex> plk;
        if (P) {
            plk = std::unique_lock<std::mutex>(P->peer_mu);
            (void) hipSetDevice(P->device);
            std::vector<int> pord((size_t) n_peer);
            for (int i = 0; i < n_peer; ++i) pord[(size_t) i] = i;
            if (C->group) std::stable_sort(pord.begin(), pord.end(), [&](int a, int b) {
                return C->bell->ids[peer_r[(size_t) a]] < C->bell->ids[peer_r[(size_t) b]];
            });
            std::vector<k3::GroupDesc> pgr((size_t) n_peer);
            std::vector<int32_t> prows((size_t) n_peer), pdst((size_t) n_peer);
            std::vector<k3::Mat> pm((size_t) 3 * n_peer);
            int png = 0;
            for (int s2 = 0; s2 < n_peer; ++s2) {
                const int idx = pord[(size_t) s2];
                const int orig_r = peer_r[(size_t) idx];
                for (int p = 0; p < 3; ++p) pm[(size_t) 3 * s2 + p] = peer_m[(size_t) 3 * idx + p];
                prows[(size_t) s2] = orig_r / K;
                pdst[(size_t) s2] = orig_r;
                const bool same = C->group && s2 > 0 && C->bell->ids[peer_r[(size_t) pord[(size_t) s2 - 1]]] == C->bell->ids[orig_r]
                                  && pgr[(size_t) png - 1].rows < 8;
                if (same) pgr[(size_t) png - 1].rows++;
                else pgr[(size_t) png++] = { pm[(size_t) 3 * s2], pm[(size_t) 3 * s2 + 1], pm[(size_t) 3 * s2 + 2], s2, 1 };
            }
            const size_t x_n = (size_t) NT * k3::Dim;
            P->peer_x.need(x_n); P->peer_w.need((size_t) R); P->peer_out.need(x_n); P->peer_kparts.need((size_t) R * k3::Dim);
            P->peer_kgroups.need((size_t) n_peer); P->peer_krows.need((size_t) n_peer); P->peer_kdst.need((size_t) n_peer);
            P->peer_kmats.need((size_t) 3 * n_peer);
            (void) hipMemcpyAsync(P->peer_x.p, C->bell->x, x_n * 4, hipMemcpyHostToDevice, P->peer_st);
            (void) hipMemcpyAsync(P->peer_w.p, C->bell->w, (size_t) R * 4, hipMemcpyHostToDevice, P->peer_st);
            (void) hipMemcpyAsync(P->peer_kgroups.p, pgr.data(), (size_t) n_peer * sizeof(k3::GroupDesc), hipMemcpyHostToDevice, P->peer_st);
            (void) hipMemcpyAsync(P->peer_krows.p, prows.data(), (size_t) n_peer * 4, hipMemcpyHostToDevice, P->peer_st);
            (void) hipMemcpyAsync(P->peer_kdst.p, pdst.data(), (size_t) n_peer * 4, hipMemcpyHostToDevice, P->peer_st);
            (void) hipMemcpyAsync(P->peer_kmats.p, pm.data(), (size_t) 3 * n_peer * sizeof(k3::Mat), hipMemcpyHostToDevice, P->peer_st);
            (void) hipMemsetAsync(P->peer_kparts.p, 0, (size_t) R * k3::Dim * 4, P->peer_st);
            const int mr = NT > 1 && C->group ? 8 : 1;
            k3::launch_rdna_k3_grouped<true>(mr, L->owner->band8, dim3(k3::kK3Tiles / 8, k3::kK3Parts, unsigned(2 * png)),
                                             P->peer_st, P->peer_x.p, k3::Dim, P->peer_krows.p, nullptr, nullptr, P->peer_kgroups.p, png, P->kz.p);
            k3::middle_grouped_f16_kernel<<<dim3((unsigned) n_peer), 256, 0, P->peer_st>>>(
                P->kz.p, P->kz.p + (size_t) k3::MaxRoutes * k3::kK3Parts * k3::Dim, P->peer_kmats.p, 0.0f, P->kmid.p, P->kmid_scale.p);
            k3::launch_rdna_k3_grouped<false>(mr, L->owner->band8, dim3(k3::kK3Tiles / 8, k3::kK3Parts, unsigned(png)),
                                              P->peer_st, nullptr, 0, nullptr, P->kmid.p, P->kmid_scale.p, P->peer_kgroups.p, png, P->kzd.p);
            k3::postscale_scatter_f32_kernel<<<dim3((unsigned) n_peer), 256, 0, P->peer_st>>>(
                P->kzd.p, P->peer_kmats.p, P->peer_kdst.p, P->peer_kparts.p);
            weighted_sum_f32<<<dim3((unsigned) ((k3::Dim + 255) / 256), (unsigned) NT), 256, 0, P->peer_st>>>(
                P->peer_kparts.p, P->peer_w.p, K, k3::Dim, P->peer_out.p);
            C->h_peer_out.resize(x_n);
            (void) hipMemcpyAsync(C->h_peer_out.data(), P->peer_out.p, x_n * 4, hipMemcpyDeviceToHost, P->peer_st);
            (void) hipSetDevice(C->device);
        }

        // routes sorted by expert: each expert's rows (tokens) in one group of up to 8, so a verify step of several
        // tokens reads an expert's weights once (the kernel accumulates each row the same way, alone or in a group)
        if (C->pin_meta && C->h_kmeta && C->d_kmeta && R <= k3::MaxRoutes) {
            auto * dst_gr = (k3::GroupDesc *) C->h_kmeta;
            auto * dst_rows = (int32_t *) (C->h_kmeta + C->kmeta_off_rows);
            auto * dst_dst = (int32_t *) (C->h_kmeta + C->kmeta_off_dst);
            auto * dst_mats = (k3::Mat *) (C->h_kmeta + C->kmeta_off_mats);
            std::memset(dst_gr, 0, (size_t) R * sizeof(k3::GroupDesc));
            std::memset(dst_mats, 0, (size_t) 3 * R * sizeof(k3::Mat));
            for (int s2 = n_loc; s2 < R; ++s2) dst_dst[s2] = -1;
            C->ord_tmp.resize((size_t) n_loc);
            for (int i = 0; i < n_loc; ++i) C->ord_tmp[(size_t) i] = i;
            if (C->group) std::stable_sort(C->ord_tmp.begin(), C->ord_tmp.end(), [&](int a, int b) {
                return C->bell->ids[loc_r[(size_t) a]] < C->bell->ids[loc_r[(size_t) b]];
            });
            int ng = 0;
            for (int s2 = 0; s2 < n_loc; ++s2) {
                const int idx = C->ord_tmp[(size_t) s2];
                const int orig_r = loc_r[(size_t) idx];
                for (int p = 0; p < 3; ++p) dst_mats[(size_t) 3 * s2 + p] = loc_m[(size_t) 3 * idx + p];
                dst_rows[s2] = orig_r / K;
                dst_dst[s2] = orig_r;
                const bool same = C->group && s2 > 0 && C->bell->ids[loc_r[(size_t) C->ord_tmp[(size_t) s2 - 1]]] == C->bell->ids[orig_r]
                                  && dst_gr[(size_t) ng - 1].rows < 8;
                if (same) dst_gr[(size_t) ng - 1].rows++;
                else dst_gr[(size_t) ng++] = { dst_mats[(size_t) 3 * s2], dst_mats[(size_t) 3 * s2 + 1], dst_mats[(size_t) 3 * s2 + 2], s2, 1 };
            }
            const size_t copy_bytes = C->kmeta_off_mats + (size_t) 3 * R * sizeof(k3::Mat);
            (void) hipMemcpyAsync(C->d_kmeta, C->h_kmeta, copy_bytes, hipMemcpyHostToDevice, C->copy);
        } else {
            C->hgr.assign((size_t) R, k3::GroupDesc{});
            C->hrows.assign((size_t) R, 0);
            C->hdst2.assign((size_t) R, -1);
            C->hmats.assign((size_t) 3 * R, k3::Mat{});
            {
                std::vector<int> ord((size_t) n_loc);
                for (int i = 0; i < n_loc; ++i) ord[(size_t) i] = i;
                if (C->group) std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                    return C->bell->ids[loc_r[(size_t) a]] < C->bell->ids[loc_r[(size_t) b]];
                });
                int ng = 0;
                for (int s2 = 0; s2 < n_loc; ++s2) {
                    const int idx = ord[(size_t) s2];
                    const int orig_r = loc_r[(size_t) idx];
                    for (int p = 0; p < 3; ++p) C->hmats[(size_t) 3 * s2 + p] = loc_m[(size_t) 3 * idx + p];
                    C->hrows[(size_t) s2] = orig_r / K;
                    C->hdst2[(size_t) s2] = orig_r;
                    const bool same = C->group && s2 > 0 && C->bell->ids[loc_r[(size_t) ord[(size_t) s2 - 1]]] == C->bell->ids[orig_r]
                                      && C->hgr[(size_t) ng - 1].rows < 8;
                    if (same) C->hgr[(size_t) ng - 1].rows++;
                    else C->hgr[(size_t) ng++] = { C->hmats[(size_t) 3 * s2], C->hmats[(size_t) 3 * s2 + 1], C->hmats[(size_t) 3 * s2 + 2], s2, 1 };
                }
            }
            (void) hipMemcpyAsync(C->kgroups.p, C->hgr.data(), (size_t) R * sizeof(k3::GroupDesc), hipMemcpyHostToDevice, C->copy);
            (void) hipMemcpyAsync(C->krows.p, C->hrows.data(), (size_t) R * 4, hipMemcpyHostToDevice, C->copy);
            (void) hipMemcpyAsync(C->kdst.p, C->hdst2.data(), (size_t) R * 4, hipMemcpyHostToDevice, C->copy);
            (void) hipMemcpyAsync(C->kmats.p, C->hmats.data(), (size_t) 3 * R * sizeof(k3::Mat), hipMemcpyHostToDevice, C->copy);
        }
        if (P) {
            (void) hipSetDevice(P->device);
            const hipError_t pe = hipStreamSynchronize(P->peer_st);
            if (pe != hipSuccess)
                std::fprintf(stderr, "hy4: peer decode L%d (n_peer=%d, R=%d, NT=%d) failed: %s\n",
                             L->layer, n_peer, R, NT, hipGetErrorString(pe));
            (void) hipSetDevice(C->device);
            const size_t x_n = (size_t) NT * k3::Dim;
            (void) hipMemcpyAsync(C->d_peer_out.p, C->h_peer_out.data(), x_n * 4, hipMemcpyHostToDevice, C->copy);
            C->bell->has_peer = 1;
            plk.unlock();
        }
        if (n_cpu > 0) {
            const auto tc0 = std::chrono::steady_clock::now();
            L->owner->cpu_moe->run_rows_join();
            const size_t x_n = (size_t) NT * k3::Dim;
            C->h_cpu_dec_out.assign(x_n, 0.0f);
            for (int r = 0; r < n_cpu; ++r) {
                const float wr = C->c_w[(size_t) r];
                const float * src = C->h_cpu_rows.data() + (size_t) r * k3::Dim;
                float * dst = C->h_cpu_dec_out.data() + (size_t) C->c_tok[(size_t) r] * k3::Dim;
                for (int j = 0; j < k3::Dim; ++j) dst[j] += wr * src[j];
            }
            (void) hipMemcpyAsync(C->d_cpu_dec_out.p, C->h_cpu_dec_out.data(), x_n * 4, hipMemcpyHostToDevice, C->copy);
            C->bell->has_cpu = 1;
            C->cpu_dec_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tc0).count();
        }
        (void) hipStreamSynchronize(C->copy);
        C->steps++;
        C->misses += (long) miss_e.size();
        C->host_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        C->bell->done = s;
        served = s;
    }
}


// copy every non-resident expert of layer Lx into prefetch buffer b (on C->copy, after the buffer's last reader)
static void pre_fill(CCard * C, CLayer * Lx, int b) {
    if (C->pre_freed[b]) (void) hipStreamWaitEvent(C->copy, C->evf[C->pre_free[b]], 0);
    auto & pos = C->pre_pos[b];
    pos.assign(512, -1);
    // one copy per run of consecutive non-resident experts: they are consecutive in the arena and in the buffer, and
    // one call per expert (about 370 a layer) kept the host busy ~4 ms while card 0 waited for the layer's groups
    int n = 0, run_e = -1, run_n = 0;
    auto flush = [&]() {
        if (run_n) (void) hipMemcpyAsync(C->pre[b] + (size_t) (n - run_n) * kRec, Lx->arena + (size_t) run_e * kRec,
                                         (size_t) run_n * kRec, hipMemcpyHostToDevice, C->copy);
        run_n = 0;
    };
    for (int e = 0; e < 512 && n < C->pre_cap; ++e) {
        if (Lx->slot_of[(size_t) e] >= 0 || (!Lx->peer_slot_of.empty() && Lx->peer_slot_of[(size_t) e] >= 0)) {
            flush(); continue;
        }
        if (!run_n) run_e = e;
        pos[(size_t) e] = n;
        ++n; ++run_n;
    }
    flush();
    const int my = C->ev_next; C->ev_next = (C->ev_next + 1) % CCard::kEv;
    (void) hipEventRecord(C->evc[my], C->copy);
    C->pre_done[b] = my;
    C->pre_layer[b] = Lx->layer;
    C->pre_tick[b] = C->tick;
}

static void run_cached(void * user, void * stream, int, const float * x, const int32_t * ids, const float * w, float * out,
                       int64_t n_in, int64_t k, int64_t nt, int64_t n_out) {
    auto * L = (CLayer *) user;
    CCard * C = L->card;
    hipStream_t st = (hipStream_t) stream;
    const int64_t routes = k * nt;
    using namespace k3;
    if (routes <= kMissSlots) {
        const int R = (int) routes;
        const bool want_peer_xw = C->peer_on && L->peer_card && !L->peer_slot_of.empty();
        const bool want_cpu_xw = C->cpu_dec_on && L->arena != nullptr;
        const bool copy_xw = (want_peer_xw || want_cpu_xw) && nt <= 8 && n_in == Dim;
        bell_publish<<<1, 64, 0, st>>>(C->bell, ids, x, w, R, (int) k, (int) nt, (int) n_in, L->layer, copy_xw);
        bell_wait<<<1, 1, 0, st>>>(C->bell);
        const int mr = nt > 1 && C->group ? 8 : 1;   // one token: every group has one row
        const k3::GroupDesc * d_gr = C->pin_meta && C->d_kmeta ? (const k3::GroupDesc *) C->d_kmeta : C->kgroups.p;
        const int32_t * d_rows = C->pin_meta && C->d_kmeta ? (const int32_t *) (C->d_kmeta + C->kmeta_off_rows) : C->krows.p;
        const int32_t * d_dst = C->pin_meta && C->d_kmeta ? (const int32_t *) (C->d_kmeta + C->kmeta_off_dst) : C->kdst.p;
        const k3::Mat * d_mats = C->pin_meta && C->d_kmeta ? (const k3::Mat *) (C->d_kmeta + C->kmeta_off_mats) : C->kmats.p;
        launch_rdna_k3_grouped<true>(mr, L->owner->band8, dim3(kK3Tiles / 8, kK3Parts, unsigned(2 * R)), st, x, (size_t) n_in,
                                     d_rows, nullptr, nullptr, d_gr, R, C->kz.p);
        middle_grouped_f16_kernel<<<dim3((unsigned) R), 256, 0, st>>>(C->kz.p, C->kz.p + (size_t) MaxRoutes * kK3Parts * Dim,
                                                                      d_mats, 0.0f, C->kmid.p, C->kmid_scale.p);
        launch_rdna_k3_grouped<false>(mr, L->owner->band8, dim3(kK3Tiles / 8, kK3Parts, unsigned(R)), st, nullptr, 0, nullptr,
                                      C->kmid.p, C->kmid_scale.p, d_gr, R, C->kzd.p);
        postscale_scatter_f32_kernel<<<dim3((unsigned) R), 256, 0, st>>>(C->kzd.p, d_mats, d_dst, C->kparts.p);
        dim3 grid((unsigned) ((n_out + 255) / 256), (unsigned) nt);
        weighted_sum_f32<<<grid, 256, 0, st>>>(C->kparts.p, w, (int) k, (int) n_out, out);
        if (copy_xw && want_peer_xw) {
            add_peer_out_f32<<<(unsigned) std::min<int64_t>(1024, (nt * n_out + 255) / 256), 256, 0, st>>>(
                out, C->d_peer_out.p, C->bell, (int) (nt * n_out));
        }
        if (copy_xw && want_cpu_xw) {
            add_cpu_dec_out_f32<<<(unsigned) std::min<int64_t>(1024, (nt * n_out + 255) / 256), 256, 0, st>>>(
                out, C->d_cpu_dec_out.p, C->bell, (int) (nt * n_out));
        }
        return;
    }
    // a prompt step: grouped by expert on the host; resident experts read in place, the others staged into one of two
    // halves of the staging slots; the copies of a slice overlap the previous slice's compute (events, no host waits)
    const auto pt0 = std::chrono::steady_clock::now();
    double stage_us = 0;
    const bool use_peer_pf = C->peer_on && L->peer_card && !L->peer_slot_of.empty();
    const bool use_cpu_pf = (L->owner->cpu_pf || C->cpu_dec_on) && L->owner->cpu_moe && L->arena != nullptr && n_in == Dim && n_out == Dim;
    C->hid.resize((size_t) routes);
    (void) hipMemcpyAsync(C->hid.data(), ids, (size_t) routes * 4, hipMemcpyDeviceToHost, st);
    if (use_peer_pf || use_cpu_pf) {
        C->h_pf_w.resize((size_t) routes);
        (void) hipMemcpyAsync(C->h_pf_w.data(), w, (size_t) routes * 4, hipMemcpyDeviceToHost, st);
    }
    if (use_cpu_pf) {
        C->h_pf_x.resize((size_t) nt * n_in);
        (void) hipMemcpyAsync(C->h_pf_x.data(), x, (size_t) nt * n_in * 4, hipMemcpyDeviceToHost, st);
    }
    C->px16.need((size_t) (n_in * nt));
    f32_to_f16<<<(unsigned) std::min<int64_t>(1024, (n_in * nt + 255) / 256), 256, 0, st>>>(x, (__half *) C->px16.p, n_in * nt);
    // --exl3-prefetch: this layer's non-resident experts from a prefetch buffer (filled now if the layer before
    // did not), the next layer's copied into the other buffer meanwhile
    int pb = -1;
    if (C->pre[0] && L->arena) {
        for (int b = 0; b < 2; ++b) if (C->pre_layer[b] == L->layer && C->pre_tick[b] == C->tick) pb = b;
        if (pb < 0) { pb = 0; pre_fill(C, L, pb); }
        auto it = std::find(C->layers.begin(), C->layers.end(), L->layer);
        CLayer * Ln = nullptr;
        for (++it; it != C->layers.end() && !Ln; ++it) if (C->by_layer[(size_t) *it]->arena) Ln = C->by_layer[(size_t) *it];
        if (Ln) pre_fill(C, Ln, 1 - pb);
        (void) hipStreamWaitEvent(st, C->evc[C->pre_done[pb]], 0);
    }
    const auto tw0 = std::chrono::steady_clock::now();
    const hipError_t syn = hipStreamSynchronize(st);
    C->pf_wait_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tw0).count();
    if (syn != hipSuccess) {
        std::fprintf(stderr, "hy4: exl3 run_cached: hipStreamSynchronize failed (%s)\n", hipGetErrorString(syn));
        return;
    }
    const int NE = 512;
    std::vector<int> cnt(NE + 1, 0);
    for (int64_t r = 0; r < routes; ++r) {
        int32_t e = C->hid[(size_t) r];
        if (e < 0 || e >= NE) {
            std::fprintf(stderr, "hy4: exl3 run_cached: invalid expert id %d at layer %d route %lld (check GPU clock/undervolt)\n",
                         (int) e, L->layer, (long long) r);
            return;
        }
        cnt[(size_t) e + 1]++;
    }
    for (int e = 0; e < NE; ++e) cnt[(size_t) e + 1] += cnt[(size_t) e];
    std::vector<int> at(cnt.begin(), cnt.end() - 1);
    C->htok.resize((size_t) routes); C->hdst.resize((size_t) routes);
    for (int64_t r = 0; r < routes; ++r) {
        const int p = at[(size_t) C->hid[(size_t) r]]++;
        C->htok[(size_t) p] = (int32_t) (r / k);
        C->hdst[(size_t) p] = (int32_t) r;
    }
    C->ptok.need((size_t) routes); C->pdst.need((size_t) routes); C->prows.need((size_t) (routes * n_out));
    const int cap = pf::kWmmaBatchCap, half = kPfSlots / 2;
    pf::MoePassScratch sc;
    sc.wmma_x = C->pwx.p; sc.group_y = C->pgy.p; sc.wmma_g = C->pwg.p; sc.wmma_u = C->pwu.p; sc.wmma_h = C->pwh.p;
    auto pm = [](const k3::Mat & m) { return pf::PfMat{ m.trellis, m.suh, m.svh, m.ki, m.nj, m.words }; };

    // HY4_EXL3_PEER=1: split peer-resident experts off to peer card in parallel (zero PCIe weight copies).
    std::vector<int32_t> p_tok, p_dst;
    std::vector<float> p_w;
    std::vector<pf::PfGroup> p_groups;
    struct PSlice { int first, rows, g0, ng; std::array<int, 4> ca; std::array<int, 3> cm; };
    std::vector<PSlice> p_sl;
    std::vector<pf::PfGroup> p_up;
    if (use_peer_pf) {
        for (int e = 0; e < NE; ++e) {
            const int f = cnt[(size_t) e], n0 = cnt[(size_t) e + 1] - f;
            if (n0 <= 0) continue;
            if (L->slot_of[(size_t) e] >= 0) continue;
            const int psl = L->peer_slot_of[(size_t) e];
            if (psl < 0) continue;
            const uint8_t * prec = L->peer_slot_ptr[(size_t) psl];
            int p_f = (int) p_tok.size();
            for (int q = 0; q < n0; ++q) {
                const int32_t orig_r = C->hdst[(size_t) (f + q)];
                p_tok.push_back(C->htok[(size_t) (f + q)]);
                p_dst.push_back(p_f + q);
                p_w.push_back(C->h_pf_w[(size_t) orig_r]);
            }
            int n = n0, cur = p_f;
            while (n > 0) {
                const int take = std::min(n, cap);
                if (p_sl.empty() || p_sl.back().rows + take > cap) {
                    p_sl.push_back({ cur, 0, (int) p_groups.size(), 0, {}, {} });
                }
                PSlice & PS = p_sl.back();
                p_groups.push_back({ pm(rec_mat(prec, 0)), pm(rec_mat(prec, 1)), pm(rec_mat(prec, 2)), cur - PS.first, take });
                PS.rows += take; PS.ng++;
                cur += take; n -= take;
            }
        }
        for (PSlice & PS : p_sl) {
            for (int c = 0; c < 3; ++c) {
                PS.ca[(size_t) c] = (int) p_up.size();
                for (int g = PS.g0; g < PS.g0 + PS.ng; ++g) {
                    const auto & G = p_groups[(size_t) g];
                    const int gc = G.rows >= 48 ? 2 : G.rows >= 17 ? 1 : 0;
                    if (gc == c) { p_up.push_back(G); PS.cm[(size_t) c] = std::max(PS.cm[(size_t) c], (int) G.rows); }
                }
            }
            PS.ca[3] = (int) p_up.size();
        }
    }
    const int n_peer_routes = (int) p_tok.size();
    CCard * P = n_peer_routes > 0 ? L->peer_card : nullptr;
    std::unique_lock<std::mutex> plk;
    std::vector<uint16_t> h_px16;
    if (P) {
        const auto ppt0 = std::chrono::steady_clock::now();
        C->peer_pf_routes += n_peer_routes;
        const size_t px_n = (size_t) nt * n_in;
        h_px16.resize(px_n);
        (void) hipMemcpyAsync(h_px16.data(), C->px16.p, px_n * 2, hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        plk = std::unique_lock<std::mutex>(P->peer_mu);
        (void) hipSetDevice(P->device);
        P->px16.need(px_n);
        P->ptok.need((size_t) n_peer_routes);
        P->pdst.need((size_t) n_peer_routes);
        P->prows.need((size_t) n_peer_routes * n_out);
        P->pgroups.need(p_up.size());
        P->peer_w.need((size_t) n_peer_routes);
        P->peer_pout32.need((size_t) nt * n_out);
        P->peer_pout16.need((size_t) nt * n_out);
        (void) hipMemcpyAsync(P->px16.p, h_px16.data(), px_n * 2, hipMemcpyHostToDevice, P->peer_st);
        (void) hipMemcpyAsync(P->ptok.p, p_tok.data(), (size_t) n_peer_routes * 4, hipMemcpyHostToDevice, P->peer_st);
        (void) hipMemcpyAsync(P->pdst.p, p_dst.data(), (size_t) n_peer_routes * 4, hipMemcpyHostToDevice, P->peer_st);
        (void) hipMemcpyAsync(P->peer_w.p, p_w.data(), (size_t) n_peer_routes * 4, hipMemcpyHostToDevice, P->peer_st);
        (void) hipMemcpyAsync(P->pgroups.p, p_up.data(), p_up.size() * sizeof(pf::PfGroup), hipMemcpyHostToDevice, P->peer_st);
        pf::MoePassScratch psc;
        psc.wmma_x = P->pwx.p; psc.group_y = P->pgy.p; psc.wmma_g = P->pwg.p; psc.wmma_u = P->pwu.p; psc.wmma_h = P->pwh.p;
        for (const PSlice & PS : p_sl) {
            (void) hipMemsetAsync(P->pwg.p, 0, (size_t) PS.rows * pf::F * 2, P->peer_st);
            (void) hipMemsetAsync(P->pwu.p, 0, (size_t) PS.rows * pf::F * 2, P->peer_st);
            (void) hipMemsetAsync(P->pwh.p, 0, (size_t) PS.rows * pf::F * 2, P->peer_st);
            (void) hipMemsetAsync(P->pwx.p, 0, (size_t) PS.rows * pf::F * 2, P->peer_st);
            (void) hipMemsetAsync(P->pgy.p, 0, (size_t) PS.rows * pf::F * 4, P->peer_st);
            for (int c = 0; c < 3; ++c) {
                const int g0 = PS.ca[(size_t) c], g1 = PS.ca[(size_t) c + 1];
                if (g1 <= g0) continue;
                pf::launch_wmma_moe_batch<false>(P->pgroups.p + g0, g1 - g0, PS.rows, PS.cm[(size_t) c], L->owner->band8, 0.0f,
                                                 P->px16.p, P->ptok.p + PS.first, P->pdst.p + PS.first, psc, P->prows.p, nullptr, nullptr, P->peer_st);
            }
        }
        (void) hipMemsetAsync(P->peer_pout32.p, 0, (size_t) nt * n_out * 4, P->peer_st);
        dim3 sgrid((unsigned) ((n_out + 255) / 256), (unsigned) n_peer_routes);
        weighted_scatter_add_f32<<<sgrid, 256, 0, P->peer_st>>>(P->prows.p, P->ptok.p, P->peer_w.p, n_peer_routes, (int) n_out, P->peer_pout32.p);
        f32_to_f16_vec<<<(unsigned) std::min<int64_t>(1024, (nt * n_out + 255) / 256), 256, 0, P->peer_st>>>(
            P->peer_pout32.p, (__half *) P->peer_pout16.p, nt * n_out);
        C->h_peer_pout16.resize((size_t) nt * n_out);
        (void) hipMemcpyAsync(C->h_peer_pout16.data(), P->peer_pout16.p, (size_t) nt * n_out * 2, hipMemcpyDeviceToHost, P->peer_st);
        const hipError_t ple = hipGetLastError();
        if (ple != hipSuccess)
            std::fprintf(stderr, "hy4: peer prefill launch L%d (n_peer=%d, nt=%lld) failed: %s\n",
                         L->layer, n_peer_routes, (long long) nt, hipGetErrorString(ple));
        (void) hipSetDevice(C->device);
        C->peer_pf_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ppt0).count();
        (void) hipMemsetAsync(C->prows.p, 0, (size_t) routes * n_out * 4, st);
    }

    // HY4_EXL3_CPU_PREFILL=1: launch non-resident, non-peer experts on CPU AVX-512 pool in parallel with GPUs.
    // On card 1 with HY4_EXL3_SPLIT_ALL=1 (cpu_dec_on), force ALL missing routes to CPU (zero PCIe x2 copies).
    const int cpu_max_r = C->cpu_dec_on ? 0 : L->owner->cpu_pf_max_rows;
    int n_cpu_routes = 0;
    if (use_cpu_pf) {
        C->c_ids.clear(); C->c_tok.clear(); C->c_dst.clear(); C->c_w.clear();
        for (int e = 0; e < NE; ++e) {
            const int f = cnt[(size_t) e], n0 = cnt[(size_t) e + 1] - f;
            if (n0 <= 0) continue;
            if (cpu_max_r > 0 && n0 > cpu_max_r) continue;
            if (L->slot_of[(size_t) e] >= 0) continue;
            if (use_peer_pf && L->peer_slot_of[(size_t) e] >= 0) continue;
            for (int q = 0; q < n0; ++q) {
                const int32_t orig_r = C->hdst[(size_t) (f + q)];
                C->c_ids.push_back(e);
                C->c_tok.push_back(C->htok[(size_t) (f + q)]);
                C->c_dst.push_back(n_cpu_routes++);
                C->c_w.push_back(C->h_pf_w[(size_t) orig_r]);
            }
        }
        if (n_cpu_routes > 0) {
            C->cpu_pf_routes += n_cpu_routes;
            C->h_cpu_rows.resize((size_t) n_cpu_routes * n_out);
            L->owner->cpu_moe->run_rows_bg(L->layer, C->h_pf_x.data(), n_in,
                                           C->c_ids.data(), C->c_tok.data(), C->c_dst.data(),
                                           n_cpu_routes, C->h_cpu_rows.data(), n_out);
            if (!P) (void) hipMemsetAsync(C->prows.p, 0, (size_t) routes * n_out * 4, st);
        }
    }

    // Repack local routes contiguously when peer or CPU experts are offloaded so each slice's group.first stays exact in [0, S.rows).
    const bool repack_local = (n_peer_routes > 0 || n_cpu_routes > 0);
    std::vector<int32_t> l_tok, l_dst;
    if (repack_local) {
        l_tok.reserve((size_t) routes - (size_t) n_peer_routes - (size_t) n_cpu_routes);
        l_dst.reserve((size_t) routes - (size_t) n_peer_routes - (size_t) n_cpu_routes);
    }

    // the slices: whole experts (an expert with more rows than cap is cut), at most cap rows and half staged experts
    struct Slice { int first, rows, g0, ng, half; };
    std::vector<Slice> sl;
    C->hgroups.clear();
    std::vector<std::pair<int, int>> stage;     // (group index, expert) to copy, per slice in order
    std::vector<int> stage_at;                  // first stage entry of each slice
    int staged = 0;
    auto open_slice = [&](int f) {
        sl.push_back({ f, 0, (int) C->hgroups.size(), 0, (int) (sl.size() % 2) });
        stage_at.push_back((int) stage.size());
        staged = 0;
    };
    for (int e = 0; e < NE; ++e) {
        int f = cnt[(size_t) e], n = cnt[(size_t) e + 1] - f;
        const int slot = L->slot_of[(size_t) e];
        const int psl = (use_peer_pf && slot < 0) ? L->peer_slot_of[(size_t) e] : -1;
        if (g_expert_map && n > 0) ((slot >= 0 || psl >= 0) ? L->n_vram : L->n_ram)[(size_t) e] += (uint32_t) n;
        if (!L->prof_hits.empty() && n > 0) L->prof_hits[(size_t) e] += (long) n;
        if (use_peer_pf && slot < 0 && psl >= 0) continue;
        if (use_cpu_pf && slot < 0 && psl < 0 && (cpu_max_r <= 0 || n <= cpu_max_r)) continue;
        int cur_f = f;
        if (repack_local && n > 0) {
            cur_f = (int) l_tok.size();
            for (int q = 0; q < n; ++q) {
                l_tok.push_back(C->htok[(size_t) (f + q)]);
                l_dst.push_back(C->hdst[(size_t) (f + q)]);
            }
        }
        while (n > 0) {
            const int take = std::min(n, cap);
            if (sl.empty() || sl.back().rows + take > cap || (pb < 0 && slot < 0 && staged == half)) open_slice(cur_f);
            Slice & S = sl.back();
            const uint8_t * rec;
            if (slot >= 0) rec = L->slot_ptr[(size_t) slot];
            else if (pb >= 0) {
                const int q = C->pre_pos[pb][(size_t) e];
                if (q < 0) { std::fprintf(stderr, "hy4: prefetch: layer %d expert %d not in buffer %d (holds layer %d)\n", L->layer, e, pb, C->pre_layer[pb]); std::abort(); }
                rec = C->pre[pb] + (size_t) q * kRec; L->pf_misses++;
            }
            else {
                rec = C->pfst + (size_t) (S.half * half + staged) * kRec;
                stage.emplace_back((int) C->hgroups.size(), e);
                ++staged; L->pf_misses++;
            }
            C->hgroups.push_back({ pm(rec_mat(rec, 0)), pm(rec_mat(rec, 1)), pm(rec_mat(rec, 2)), cur_f - S.first, take });
            S.rows += take; S.ng++;
            cur_f += take; n -= take;
        }
    }
    if (repack_local) {
        if (!l_tok.empty()) {
            (void) hipMemcpyAsync(C->ptok.p, l_tok.data(), l_tok.size() * 4, hipMemcpyHostToDevice, st);
            (void) hipMemcpyAsync(C->pdst.p, l_dst.data(), l_dst.size() * 4, hipMemcpyHostToDevice, st);
        }
    } else {
        (void) hipMemcpyAsync(C->ptok.p, C->htok.data(), (size_t) routes * 4, hipMemcpyHostToDevice, st);
        (void) hipMemcpyAsync(C->pdst.p, C->hdst.data(), (size_t) routes * 4, hipMemcpyHostToDevice, st);
    }
    // the groups of every slice in one upload, sorted by size class inside each slice
    std::vector<pf::PfGroup> up;
    std::vector<std::array<int, 4>> cls_at;     // per slice: start of class 0, 1, 2 in `up`, end
    std::vector<std::array<int, 3>> cls_max;
    for (const Slice & S : sl) {
        std::array<int, 4> ca{}; std::array<int, 3> cm{};
        for (int c = 0; c < 3; ++c) {
            ca[(size_t) c] = (int) up.size();
            for (int g = S.g0; g < S.g0 + S.ng; ++g) {
                const auto & G = C->hgroups[(size_t) g];
                const int gc = G.rows >= 48 ? 2 : G.rows >= 17 ? 1 : 0;
                if (gc == c) { up.push_back(G); cm[(size_t) c] = std::max(cm[(size_t) c], (int) G.rows); }
            }
        }
        ca[3] = (int) up.size();
        cls_at.push_back(ca); cls_max.push_back(cm);
    }
    C->hup = up;
    C->pgroups.need(up.size());
    (void) hipMemcpyAsync(C->pgroups.p, C->hup.data(), up.size() * sizeof(pf::PfGroup), hipMemcpyHostToDevice, st);
    for (size_t i = 0; i < sl.size(); ++i) {
        const Slice & S = sl[i];
        const int h = S.half;
        const int s0 = stage_at[i], s1 = i + 1 < sl.size() ? stage_at[i + 1] : (int) stage.size();
        const int my = C->ev_next;
        C->ev_next = (C->ev_next + 1) % CCard::kEv;
        if (s1 > s0) {
            if (C->free_of_half[h] >= 0)                                // the slice that last used this half is done
                (void) hipStreamWaitEvent(C->copy, C->evf[C->free_of_half[h]], 0);
            for (int q = s0; q < s1; ++q)
                (void) hipMemcpyAsync(C->pfst + (size_t) (h * half + (q - s0)) * kRec, L->arena + (size_t) stage[(size_t) q].second * kRec,
                                      kRec, hipMemcpyHostToDevice, C->copy);
            (void) hipEventRecord(C->evc[my], C->copy);
            (void) hipStreamWaitEvent(st, C->evc[my], 0);
        }
        // a class's launch reads rows the others left: start them clean
        (void) hipMemsetAsync(C->pwg.p, 0, (size_t) S.rows * pf::F * 2, st);
        (void) hipMemsetAsync(C->pwu.p, 0, (size_t) S.rows * pf::F * 2, st);
        (void) hipMemsetAsync(C->pwh.p, 0, (size_t) S.rows * pf::F * 2, st);
        (void) hipMemsetAsync(C->pwx.p, 0, (size_t) S.rows * pf::F * 2, st);
        (void) hipMemsetAsync(C->pgy.p, 0, (size_t) S.rows * pf::F * 4, st);
        for (int c = 0; c < 3; ++c) {
            const int g0 = cls_at[i][(size_t) c], g1 = cls_at[i][(size_t) c + 1];
            if (g1 <= g0) continue;
            pf::launch_wmma_moe_batch<false>(C->pgroups.p + g0, g1 - g0, S.rows, cls_max[i][(size_t) c], L->owner->band8, 0.0f,
                                             C->px16.p, C->ptok.p + S.first, C->pdst.p + S.first, sc, C->prows.p, nullptr, nullptr, st);
        }
        (void) hipEventRecord(C->evf[my], st);
        C->free_of_half[h] = my;
        // one slice at a time: without this wait the pipelined slices gave NaN (a race not found yet, 2026-11-30)
        if (pb < 0 && !std::getenv("HY4_EXL3_PF_PIPELINE")) { (void) hipStreamSynchronize(st); (void) hipStreamSynchronize(C->copy); }
    }
    if (!sl.empty()) {
        dim3 grid((unsigned) ((n_out + 255) / 256), (unsigned) nt);
        weighted_sum_f32<<<grid, 256, 0, st>>>(C->prows.p, w, (int) k, (int) n_out, out);
    } else {
        (void) hipMemsetAsync(out, 0, (size_t) nt * n_out * 4, st);
    }
    if (P) {
        (void) hipSetDevice(P->device);
        const hipError_t pe = hipStreamSynchronize(P->peer_st);
        if (pe != hipSuccess)
            std::fprintf(stderr, "hy4: peer prefill sync L%d (n_peer=%d, nt=%lld) failed: %s\n",
                         L->layer, n_peer_routes, (long long) nt, hipGetErrorString(pe));
        (void) hipSetDevice(C->device);
        const size_t px_o = (size_t) nt * n_out;
        (void) hipMemcpyAsync(C->d_peer_pout16.p, C->h_peer_pout16.data(), px_o * 2, hipMemcpyHostToDevice, st);
        add_f16_to_f32<<<(unsigned) std::min<int64_t>(1024, (px_o + 255) / 256), 256, 0, st>>>(
            out, (const __half *) C->d_peer_pout16.p, px_o);
        plk.unlock();
    }
    if (n_cpu_routes > 0) {
        const auto tj0 = std::chrono::steady_clock::now();
        L->owner->cpu_moe->run_rows_join();
        C->cpu_pf_join_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tj0).count();
        const size_t px_o = (size_t) nt * n_out;
        C->h_cpu_sum.assign(px_o, 0.0f);
        for (int r = 0; r < n_cpu_routes; ++r) {
            const float wr = C->c_w[(size_t) r];
            const float * src = C->h_cpu_rows.data() + (size_t) r * n_out;
            float * dst = C->h_cpu_sum.data() + (size_t) C->c_tok[(size_t) r] * n_out;
            for (int64_t j = 0; j < n_out; ++j) dst[j] += wr * src[j];
        }
        C->d_cpu_out.need(px_o);
        (void) hipMemcpyAsync(C->d_cpu_out.p, C->h_cpu_sum.data(), px_o * 4, hipMemcpyHostToDevice, st);
        add_f32_to_f32<<<(unsigned) std::min<int64_t>(1024, (px_o + 255) / 256), 256, 0, st>>>(
            out, C->d_cpu_out.p, (long) px_o);
    }
    if (pb >= 0) {
        const int my = C->ev_next; C->ev_next = (C->ev_next + 1) % CCard::kEv;
        (void) hipEventRecord(C->evf[my], st);
        C->pre_free[pb] = my; C->pre_freed[pb] = true;
    }
    C->pf_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - pt0).count();
    C->pf_stage_us += stage_us;
    (void) stage_us;
    C->pf_calls++;
}


Exl3Experts::~Exl3Experts() {
    // Stop and join all card threads first so no thread touches a peer card's freed allocations.
    for (auto & C : ccards) C->stop = true;
    for (auto & C : ccards) if (C->th.joinable()) C->th.join();
    for (auto & C : ccards) {
        (void) hipSetDevice(C->device);
        for (auto * p : C->slot_blocks) (void) hipFree(p);
        if (C->miss) (void) hipFree(C->miss);
        if (C->pfst) (void) hipFree(C->pfst);
        for (int b = 0; b < 2; ++b) if (C->pre[b]) (void) hipFree(C->pre[b]);
        if (C->copy) (void) hipStreamDestroy(C->copy);
        if (C->peer_st) (void) hipStreamDestroy(C->peer_st);
        if (C->bell) (void) hipHostFree((void *) C->bell);
        if (C->h_kmeta) (void) hipHostFree(C->h_kmeta);
        if (C->d_kmeta) (void) hipFree(C->d_kmeta);
    }
    for (auto * p : arenas) if (p) (void) hipHostFree(p);
}

bool exl3_load_cached(Exl3Experts * x, const std::vector<std::pair<int, int>> & layer_dev, int first_moe,
                      const std::string & profile, const std::map<int, size_t> & budget, bool prefetch, std::string & err) {
    try {
        // The copies go through SDMA (the runtime's default). Until 2026-12-03 the cache required blit copies
        // (HSA_ENABLE_SDMA=0) after greedy text changed run to run with SDMA; that was measured with the cards
        // undervolted and overclocked. At factory settings SDMA gives the exact ppl and the same greedy text on every
        // run, and the blit copies are the ones that diverge or give NaN now and then (docs/hy4/EXL3.md).
        const auto t0 = std::chrono::steady_clock::now();
        // the usage profile: one line per MoE layer from first_moe, 512 counts (local/hy4-expert-profile.txt)
        x->first_moe = first_moe;
        if (const char * ps = std::getenv("HY4_EXL3_PROFILE_SAVE")) x->profile_save = ps;
        const bool global_prof = std::getenv("HY4_EXL3_GLOBAL_PROF") && std::getenv("HY4_EXL3_GLOBAL_PROF")[0] == '1';
        const bool split_all = std::getenv("HY4_EXL3_SPLIT_ALL") && std::getenv("HY4_EXL3_SPLIT_ALL")[0] == '1';
        const bool peer_mode = split_all || (std::getenv("HY4_EXL3_PEER") && std::getenv("HY4_EXL3_PEER")[0] == '1');
        const int peer_c1_own_env = (std::getenv("HY4_EXL3_PEER_C1_OWN") && std::atoi(std::getenv("HY4_EXL3_PEER_C1_OWN")) > 0)
                                        ? std::atoi(std::getenv("HY4_EXL3_PEER_C1_OWN")) : 0;
        const size_t peer_keep_mib = (std::getenv("HY4_EXL3_PEER_KEEP_MIB") && std::atoi(std::getenv("HY4_EXL3_PEER_KEEP_MIB")) > 0)
                                         ? (size_t) std::atoi(std::getenv("HY4_EXL3_PEER_KEEP_MIB")) : 3300ull;
        const bool cpu_pf_mode = std::getenv("HY4_EXL3_CPU_PREFILL") && std::getenv("HY4_EXL3_CPU_PREFILL")[0] == '1';
        const bool cpu_pf_drop_prefetch = !(std::getenv("HY4_EXL3_CPU_NO_PREFETCH") && std::getenv("HY4_EXL3_CPU_NO_PREFETCH")[0] == '0');
        const int cpu_pf_threads = (std::getenv("HY4_EXL3_CPU_THREADS") && std::atoi(std::getenv("HY4_EXL3_CPU_THREADS")) > 0)
                                       ? std::atoi(std::getenv("HY4_EXL3_CPU_THREADS")) : 0;
        const int cpu_pf_max_rows = (std::getenv("HY4_EXL3_CPU_MAX_ROWS") && std::atoi(std::getenv("HY4_EXL3_CPU_MAX_ROWS")) > 0)
                                        ? std::atoi(std::getenv("HY4_EXL3_CPU_MAX_ROWS")) : 0;
        const bool adapt_lfu = std::getenv("HY4_EXL3_ADAPT_LFU") && std::getenv("HY4_EXL3_ADAPT_LFU")[0] == '1';
        const uint32_t decay_steps = (std::getenv("HY4_EXL3_DECAY_STEPS") && std::atoi(std::getenv("HY4_EXL3_DECAY_STEPS")) > 0)
                                         ? (uint32_t) std::atoi(std::getenv("HY4_EXL3_DECAY_STEPS")) : 256u;
        const uint64_t stale_steps = (std::getenv("HY4_EXL3_STALE_STEPS") && std::atoll(std::getenv("HY4_EXL3_STALE_STEPS")) >= 0)
                                         ? (uint64_t) std::atoll(std::getenv("HY4_EXL3_STALE_STEPS")) : 256ull;
        std::vector<std::vector<long>> prof;
        if (!profile.empty()) {
            if (!almond::exl3::cache::load_routes_profile(profile, 512, prof, err)) return false;
        }
        // the arena: every layer's 512 records in pinned host memory, read with 16 threads
        const int NE = 512;
        std::vector<CLayer *> ls;
        for (auto & ld : layer_dev) {
            void * p = nullptr;
            if (hipHostMalloc(&p, (size_t) NE * kRec, hipHostMallocPortable) != hipSuccess) { err = "cannot pin the expert arena"; return false; }
            x->arenas.push_back((uint8_t *) p);
            auto L = std::make_unique<CLayer>();
            L->layer = ld.first; L->arena = (const uint8_t *) p; L->owner = x;
            ls.push_back(L.get());
            x->clayers.push_back(std::move(L));
        }
        // every tensor's file and range first, on this thread (the pack's shard table opens shards lazily, not thread-safe)
        static const char * P[3] = { ".gate_proj", ".up_proj", ".down_proj" }, * S[3] = { ".trellis", ".suh", ".svh" };
        const size_t sz[3] = { kTr, kSc, kSc }, off[3] = { 0, kTr, kTr + kSc };
        struct Job { uint8_t * dst; int file; size_t off, n; };
        std::vector<Job> jobs;
        std::vector<std::string> files;
        std::map<std::string, int> fidx;
        std::string bad_name;
        for (CLayer * L : ls)
            for (int e = 0; e < NE; ++e)
                for (int pj = 0; pj < 3; ++pj)
                    for (int k = 0; k < 3; ++k) {
                        const std::string name = "model.layers." + std::to_string(L->layer) + ".mlp.experts." +
                                                 std::to_string(e) + P[pj] + S[k];
                        std::string path; size_t o = 0, n = 0;
                        if (!x->model->locate(name, path, o, n) || n != sz[k]) {
                            err = "--exl3-cache: " + name + " is " + std::to_string(n) + " bytes, not " + std::to_string(sz[k]) +
                                  " (only K3 1536 x 1536 experts are cached)";
                            return false;
                        }
                        auto it = fidx.find(path);
                        if (it == fidx.end()) { it = fidx.emplace(path, (int) files.size()).first; files.push_back(path); }
                        jobs.push_back({ (uint8_t *) L->arena + (size_t) e * kRec + (size_t) pj * kProj + off[k], it->second, o, n });
                    }
        std::atomic<size_t> next{0};
        std::atomic<bool> bad{false};
        std::vector<std::thread> th;
        for (int t = 0; t < 16; ++t)
            th.emplace_back([&] {
                std::vector<int> fds(files.size(), -1);
                for (size_t i = 0; i < files.size(); ++i) fds[i] = ::open(files[i].c_str(), O_RDONLY);
                for (size_t i; (i = next.fetch_add(1)) < jobs.size() && !bad;) {
                    const Job & j = jobs[i];
                    size_t done = 0;
                    while (done < j.n) {
                        const ssize_t r = ::pread(fds[(size_t) j.file], j.dst + done, j.n - done, (off_t) (j.off + done));
                        if (r <= 0) { bad = true; break; }
                        done += (size_t) r;
                    }
                }
                for (int f : fds) if (f >= 0) ::close(f);
            });
        for (auto & t : th) t.join();
        if (bad) bad_name = "a pread of the pack failed";
        // Band-8 (the fork's arena layout): tile (kt, nt) of a 96 x 96-tile trellis at ((nt / 8) * 96 + kt) * 8 + nt % 8,
        // eight output tiles of one k-tile side by side; the kernels read it with their BAND8 variants
        const bool band8 = !std::getenv("HY4_EXL3_NATIVE");
        if (!bad && band8) {
            std::atomic<size_t> nr{0};
            std::vector<std::thread> rp;
            for (int t = 0; t < 16; ++t)
                rp.emplace_back([&] {
                    std::vector<uint8_t> tmp(kTr);
                    const size_t tile = 48 * 2;
                    for (size_t i; (i = nr.fetch_add(1)) < ls.size() * NE;) {
                        uint8_t * rec = (uint8_t *) ls[i / NE]->arena + (i % NE) * kRec;
                        for (int pj = 0; pj < 3; ++pj) {
                            uint8_t * tr = rec + (size_t) pj * kProj;
                            std::memcpy(tmp.data(), tr, kTr);
                            for (int kt = 0; kt < 96; ++kt)
                                for (int nt = 0; nt < 96; ++nt)
                                    std::memcpy(tr + ((size_t) ((nt / 8) * 96 + kt) * 8 + nt % 8) * tile,
                                                tmp.data() + ((size_t) kt * 96 + nt) * tile, tile);
                        }
                    }
                });
            for (auto & t : rp) t.join();
        }
        x->band8 = band8;
        if (bad) { err = bad_name; return false; }
        const double read_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        // the cards: miss and staging slots, the handoff, the buffers; then the resident slots from what is left
        std::map<int, CCard *> cards;
        std::map<int, int> nl;
        for (auto & ld : layer_dev) nl[ld.second]++;
        int max_layer = 0;
        for (auto & ld : layer_dev) max_layer = std::max(max_layer, ld.first);
        for (auto & kv : nl) {
            const int dev = kv.first;
            (void) hipSetDevice(dev);
            auto C = std::make_unique<CCard>();
            C->device = dev;
            C->by_layer.assign((size_t) max_layer + 1, nullptr);
            if (hipStreamCreateWithFlags(&C->copy, hipStreamNonBlocking) != hipSuccess) { err = "stream"; return false; }
            if (peer_mode && hipStreamCreateWithFlags(&C->peer_st, hipStreamNonBlocking) != hipSuccess) { err = "peer stream"; return false; }
            for (int q = 0; q < CCard::kEv; ++q) {
                (void) hipEventCreateWithFlags(&C->evc[q], hipEventDisableTiming);
                (void) hipEventCreateWithFlags(&C->evf[q], hipEventDisableTiming);
            }
            for (int h = 0; h < 2; ++h) {
                (void) hipEventCreateWithFlags(&C->ev_copy[h], hipEventDisableTiming);
                (void) hipEventCreateWithFlags(&C->ev_free[h], hipEventDisableTiming);
                (void) hipEventRecord(C->ev_free[h], C->copy);
            }
            void * b = nullptr;
            if (hipHostMalloc(&b, sizeof(HBell), hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) { err = "mapped bell"; return false; }
            std::memset(b, 0, sizeof(HBell));
            C->bell = (HBell *) b;
            if (hipMalloc(&C->miss, (size_t) kMissSlots * kRec) != hipSuccess ||
                hipMalloc(&C->pfst, (size_t) kPfSlots * kRec) != hipSuccess) { err = "miss slots"; return false; }
            using namespace k3;
            C->kmats.need(3 * MaxRoutes); C->kgroups.need(MaxRoutes); C->krows.need(MaxRoutes); C->kdst.need(MaxRoutes);
            C->pin_meta = std::getenv("HY4_EXL3_PIN_META") && std::getenv("HY4_EXL3_PIN_META")[0] == '1';
            if (C->pin_meta) {
                auto align256 = [](size_t v) { return (v + 255) & ~(size_t) 255; };
                C->kmeta_off_rows = align256((size_t) MaxRoutes * sizeof(k3::GroupDesc));
                C->kmeta_off_dst  = align256(C->kmeta_off_rows + (size_t) MaxRoutes * 4);
                C->kmeta_off_mats = align256(C->kmeta_off_dst  + (size_t) MaxRoutes * 4);
                C->kmeta_bytes    = align256(C->kmeta_off_mats + (size_t) 3 * MaxRoutes * sizeof(k3::Mat));
                void * hm = nullptr;
                if (hipHostMalloc(&hm, C->kmeta_bytes, hipHostMallocPortable) == hipSuccess &&
                    hipMalloc(&C->d_kmeta, C->kmeta_bytes) == hipSuccess) {
                    C->h_kmeta = (uint8_t *) hm;
                } else {
                    if (hm) (void) hipHostFree(hm);
                    C->pin_meta = false;
                }
            }
            C->kz.need((size_t) 2 * MaxRoutes * kK3Parts * Dim); C->kzd.need((size_t) MaxRoutes * kK3Parts * Dim);
            C->kmid.need((size_t) MaxRoutes * Dim / 2); C->kmid_scale.need(MaxRoutes); C->kparts.need((size_t) MaxRoutes * Dim);
            const size_t capr = pf::kWmmaBatchCap;
            C->pwx.need(capr * pf::F); C->pwg.need(capr * pf::F); C->pwu.need(capr * pf::F); C->pwh.need(capr * pf::F);
            C->pgy.need(capr * pf::F); C->pgroups.need(3 * 512);
            C->prows.need((size_t) 32768 * pf::F); C->ptok.need(32768); C->pdst.need(32768); C->px16.need((size_t) 2048 * pf::F);
            if (peer_mode) {
                C->d_peer_out.need((size_t) 8 * Dim);
                C->d_peer_pout16.need((size_t) 2048 * Dim);
                C->peer_x.need((size_t) 8 * Dim);
                C->peer_w.need(32768);
                C->peer_out.need((size_t) 8 * Dim);
                C->peer_kparts.need((size_t) MaxRoutes * Dim);
                C->peer_pout32.need((size_t) 2048 * Dim);
                C->peer_pout16.need((size_t) 2048 * Dim);
                C->peer_kmats.need(3 * MaxRoutes);
                C->peer_kgroups.need(MaxRoutes);
                C->peer_krows.need(MaxRoutes);
                C->peer_kdst.need(MaxRoutes);
            }
            if (cpu_pf_mode || split_all) {
                C->d_cpu_out.need((size_t) 2048 * Dim);
                if (split_all) C->d_cpu_dec_out.need((size_t) 8 * Dim);
            }
            cards[dev] = C.get();
            x->ccards.push_back(std::move(C));
        }
        // Pre-compute per-card room slots so HY4_EXL3_PEER=1 can donate cold-tail slots from card 1 to card 0's hot misses.
        std::map<int, int64_t> card_room_slots;
        for (auto & kv : nl) {
            const int dev = kv.first;
            (void) hipSetDevice(dev);
            size_t fr = 0, tot = 0;
            (void) hipMemGetInfo(&fr, &tot);
            const size_t want = budget.count(dev) ? budget.at(dev) : 0;
            const size_t room = fr > want ? fr - want : 0;
            card_room_slots[dev] = (int64_t) (room / kRec);
        }
        const bool peer_active = peer_mode && nl.size() == 2 && !prof.empty();
        int c0_dev = -1, c1_dev = -1;
        if (peer_active) {
            auto it = nl.begin();
            c0_dev = it->first; ++it; c1_dev = it->first;
            if (cards[c0_dev]->layers.empty()) { /* populated below */ }
        }
        size_t resident = 0, total_slots = 0, freed = 0;
        std::map<int, int> peer_spare;            // dev -> extra slots left on dev for the other card's hot misses
        for (auto & kv : nl) {
            const int dev = kv.first;
            CCard * C = cards[dev];
            (void) hipSetDevice(dev);
            const int64_t room_slots = card_room_slots[dev];
            std::vector<CLayer *> card_ls;
            std::vector<std::vector<long>> card_prof;
            for (auto & ld : layer_dev) {
                if (ld.second != dev) continue;
                for (auto * q : ls) {
                    if (q->layer != ld.first) continue;
                    card_ls.push_back(q);
                    const int pi = q->layer - first_moe;
                    if (pi >= 0 && pi < (int) prof.size()) card_prof.push_back(prof[(size_t) pi]);
                    else card_prof.emplace_back();
                }
            }
            const bool use_pf = prefetch && !(cpu_pf_mode && cpu_pf_drop_prefetch);
            almond::exl3::cache::SlotPlan plan;
            int min_per = 0, max_per = 0;
            if (peer_active && dev == c1_dev) {
                // Card 1 holds its own layers' top experts (zero PCIe x2 weight copies) and donates the remaining slots
                // to card 0's hot misses. With HY4_EXL3_SPLIT_ALL=1, card 1 allocates globally across all 41 MoE layers
                // (its cold-tail misses run on CPU AVX-512 instead of PCIe x2).
                const int nlay = (int) card_ls.size();
                const size_t want_dev = budget.count(dev) ? budget.at(dev) : 0;
                const size_t target_free = peer_keep_mib << 20;
                const int64_t extra_keep = want_dev < target_free
                                               ? (int64_t) (((target_free - want_dev) + kRec - 1) / kRec) : 0;
                const int64_t c1_cap = std::max<int64_t>(0, room_slots - extra_keep);
                const int max_uniform = (int) std::min<int64_t>(NE, nlay > 0 ? c1_cap / nlay : 0);
                if (split_all && peer_c1_own_env <= 0 && !prof.empty()) {
                    // Global allocation across all 41 MoE layers using c0 + c1 total slots.
                    const int64_t c0_cap = std::max<int64_t>(0, card_room_slots[c0_dev] - (use_pf ? 2 * NE : 0));
                    const int64_t tot_cap = c0_cap + c1_cap;
                    std::vector<std::vector<long>> all_prof;
                    std::vector<int> c1_idx;
                    for (auto * q : ls) {
                        const int pi = q->layer - first_moe;
                        all_prof.push_back((pi >= 0 && pi < (int) prof.size()) ? prof[(size_t) pi] : std::vector<long>{});
                    }
                    auto plan_all = almond::exl3::cache::allocate_slots_global(all_prof, (int) ls.size(), NE, (int) std::min<int64_t>(tot_cap, (int64_t) ls.size() * NE), 0, NE);
                    std::vector<int> c1_cnt((size_t) nlay, 0);
                    int64_t c1_sum = 0;
                    for (size_t ci = 0; ci < card_ls.size(); ++ci) {
                        for (size_t ai = 0; ai < ls.size(); ++ai) {
                            if (ls[ai]->layer == card_ls[ci]->layer) {
                                c1_cnt[ci] = plan_all.counts[ai];
                                c1_sum += c1_cnt[ci];
                                break;
                            }
                        }
                    }
                    while (c1_sum > c1_cap) {
                        int best_i = -1;
                        for (size_t ci = 0; ci < card_ls.size(); ++ci)
                            if (c1_cnt[ci] > 0 && (best_i < 0 || c1_cnt[ci] > c1_cnt[(size_t) best_i])) best_i = (int) ci;
                        if (best_i < 0) break;
                        c1_cnt[(size_t) best_i]--;
                        c1_sum--;
                    }
                    plan.counts = c1_cnt;
                    plan.order.resize((size_t) nlay);
                    plan.total_used = (int) c1_sum;
                    min_per = NE; max_per = 0;
                    for (size_t ci = 0; ci < card_ls.size(); ++ci) {
                        min_per = std::min(min_per, c1_cnt[ci]);
                        max_per = std::max(max_per, c1_cnt[ci]);
                        std::vector<int> ord(NE);
                        for (int e = 0; e < NE; ++e) ord[(size_t) e] = e;
                        if (!card_prof[ci].empty())
                            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                                return card_prof[ci][(size_t) a] > card_prof[ci][(size_t) b];
                            });
                        plan.order[ci] = std::move(ord);
                    }
                    peer_spare[dev] = (int) std::max<int64_t>(0, c1_cap - c1_sum);
                } else {
                    const int c1_own = peer_c1_own_env > 0 ? std::min(peer_c1_own_env, max_uniform) : max_uniform;
                    plan = almond::exl3::cache::allocate_slots_global(card_prof, nlay, NE, c1_own * nlay, c1_own, c1_own);
                    min_per = max_per = c1_own;
                    peer_spare[dev] = (int) std::max<int64_t>(0, c1_cap - (int64_t) plan.total_used);
                }
            } else if (global_prof && !prof.empty()) {
                plan = almond::exl3::cache::allocate_slots_global_with_prefetch(card_prof, (int) card_ls.size(), NE, room_slots, use_pf);
                min_per = plan.min_count;
                for (int c : plan.counts) max_per = std::max(max_per, c);
            } else {
                int per = (int) std::min<size_t>(NE, (size_t) std::max<int64_t>(0, room_slots) / (size_t) kv.second);
                if (per < NE && use_pf) {
                    const int64_t nlay = kv.second;
                    per = (int) std::max<int64_t>(0, std::min<int64_t>(NE, nlay > 2 ? (room_slots - 2 * NE) / (nlay - 2) : 0));
                }
                plan = almond::exl3::cache::allocate_slots_global(card_prof, (int) card_ls.size(), NE, per * (int) card_ls.size(), per, per);
                min_per = max_per = per;
            }
            if (min_per < NE && use_pf && !(peer_active && dev == c1_dev)) {
                C->pre_cap = NE - min_per;
                for (int b = 0; b < 2; ++b) {
                    if (hipMalloc(&C->pre[b], (size_t) C->pre_cap * kRec) != hipSuccess) { err = "prefetch buffers"; return false; }
                }
                std::fprintf(stderr, "hy4: --exl3-experts cache: card %d, prompt prefetch buffers 2 x %d experts (%.2f GiB)\n", dev,
                             C->pre_cap, 2.0 * C->pre_cap * kRec / 1073741824.0);
            }
            for (size_t ci = 0; ci < card_ls.size(); ++ci) {
                CLayer * L = card_ls[ci];
                const int per = plan.counts[ci];
                const auto & order = plan.order[ci];
                L->card = C;
                C->by_layer[(size_t) L->layer] = L;
                C->layers.push_back(L->layer);
                L->slot_of.assign(NE, -1);
                if (g_expert_map) { L->n_vram.assign(NE, 0); L->n_ram.assign(NE, 0); }
                if (!x->profile_save.empty()) L->prof_hits.assign(NE, 0);
                if (adapt_lfu) {
                    L->lfu.init(NE, decay_steps, stale_steps);
                    if (!card_prof[ci].empty()) L->lfu.seed_from_profile(card_prof[ci]);
                }
                if (per > 0) {
                    uint8_t * blk = nullptr;
                    if (hipMalloc(&blk, (size_t) per * kRec) != hipSuccess) { err = "resident slots"; return false; }
                    C->slot_blocks.push_back(blk);
                    for (int s = 0; s < per; ++s) {
                        const int e = order[(size_t) s];
                        L->slot_of[(size_t) e] = s;
                        L->slot_ptr.push_back(blk + (size_t) s * kRec);
                        L->slot_e.push_back(e);
                        L->slot_used.push_back(0);
                        (void) hipMemcpy(blk + (size_t) s * kRec, L->arena + (size_t) e * kRec, kRec, hipMemcpyHostToDevice);
                    }
                    resident += (size_t) per;
                    if (per == NE && !std::getenv("HY4_EXL3_KEEP_ARENA")) {
                        // every expert of the layer is resident: nothing is ever copied in, its arena goes back to RAM
                        // (the Engram table can then be read into RAM next to the others)
                        for (auto & a : x->arenas) if (a == L->arena) { (void) hipHostFree(a); a = nullptr; }
                        L->arena = nullptr;
                        freed += (size_t) NE * kRec;
                    }
                }
                total_slots += NE;
            }
            if (min_per == max_per)
                std::fprintf(stderr, "hy4: --exl3-experts cache: card %d, %d layers, %d resident experts a layer\n", dev, kv.second, min_per);
            else
                std::fprintf(stderr, "hy4: --exl3-experts cache: card %d, %d layers, %d..%d resident experts a layer (global profile, %d total)\n",
                             dev, kv.second, min_per, max_per, plan.total_used);
        }
        // Populate static peer experts on card 1 from card 0's hottest non-resident experts.
        if (peer_active && peer_spare[c1_dev] > 0) {
            CCard * C0 = cards[c0_dev];
            CCard * C1 = cards[c1_dev];
            struct PCand { long score; CLayer * L; int e; };
            std::vector<PCand> cands;
            for (int l : C0->layers) {
                CLayer * L = C0->by_layer[(size_t) l];
                const int pi = l - first_moe;
                if (pi < 0 || pi >= (int) prof.size()) continue;
                for (int e = 0; e < NE; ++e) {
                    if (L->slot_of[(size_t) e] >= 0) continue;
                    cands.push_back({ prof[(size_t) pi][(size_t) e], L, e });
                }
            }
            std::stable_sort(cands.begin(), cands.end(), [](const PCand & a, const PCand & b) {
                return a.score > b.score;
            });
            const size_t take = std::min<size_t>((size_t) peer_spare[c1_dev], cands.size());
            if (take > 0) {
                (void) hipSetDevice(C1->device);
                uint8_t * pblk = nullptr;
                if (hipMalloc(&pblk, take * kRec) != hipSuccess) { err = "peer expert slots"; return false; }
                C1->slot_blocks.push_back(pblk);
                for (int l : C0->layers) {
                    CLayer * L = C0->by_layer[(size_t) l];
                    L->peer_card = C1;
                    L->peer_slot_of.assign(NE, -1);
                }
                for (size_t i = 0; i < take; ++i) {
                    CLayer * L = cands[i].L;
                    const int e = cands[i].e;
                    uint8_t * dst = pblk + i * kRec;
                    (void) hipMemcpy(dst, L->arena + (size_t) e * kRec, kRec, hipMemcpyHostToDevice);
                    L->peer_slot_of[(size_t) e] = (int) L->peer_slot_ptr.size();
                    L->peer_slot_ptr.push_back(dst);
                }
                C0->peer_on = true;
                C0->peer_card = C1;
                resident += take;
                std::fprintf(stderr, "hy4: --exl3-experts cache: peer card %d holds %zu static hot experts from card %d (%.2f GiB)\n",
                             C1->device, take, C0->device, take * (double) kRec / 1073741824.0);
            }
        }
        if (cpu_pf_mode || (split_all && peer_active)) {
            using namespace almond::exl3::kernels::cpu;
            if (!Exl3CpuMoe::supported() || (x->band8 && !Exl3CpuMoe::band8_supported())) {
                std::fprintf(stderr, "hy4: EXL3 CPU MoE disabled (CPU does not support required EXL3 ISA%s)\n",
                             x->band8 ? " for Band8" : "");
            } else {
                x->cpu_moe = std::make_unique<Exl3CpuMoe>();
                x->cpu_moe->set_cache_budget(0);
                if (cpu_pf_threads > 0) x->cpu_moe->set_threads(cpu_pf_threads);
                const Exl3CpuTrellisLayout lay = x->band8 ? Exl3CpuTrellisLayout::Band8 : Exl3CpuTrellisLayout::Native;
                std::vector<Exl3CpuMatrix> mg(NE), mu(NE), md(NE);
                int nreg = 0, c1_reg = 0;
                for (auto & L : x->clayers) {
                    if (!L->arena) continue;
                    const bool is_c1 = peer_active && L->card && L->card->device == c1_dev;
                    if (!cpu_pf_mode && !is_c1) continue;
                    for (int e = 0; e < NE; ++e) {
                        const uint8_t * rec = L->arena + (size_t) e * kRec;
                        auto g = rec_mat(rec, 0), u = rec_mat(rec, 1), d = rec_mat(rec, 2);
                        mg[(size_t) e] = { g.trellis, g.suh, g.svh, k3::Dim, k3::Dim, 3, 0, lay };
                        mu[(size_t) e] = { u.trellis, u.suh, u.svh, k3::Dim, k3::Dim, 3, 0, lay };
                        md[(size_t) e] = { d.trellis, d.suh, d.svh, k3::Dim, k3::Dim, 3, 0, lay };
                    }
                    x->cpu_moe->add_layer(L->layer, mg.data(), mu.data(), md.data(), NE);
                    ++nreg;
                    if (is_c1) ++c1_reg;
                }
                if (cpu_pf_mode) {
                    x->cpu_pf = (nreg > 0);
                    x->cpu_pf_max_rows = cpu_pf_max_rows;
                    std::fprintf(stderr, "hy4: --exl3-experts cache: CPU prefill enabled (%d non-full layers, %s, threads=%d, max_rows=%d, drop_prefetch=%d)\n",
                                 nreg, x->band8 ? "Band8" : "Native", cpu_pf_threads, cpu_pf_max_rows, cpu_pf_drop_prefetch ? 1 : 0);
                }
                if (split_all && peer_active && c1_reg > 0) {
                    cards[c1_dev]->cpu_dec_on = true;
                    std::fprintf(stderr, "hy4: --exl3-experts cache: SPLIT_ALL card %d CPU overflow enabled (%d layers, zero PCIe x2 copies)\n",
                                 c1_dev, c1_reg);
                }
            }
        }
        for (auto & C : x->ccards) {
            C->adapt = !std::getenv("HY4_EXL3_NO_ADAPT") && !C->cpu_dec_on;
            C->adapt_lfu = adapt_lfu;
            C->group = !std::getenv("HY4_EXL3_NO_GROUP");
            C->th = std::thread(card_loop, C.get());
        }
        std::fprintf(stderr, "hy4: --exl3-experts cache: %zu layers, arena %.1f GiB read in %.1f s (%.1f GiB kept), %zu of %zu experts resident (%.1f%%), %.1f s in all\n",
                     ls.size(), ls.size() * NE * (double) kRec / 1073741824.0, read_s,
                     (ls.size() * NE * (double) kRec - (double) freed) / 1073741824.0, resident, total_slots,
                     100.0 * resident / std::max<size_t>(1, total_slots),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return true;
    } catch (const std::exception & e) { err = e.what(); return false; }
}

void * exl3_user_cached(Exl3Experts * x, int layer) {
    for (auto & L : x->clayers) if (L->layer == layer) return L.get();
    return nullptr;
}

bool exl3_kv_lend(Exl3Experts * x, int device, void * base, size_t row_bytes, int64_t rows) {
    CCard * C = nullptr;
    for (auto & c : x->ccards) if (c->device == device) C = c.get();
    if (!C || !base || !row_bytes) return false;
    std::vector<CLayer *> ls;                 // the card's layers that copy experts in (not every expert resident)
    for (int l : C->layers) if (C->by_layer[(size_t) l]->arena) ls.push_back(C->by_layer[(size_t) l]);
    if (ls.empty()) return false;
    const size_t total = row_bytes * (size_t) rows;
    size_t rr = 0;
    for (auto & b : C->bslots) rr += b.L != nullptr;   // round-robin continues across the card's caches
    for (size_t k = 0; (k + 1) * kRec + row_bytes * 256 <= total; ++k) {   // the first 256 rows are never lent
        const size_t off = total - (k + 1) * kRec;
        CLayer * L = ls[(rr++) % ls.size()];
        L->slot_ptr.push_back((uint8_t *) base + off);
        L->slot_e.push_back(-1);
        L->slot_used.push_back(0);
        C->bslots.push_back({ L, (int) L->slot_ptr.size() - 1, (int64_t) (off / row_bytes), true });
    }
    return true;
}

int64_t exl3_kv_need(Exl3Experts * x, int64_t rows) {
    int64_t alive = 0;
    int prev = 0;
    (void) hipGetDevice(&prev);
    for (auto & C : x->ccards) {
        bool changed = false, synced = false;
        for (auto & b : C->bslots) {
            const bool want = b.first_row >= rows;
            if (b.alive && !want) {
                if (!synced) { (void) hipSetDevice(C->device); (void) hipStreamSynchronize(C->copy); synced = true; }
                CLayer * L = b.L;
                if (L->slot_e[(size_t) b.idx] >= 0) L->slot_of[(size_t) L->slot_e[(size_t) b.idx]] = -1;
                L->slot_e[(size_t) b.idx] = -1;
                L->slot_used[(size_t) b.idx] = UINT64_MAX;          // never chosen again while dead
                (void) hipMemset(L->slot_ptr[(size_t) b.idx], 0, kRec); // the KV rows read as padding stay finite
                b.alive = false; changed = true;
            } else if (!b.alive && want) {
                b.L->slot_e[(size_t) b.idx] = -1;
                b.L->slot_used[(size_t) b.idx] = 0;
                b.alive = true; changed = true;
            }
            alive += b.alive;
        }
        if (changed) { C->pre_layer[0] = C->pre_layer[1] = -1; }
    }
    (void) hipSetDevice(prev);
    return alive;
}

void exl3_cache_summary(Exl3Experts * x, int64_t & slots, int64_t & cache_mib) {
    slots = 0;
    cache_mib = 0;
    if (!x) return;
    size_t n = 0;
    for (auto & L : x->clayers) n += L->slot_ptr.size();
    slots = (int64_t) n;
    cache_mib = (int64_t) ((n * (size_t) kRec) >> 20);
}

bool exl3_expert_map(Exl3Experts * x, const std::string & path) {
    if (!g_expert_map || x->clayers.empty()) return false;
    const std::string tmp = path + ".tmp";
    FILE * f = std::fopen(tmp.c_str(), "w");
    if (!f) return false;
    std::fprintf(f, "{\"engine\":\"hy4\",\"time\":%lld,\"experts\":512,\"sources\":[\"vram\",\"ram\"],\"layers\":[",
                 (long long) std::time(nullptr));
    bool first = true;
    for (auto & L : x->clayers) {
        if (L->n_vram.empty()) continue;
        std::fprintf(f, "%s{\"layer\":%d,\"card\":%d,\"resident\":\"", first ? "" : ",", L->layer, L->card ? L->card->device : -1);
        for (int v : L->slot_of) std::fputc(v >= 0 ? '1' : '0', f);
        std::fputs("\",\"vram\":[", f);
        for (size_t e = 0; e < L->n_vram.size(); ++e) std::fprintf(f, e ? ",%u" : "%u", L->n_vram[e]);
        std::fputs("],\"ram\":[", f);
        for (size_t e = 0; e < L->n_ram.size(); ++e) std::fprintf(f, e ? ",%u" : "%u", L->n_ram[e]);
        std::fputs("]}", f);
        first = false;
    }
    std::fputs("]}\n", f);
    const bool ok = std::fclose(f) == 0;
    return ok && std::rename(tmp.c_str(), path.c_str()) == 0;
}

void exl3_cache_stats(Exl3Experts * x) {
    for (auto & C : x->ccards) {
        std::fprintf(stderr, "hy4: --exl3-experts cache: card %d, %ld decode steps, %ld expert copies, %.1f ms host time; "
                     "%ld prompt calls, %.2f s (%.2f s waiting for staged experts)\n",
                     C->device, C->steps, C->misses, C->host_us / 1e3, C->pf_calls, C->pf_us / 1e6, (C->pf_stage_us + C->pf_wait_us) / 1e6);
        if (C->peer_on)
            std::fprintf(stderr, "hy4: --exl3-experts cache: card %d peer offloaded %ld decode routes, %ld prompt routes (%.2f s peer launch)\n",
                         C->device, C->peer_dec_routes, C->peer_pf_routes, C->peer_pf_us / 1e6);
        if (C->cpu_dec_routes > 0)
            std::fprintf(stderr, "hy4: --exl3-experts cache: card %d CPU decode computed %ld routes (%.1f ms join+add)\n",
                         C->device, C->cpu_dec_routes, C->cpu_dec_us / 1e3);
        if (C->cpu_pf_routes > 0)
            std::fprintf(stderr, "hy4: --exl3-experts cache: card %d CPU prefill computed %ld routes (%.2f s join wait)\n",
                         C->device, C->cpu_pf_routes, C->cpu_pf_join_us / 1e6);
    }
    if ((x->cpu_pf || x->cpu_moe) && x->cpu_moe) {
        const auto st = x->cpu_moe->stats();
        static const char * kIsa[] = { "scalar", "avx2", "avx512bw", "avx512vnni", "avx512vbmi" };
        const char * isa_s = (st.isa >= 0 && st.isa <= 4) ? kIsa[st.isa] : "?";
        std::fprintf(stderr, "hy4: --exl3-experts cache: CPU pool %s, threads=%d (bg=%d), calls=%lld, rows=%lld, trellis=%.1f GB\n",
                     isa_s, st.threads, st.bg_workers, (long long) st.calls, (long long) st.rows, st.trellis_gb);
    }
    long h = 0, m = 0, pm2 = 0, sw = 0, dec = 0;
    for (auto & L : x->clayers) { h += L->hits; m += L->misses; pm2 += L->pf_misses; sw += L->swaps; dec += L->declined; }
    std::fprintf(stderr, "hy4: --exl3-experts cache: %ld experts swapped in%s\n", sw,
                 dec ? (" (" + std::to_string(dec) + " LFU misses served without eviction)").c_str() : "");
    if (h + m) std::fprintf(stderr, "hy4: --exl3-experts cache: decode routes %.1f%% resident, prompt experts staged %ld\n",
                            100.0 * h / (h + m), pm2);
    if (!x->profile_save.empty() && !x->clayers.empty()) {
        std::vector<std::vector<long>> delta;
        delta.reserve(x->clayers.size());
        for (auto & L : x->clayers) {
            if (!L->prof_hits.empty()) delta.push_back(L->prof_hits);
            else delta.emplace_back(512, 0L);
        }
        if (almond::exl3::cache::save_routes_profile_merged(x->profile_save, "strata-hy4-routes-v1", 512, delta))
            std::fprintf(stderr, "hy4: --exl3-experts cache: merged route profile saved to %s\n", x->profile_save.c_str());
        else
            std::fprintf(stderr, "hy4: --exl3-experts cache: failed to save route profile to %s\n", x->profile_save.c_str());
    }
}

Exl3Experts * exl3_open(const std::string & dir, std::string & err) {
    try {
        auto * x = new Exl3Experts;
        x->model = std::make_unique<almond::exl3::Exl3Model>(dir);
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
            const almond::exl3::Exl3Linear & l = x->model->linear(name);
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
        if (!C->wsd) {
            const int n_in = L->gate[0].ki * 16, n_ff = L->gate[0].nj * 16, n_out = L->down[0].nj * 16;
            C->wsd = std::make_unique<Exl3MoeWorkspace>();
            C->wsd->set_trellis_layout(L->gate[0].layout);
            C->wsd->reserve(kSmallRoutes, n_in, n_ff, n_out, true);
            C->wsd->reserve_runtime_scratch(kSmallRoutes, n_in, n_ff, n_out);
            C->dg.need(kSmallRoutes); C->du.need(kSmallRoutes); C->dd.need(kSmallRoutes);
            C->drows.need(kSmallRoutes);
            C->dx16.need((size_t) n_in * kSmallRoutes);
        }
        {
            std::vector<Exl3Mat> t(3 * 512);
            for (int e = 0; e < n_expert && e < 512; ++e) { t[(size_t) e] = L->gate[(size_t) e]; t[(size_t) 512 + e] = L->up[(size_t) e]; t[(size_t) 1024 + e] = L->down[(size_t) e]; }
            L->table = (Exl3Mat *) put(t.size() * sizeof(Exl3Mat), t.data());
            // the K3 chain (the EXL3 K3 kernels) takes the layer when every expert is K3, mul1, 1536 x 1536, native
            bool k3ok = n_expert == 512 && !std::getenv("HY4_EXL3_NO_K3");
            for (const auto & m : t)
                k3ok = k3ok && m.bits == 3 && m.frac == 0 && m.cb == 2 && m.ki * 16 == k3::Dim && m.nj * 16 == k3::Dim &&
                       m.layout == almond::exl3::Exl3TrellisLayout::Native;
            if (k3ok) {
                std::vector<k3::Mat> kt(t.size());
                for (size_t i = 0; i < t.size(); ++i) kt[i] = { t[i].trellis, t[i].suh, t[i].svh, t[i].ki, t[i].nj, 16 * t[i].bits };
                L->ktable = (k3::Mat *) put(kt.size() * sizeof(k3::Mat), kt.data());
                L->khost = kt;
                if (!C->kmats.p) {
                    using namespace k3;
                    C->kmats.need(3 * MaxRoutes); C->kgroups.need(MaxRoutes); C->krows.need(MaxRoutes); C->kdst.need(MaxRoutes);
                    C->kz.need((size_t) 2 * MaxRoutes * kK3Parts * Dim); C->kzd.need((size_t) MaxRoutes * kK3Parts * Dim);
                    C->kmid.need((size_t) MaxRoutes * Dim / 2); C->kmid_scale.need(MaxRoutes); C->kparts.need((size_t) MaxRoutes * Dim);
                }
            }
        }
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
void exl3_stats(Exl3Experts * x, long & d, long & b) {
    d = x->decode_calls; b = x->batch_calls;
    std::fprintf(stderr, "hy4: --exl3-experts: prompt groups %ld WMMA, %ld GEMM, %.1f s in prompt calls\n", x->wmma_groups, x->gemm_groups, x->batch_us / 1e6);
}
void exl3_close(Exl3Experts * x) { delete x; }

// ---- --exl3-dense: the dense trunk linears in their trellis ----
namespace {
struct DenseLin {
    int device = -1;
    const uint16_t * tr = nullptr, * suh = nullptr, * svh = nullptr;   // device copies
    int ki = 0, nj = 0, bits = 0, cb = 2, out = 0;
};
struct DenseDev {                    // a card's scratch for the prompt calls
    __half * recon = nullptr; int64_t recon_n = 0;   // W_hat, fp16 [in][wide]
    __half * x16 = nullptr;   int64_t x16_n = 0;     // H(suh . x), fp16 [nt][in]
    float * y32 = nullptr;    int64_t y32_n = 0;     // W_hat^T H(suh . x), [nt][wide]
    hipblasHandle_t blas = nullptr;
};

// one 128-block of a row through the Hadamard / sqrt(128), in shared memory
__device__ __forceinline__ float had128(float v, float * sh) {
    const int t = threadIdx.x;
    for (int step = 1; step < 128; step <<= 1) {
        sh[t] = v;
        __syncthreads();
        const float o = sh[t ^ step];
        __syncthreads();
        v = (t & step) ? (o - v) : (v + o);
    }
    return v * 0.08838834764831845f;
}
// x16[t][i] = H(suh . x[t])[i]: grid (in / 128, nt), 128 threads
__global__ void dense_rot_in(const float * __restrict__ x, const uint16_t * __restrict__ suh, __half * __restrict__ y, int in) {
    __shared__ float sh[128];
    const int t = blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
    const float v = x[(size_t) t * in + i] * __half2float(__ushort_as_half(suh[i]));
    y[(size_t) t * in + i] = __float2half(had128(v, sh));
}
// out[t][o] = svh[o] . H(y32[t])[o] for o < n_out: grid (wide / 128, nt), 128 threads
__global__ void dense_rot_out(const float * __restrict__ y, const uint16_t * __restrict__ svh, float * __restrict__ out, int wide, int n_out) {
    __shared__ float sh[128];
    const int t = blockIdx.y, o = blockIdx.x * 128 + threadIdx.x;
    const float v = had128(y[(size_t) t * wide + o], sh);
    if (o < n_out) out[(size_t) t * n_out + o] = v * __half2float(__ushort_as_half(svh[o]));
}
std::mutex dense_mu;
std::map<int, DenseDev> dense_dev;

void dense_run(void * user, void * stream, int, const float * x, const int32_t *, const float *, float * out,
               int64_t n_in, int64_t, int64_t nt, int64_t n_out) {
    const DenseLin & L = *(const DenseLin *) user;
    hipStream_t st = (hipStream_t) stream;
    namespace K = almond::exl3::kernels;
    static const bool all_gemv = std::getenv("HY4_EXL3_DENSE_GEMV") != nullptr;   // diagnosis: fp32 GEMV for every step
    if ((nt <= 8 || all_gemv) && K::exl3_dense_mr_available()) {
        for (int64_t t0 = 0; t0 < nt; t0 += 8)
            K::exl3_dense_gemv_multi(L.device, x + t0 * n_in, (long) n_in, L.tr, L.suh, L.svh, L.ki, L.nj, L.bits, L.cb,
                                     (int) std::min<int64_t>(8, nt - t0), out + t0 * n_out, (long) n_out, st, 0, (int) n_out);
        return;
    }
    DenseDev & D = dense_dev[L.device];       // reserved at load, before any capture
    const int64_t wide = (int64_t) L.nj * 16;
    // W = diag(suh) H W_hat H diag(svh): y = svh . H(W_hat^T H(suh . x)), W_hat decoded, never W
    K::exl3_decode_what(L.tr, L.ki, L.nj, L.bits, L.cb, (uint16_t *) D.recon, st);                     // fp16 [in][wide]
    dense_rot_in<<<dim3((unsigned) (n_in / 128), (unsigned) nt), 128, 0, st>>>(x, L.suh, D.x16, (int) n_in);
    // y32 (column-major wide x nt) = W_hat^T x16: W_hat is column-major wide x in (lda wide), x16 in x nt (ldb in)
    const float a = 1.0f, b = 0.0f;
    hipblasSetStream(D.blas, st);
    hipblasGemmEx(D.blas, HIPBLAS_OP_N, HIPBLAS_OP_N, (int) wide, (int) nt, (int) n_in, &a, D.recon, HIPBLAS_R_16F, (int) wide,
                  D.x16, HIPBLAS_R_16F, (int) n_in, &b, D.y32, HIPBLAS_R_32F, (int) wide, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    dense_rot_out<<<dim3((unsigned) (wide / 128), (unsigned) nt), 128, 0, st>>>(D.y32, L.svh, out, (int) wide, (int) n_out);
}
}  // namespace

void * exl3_dense_upload(int device, const DenseHost & h, std::string & err) {
    (void) hipSetDevice(device);
    auto * L = new DenseLin{ device, nullptr, nullptr, nullptr, h.ki, h.nj, h.bits, h.cb, h.out };
    const size_t tb = (size_t) h.ki * h.nj * 16 * h.bits * 2, ib = (size_t) h.ki * 16 * 2, ob = (size_t) h.nj * 16 * 2;
    void * t = nullptr, * su = nullptr, * sv = nullptr;
    if (hipMalloc(&t, tb) != hipSuccess || hipMalloc(&su, ib) != hipSuccess || hipMalloc(&sv, ob) != hipSuccess) {
        err = "cannot allocate a dense EXL3 linear"; delete L; return nullptr;
    }
    (void) hipMemcpy(t, h.trellis, tb, hipMemcpyHostToDevice);
    (void) hipMemcpy(su, h.suh, ib, hipMemcpyHostToDevice);
    (void) hipMemcpy(sv, h.svh, ob, hipMemcpyHostToDevice);
    L->tr = (const uint16_t *) t; L->suh = (const uint16_t *) su; L->svh = (const uint16_t *) sv;
    almond::exl3::kernels::exl3_dense_mr_reserve_shape(device, h.ki, h.nj);
    return L;
}

bool exl3_dense_reserve(int device, int64_t max_recon, int64_t max_in, int64_t max_nt, std::string & err, int64_t max_wide) {
    std::lock_guard<std::mutex> lk(dense_mu);
    (void) hipSetDevice(device);
    DenseDev & D = dense_dev[device];
    if (!D.blas && hipblasCreate(&D.blas) != HIPBLAS_STATUS_SUCCESS) { err = "hipblasCreate failed"; return false; }
    if (max_recon > D.recon_n) {
        if (D.recon) (void) hipFree(D.recon);
        if (hipMalloc(&D.recon, (size_t) max_recon * 2) != hipSuccess) { err = "dense EXL3 scratch"; return false; }
        D.recon_n = max_recon;
    }
    if (max_in * max_nt > D.x16_n) {
        if (D.x16) (void) hipFree(D.x16);
        if (hipMalloc(&D.x16, (size_t) (max_in * max_nt) * 2) != hipSuccess) { err = "dense EXL3 scratch"; return false; }
        D.x16_n = max_in * max_nt;
    }
    if (max_wide * max_nt > D.y32_n) {
        if (D.y32) (void) hipFree(D.y32);
        if (hipMalloc(&D.y32, (size_t) (max_wide * max_nt) * 4) != hipSuccess) { err = "dense EXL3 scratch"; return false; }
        D.y32_n = max_wide * max_nt;
    }
    return true;
}

ggml_ext_moe_fn exl3_dense_fn() { return &dense_run; }

}  // namespace hy4x

#else

namespace hy4x {
struct Exl3Experts {};
Exl3Experts * exl3_open(const std::string &, std::string & err) {
    err = "this build has no EXL3 (configure with -DALMOND_EXL3=ON)";
    return nullptr;
}
bool exl3_load_layer(Exl3Experts *, int, int, size_t &, std::string & err) { err = "no EXL3"; return false; }
uint64_t exl3_layer_bytes(Exl3Experts *, int, int) { return 0; }
bool exl3_load_cached(Exl3Experts *, const std::vector<std::pair<int, int>> &, int, const std::string &, const std::map<int, size_t> &, bool, std::string & err) { err = "no EXL3"; return false; }
void * exl3_user_cached(Exl3Experts *, int) { return nullptr; }
void exl3_cache_stats(Exl3Experts *) {}
void exl3_cache_summary(Exl3Experts *, int64_t & slots, int64_t & cache_mib) { slots = 0; cache_mib = 0; }
bool exl3_expert_map(Exl3Experts *, const std::string &) { return false; }
bool exl3_kv_lend(Exl3Experts *, int, void *, size_t, int64_t) { return false; }
int64_t exl3_kv_need(Exl3Experts *, int64_t) { return 0; }
ggml_ext_moe_fn exl3_fn() { return nullptr; }
void * exl3_user(Exl3Experts *, int) { return nullptr; }
void exl3_stats(Exl3Experts *, long & d, long & b) { d = b = 0; }
void exl3_close(Exl3Experts *) {}
void * exl3_dense_upload(int, const DenseHost &, std::string & err) { err = "no EXL3"; return nullptr; }
bool exl3_dense_reserve(int, int64_t, int64_t, int64_t, std::string & err, int64_t) { err = "no EXL3"; return false; }
ggml_ext_moe_fn exl3_dense_fn() { return nullptr; }
}  // namespace hy4x

#endif
