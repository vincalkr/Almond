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
#include <type_traits>
#include <vector>

// ---- ported from nasone32/Strata-EXL3-fork src/program/hy4_exl3_hip.hip (MIT, Niko1221 and the Strata contributors):
// the gfx11 K3 mul1 grouped expert chain for the 1536-wide Hy4 routed experts, the code unchanged
namespace k3 {
constexpr int HAD = 128; constexpr float Unit = 0.08838834764831845f;
constexpr int Dim = 1536, MaxRoutes = 64;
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
                        const float d = __shfl_xor(v, s, 32);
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
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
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
            acc0[mm] += __shfl_xor(acc0[mm], delta, 32);
            acc1[mm] += __shfl_xor(acc1[mm], delta, 32);
            xsum[mm] += __shfl_xor(xsum[mm], delta, 32);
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
    // the K3 chain (Strata's Hy4 kernels): its descriptors and partial sums
    DevBuf<k3::Mat> kmats;
    DevBuf<k3::GroupDesc> kgroups;
    DevBuf<int32_t> krows, kdst;
    DevBuf<float> kz, kzd, kmid_scale, kparts;
    DevBuf<uint32_t> kmid;
    DevBuf<__half> x16, rows16;
    DevBuf<float> rows32, wdev;
    DevBuf<int> idev;
};

struct Layer {
    int layer = -1, device = -1;
    std::vector<Exl3Mat> gate, up, down;
    std::vector<void *> allocs;
    Card * card = nullptr;
    Exl3Mat * table = nullptr;                // device: gate[512], up[512], down[512]
    k3::Mat * ktable = nullptr;               // the same for the K3 chain, when every expert is K3 mul1 at 1536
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
    if (routes <= kSmallRoutes) {
        // no host round trip: the descriptors are gathered on the card and the masked FFN reads them there, so the
        // step can be captured as a graph
        L->owner->decode_calls++;
        if (L->ktable && n_in == k3::Dim && n_out == k3::Dim) {
            using namespace k3;
            const int R = (int) routes;
            gather_k3<<<1, 64, 0, st>>>(L->ktable, ids, R, (int) k, C->kmats.p, C->kgroups.p, C->krows.p, C->kdst.p);
            launch_rdna_k3_grouped<true>(1, false, dim3(kK3Tiles / 8, kK3Parts, unsigned(2 * R)), st, x, (size_t) n_in,
                                         C->krows.p, nullptr, nullptr, C->kgroups.p, R, C->kz.p);
            middle_grouped_f16_kernel<<<dim3((unsigned) R), 256, 0, st>>>(C->kz.p, C->kz.p + (size_t) MaxRoutes * kK3Parts * Dim,
                                                                          C->kmats.p, 0.0f, C->kmid.p, C->kmid_scale.p);
            launch_rdna_k3_grouped<false>(1, false, dim3(kK3Tiles / 8, kK3Parts, unsigned(R)), st, nullptr, 0, nullptr,
                                          C->kmid.p, C->kmid_scale.p, C->kgroups.p, R, C->kzd.p);
            postscale_scatter_f32_kernel<<<dim3((unsigned) R), 256, 0, st>>>(C->kzd.p, C->kmats.p, C->kdst.p, C->kparts.p);
            dim3 grid((unsigned) ((n_out + 255) / 256), (unsigned) nt);
            weighted_sum_f32<<<grid, 256, 0, st>>>(C->kparts.p, w, (int) k, (int) n_out, out);
            return;
        }
        f32_to_f16<<<(unsigned) std::min<int64_t>(1024, (n_in * nt + 255) / 256), 256, 0, st>>>(x, C->dx16.p, n_in * nt);
        gather_routes<<<1, 64, 0, st>>>(L->table, ids, (int) routes, (int) k, C->dg.p, C->du.p, C->dd.p, C->drows.p);
        const uint16_t * rows = strata::kernels::exl3_moe_rows_masked(C->dg.p, C->du.p, C->dd.p, (int) routes, (int) n_in,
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
            // the K3 chain (Strata's Hy4 kernels) takes the layer when every expert is K3, mul1, 1536 x 1536, native
            bool k3ok = n_expert == 512 && !std::getenv("HY4_EXL3_NO_K3");
            for (const auto & m : t)
                k3ok = k3ok && m.bits == 3 && m.frac == 0 && m.cb == 2 && m.ki * 16 == k3::Dim && m.nj * 16 == k3::Dim &&
                       m.layout == strata::Exl3TrellisLayout::Native;
            if (k3ok) {
                std::vector<k3::Mat> kt(t.size());
                for (size_t i = 0; i < t.size(); ++i) kt[i] = { t[i].trellis, t[i].suh, t[i].svh, t[i].ki, t[i].nj, 16 * t[i].bits };
                L->ktable = (k3::Mat *) put(kt.size() * sizeof(k3::Mat), kt.data());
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
