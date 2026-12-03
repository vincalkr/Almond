// gpu_stress.hip - stability test for overclocked / undervolted AMD GPUs (RDNA3, gfx1100).
//
// Three tests, each one checking every result, so a wrong bit is counted, not only a crash:
//   mem      VRAM: fill / verify / invert / verify with hashed, constant and address patterns
//            over the free VRAM (moving inversions); errors are reported with their offsets.
//   alu      FP32 FMA and integer chains per thread; each round is checked against a golden run
//            and a sample of threads against the CPU (same IEEE fmaf, so bit-exact).
//   wmma     matrix cores (v_wmma_f32_16x16x16_f16): small-integer f16 tiles, f32 sums that are
//            exact, checked against the CPU on a sample of waves and against the golden run.
//
// Build:  hipcc -O2 -ffp-contract=off --offload-arch=gfx1100 tools/gpu/gpu_stress.hip -o build-gpu/gpu_stress
// Run:    build-gpu/gpu_stress --gpu all --seconds 600
// Exit code: 0 no errors, 1 errors found, 2 setup failure.

#include <hip/hip_runtime.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "[gpu %d] HIP error %s at %s:%d\n", dev, hipGetErrorString(e_), __FILE__, __LINE__); \
    return false; } } while (0)

static std::mutex g_print;
#define LOG(...) do { std::lock_guard<std::mutex> l_(g_print); printf(__VA_ARGS__); fflush(stdout); } while (0)

__host__ __device__ static inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x;
}

// ---------------------------------------------------------------- memory
// kind: 0 hash(seed, index), 1 constant seed, 2 index ^ seed
__device__ static inline uint32_t pat(int kind, uint32_t seed, uint64_t i) {
    if (kind == 0) return mix32((uint32_t)i ^ seed ^ mix32((uint32_t)(i >> 32) + seed));
    if (kind == 1) return seed;
    return (uint32_t)i ^ seed;
}

__global__ void k_fill(uint32_t* p, uint64_t n, uint64_t base, int kind, uint32_t seed) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        p[i] = pat(kind, seed, base + i);
}

// Verifies the pattern, then writes its inverse (when inv) - read and write in one pass.
__global__ void k_check(uint32_t* p, uint64_t n, uint64_t base, int kind, uint32_t seed, uint32_t flip,
                        int inv, unsigned long long* nerr, unsigned long long* first) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint32_t want = pat(kind, seed, base + i) ^ flip;
        uint32_t got = p[i];
        if (got != want) {
            unsigned long long k = atomicAdd(nerr, 1ULL);
            if (k < 8) { first[2 * k] = base + i; first[2 * k + 1] = ((unsigned long long)got << 32) | want; }
        }
        if (inv) p[i] = ~want;
    }
}

// ---------------------------------------------------------------- ALU
#define ALU_ITERS 4096
__host__ __device__ static inline void alu_chain(uint32_t tid, uint32_t seed, float* fo, uint32_t* uo) {
    uint32_t h = mix32(tid * 2654435761U + seed);
    float a = 1.0f + (h & 0xffff) * (1.0f / 65536.0f);
    float b = 0.5f + ((h >> 16) & 0xffff) * (1.0f / 131072.0f);
    float x = a, y = b;
    uint32_t u = h, v = ~h;
    for (int i = 0; i < ALU_ITERS; ++i) {
        x = fmaf(x, 0.999755859375f, y * 0.000244140625f);
        y = fmaf(y, -0.99951171875f, x);
        y = fmaf(y, 0.5f, 0.75f);
        u = u * 1664525U + 1013904223U;
        v ^= (u >> 7) + (v << 3);
        v = __builtin_rotateleft32(v, 5) + u;
    }
    *fo = x + y;
    *uo = u ^ v;
}

__global__ void k_alu(float* fo, uint32_t* uo, uint32_t seed) {
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    alu_chain(t, seed, fo + t, uo + t);
}

// ---------------------------------------------------------------- WMMA
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
#define WMMA_REPS 2048

__host__ __device__ static inline float wval(uint32_t wave, uint32_t which, uint32_t r, uint32_t c, uint32_t seed) {
    // values -2..2, so 16-term dot products and REPS sums stay exact in f32
    return (float)((int)(mix32(wave * 0x9E3779B9U ^ (which << 24) ^ (r << 8) ^ c ^ seed) % 5) - 2);
}

__global__ void k_wmma(float* out, uint32_t seed) {
    uint32_t lane = threadIdx.x & 31;
    uint32_t wave = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t l = lane & 15;
    half16 a, b;
    for (int k = 0; k < 16; ++k) {
        a[k] = (_Float16)wval(wave, 0, l, k, seed);   // A row l
        b[k] = (_Float16)wval(wave, 1, k, l, seed);   // B column l
    }
    float8 c = {};
    for (int r = 0; r < WMMA_REPS; ++r)
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    // lane holds column l, rows 2*i + lane/16
    for (int i = 0; i < 8; ++i)
        out[(size_t)wave * 256 + (2 * i + (lane >> 4)) * 16 + l] = c[i];
}

static float wmma_ref(uint32_t wave, int row, int col, uint32_t seed) {
    float s = 0;
    for (int k = 0; k < 16; ++k) s += wval(wave, 0, row, k, seed) * wval(wave, 1, k, col, seed);
    return s * WMMA_REPS;
}

// ---------------------------------------------------------------- per-GPU driver
struct Opt {
    double seconds = 300;
    double mem_frac = 0.92;     // of the free VRAM
    bool mem = true, alu = true, wmma = true;
};

struct Stats {
    std::atomic<unsigned long long> mem_err{0}, alu_err{0}, wmma_err{0}, rounds{0};
    std::atomic<unsigned long long> mem_bytes{0};
    std::atomic<bool> failed{false};
};

static bool run_gpu(int dev, const Opt& o, Stats& st) {
    CK(hipSetDevice(dev));
    hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, dev));
    size_t fre = 0, tot = 0; CK(hipMemGetInfo(&fre, &tot));
    int cus = pr.multiProcessorCount;

    // ALU / WMMA buffers
    const uint32_t alu_threads = cus * 2048, wmma_waves = cus * 64;
    float *d_f, *d_w; uint32_t* d_u;
    CK(hipMalloc(&d_f, alu_threads * 4)); CK(hipMalloc(&d_u, alu_threads * 4));
    CK(hipMalloc(&d_w, (size_t)wmma_waves * 256 * 4));
    unsigned long long *d_nerr, *d_first;
    CK(hipMalloc(&d_nerr, 8)); CK(hipMalloc(&d_first, 16 * 8));
    std::vector<float> gf(alu_threads), hf(alu_threads), gw((size_t)wmma_waves * 256), hw(gw.size());
    std::vector<uint32_t> gu(alu_threads), hu(alu_threads);

    // VRAM chunks of 256 MiB up to mem_frac of the free memory
    std::vector<uint32_t*> chunks;
    const size_t CH = 256ull << 20;
    if (o.mem) {
        CK(hipMemGetInfo(&fre, &tot));
        size_t want = (size_t)(fre * o.mem_frac);
        for (size_t got = 0; got + CH <= want; got += CH) {
            uint32_t* p = nullptr;
            if (hipMalloc(&p, CH) != hipSuccess) { (void)hipGetLastError(); break; }
            chunks.push_back(p);
        }
    }
    LOG("[gpu %d] %s, %d CUs, %.1f/%.1f GiB free; testing %.2f GiB of VRAM\n", dev, pr.name, cus,
        fre / 1073741824.0, tot / 1073741824.0, chunks.size() * (CH / 1073741824.0));

    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    uint32_t round = 0;
    // golden ALU / WMMA results come from round 0 (checked on the CPU in full)
    const uint32_t seed_alu = 0x1234567u, seed_w = 0x89abcdeu;
    bool golden = false;

    while (elapsed() < o.seconds) {
        uint64_t me = 0, ae = 0, we = 0;
        if (o.alu) {
            for (int rep = 0; rep < 8; ++rep) hipLaunchKernelGGL(k_alu, dim3(alu_threads / 256), dim3(256), 0, 0, d_f, d_u, seed_alu);
            CK(hipDeviceSynchronize());
            CK(hipMemcpy(hf.data(), d_f, alu_threads * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(hu.data(), d_u, alu_threads * 4, hipMemcpyDeviceToHost));
            if (!golden) {
                for (uint32_t t = 0; t < alu_threads; ++t) alu_chain(t, seed_alu, &gf[t], &gu[t]);
            }
            for (uint32_t t = 0; t < alu_threads; ++t)
                if (memcmp(&hf[t], &gf[t], 4) || hu[t] != gu[t]) {
                    if (ae < 4) LOG("[gpu %d] ALU ERROR thread %u: got %08x/%08x want %08x/%08x\n", dev, t,
                                    *(uint32_t*)&hf[t], hu[t], *(uint32_t*)&gf[t], gu[t]);
                    ++ae;
                }
        }
        if (o.wmma) {
            for (int rep = 0; rep < 4; ++rep) hipLaunchKernelGGL(k_wmma, dim3(wmma_waves / 8), dim3(256), 0, 0, d_w, seed_w);
            CK(hipDeviceSynchronize());
            CK(hipMemcpy(hw.data(), d_w, gw.size() * 4, hipMemcpyDeviceToHost));
            if (!golden) {
                // the matrix cores' f32 sums are not IEEE-exact (off by an ulp or so), but they are
                // deterministic: round 0 is checked against the CPU with a tolerance and becomes the
                // golden copy that every later round must match bit for bit.
                uint64_t bad = 0;
                for (uint32_t w = 0; w < wmma_waves; ++w)
                    for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) {
                        size_t i = (size_t)w * 256 + r * 16 + c;
                        float ref = wmma_ref(w, r, c, seed_w);
                        if (fabsf(hw[i] - ref) > 1e-5f * fmaxf(fabsf(ref), 1.0f) + 0.1f) {
                            if (bad < 4) LOG("[gpu %d] WMMA ERROR vs CPU wave %u (%d,%d): got %f want %f\n", dev, w, r, c, hw[i], ref);
                            ++bad;
                        }
                    }
                gw = hw;
                we += bad;
            }
            for (size_t i = 0; i < gw.size(); ++i)
                if (hw[i] != gw[i]) {
                    if (we < 4) LOG("[gpu %d] WMMA ERROR wave %zu elem %zu: got %.1f (%08x) want %.1f (%08x)\n", dev, i / 256, i % 256, hw[i], *(uint32_t*)&hw[i], gw[i], *(uint32_t*)&gw[i]);
                    ++we;
                }
        }
        golden = true;
        if (o.mem && !chunks.empty()) {
            static const int kinds[] = {0, 1, 1, 2, 0};
            const uint32_t seeds[] = {mix32(round + 1), 0x55555555u, 0xAAAAAAAAu, mix32(round * 7 + 3), mix32(~round)};
            int pi = round % 5;
            int kind = kinds[pi]; uint32_t seed = seeds[pi];
            const uint64_t n = CH / 4;
            for (size_t c = 0; c < chunks.size(); ++c)
                hipLaunchKernelGGL(k_fill, dim3(cus * 32), dim3(256), 0, 0, chunks[c], n, c * n, kind, seed);
            // pass 1: check pattern, write inverse; pass 2: check inverse
            for (int pass = 0; pass < 2; ++pass) {
                CK(hipMemset(d_nerr, 0, 8));
                for (size_t c = 0; c < chunks.size(); ++c)
                    hipLaunchKernelGGL(k_check, dim3(cus * 32), dim3(256), 0, 0, chunks[c], n, c * n, kind, seed,
                                       pass ? 0xFFFFFFFFu : 0u, pass == 0, d_nerr, d_first);
                CK(hipDeviceSynchronize());
                unsigned long long ne = 0, fi[16];
                CK(hipMemcpy(&ne, d_nerr, 8, hipMemcpyDeviceToHost));
                if (ne) {
                    CK(hipMemcpy(fi, d_first, sizeof fi, hipMemcpyDeviceToHost));
                    for (unsigned k = 0; k < ne && k < 8; ++k) {
                        uint32_t got = fi[2 * k + 1] >> 32, want = (uint32_t)fi[2 * k + 1];
                        LOG("[gpu %d] MEM ERROR offset 0x%llx: got %08x want %08x (bits %08x)\n", dev,
                            fi[2 * k] * 4, got, want, got ^ want);
                    }
                    me += ne;
                }
            }
            st.mem_bytes += chunks.size() * CH * 4;   // fill + 2 reads + 1 write
        }
        st.mem_err += me; st.alu_err += ae; st.wmma_err += we; st.rounds++;
        ++round;
        if (round % 10 == 0 || me || ae || we)
            LOG("[gpu %d] round %u, %.0f s: errors mem %llu alu %llu wmma %llu\n", dev, round, elapsed(),
                st.mem_err.load(), st.alu_err.load(), st.wmma_err.load());
    }
    for (auto p : chunks) (void)hipFree(p);
    (void)hipFree(d_f); (void)hipFree(d_u); (void)hipFree(d_w); (void)hipFree(d_nerr); (void)hipFree(d_first);
    return true;
}

static void usage() {
    printf("usage: gpu_stress [--gpu N|all] [--seconds S] [--mem-frac F] [--tests mem,alu,wmma]\n"
           "  --gpu       device index, or all (default all)\n"
           "  --seconds   duration (default 300)\n"
           "  --mem-frac  fraction of the free VRAM to test (default 0.92)\n"
           "  --tests     comma list of mem, alu, wmma (default all three)\n");
}

int main(int argc, char** argv) {
    Opt o; std::string gpu = "all";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { if (i + 1 >= argc) { usage(); exit(2); } return argv[++i]; };
        if (a == "--gpu") gpu = next();
        else if (a == "--seconds") o.seconds = atof(next());
        else if (a == "--mem-frac") o.mem_frac = atof(next());
        else if (a == "--tests") {
            std::string t = next();
            o.mem = t.find("mem") != std::string::npos; o.alu = t.find("alu") != std::string::npos;
            o.wmma = t.find("wmma") != std::string::npos;
        } else { usage(); return a == "-h" || a == "--help" ? 0 : 2; }
    }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { fprintf(stderr, "no HIP device\n"); return 2; }
    std::vector<int> devs;
    if (gpu == "all") for (int d = 0; d < ndev; ++d) {
        hipDeviceProp_t p; if (hipGetDeviceProperties(&p, d) == hipSuccess && strstr(p.gcnArchName, "gfx1100")) devs.push_back(d);
    } else devs.push_back(atoi(gpu.c_str()));
    if (devs.empty()) { fprintf(stderr, "no gfx1100 device\n"); return 2; }

    std::vector<Stats> st(devs.size());
    std::vector<std::thread> th;
    for (size_t k = 0; k < devs.size(); ++k)
        th.emplace_back([&, k] { if (!run_gpu(devs[k], o, st[k])) st[k].failed = true; });
    for (auto& t : th) t.join();

    int rc = 0;
    printf("\n=== result ===\n");
    for (size_t k = 0; k < devs.size(); ++k) {
        auto& s = st[k];
        unsigned long long e = s.mem_err + s.alu_err + s.wmma_err;
        printf("gpu %d: %s  rounds %llu, %.0f GiB moved; errors mem %llu alu %llu wmma %llu\n", devs[k],
               s.failed ? "FAILED (HIP error, see above)" : e ? "ERRORS" : "PASS",
               s.rounds.load(), s.mem_bytes / 1073741824.0, s.mem_err.load(), s.alu_err.load(), s.wmma_err.load());
        if (s.failed) rc = rc ? rc : 2;
        if (e) rc = 1;
    }
    return rc;
}
