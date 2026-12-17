// local/bench-v41/bench-cpu-expert-l3pf.cpp - an L3 prefetch of the next layer's CPU experts, as the engine would do
// it under the card's attention, against none (2026-12-17).  Each "layer": a prefetch phase (not timed: in the engine
// it overlaps the attention) in which thread t reads the slices that thread map(t) will compute, then the compute
// phase (timed) as bench-cpu-expert-l3: gate/up slice, barrier, down slice.  Arms: none (cold), self (t reads its own
// slices), sameccd (a thread of the same CCD's), otherccd (a thread of the other CCD's: cores 0-5 / 6-11).
// Earlier header of the bench it extends:
//
// Answers one question before an L3 prefetch of predicted experts is built: is the CPU tier limited by the RAM (then
// experts already in L3 compute much faster) or by its own arithmetic (then they do not)?  Each "layer" computes E
// experts the way the engine's pool does (every thread a fixed slice of the gate/up rows, a barrier, then a slice of
// the down rows), with the engine's native kernels (native_gu_rows / native_down_rows) on real bytes of the pack:
//   cold: the E experts of each layer are new (a ring of NB blobs, far larger than L3)
//   hot:  the same E experts every layer (their bytes stay in L3; each thread keeps its own slice)
//
//   bench-cpu-expert-l3pf SHARD GU_TYPE D_TYPE [THREADS=12] [E=2] [NB=96] [LAYERS=2000]
// ggml types: 29 IQ1_M, 16 IQ2_XXS, 17 IQ2_XS.  Build: local/bench-v41/bench-cpu-expert-l3.sh
#include "almond/kernels/cpu/native_expert.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <pthread.h>
#include <random>
#include <sched.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace almond::kernels::cpu;

int main(int argc, char ** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s SHARD GU_TYPE D_TYPE [THREADS] [E] [NB] [LAYERS]\n", argv[0]); return 2; }
    const int gu = std::atoi(argv[2]), dt = std::atoi(argv[3]);
    const int T = argc > 4 ? std::atoi(argv[4]) : 12, E = argc > 5 ? std::atoi(argv[5]) : 2;
    const int NB = argc > 6 ? std::atoi(argv[6]) : 96, L = argc > 7 ? std::atoi(argv[7]) : 2000;
    NativeFmt f;
    std::string err;
    if (!native_fmt(gu, dt, 5120, 2304, f, err)) { std::fprintf(stderr, "native_fmt: %s\n", err.c_str()); return 1; }
    // real quantized bytes: NB blob-sized windows from the middle of a shard (expert data), aligned like the arena
    const size_t B = (f.bytes + 4095) & ~(size_t) 4095;
    uint8_t * pool = (uint8_t *) std::aligned_alloc(4096, B * (size_t) NB);
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { std::perror(argv[1]); return 1; }
    for (int i = 0; i < NB; ++i)
        if (pread(fd, pool + B * (size_t) i, f.bytes, (off_t) (8ull << 30) + (off_t) B * i) != (ssize_t) f.bytes) { std::perror("pread"); return 1; }
    close(fd);
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) f.n_embd), h((size_t) f.n_ff);
    for (auto & v : x) v = nd(rng);
    for (auto & v : h) v = 0.1f * nd(rng);
    std::vector<uint8_t> act(f.act_bytes), hq(f.h_bytes);
    native_quant_act(f, x.data(), act.data());
    native_quant_h(f, h.data(), hq.data());
    std::vector<std::vector<float>> ff((size_t) E, std::vector<float>((size_t) f.n_ff)), out((size_t) E, std::vector<float>((size_t) f.n_embd));

    std::atomic<int> bar{0};
    std::atomic<int> gen{0};
    auto barrier = [&](int & local_gen) {
        const int g = local_gen;
        if (bar.fetch_add(1) == T - 1) { bar.store(0); gen.store(g + 1, std::memory_order_release); }
        else while (gen.load(std::memory_order_acquire) == g) {}
        local_gen = g + 1;
    };
    auto touch = [](const uint8_t * p, size_t n) {
        uint64_t s = 0;
        for (size_t i = 0; i < n; i += 64) s += p[i];
        asm volatile("" :: "r"(s));
    };
    // mode 0 none, 1 self, 2 same CCD, 3 other CCD
    auto run = [&](int mode) {
        std::vector<std::thread> th;
        std::atomic<long long> comp_ns{0};
        bar.store(0); gen.store(0);   // every run starts its barrier count afresh (a stale gen let threads run through)
        for (int t = 0; t < T; ++t)
            th.emplace_back([&, t] {
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(t, &cs);
                pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
                int lg = 0;
                const int half = T / 2;
                const int src = mode == 1 ? t : mode == 2 ? (t / half) * half + (t % half + 1) % half : (t + half) % T;
                const void * a1[1] = { act.data() };
                const void * h1[1] = { hq.data() };
                auto slices = [&](int u, int & g0, int & g1, int & d0, int & d1) {
                    g0 = (int) (f.n_ff * u / T); g1 = (int) (f.n_ff * (u + 1) / T);
                    d0 = (int) (f.n_embd * u / T); d1 = (int) (f.n_embd * (u + 1) / T);
                };
                int g0, g1, d0, d1;
                slices(t, g0, g1, d0, d1);
                long long mine = 0;
                for (int l = 0; l < L; ++l) {
                    if (mode) {   // prefetch: the slices thread `src` computes, of this layer's (cold) experts
                        int pg0, pg1, pd0, pd1;
                        slices(src, pg0, pg1, pd0, pd1);
                        for (int e = 0; e < E; ++e) {
                            const uint8_t * blob = pool + B * (size_t) ((l * E + e) % NB);
                            // the blob: gate rows, up rows at f.up_off, down rows at f.down_off
                            touch(blob + (size_t) pg0 * f.gu_row, (size_t) (pg1 - pg0) * f.gu_row);
                            { const size_t ur = f.up_row ? f.up_row : f.gu_row; touch(blob + f.up_off + (size_t) pg0 * ur, (size_t) (pg1 - pg0) * ur); }
                            touch(blob + f.down_off + (size_t) pd0 * f.d_row, (size_t) (pd1 - pd0) * f.d_row);
                        }
                    }
                    barrier(lg);
                    const auto c0 = std::chrono::steady_clock::now();
                    for (int e = 0; e < E; ++e) {
                        const uint8_t * blob = pool + B * (size_t) ((l * E + e) % NB);
                        float * o[1] = { ff[(size_t) e].data() };
                        native_gu_rows(f, blob, a1, 1, o, g0, g1);
                    }
                    barrier(lg);
                    for (int e = 0; e < E; ++e) {
                        const uint8_t * blob = pool + B * (size_t) ((l * E + e) % NB);
                        float * o[1] = { out[(size_t) e].data() };
                        native_down_rows(f, blob, h1, 1, o, d0, d1);
                    }
                    barrier(lg);
                    if (t == 0) mine += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - c0).count();
                }
                if (t == 0) comp_ns = mine;
            });
        for (auto & x : th) x.join();
        return comp_ns.load() / 1e9;
    };
    run(0);   // warm-up
    const double n = (double) L * E;
    const char * names[4] = { "none", "self", "sameccd", "otherccd" };
    double base = 0;
    for (int m = 0; m < 4; ++m) {
        const double s = run(m);
        if (m == 0) base = s;
        std::printf("gu %d d %d, %d threads, %d experts, blob %.2f MB, prefetch %-8s: compute %.1f us/expert (%.1f GB/s), x%.2f\n",
                    gu, dt, T, E, f.bytes / 1e6, names[m], s / n * 1e6, n * f.bytes / s / 1e9, base / s);
    }
    return 0;
}
