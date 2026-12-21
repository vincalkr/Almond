#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace almond::mistral {

// Persistent AVX-512 VNNI thread pool for CPU-offloaded MXFP4 MoE experts (up [latent->ff] ->
// clamped_relu2(clamp_scale) -> down [ff->latent]). Designed to run asynchronously in parallel
// with GPU execution of VRAM-resident experts on the same layer.
class CpuMoePool {
public:
    explicit CpuMoePool(int n_threads = 12);
    ~CpuMoePool();

    CpuMoePool(const CpuMoePool&) = delete;
    CpuMoePool& operator=(const CpuMoePool&) = delete;

    struct Job {
        const uint8_t* up_exps = nullptr;    // base of blk.L.ffn_up_exps.weight (MXFP4 or IQ2_XXS)
        const uint8_t* down_exps = nullptr;  // base of blk.L.ffn_down_exps.weight (MXFP4 or IQ2_XXS)
        bool is_iq2xxs = false;              // false = MXFP4 (17 B / 32), true = IQ2_XXS (66 B / 256)
        int latent = 768;
        int exp_ff = 4096;
        float clamp_scale = 16.0f;
        int n_tokens = 0;
        int top_k = 10;
        const float* x_latent = nullptr;     // [n_tokens, latent]
        const int32_t* topk_ids = nullptr;   // [n_tokens, top_k]
        const float* topk_w = nullptr;       // [n_tokens, top_k]
        const uint8_t* on_gpu = nullptr;     // [n_experts] 1 if on GPU, 0 if CPU executes it
        float* out_sum = nullptr;            // [n_tokens, latent], zero-initialized by run()
        int cpu_hits = 0;                    // filled with number of (token, expert) pairs run on CPU
    };

    // Synchronous execution across the persistent worker pool.
    void run(Job& job);

    // Asynchronous launch + wait (for overlapping CPU experts with GPU VRAM experts).
    void launch(Job& job);
    void wait();

    int n_threads() const { return n_threads_; }

private:
    struct PairTask {
        int tok;
        int exp;
        float weight;
    };

    void worker_loop(int tid);
    void run_range(int tid);

    int n_threads_ = 12;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> pending_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<bool> done_waiting_{false};

    // Active job state
    Job* cur_job_ = nullptr;
    std::vector<PairTask> tasks_;
    std::vector<int8_t> x_q8_;         // [n_tokens, latent] quantized activations
    std::vector<float> x_d_;           // [n_tokens, latent/32] block scales
    std::vector<int32_t> x_sum_;       // [n_tokens, latent/32] block int8 sums
    std::vector<float> hidden_buf_;    // [tasks_.size(), exp_ff]
    std::vector<float> partial_out_;   // [n_threads_, n_tokens * latent]
    std::atomic<int> next_item_{0};
    int phase_ = 0;                    // 0 = single-expert-per-thread or row-parallel
    bool async_active_ = false;
};

}  // namespace almond::mistral
