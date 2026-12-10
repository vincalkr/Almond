// test_ds41_normrope --cuda - the rms_norm -> mul -> rope (with ggml_rope_set_offset) chain ALMOND_NORM_ROPE builds,
// for DeepSeek's row widths and both rope settings (ratio 0: no YaRN; ratio > 0: YaRN). Prints a hash of the outputs:
// run once plain and once with GGML_CUDA_ROPE_OFFS_FUSE=1 (the fused kernel); the hashes must be the same.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (!(argc > 1 && std::string(argv[1]) == "--cuda")) { std::printf("needs --cuda\n"); return 2; }
    ggml_backend_t be = ggml_backend_cuda_init(0);
    uint64_t h = 1469598103934665603ull;
    for (int64_t W : { (int64_t) 512, (int64_t) 128 })
    for (int yarn : { 0, 1 })
    for (int64_t n : { (int64_t) 1, (int64_t) 5 }) {
        const int nd = 64;
        ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, 1, n);
        ggml_tensor * w = ggml_new_tensor_1d(c, GGML_TYPE_F32, W);
        ggml_tensor * pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
        const float fscale = yarn ? 1.0f / 16.0f : 1.0f;
        ggml_tensor * r = ggml_rope_ext(c, ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), w), pos, nullptr, nd, GGML_ROPE_TYPE_NORMAL,
                                        yarn ? 65536 : 0, yarn ? 160000.0f : 10000.0f, fscale, yarn ? 1.0f : 0.0f,
                                        yarn ? 1.0f / (1.0f + 0.1f * std::log(1.0f / fscale)) : 1.0f, yarn ? 32.0f : 0.0f, yarn ? 1.0f : 0.0f);
        r = ggml_rope_set_offset(r, (int) (W - nd));
        ggml_set_output(r);
        ggml_cgraph * g = ggml_new_graph(c);
        ggml_build_forward_expand(g, pos);
        ggml_build_forward_expand(g, r);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        std::mt19937_64 rng(77 + W + yarn * 3 + n);
        std::normal_distribution<float> nd_(0.0f, 3.0f);
        std::vector<float> xv((size_t) (W * n)), wv((size_t) W);
        for (auto & v : xv) v = nd_(rng);
        for (auto & v : wv) v = 1.0f + 0.2f * nd_(rng);
        std::vector<int32_t> pv((size_t) n);
        for (int64_t i = 0; i < n; ++i) pv[i] = (int32_t) (12345 + 977 * i);
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(w, wv.data(), 0, ggml_nbytes(w));
        ggml_backend_tensor_set(pos, pv.data(), 0, ggml_nbytes(pos));
        ggml_backend_graph_compute(be, g);
        std::vector<uint32_t> out((size_t) (W * n));
        ggml_backend_tensor_get(r, out.data(), 0, ggml_nbytes(r));
        uint64_t hc = 1469598103934665603ull;
        for (uint32_t v : out) { hc = (hc ^ v) * 1099511628211ull; h = (h ^ v) * 1099511628211ull; }
        std::printf("W %3lld yarn %d n %lld: %016llx\n", (long long) W, yarn, (long long) n, (unsigned long long) hc);
        ggml_backend_buffer_free(buf);
        ggml_free(c);
    }
    std::printf("all: %016llx\n", (unsigned long long) h);
    ggml_backend_free(be);
    return 0;
}
