// tools/models/hy4/exl3/pack_image_check.cpp - phase A's CPU check of the trunk image that `--hy4 -m DIR` builds from an EXL3
// pack (src/hy4/hy4_pack.cpp, docs/hy4/EXL3_NATIVE_PLAN.md): the image opened as the engine opens it, its geometry read
// as the engine reads it, and its tensors against a reference GGUF of the model (the Q8_0) by name, shape and, for the
// ones both keep in a float type or Q8_0, values (relative L2). The reference's routed experts and Engram table are
// not in the image by design (they stay in the pack).
//
//   pack_image_check PACK_DIR MTP.gguf REF.gguf
#include "hy4_pack.hpp"
#include "hy4_geometry.hpp"
#include "almond/artifact/gguf_reader.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using almond::GgufModel;
using almond::TensorInfo;

static std::vector<float> floats(const GgufModel & m, const TensorInfo & t, size_t sh) {
    const int64_t ne0 = (int64_t) t.shape[0], n = (int64_t) t.elements();
    std::vector<float> v((size_t) n);
    const uint8_t * p = m.shard(sh).tensor_data(t);
    const size_t rb = ggml_row_size((ggml_type) t.type, ne0);
    const auto * tr = ggml_get_type_traits((ggml_type) t.type);
    for (int64_t r = 0; r < n / ne0; ++r) {
        if (t.type == GGML_TYPE_F32) std::memcpy(v.data() + r * ne0, p + r * rb, (size_t) ne0 * 4);
        else tr->to_float(p + r * rb, v.data() + r * ne0, ne0);
    }
    return v;
}

int main(int argc, char ** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: pack_image_check PACK_DIR MTP.gguf REF.gguf\n"); return 2; }
    setvbuf(stdout, nullptr, _IONBF, 0);
    ggml_cpu_init();
    std::string err;
    hy4p::Pack * pk = hy4p::pack_open(argv[1], argv[2], true, err);
    if (!pk) { std::fprintf(stderr, "pack: %s\n", err.c_str()); return 1; }
    GgufModel img = GgufModel::open(hy4p::pack_gguf_path(pk));
    GgufModel ref = GgufModel::open(argv[3]);
    almond::hy4::Hy4Geometry G, R;
    if (!(err = almond::hy4::hy4_read_geometry(img, G)).empty()) { std::printf("image geometry: %s\n", err.c_str()); return 1; }
    if (!(err = almond::hy4::hy4_read_geometry(ref, R)).empty()) { std::printf("reference geometry: %s\n", err.c_str()); return 1; }
    std::printf("geometry: layers %lld (ref %lld), nextn %lld, embd %lld, vocab %lld, experts %lld, Engram layers %zu, token map %zu (ref %zu)\n",
                (long long) G.n_layer, (long long) R.n_layer, (long long) G.n_nextn, (long long) G.n_embd, (long long) G.n_vocab,
                (long long) G.n_expert, G.ple_layers.size(), G.token_map.size(), R.token_map.size());
    long tm_diff = 0;
    for (size_t i = 0; i < std::min(G.token_map.size(), R.token_map.size()); ++i) tm_diff += G.token_map[i] != R.token_map[i];
    std::printf("token map entries that differ from the reference's: %ld\n", tm_diff);
    int missing = 0, shape = 0, high = 0, n = 0;
    for (size_t s = 0; s < ref.size(); ++s)
        for (const auto & t : ref.shard(s).tensors()) {
            if (t.name.find("_exps") != std::string::npos || t.name == "per_layer_token_embd.weight") continue;
            if (t.name.rfind("blk.", 0) == 0 && std::atoi(t.name.c_str() + 4) >= (int) (G.n_layer - G.n_nextn)) continue;   // the MTP block
            size_t si = 0;
            const TensorInfo * u = img.find(t.name, &si);
            if (!u) { std::printf("missing in the image: %s\n", t.name.c_str()); ++missing; continue; }
            if (u->shape != t.shape) {
                std::string a, b;
                for (auto d : u->shape) a += std::to_string(d) + " ";
                for (auto d : t.shape) b += std::to_string(d) + " ";
                std::printf("shape %s: image [%s] ref [%s]\n", t.name.c_str(), a.c_str(), b.c_str());
                ++shape; continue;
            }
            const auto x = floats(img, *u, si), y = floats(ref, t, s);
            double e = 0, q = 0;
            for (size_t i = 0; i < y.size(); ++i) { e += (double) (x[i] - y[i]) * (x[i] - y[i]); q += (double) y[i] * y[i]; }
            const double rel = std::sqrt(e / std::max(q, 1e-30));
            ++n;
            const bool flag = rel > (u->type == GGML_TYPE_Q8_0 ? 0.08 : 0.2) || !std::isfinite(rel);
            high += flag;
            if (flag) std::printf("high %s: %s %.4f\n", t.name.c_str(), u->type_name(), rel);
        }
    size_t extra = 0;
    for (size_t s = 0; s < img.size(); ++s)
        for (const auto & t : img.shard(s).tensors()) if (!ref.find(t.name)) { std::printf("extra in the image: %s\n", t.name.c_str()); ++extra; }
    std::printf("%d tensors compared: %d missing, %d shape mismatches, %d above the bound, %zu extra; image %.2f GiB\n", n, missing,
                shape, high, extra, hy4p::pack_image_bytes(pk) / 1073741824.0);
    hy4p::pack_close(pk);
    return missing || shape || high ? 1 : 0;
}
