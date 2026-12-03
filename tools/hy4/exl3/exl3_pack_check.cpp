// tools/hy4/exl3/exl3_pack_check.cpp - phase A's first check (docs/hy4/EXL3_NATIVE_PLAN.md): every weight the Strata
// fork's pack reader (strata::hy4x::Checkpoint, MIT) gives a trunk layer, against the same tensor of a reference GGUF
// (the Q8_0), on the CPU: the EXL3 linears reconstructed to fp16, the unquantized ones as stored. Prints, per tensor,
// the GGUF name it maps to, the shapes and the relative L2 error from the reference.
//
//   exl3_pack_check EXL3_DIR REF.gguf [LAYER ...]        (default layers: 0 1 2 11 41)
//   exl3_pack_check EXL3_DIR REF.gguf --engram GEOM.txt  the Engram rows: for each module and head, random rows of the
//       pack's ring (decode_ring) against the same rows of the GGUF's FP8 table; GEOM.txt holds the GGUF's
//       ple.head_offsets and ple.head_vocab_sizes, one line each
#include "almond/artifact/gguf_reader.hpp"
#include "hy4_exl3.hpp"
#include "../../../src/hy4/hy4_engram.hpp"   // Almond's FP8 decode (the path keeps the fork's hy4_exl3.hpp first)

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace S = strata::hy4;
namespace X = strata::hy4x;

static float h2f(uint16_t h) { return ggml_fp16_to_fp32(h); }
static float b2f(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }

// The pack's tensor as floats in the GGUF's order: row-major [out][in] for a matrix (ne0 = in fastest).
static bool pack_floats(const S::Tensor & t, std::vector<float> & v, int64_t & in, int64_t & out, std::string & how) {
    if (!t.data && !t.exl && !t.ring) return false;
    if (t.type == S::kExl3) {
        const S::TrellisLinear & L = *t.exl;
        in = L.in(); out = L.out > 0 ? L.out : L.nj * 16;
        const int64_t wide = (int64_t) L.nj * 16;
        std::vector<uint16_t> r((size_t) (in * wide));
        X::reconstruct(L, r.data());                     // fp16 [in][wide]
        v.resize((size_t) (in * out));
        for (int64_t o = 0; o < out; ++o)
            for (int64_t i = 0; i < in; ++i) v[(size_t) (o * in + i)] = h2f(r[(size_t) (i * wide + o)]);
        how = "exl3 " + std::to_string(L.bits) + "b";
        return true;
    }
    if (t.type == S::kExl3Ring) return false;
    in = t.cols; out = t.rows;
    // a vector (one row or one column) is contiguous whatever its stride says (the reader builds them as
    // tensor(data, n, 1, type, n * 4))
    if (in == 1 || out == 1) { in = in * out; out = 1; }
    v.resize((size_t) (in * out));
    const auto * tr = ggml_get_type_traits((ggml_type) t.type);
    for (int64_t o = 0; o < out; ++o) {
        const uint8_t * row = t.data + (size_t) o * t.stride;
        if (t.type == GGML_TYPE_F32) std::memcpy(v.data() + o * in, row, (size_t) in * 4);
        else if (t.type == GGML_TYPE_BF16) for (int64_t i = 0; i < in; ++i) v[(size_t) (o * in + i)] = b2f(((const uint16_t *) row)[i]);
        else if (t.type == GGML_TYPE_F16) for (int64_t i = 0; i < in; ++i) v[(size_t) (o * in + i)] = h2f(((const uint16_t *) row)[i]);
        else if (tr && tr->to_float) tr->to_float(row, v.data() + o * in, in);
        else return false;
    }
    how = ggml_type_name((ggml_type) t.type);
    return true;
}

static bool ref_floats(const almond::GgufModel & m, const std::string & name, std::vector<float> & v, std::string & shape) {
    size_t sh = 0;
    const auto * t = m.find(name, &sh);
    if (!t) return false;
    int64_t n = 1;
    shape.clear();
    for (auto d : t->shape) { n *= (int64_t) d; shape += (shape.empty() ? "" : "x") + std::to_string(d); }
    const int64_t ne0 = (int64_t) t->shape[0];
    const auto * tr = ggml_get_type_traits((ggml_type) t->type);
    const size_t rb = ggml_row_size((ggml_type) t->type, ne0);
    const uint8_t * p = m.shard(sh).tensor_data(*t);
    v.resize((size_t) n);
    for (int64_t r = 0; r < n / ne0; ++r) {
        if (t->type == GGML_TYPE_F32) std::memcpy(v.data() + r * ne0, p + r * rb, (size_t) ne0 * 4);
        else tr->to_float(p + r * rb, v.data() + r * ne0, ne0);
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: exl3_pack_check EXL3_DIR REF.gguf [LAYER ...]\n"); return 2; }
    setvbuf(stdout, nullptr, _IONBF, 0);
    ggml_cpu_init();
    std::vector<int> layers;
    for (int i = 3; i < argc; ++i) layers.push_back(std::atoi(argv[i]));
    if (layers.empty()) layers = { 0, 1, 2, 11, 41 };
    auto ref = almond::GgufModel::open(argv[2]);
    X::Checkpoint ck(argv[1]);
    std::printf("pack: %s\n", ck.timing().c_str());
    if (argc >= 5 && std::string(argv[3]) == "--engram") {
        std::ifstream g(argv[4]);
        std::string l1, l2;
        std::getline(g, l1); std::getline(g, l2);
        std::vector<uint64_t> off, sz;
        { std::istringstream a(l1); for (uint64_t v; a >> v;) off.push_back(v); }
        { std::istringstream a(l2); for (uint64_t v; a >> v;) sz.push_back(v); }
        size_t sh = 0;
        const auto * t = ref.find("per_layer_token_embd.weight", &sh);
        if (!t) { std::fprintf(stderr, "no Engram table in the reference\n"); return 1; }
        const uint8_t * tab = ref.shard(sh).tensor_data(*t);
        const int64_t dim = (int64_t) t->shape[0];
        std::mt19937_64 rng(7);
        const auto & en = ck.engram();
        int flagged = 0;
        for (size_t e = 0; e < en.size(); ++e) {
            const S::Exl3Ring & R = *en[e].table.ring;
            const int heads = S::EN;
            uint64_t want = 0;
            for (int j = 0; j < heads; ++j) want += sz[e * heads + j];
            std::printf("== module %zu (layer %d): ring %zu rows x %d (K %d), GGUF %llu rows; dim %d / %lld\n", e, en[e].layer, R.rows,
                        R.dim, R.K, (unsigned long long) want, R.dim, (long long) dim);
            double ee = 0, ss = 0, ratio_sum = 0;
            long ratio_n = 0;
            for (int j = 0; j < heads; ++j) {
                const uint64_t base_g = off[e * heads + j], n = sz[e * heads + j];
                const uint64_t base_p = R.offsets[j];
                if (base_g - off[e * heads] != base_p) { std::printf("  head %d: offset %llu in the pack, %llu in the GGUF (rebased)\n", j,
                    (unsigned long long) base_p, (unsigned long long) (base_g - off[e * heads])); ++flagged; }
                double he = 0, hs = 0;
                for (int q = 0; q < 64; ++q) {
                    const uint64_t r = rng() % n;
                    std::vector<float> a((size_t) R.dim);
                    X::decode_ring(R, (size_t) (base_p + r), a.data());
                    const uint8_t * row = tab + (size_t) (base_g + r) * (size_t) dim;
                    // the graph RMS-normalizes each row before it uses it (engram_lookup_norm): compare the rows
                    // normalized, and report the ratio of their RMS
                    std::vector<float> b((size_t) R.dim);
                    double na = 0, nb = 0;
                    for (int i = 0; i < R.dim; ++i) {
                        b[(size_t) i] = almond::hy4::hy4_f8_e4m3_to_float(row[i]);
                        na += (double) a[(size_t) i] * a[(size_t) i]; nb += (double) b[(size_t) i] * b[(size_t) i];
                    }
                    na = std::sqrt(na / R.dim) + 1e-30; nb = std::sqrt(nb / R.dim) + 1e-30;
                    ratio_sum += na / nb; ++ratio_n;
                    for (int i = 0; i < R.dim; ++i) {
                        const double x = a[(size_t) i] / na, y = b[(size_t) i] / nb;
                        he += (x - y) * (x - y); hs += y * y;
                    }
                }
                ee += he; ss += hs;
                if (std::sqrt(he / std::max(hs, 1e-30)) > 0.1) { std::printf("  head %d: rel L2 %.4f  <-- high\n", j, std::sqrt(he / std::max(hs, 1e-30))); ++flagged; }
            }
            std::printf("  64 rows a head: rel L2 %.5f from the GGUF's FP8 rows (each RMS-normalized); RMS ratio pack / GGUF %.4f\n",
                        std::sqrt(ee / std::max(ss, 1e-30)), ratio_sum / std::max(ratio_n, 1L));
        }
        std::printf("%d flagged\n", flagged);
        return flagged ? 1 : 0;
    }
    int bad = 0, n = 0;
    auto check = [&](const S::Tensor & t, const std::string & name) {
        std::vector<float> a, b;
        int64_t in = 0, out = 0;
        std::string how, shape;
        if (!pack_floats(t, a, in, out, how)) { std::printf("%-40s  (not materialized by the reader)\n", name.c_str()); return; }
        if (!ref_floats(ref, name, b, shape)) { std::printf("%-40s  no such tensor in the reference\n", name.c_str()); ++bad; return; }
        ++n;
        if (a.size() != b.size()) {
            std::printf("%-40s  %-8s pack %lldx%lld (%zu) vs ref %s (%zu)  SIZE MISMATCH\n", name.c_str(), how.c_str(),
                        (long long) in, (long long) out, a.size(), shape.c_str(), b.size());
            ++bad;
            return;
        }
        double e = 0, s = 0;
        for (size_t i = 0; i < a.size(); ++i) { e += (double) (a[i] - b[i]) * (a[i] - b[i]); s += (double) b[i] * b[i]; }
        const double rel = std::sqrt(e / std::max(s, 1e-30));
        const bool flag = rel > (how.rfind("exl3", 0) == 0 ? 0.15 : 0.02);
        bad += flag;
        std::printf("%-40s  %-8s %-14s rel L2 %.5f%s\n", name.c_str(), how.c_str(), shape.c_str(), rel, flag ? "  <-- high" : "");
    };
    for (int il : layers) {
        S::Layer l;
        ck.load_layer(il, l);
        const std::string b = "blk." + std::to_string(il) + ".";
        const bool moe = l.router.data != nullptr;
        const std::pair<const S::Tensor *, const char *> map[] = {
            { &l.an, "attn_norm.weight" }, { &l.q_a, "attn_q_a.weight" }, { &l.q_n, "attn_q_a_norm.weight" },
            { &l.q_b, "attn_q_b.weight" }, { &l.kv_a, "attn_kv_a_mqa.weight" }, { &l.kv_n, "attn_kv_a_norm.weight" },
            { &l.k_b, "attn_k_b.weight" }, { &l.v_b, "attn_v_b.weight" }, { &l.gate, "attn_gate.weight" },
            { &l.out, "attn_output.weight" }, { &l.sinks, "attn_sinks.weight" }, { &l.an_post, "post_attention_norm.weight" },
            { &l.fn, "ffn_norm.weight" }, { &l.fn_post, "post_ffw_norm.weight" },
            { &l.attn_mix.fn, "hc_attn_fn.weight" }, { &l.attn_mix.base, "hc_attn_base.weight" }, { &l.attn_mix.scale, "hc_attn_scale.weight" },
            { &l.ffn_mix.fn, "hc_ffn_fn.weight" }, { &l.ffn_mix.base, "hc_ffn_base.weight" }, { &l.ffn_mix.scale, "hc_ffn_scale.weight" },
            { &l.router, "ffn_gate_inp.weight" }, { &l.bias, "exp_probs_b.bias" },
            { &l.latent_down, "ffn_routed_down.weight" }, { &l.latent_up, "ffn_routed_up.weight" },
            // the reader's `dense` is a MoE layer's shared expert and the dense layer's MLP (`experts` are the routed ones)
            { &l.dense.gate, moe ? "ffn_gate_shexp.weight" : "ffn_gate.weight" }, { &l.dense.up, moe ? "ffn_up_shexp.weight" : "ffn_up.weight" },
            { &l.dense.down, moe ? "ffn_down_shexp.weight" : "ffn_down.weight" },
            { &l.ik, "indexer.attn_k.weight" }, { &l.ikn, "indexer.k_norm.weight" }, { &l.iq, "indexer.attn_q_b.weight" },
            { &l.iw, "indexer.proj.weight" }, { &l.iv, "indexer_compressor_value.weight" }, { &l.ig, "indexer_compressor_gate.weight" },
            { &l.iape, "indexer_compressor_ape.weight" }, { &l.ipn, "indexer_compressor_norm.weight" },
            { &l.ekv, "engram_kv.weight" }, { &l.ekvb, "engram_kv_b.weight" }, { &l.eg, "engram_gate.weight" },
            { &l.eln, "engram_lookup_norm.weight" }, { &l.epg, "engram_pre_gamma.weight" }, { &l.ehs, "engram_hc_scale.weight" },
        };
        std::printf("== layer %d (%s%s)\n", il, l.sliding ? "sliding" : "full", l.engram >= 0 ? ", Engram" : "");
        for (auto & [t, nm] : map) if (t->data || t->exl) check(*t, b + nm);
    }
    {
        S::Mix mix; S::Tensor norm, head, emb;
        ck.load_head(mix, norm, head, emb);
        std::printf("== head\n");
        check(norm, "output_norm.weight"); check(head, "output.weight"); check(emb, "token_embd.weight");
        check(mix.fn, "output_hc_fn.weight"); check(mix.base, "output_hc_base.weight"); check(mix.scale, "output_hc_scale.weight");
    }
    std::printf("%d tensors compared, %d flagged\n", n, bad);
    return bad ? 1 : 0;
}
