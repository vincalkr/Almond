// src/hy4/hy4_pack.cpp - see hy4_pack.hpp. Compiled with the pack reader's defines (ALMOND_EXL3_HY4_EXL3, no
// ALMOND_EXL3_HY4_HIP), so the reader's structs here are the ones src/exl3/hy4/pack_reader.cpp was built with.
#include "hy4_pack.hpp"

#include "../exl3/hy4/pack_reader.hpp"
#include "almond/artifact/gguf_reader.hpp"

#include "ggml.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <memory>
#include <omp.h>
#include <vector>

namespace S = almond::exl3::hy4;
namespace X = almond::exl3::hy4x;

namespace hy4p {

struct Pack {
    std::unique_ptr<X::Checkpoint> ck;
    int fd = -1;
    uint64_t bytes = 0;
    std::vector<uint64_t> ring_base;            // module -> first global Engram row
    std::vector<const S::Exl3Ring *> rings;
    std::map<std::string, PackLinear> linears;  // --exl3-dense: the trunk linears kept in the trellis
};

namespace {

using almond::MetaType;
using almond::MetaValue;

struct Out {
    int fd;
    uint64_t at = 0;
    bool ok = true;
    std::string * mem = nullptr;   // fd < 0: the bytes go here (the header, to key the image saved on disk)
    void put(const void * p, size_t n) {
        const auto * b = (const uint8_t *) p;
        if (mem) { mem->append((const char *) b, n); at += n; return; }
        while (n && ok) {
            const ssize_t w = ::pwrite(fd, b, n, (off_t) at);
            if (w <= 0) { ok = false; return; }
            b += w; n -= (size_t) w; at += (uint64_t) w;
        }
    }
    template<class T> void num(T v) { put(&v, sizeof v); }
    void str(const std::string & s) { num<uint64_t>(s.size()); put(s.data(), s.size()); }
    void pad(uint64_t a) { static const uint8_t z[64] = {}; while (at % a) put(z, (size_t) std::min<uint64_t>(64, a - at % a)); }
};

void put_value(Out & o, const MetaValue & v) {
    switch (v.type) {
        case MetaType::U8: case MetaType::I8: case MetaType::BOOL: o.num<uint8_t>((uint8_t) v.u); break;
        case MetaType::U16: case MetaType::I16: o.num<uint16_t>((uint16_t) v.u); break;
        case MetaType::U32: case MetaType::I32: o.num<uint32_t>((uint32_t) v.u); break;
        case MetaType::U64: case MetaType::I64: o.num<uint64_t>(v.u); break;
        case MetaType::F32: o.num<float>((float) v.f); break;
        case MetaType::F64: o.num<double>(v.f); break;
        case MetaType::STRING: o.str(v.s); break;
        case MetaType::ARRAY:
            o.num<uint32_t>((uint32_t) v.elem);
            o.num<uint64_t>((uint64_t) v.items.size());
            for (const auto & it : v.items) put_value(o, it);
            break;
    }
}

// One tensor of the image: its GGUF shape and type, and how to make its bytes.
struct Item {
    std::string name;
    std::vector<uint64_t> shape;
    ggml_type type;
    const S::Tensor * src;
    uint64_t offset = 0, bytes = 0;
};

float h2f(uint16_t h) { return ggml_fp16_to_fp32(h); }

// The tensor's values as floats in the GGUF order ([out][in], in fastest), for the trellis ones.
std::vector<float> trellis_rows(const S::TrellisLinear & L, int64_t out) {
    const int64_t in = L.in(), wide = (int64_t) L.nj * 16;
    std::vector<uint16_t> r((size_t) (in * wide));
    X::reconstruct(L, r.data());
    std::vector<float> v((size_t) (in * out));
#pragma omp parallel for
    for (int64_t o = 0; o < out; ++o)
        for (int64_t i = 0; i < in; ++i) v[(size_t) (o * in + i)] = h2f(r[(size_t) (i * wide + o)]);
    return v;
}

// FNV-1a 64
uint64_t fnv(const void * p, size_t n, uint64_t h = 1469598103934665603ull) {
    const auto * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

// What the image's bytes come from besides its header: the pack's files and the metadata GGUF (name, size, mtime)
uint64_t sources_key(const std::string & dir, const std::string & meta_gguf) {
    std::vector<std::string> names;
    if (DIR * d = ::opendir(dir.c_str())) {
        while (const dirent * e = ::readdir(d)) {
            const std::string n = e->d_name;
            if (n.size() > 12 && (n.compare(n.size() - 12, 12, ".safetensors") == 0 || n == "model.safetensors.index.json"))
                names.push_back(dir + "/" + n);
        }
        ::closedir(d);
    }
    std::sort(names.begin(), names.end());
    names.push_back(meta_gguf);
    uint64_t h = fnv("hy4-trunk-image-v1", 18);
    for (const auto & f : names) {
        struct stat st{};
        if (::stat(f.c_str(), &st) != 0) continue;
        h = fnv(f.data(), f.size(), h);
        const int64_t v[3] = { (int64_t) st.st_size, (int64_t) st.st_mtim.tv_sec, (int64_t) st.st_mtim.tv_nsec };
        h = fnv(v, sizeof v, h);
    }
    return h;
}

// a saved image is used only when it starts with the very header this start would write and has the full size
bool saved_image_ok(int fd, const std::string & header, uint64_t bytes) {
    struct stat st{};
    if (::fstat(fd, &st) != 0 || (uint64_t) st.st_size != bytes) return false;
    std::string got(header.size(), '\0');
    return ::pread(fd, got.data(), got.size(), 0) == (ssize_t) got.size() && got == header;
}

}  // namespace

Pack * pack_open(const std::string & dir, const std::string & meta_gguf, bool verbose, std::string & err, bool dense_exl3) {
    auto P = std::make_unique<Pack>();
    const auto t0 = std::chrono::steady_clock::now();
    try {
        if (!X::is_checkpoint(dir)) { err = dir + " is not an EXL3 checkpoint directory"; return nullptr; }
        P->ck = std::make_unique<X::Checkpoint>(dir);
        const X::Config & c = P->ck->config();
        auto meta = almond::GgufModel::open(meta_gguf);

        // the trunk's tensors by the GGUF's names (the reader's `dense` is a MoE layer's shared expert)
        std::vector<S::Layer> layers((size_t) c.layers);
        S::Mix mix; S::Tensor norm, head, emb;
        std::vector<Item> items;
        auto add = [&](const std::string & name, const S::Tensor & t, std::vector<uint64_t> shape = {}) {
            if (!t.data && !t.exl) return;
            // HY4_EXL3_DENSE_ONLY=a,b,...: a diagnosis, only the names that contain one of these stay in the pack
            auto keep = [&](const std::string & nm) {
                const char * f = std::getenv("HY4_EXL3_DENSE_ONLY");
                if (!f) return true;
                std::string all = f;
                for (size_t a = 0; a <= all.size();) {
                    const size_t b = all.find(',', a);
                    const std::string part = all.substr(a, b == std::string::npos ? std::string::npos : b - a);
                    if (!part.empty() && nm.find(part) != std::string::npos) return true;
                    if (b == std::string::npos) break;
                    a = b + 1;
                }
                return false;
            };
            if (dense_exl3 && t.type == S::kExl3 && name.rfind("blk.", 0) == 0 && keep(name)) {   // stays in the pack
                const S::TrellisLinear & L = *t.exl;
                PackLinear pl{ L.trellis, L.suh, L.svh, L.ki, L.nj, L.bits, L.cb, L.out > 0 ? L.out : L.nj * 16,
                               (uint64_t) L.ki * L.nj * L.words() * 2 + (uint64_t) (L.ki + L.nj) * 16 * 2,
                               std::atoi(name.c_str() + 4) };
                P->linears[name] = pl;
                return;
            }
            Item it{ name, {}, GGML_TYPE_F32, &t };
            int64_t in = t.cols, out = t.rows;
            if (t.type == S::kExl3) { in = t.exl->in(); out = t.exl->out > 0 ? t.exl->out : t.exl->nj * 16; it.type = GGML_TYPE_Q8_0; }
            else it.type = (ggml_type) t.type;
            if (shape.empty()) shape = (in == 1 || out == 1) ? std::vector<uint64_t>{ (uint64_t) (in * out) }
                                                             : std::vector<uint64_t>{ (uint64_t) in, (uint64_t) out };
            it.shape = shape;
            uint64_t n = 1;
            for (auto d : shape) n *= d;
            if (n != (uint64_t) (in * out)) throw std::runtime_error("pack: " + name + ": shape does not hold the tensor");
            it.bytes = ggml_row_size(it.type, (int64_t) shape[0]) * (n / shape[0]);
            items.push_back(std::move(it));
        };
        for (int il = 0; il < c.layers; ++il) {
            S::Layer & l = layers[(size_t) il];
            P->ck->load_layer(il, l);
            const std::string b = "blk." + std::to_string(il) + ".";
            const bool moe = l.router.data != nullptr;
            const uint64_t H = (uint64_t) c.hidden, heads = (uint64_t) c.heads[(size_t) il];
            add(b + "attn_norm.weight", l.an); add(b + "attn_q_a.weight", l.q_a); add(b + "attn_q_a_norm.weight", l.q_n);
            add(b + "attn_q_b.weight", l.q_b); add(b + "attn_kv_a_mqa.weight", l.kv_a); add(b + "attn_kv_a_norm.weight", l.kv_n);
            add(b + "attn_k_b.weight", l.k_b, { (uint64_t) c.nope, (uint64_t) c.kv_rank, heads });
            add(b + "attn_v_b.weight", l.v_b, { (uint64_t) c.kv_rank, (uint64_t) c.v, heads });
            add(b + "attn_gate.weight", l.gate); add(b + "attn_output.weight", l.out); add(b + "attn_sinks.weight", l.sinks);
            add(b + "post_attention_norm.weight", l.an_post); add(b + "ffn_norm.weight", l.fn); add(b + "post_ffw_norm.weight", l.fn_post);
            add(b + "hc_attn_fn.weight", l.attn_mix.fn, { H * (uint64_t) c.hc, 2 * (uint64_t) c.hc });
            add(b + "hc_attn_base.weight", l.attn_mix.base); add(b + "hc_attn_scale.weight", l.attn_mix.scale);
            add(b + "hc_ffn_fn.weight", l.ffn_mix.fn, { H * (uint64_t) c.hc, 2 * (uint64_t) c.hc });
            add(b + "hc_ffn_base.weight", l.ffn_mix.base); add(b + "hc_ffn_scale.weight", l.ffn_mix.scale);
            if (moe) {
                add(b + "ffn_gate_inp.weight", l.router); add(b + "exp_probs_b.bias", l.bias);
                add(b + "ffn_routed_down.weight", l.latent_down); add(b + "ffn_routed_up.weight", l.latent_up);
                add(b + "ffn_gate_shexp.weight", l.dense.gate); add(b + "ffn_up_shexp.weight", l.dense.up);
                add(b + "ffn_down_shexp.weight", l.dense.down);
            } else {
                add(b + "ffn_gate.weight", l.dense.gate); add(b + "ffn_up.weight", l.dense.up); add(b + "ffn_down.weight", l.dense.down);
            }
            add(b + "indexer.attn_k.weight", l.ik); add(b + "indexer.k_norm.weight", l.ikn); add(b + "indexer.attn_q_b.weight", l.iq);
            add(b + "indexer.proj.weight", l.iw); add(b + "indexer_compressor_value.weight", l.iv);
            add(b + "indexer_compressor_gate.weight", l.ig);
            add(b + "indexer_compressor_ape.weight", l.iape, { (uint64_t) c.index_dim, (uint64_t) c.index_group });
            add(b + "indexer_compressor_norm.weight", l.ipn);
            if (l.engram >= 0) {
                const uint64_t EH = (uint64_t) c.engram_row_dim, EN = (uint64_t) (c.engram_heads_per_ngram * (c.engram_max_ngram - 1));
                add(b + "engram_kv.weight", l.ekv); add(b + "engram_kv_b.weight", l.ekvb, { H, (uint64_t) c.hc + 1 });
                add(b + "engram_gate.weight", l.eg, { H, (uint64_t) c.hc });
                add(b + "engram_lookup_norm.weight", l.eln, { EH, EN });
                add(b + "engram_pre_gamma.weight", l.epg); add(b + "engram_hc_scale.weight", l.ehs, { H, (uint64_t) c.hc });
            }
        }
        P->ck->load_head(mix, norm, head, emb);
        add("output_norm.weight", norm); add("output.weight", head); add("token_embd.weight", emb);
        add("output_hc_fn.weight", mix.fn, { (uint64_t) c.hidden * (uint64_t) c.hc, (uint64_t) c.hc });
        add("output_hc_base.weight", mix.base); add("output_hc_scale.weight", mix.scale);

        // the metadata: the model's from meta_gguf, minus its split / tokenizer keys (chat_template and bos_token_id
        // are written below from the pack's own files, so a vocab-only meta_gguf with large tokenizer arrays stays clean)
        std::map<std::string, MetaValue> kv;
        for (const auto & [k, v] : meta.meta().metadata())
            if (k.rfind("split.", 0) != 0 && k.rfind("GGUF.", 0) != 0 && k.rfind("tokenizer.", 0) != 0) kv[k] = v;
        const std::string arch = kv.count("general.architecture") ? kv["general.architecture"].s : "hy_v4_flash";
        {   // the image is the trunk alone, as a GGUF without an MTP block: the MTP block's file counts its layer, so
            // block_count loses it, nextn_predict_layers is 0 and every per-layer array drops its last entries (the
            // engine then reads the block from --mtp-from, as for any GGUF without one)
            auto bc = kv.find(arch + ".block_count");
            auto nx = kv.find(arch + ".nextn_predict_layers");
            if (bc != kv.end() && nx != kv.end() && nx->second.u > 0) {
                const uint64_t all = bc->second.u, drop = nx->second.u;
                for (auto & [k, v] : kv)
                    if (v.type == MetaType::ARRAY && v.items.size() == all) { v.items.resize(all - drop); v.count = v.items.size(); }
                bc->second.u = all - drop;
                nx->second.u = 0;
            }
        }
        {
            MetaValue tm; tm.type = MetaType::ARRAY; tm.elem = MetaType::U32;
            for (uint64_t id : P->ck->token_map()) { MetaValue x; x.type = MetaType::U32; x.u = id; tm.items.push_back(x); }
            tm.count = tm.items.size();
            kv[arch + ".engram.token_map"] = tm;
        }
        {   // the tokenizer keys the geometry needs: the chat template and the BOS id, from the pack's own files
            auto slurp = [](const std::string & f) { std::FILE * h = std::fopen(f.c_str(), "rb"); std::string s;
                if (!h) return s; char b[65536]; size_t n; while ((n = std::fread(b, 1, sizeof b, h)) > 0) s.append(b, n); std::fclose(h); return s; };
            const std::string tpl = slurp(dir + "/chat_template.jinja");
            if (tpl.empty()) throw std::runtime_error(dir + "/chat_template.jinja: missing or empty");
            MetaValue t; t.type = MetaType::STRING; t.s = tpl;
            kv["tokenizer.chat_template"] = t;
            const std::string cfg = slurp(dir + "/config.json");
            const size_t at = cfg.find("\"bos_token_id\"");
            if (at == std::string::npos) throw std::runtime_error(dir + "/config.json: no bos_token_id");
            MetaValue b; b.type = MetaType::U32; b.u = std::strtoull(cfg.c_str() + cfg.find(':', at) + 1, nullptr, 10);
            kv["tokenizer.ggml.bos_token_id"] = b;
        }

        // layout; the image is saved next to the pack (`.almond-trunk-<key>.gguf`, key: the header's bytes and the
        // sources' names, sizes and times) and read back on later starts; a memfd when the folder is not writable
        // or HY4_PACK_NO_SAVE is set
        const uint64_t align = 32;
        uint64_t off = 0;
        for (auto & it : items) { it.offset = off; off += (it.bytes + align - 1) / align * align; }
        auto write_header = [&](Out & o) {
            o.num<uint32_t>(0x46554747u); o.num<uint32_t>(3);
            o.num<uint64_t>(items.size()); o.num<uint64_t>(kv.size());
            for (const auto & [k, v] : kv) { o.str(k); o.num<uint32_t>((uint32_t) v.type); put_value(o, v); }
            for (const auto & it : items) {
                o.str(it.name);
                o.num<uint32_t>((uint32_t) it.shape.size());
                for (auto d : it.shape) o.num<uint64_t>(d);
                o.num<uint32_t>((uint32_t) it.type);
                o.num<uint64_t>(it.offset);
            }
            o.pad(align);
        };
        std::string header;
        { Out h{ -1 }; h.mem = &header; write_header(h); }
        const uint64_t total = header.size() + off;
        const bool save = std::getenv("HY4_PACK_NO_SAVE") == nullptr;
        char key[17];
        std::snprintf(key, sizeof key, "%016llx", (unsigned long long) fnv(header.data(), header.size(), sources_key(dir, meta_gguf)));
        const std::string saved = dir + "/.almond-trunk-" + key + ".gguf", tmp = saved + ".part";
        if (save) {
            const int fd = ::open(saved.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0 && saved_image_ok(fd, header, total)) {
                P->fd = fd;
                P->bytes = total;
            } else if (fd >= 0) ::close(fd);
        }
        bool saving = false;
        if (P->fd < 0 && save) {
            P->fd = ::open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            saving = P->fd >= 0;
        }
        if (P->fd < 0) P->fd = (int) ::memfd_create("hy4-pack", MFD_CLOEXEC);
        if (P->fd < 0) { err = "memfd_create failed"; return nullptr; }
        const bool reused = P->bytes != 0;
        if (!reused) {
            std::fprintf(stderr, "hy4: building the %.2f GiB trunk image from the pack (no saved image for these files and flags; "
                                 "about 3 minutes, %s)\n", total / 1073741824.0,
                         saving ? "saved for the next starts" : "not saved: this start only");
            Out o{ P->fd };
            o.put(header.data(), header.size());
            const uint64_t data0 = o.at;
            for (const auto & it : items) {
                std::vector<uint8_t> buf(it.bytes);
                const S::Tensor & t = *it.src;
                if (t.type == S::kExl3) {
                    const int64_t in = (int64_t) it.shape[0], out = (int64_t) (it.bytes / ggml_row_size(GGML_TYPE_Q8_0, in));
                    const auto v = trellis_rows(*t.exl, out);
                    ggml_quantize_chunk(GGML_TYPE_Q8_0, v.data(), buf.data(), 0, out, in, nullptr);
                } else {
                    // a reader tensor: rows of `stride` bytes (a vector is contiguous whatever its stride says)
                    const bool vec = t.cols == 1 || t.rows == 1;
                    const size_t rb = ggml_row_size((ggml_type) t.type, t.cols);
                    if (vec || t.stride == rb) std::memcpy(buf.data(), t.data, it.bytes);
                    else for (int r = 0; r < t.rows; ++r) std::memcpy(buf.data() + (size_t) r * rb, t.data + (size_t) r * t.stride, rb);
                }
                o.at = data0 + it.offset;
                o.put(buf.data(), buf.size());
                if (!o.ok) { err = "writing the trunk image failed"; if (saving) ::unlink(tmp.c_str()); return nullptr; }
            }
            P->bytes = data0 + off;
            if (::ftruncate(P->fd, (off_t) P->bytes) != 0) { err = "sizing the trunk image failed"; if (saving) ::unlink(tmp.c_str()); return nullptr; }
            if (saving) {   // complete on disk before it gets its name: a start cut short leaves only the .part
                if (::fsync(P->fd) != 0 || ::rename(tmp.c_str(), saved.c_str()) != 0) {
                    ::unlink(tmp.c_str());
                    if (verbose) std::fprintf(stderr, "hy4: the trunk image could not be saved in %s (used from this start only)\n", dir.c_str());
                } else {
                    if (verbose) std::fprintf(stderr, "hy4: trunk image saved as %s\n", saved.c_str());
                    // older images of this pack (other flags or files) are not kept: one image a pack
                    if (DIR * d = ::opendir(dir.c_str())) {
                        const std::string mine = saved.substr(dir.size() + 1);
                        while (const dirent * e = ::readdir(d)) {
                            const std::string n = e->d_name;
                            if (n.rfind(".almond-trunk-", 0) == 0 && n != mine) ::unlinkat(::dirfd(d), n.c_str(), 0);
                        }
                        ::closedir(d);
                    }
                }
            }
        }

        // the Engram rings, by the GGUF's global row: module after module
        uint64_t base = 0;
        for (const auto & e : P->ck->engram()) {
            P->ring_base.push_back(base);
            P->rings.push_back(e.table.ring);
            base += e.table.ring->rows;
        }
        if (verbose)
            std::fprintf(stderr, "hy4: --hy4 pack %s: %zu trunk tensors, %.2f GiB image (%s), %zu linears kept in EXL3, %zu Engram rings, %.1f s\n",
                         dir.c_str(), items.size(), P->bytes / 1073741824.0, reused ? "read back from disk" : (saving ? "built, saved" : "built"), P->linears.size(), P->rings.size(),
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } catch (const std::exception & e) {
        err = std::string("pack: ") + e.what();
        if (P->fd >= 0) ::close(P->fd);
        return nullptr;
    }
    return P.release();
}

std::string pack_gguf_path(const Pack * p) { return "/proc/self/fd/" + std::to_string(p->fd); }

const PackLinear * pack_linear(const Pack * p, const std::string & name) {
    if (!p) return nullptr;
    auto it = p->linears.find(name);
    return it == p->linears.end() ? nullptr : &it->second;
}

void pack_linears(const Pack * p, void (*fn)(const std::string &, const PackLinear &, void *), void * ud) {
    if (p) for (const auto & [n, l] : p->linears) fn(n, l, ud);
}

bool pack_engram_row(const Pack * p, uint64_t id, float * out, int dim, float scale) {
    for (size_t e = p->rings.size(); e-- > 0;)
        if (id >= p->ring_base[e]) {
            const S::Exl3Ring & R = *p->rings[e];
            const uint64_t local = id - p->ring_base[e];
            if (local >= R.rows || R.dim != dim) return false;
            X::decode_ring(R, (size_t) local, out);
            if (scale != 1.0f) for (int i = 0; i < dim; ++i) out[i] *= scale;
            return true;
        }
    return false;
}

uint64_t pack_image_bytes(const Pack * p) { return p->bytes; }

void pack_close(Pack * p) {
    if (!p) return;
    if (p->fd >= 0) ::close(p->fd);
    delete p;
}

}  // namespace hy4p
