#include "mistral_model.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace almond::mistral {

ShardMmap::~ShardMmap() {
    if (meta) ggml_free(meta);
    if (gguf) gguf_free(gguf);
    if (map && map != MAP_FAILED) ::munmap(map, size);
    if (fd >= 0) ::close(fd);
}

namespace {

uint32_t k_u32(gguf_context* g, const char* key, uint32_t def) {
    const int64_t id = gguf_find_key(g, key);
    return id >= 0 ? gguf_get_val_u32(g, id) : def;
}

float k_f32(gguf_context* g, const char* key, float def) {
    const int64_t id = gguf_find_key(g, key);
    return id >= 0 ? gguf_get_val_f32(g, id) : def;
}

bool k_bool(gguf_context* g, const char* key, bool def) {
    const int64_t id = gguf_find_key(g, key);
    return id >= 0 ? gguf_get_val_bool(g, id) : def;
}

std::vector<int> k_i32_arr(gguf_context* g, const char* key, int n_layer) {
    std::vector<int> out(n_layer, 0);
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) return out;
    const gguf_type t = gguf_get_kv_type(g, id);
    if (t == GGUF_TYPE_ARRAY) {
        const size_t n = gguf_get_arr_n(g, id);
        const gguf_type at = gguf_get_arr_type(g, id);
        const void* data = gguf_get_arr_data(g, id);
        for (int i = 0; i < n_layer && (size_t) i < n; ++i) {
            if (at == GGUF_TYPE_UINT32) out[i] = (int) ((const uint32_t*) data)[i];
            else if (at == GGUF_TYPE_INT32) out[i] = ((const int32_t*) data)[i];
        }
    } else if (t == GGUF_TYPE_UINT32) {
        std::fill(out.begin(), out.end(), (int) gguf_get_val_u32(g, id));
    } else if (t == GGUF_TYPE_INT32) {
        std::fill(out.begin(), out.end(), gguf_get_val_i32(g, id));
    }
    return out;
}

// Discover sibling split shards (e.g. ...-00001-of-00002.gguf -> ...-00002-of-00002.gguf)
std::vector<std::string> discover_shards(const std::string& first_path, gguf_context* g0) {
    std::vector<std::string> res = {first_path};
    const int64_t sc_id = gguf_find_key(g0, "split.count");
    if (sc_id < 0) return res;
    const int count = (int) gguf_get_val_u16(g0, sc_id);
    if (count <= 1) return res;

    const std::string tag = "-00001-of-";
    const size_t pos = first_path.rfind(tag);
    if (pos == std::string::npos) return res;
    const std::string prefix = first_path.substr(0, pos);
    const std::string suffix = first_path.substr(pos + tag.size());
    for (int i = 2; i <= count; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "-%05d-of-", i);
        res.push_back(prefix + buf + suffix);
    }
    return res;
}

}  // namespace

std::string ModelHost::map_shard(const std::string& path) {
    auto sh = std::make_unique<ShardMmap>();
    sh->path = path;
    sh->fd = ::open(path.c_str(), O_RDONLY);
    if (sh->fd < 0) return "cannot open " + path;
    struct stat st{};
    if (::fstat(sh->fd, &st) != 0 || st.st_size <= 0) return "cannot stat " + path;
    sh->size = (size_t) st.st_size;
    sh->map = ::mmap(nullptr, sh->size, PROT_READ, MAP_PRIVATE, sh->fd, 0);
    if (sh->map == MAP_FAILED) return "mmap failed for " + path;
    // Prefault smaller shards (e.g. Nano 49.7 GiB); avoid thrashing page cache on 116 GiB+ models
    // where ~30 GiB of routed experts are immediately repacked into GPU VRAM.
    if (sh->size < (80ull << 30)) {
        ::madvise(sh->map, sh->size, MADV_WILLNEED);
    }

    gguf_init_params gp = {true, &sh->meta};
    sh->gguf = gguf_init_from_file(path.c_str(), gp);
    if (!sh->gguf) return "gguf parse failed for " + path;

    const size_t data_off = gguf_get_data_offset(sh->gguf);
    const int64_t nt = gguf_get_n_tensors(sh->gguf);
    const uint8_t* base = (const uint8_t*) sh->map;
    for (int64_t i = 0; i < nt; ++i) {
        const char* name = gguf_get_tensor_name(sh->gguf, i);
        ggml_tensor* t = ggml_get_tensor(sh->meta, name);
        if (!t) continue;
        HostTensor ht;
        ht.name = name;
        ht.type = t->type;
        ht.n_dims = ggml_n_dims(t);
        for (int d = 0; d < 4; ++d) ht.ne[d] = t->ne[d];
        ht.nbytes = ggml_nbytes(t);
        const size_t off = data_off + gguf_get_tensor_offset(sh->gguf, i);
        if (off + ht.nbytes > sh->size) return "tensor " + ht.name + " exceeds shard bounds";
        ht.data = base + off;
        all_tensors_.push_back(std::move(ht));
    }
    shards.push_back(std::move(sh));
    return "";
}

const HostTensor* ModelHost::find(const std::string& name) const {
    for (const HostTensor& t : all_tensors_)
        if (t.name == name) return &t;
    return nullptr;
}

std::string ModelHost::load(const std::string& model_path, const std::string& mtp_path) {
    if (std::string err = map_shard(model_path); !err.empty()) return err;
    gguf_context* g0 = shards[0]->gguf;

    {
        const int64_t aid = gguf_find_key(g0, "general.architecture");
        const std::string arch = aid >= 0 ? gguf_get_val_str(g0, aid) : "";
        if (arch != "nemochonk") return "expected general.architecture 'nemochonk', got '" + arch + "'";
    }

    auto shard_paths = discover_shards(model_path, g0);
    for (size_t i = 1; i < shard_paths.size(); ++i) {
        if (std::string err = map_shard(shard_paths[i]); !err.empty()) return err;
    }

    hp.n_layer = (int) k_u32(g0, "nemochonk.block_count", 40);
    hp.n_embd = (int) k_u32(g0, "nemochonk.embedding_length", 3072);
    hp.n_stream = (int) k_u32(g0, "nemochonk.hyper_connection.count", 3);
    hp.n_vocab = (int) k_u32(g0, "nemochonk.vocab_size", 262144);
    hp.n_ctx_train = (int) k_u32(g0, "nemochonk.context_length", 1048576);
    hp.rms_eps = k_f32(g0, "nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    hp.ln_eps = k_f32(g0, "nemochonk.attention.layer_norm_epsilon", 1e-6f);
    hp.n_head = (int) k_u32(g0, "nemochonk.attention.head_count", 16);
    hp.head_dim = (int) k_u32(g0, "nemochonk.attention.key_length", 256);
    hp.idx_heads = (int) k_u32(g0, "nemochonk.attention.indexer.head_count", 4);
    hp.idx_dim = (int) k_u32(g0, "nemochonk.attention.indexer.key_length", 128);
    hp.idx_topk = (int) k_u32(g0, "nemochonk.attention.indexer.top_k", 2048);
    hp.gdp_heads = (int) k_u32(g0, "nemochonk.ssm.group_count", 24);
    hp.gdp_k_dim = (int) k_u32(g0, "nemochonk.ssm.state_size", 128);
    hp.gdp_inner = (int) k_u32(g0, "nemochonk.ssm.inner_size", 1536);
    hp.gdp_v_dim = hp.gdp_inner / hp.gdp_heads;
    hp.gdp_conv_k = (int) k_u32(g0, "nemochonk.ssm.conv_kernel", 4);
    hp.n_experts = (int) k_u32(g0, "nemochonk.expert_count", 512);
    hp.top_k = (int) k_u32(g0, "nemochonk.expert_used_count", 10);
    hp.n_shared = (int) k_u32(g0, "nemochonk.expert_shared_count", 1);
    hp.moe_latent = (int) k_u32(g0, "nemochonk.moe_latent_size", 768);
    hp.routed_scale = k_f32(g0, "nemochonk.expert_weights_scale", 3.16f);
    hp.norm_topk = k_bool(g0, "nemochonk.expert_weights_norm", true);
    {
        const int64_t bid = gguf_find_key(g0, "nemochonk.router_bias_space");
        if (bid >= 0) hp.bias_score_space = (std::string(gguf_get_val_str(g0, bid)) != "logit");
    }

    auto kv_heads = k_i32_arr(g0, "nemochonk.attention.head_count_kv", hp.n_layer);
    auto ffn_lens = k_i32_arr(g0, "nemochonk.feed_forward_length", hp.n_layer);
    auto exp_lens = k_i32_arr(g0, "nemochonk.expert_feed_forward_length", hp.n_layer);

    hp.mixer.resize(hp.n_layer);
    hp.ffn.resize(hp.n_layer);
    hp.dense_ff = ffn_lens;
    for (int il = 0; il < hp.n_layer; ++il) {
        hp.mixer[il] = kv_heads[il] > 0 ? MixerKind::SparseMQA : MixerKind::GDP;
        if (exp_lens[il] > 0) {
            hp.ffn[il] = FfnKind::MoE;
            hp.exp_ff = exp_lens[il];
        } else if (ffn_lens[il] > 0) {
            hp.ffn[il] = FfnKind::Dense;
        } else {
            hp.ffn[il] = FfnKind::None;
        }
    }

    // Build fast lookup map for trunk tensors (before MTP so trunk token_embd/output win)
    std::unordered_map<std::string, const HostTensor*> tmap;
    tmap.reserve(all_tensors_.size() * 2);
    for (const HostTensor& t : all_tensors_) tmap[t.name] = &t;

    // Optional MTP shard (or embedded blk.<n_layer> inside the main GGUF, e.g. Mistral 5 Flash)
    if (!mtp_path.empty()) {
        const size_t before = all_tensors_.size();
        if (std::string err = map_shard(mtp_path); !err.empty()) return err;
        for (size_t i = before; i < all_tensors_.size(); ++i) {
            const HostTensor& t = all_tensors_[i];
            if (t.name.rfind("blk.", 0) == 0) tmap[t.name] = &t;
        }
    }
    has_mtp = tmap.count("blk." + std::to_string(hp.n_layer) + ".nextn.eh_proj.weight") > 0;
    // Wait: if the main GGUF already contains the MTP block (e.g. Flash blk.52), block_count includes it!
    // Detect whether blk.<n_layer-1> is an MTP block and adjust n_layer accordingly.
    if (!has_mtp && hp.n_layer > 1 &&
        tmap.count("blk." + std::to_string(hp.n_layer - 1) + ".nextn.eh_proj.weight") > 0) {
        hp.n_layer -= 1;
        hp.mixer.resize(hp.n_layer);
        hp.ffn.resize(hp.n_layer);
        hp.dense_ff.resize(hp.n_layer);
        has_mtp = true;
    }

    auto req = [&](const std::string& name, HostTensor& dst) -> std::string {
        auto it = tmap.find(name);
        if (it == tmap.end()) return "missing required tensor " + name;
        dst = *it->second;
        return "";
    };
    auto opt = [&](const std::string& name, HostTensor& dst) {
        auto it = tmap.find(name);
        if (it != tmap.end()) dst = *it->second;
    };

    if (auto e = req("token_embd.weight", tok_embd); !e.empty()) return e;
    if (auto e = req("output_norm.weight", output_norm); !e.empty()) return e;
    if (auto e = req("output.weight", output); !e.empty()) return e;
    if (auto e = req("hc_head_read.weight", hc_head_read); !e.empty()) return e;
    hp.n_vocab = (int) tok_embd.ne[1];

    const int total_layers = hp.n_layer + (has_mtp ? 1 : 0);
    layers.resize(total_layers);
    for (int il = 0; il < total_layers; ++il) {
        LayerHost& l = layers[il];
        const bool is_mtp = (il == hp.n_layer);
        l.is_mtp = is_mtp;
        l.mixer = is_mtp ? MixerKind::SparseMQA : hp.mixer[il];
        l.ffn = is_mtp ? FfnKind::MoE : hp.ffn[il];

        const std::string p = "blk." + std::to_string(il) + ".";
        if (auto e = req(p + "attn_norm.weight", l.attn_norm); !e.empty()) return e;
        if (!is_mtp) {
            if (auto e = req(p + "hc_attn_read.weight", l.hc_attn_read); !e.empty()) return e;
            if (auto e = req(p + "hc_attn_mix.weight", l.hc_attn_mix); !e.empty()) return e;
            if (auto e = req(p + "hc_attn_write.weight", l.hc_attn_write); !e.empty()) return e;
        } else {
            if (auto e = req(p + "nextn.eh_proj.weight", l.nextn_eh_proj); !e.empty()) return e;
            if (auto e = req(p + "nextn.enorm.weight", l.nextn_enorm); !e.empty()) return e;
            if (auto e = req(p + "nextn.hnorm.weight", l.nextn_hnorm); !e.empty()) return e;
            if (auto e = req(p + "nextn.shared_head_norm.weight", l.nextn_head_norm); !e.empty()) return e;
        }

        if (auto e = req(p + "attn_q.weight", l.wq); !e.empty()) return e;
        if (auto e = req(p + "attn_k.weight", l.wk); !e.empty()) return e;
        if (auto e = req(p + "attn_v.weight", l.wv); !e.empty()) return e;
        if (auto e = req(p + "attn_output.weight", l.wo); !e.empty()) return e;

        if (l.mixer == MixerKind::GDP) {
            if (auto e = req(p + "attn_gate.weight", l.wgate); !e.empty()) return e;
            if (auto e = req(p + "ssm_alpha.weight", l.ssm_alpha); !e.empty()) return e;
            if (auto e = req(p + "ssm_beta.weight", l.ssm_beta); !e.empty()) return e;
            if (auto e = req(p + "ssm_conv1d.weight", l.ssm_conv1d); !e.empty()) return e;
            if (auto e = req(p + "ssm_a.weight", l.ssm_a); !e.empty()) return e;
            if (auto e = req(p + "ssm_dt.bias", l.ssm_dt); !e.empty()) return e;
            if (auto e = req(p + "ssm_norm.weight", l.ssm_norm); !e.empty()) return e;
        } else {
            if (auto e = req(p + "indexer.attn_q_b.weight", l.idx_q_b); !e.empty()) return e;
            if (auto e = req(p + "indexer.attn_k.weight", l.idx_k); !e.empty()) return e;
            if (auto e = req(p + "indexer.proj.weight", l.idx_proj); !e.empty()) return e;
            if (auto e = req(p + "indexer.q_norm.weight", l.idx_q_norm_w); !e.empty()) return e;
            if (auto e = req(p + "indexer.q_norm.bias", l.idx_q_norm_b); !e.empty()) return e;
            if (auto e = req(p + "indexer.k_norm.weight", l.idx_k_norm_w); !e.empty()) return e;
            if (auto e = req(p + "indexer.k_norm.bias", l.idx_k_norm_b); !e.empty()) return e;
        }

        if (l.ffn != FfnKind::None) {
            if (auto e = req(p + "ffn_norm.weight", l.ffn_norm); !e.empty()) return e;
            if (!is_mtp) {
                if (auto e = req(p + "hc_ffn_read.weight", l.hc_ffn_read); !e.empty()) return e;
                if (auto e = req(p + "hc_ffn_mix.weight", l.hc_ffn_mix); !e.empty()) return e;
                if (auto e = req(p + "hc_ffn_write.weight", l.hc_ffn_write); !e.empty()) return e;
            }
            if (l.ffn == FfnKind::Dense) {
                if (auto e = req(p + "ffn_up.weight", l.ffn_up); !e.empty()) return e;
                if (auto e = req(p + "ffn_down.weight", l.ffn_down); !e.empty()) return e;
            } else {
                if (!is_mtp) {
                    if (auto e = req(p + "hc_moe_read.weight", l.hc_moe_read); !e.empty()) return e;
                    if (auto e = req(p + "ffn_pre_exp_norm.weight", l.ffn_pre_exp_norm); !e.empty()) return e;
                } else {
                    opt(p + "ffn_pre_exp_norm.weight", l.ffn_pre_exp_norm);
                    if (!l.ffn_pre_exp_norm.valid()) l.ffn_pre_exp_norm = l.ffn_norm;
                }
                if (auto e = req(p + "ffn_gate_inp.weight", l.ffn_gate_inp); !e.empty()) return e;
                opt(p + "exp_probs_b.bias", l.exp_probs_b);
                if (auto e = req(p + "ffn_latent_down.weight", l.ffn_latent_down); !e.empty()) return e;
                if (auto e = req(p + "ffn_routed_norm.weight", l.ffn_routed_norm); !e.empty()) return e;
                if (auto e = req(p + "ffn_latent_up.weight", l.ffn_latent_up); !e.empty()) return e;
                if (auto e = req(p + "ffn_up_exps.weight", l.ffn_up_exps); !e.empty()) return e;
                if (auto e = req(p + "ffn_down_exps.weight", l.ffn_down_exps); !e.empty()) return e;
                if (auto e = req(p + "ffn_up_shexp.weight", l.ffn_up_shexp); !e.empty()) return e;
                if (auto e = req(p + "ffn_down_shexp.weight", l.ffn_down_shexp); !e.empty()) return e;
            }
        }
    }
    return "";
}

}  // namespace almond::mistral
