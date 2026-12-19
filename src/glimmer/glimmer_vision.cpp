#include "glimmer_vision.hpp"

#include "ggml-alloc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace almond::glimmer {

namespace {

uint32_t g_u32(gguf_context* g, const char* k, uint32_t def) {
    const int64_t id = gguf_find_key(g, k);
    return id >= 0 ? gguf_get_val_u32(g, id) : def;
}

float g_f32(gguf_context* g, const char* k, float def) {
    const int64_t id = gguf_find_key(g, k);
    return id >= 0 ? gguf_get_val_f32(g, id) : def;
}

ggml_tensor* layer_norm(ggml_context* c, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, float eps) {
    x = ggml_norm(c, x, eps);
    if (w) x = ggml_mul(c, x, w);
    if (b) x = ggml_add(c, x, b);
    return x;
}

ggml_tensor* linear(ggml_context* c, ggml_tensor* w, ggml_tensor* b, ggml_tensor* x) {
    x = ggml_mul_mat(c, w, x);
    if (b) x = ggml_add(c, x, b);
    return x;
}

// 2D RoPE: first half of head_dim uses pos_w, second half uses pos_h (no interleave).
ggml_tensor* rope_2d(ggml_context* c, ggml_tensor* x, ggml_tensor* pos_w, ggml_tensor* pos_h, float theta) {
    const int64_t D = x->ne[0];
    const int64_t H = x->ne[1];
    const int64_t T = x->ne[2];
    const int64_t half = D / 2;
    const size_t es = ggml_element_size(x);
    ggml_tensor* lo = ggml_cont(c, ggml_view_3d(c, x, half, H, T, x->nb[1], x->nb[2], 0));
    ggml_tensor* hi = ggml_cont(c, ggml_view_3d(c, x, half, H, T, x->nb[1], x->nb[2], (size_t) half * es));
    lo = ggml_rope_ext(c, lo, pos_w, nullptr, (int) half, 0, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    hi = ggml_rope_ext(c, hi, pos_h, nullptr, (int) half, 0, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    return ggml_concat(c, lo, hi, 0);
}

}  // namespace

VisionEncoder::~VisionEncoder() {
    if (wbuf_) ggml_backend_buffer_free(wbuf_);
    if (wctx_) ggml_free(wctx_);
    if (meta_) ggml_free(meta_);
    if (gguf_) gguf_free(gguf_);
}

std::string VisionEncoder::load(const std::string& path, ggml_backend_t gpu, ggml_backend_t cpu) {
    const auto t0 = std::chrono::steady_clock::now();
    gguf_init_params gp = {true, &meta_};
    gguf_ = gguf_init_from_file(path.c_str(), gp);
    if (!gguf_) return "cannot open mmproj " + path;

    dev_ = gpu ? gpu : cpu;
    cpu_ = cpu;

    n_layer_ = (int) g_u32(gguf_, "clip.vision.block_count", 50);
    n_embd_ = (int) g_u32(gguf_, "clip.vision.embedding_length", 1536);
    n_ff_ = (int) g_u32(gguf_, "clip.vision.feed_forward_length", 8960);
    n_head_ = (int) g_u32(gguf_, "clip.vision.attention.head_count", 16);
    head_dim_ = n_embd_ / n_head_;
    patch_size_ = (int) g_u32(gguf_, "clip.vision.patch_size", 14);
    merge_size_ = (int) g_u32(gguf_, "clip.vision.spatial_merge_size", 2);
    proj_dim_ = (int) g_u32(gguf_, "clip.vision.projection_dim", 6656);
    eps_ = g_f32(gguf_, "clip.vision.attention.layer_norm_rms_epsilon",
                 g_f32(gguf_, "clip.vision.attention.layer_norm_epsilon", 1e-5f));
    {
        const int64_t mid = gguf_find_key(gguf_, "clip.vision.image_mean");
        if (mid >= 0 && gguf_get_arr_n(gguf_, mid) >= 3) {
            const float* m = (const float*) gguf_get_arr_data(gguf_, mid);
            for (int i = 0; i < 3; ++i) img_mean_[i] = m[i];
        }
        const int64_t sid = gguf_find_key(gguf_, "clip.vision.image_std");
        if (sid >= 0 && gguf_get_arr_n(gguf_, sid) >= 3) {
            const float* s = (const float*) gguf_get_arr_data(gguf_, sid);
            for (int i = 0; i < 3; ++i) img_std_[i] = s[i];
        }
    }

    ggml_init_params ip = {ggml_tensor_overhead() * (size_t) (n_layer_ * 18 + 64), nullptr, true};
    wctx_ = ggml_init(ip);
    auto P = [&](const std::string& name, bool req = true) -> ggml_tensor* {
        ggml_tensor* t = ggml_get_tensor(meta_, name.c_str());
        if (!t) {
            if (req) return nullptr;
            return nullptr;
        }
        ggml_tensor* d = ggml_dup_tensor(wctx_, t);
        ggml_set_name(d, name.c_str());
        return d;
    };

    patch_w0_ = P("v.patch_embd.weight");
    patch_w1_ = P("v.patch_embd.weight.1", false);
    pos_embd_ = P("v.position_embd.weight");
    pre_ln_w_ = P("v.pre_ln.weight", false);
    pre_ln_b_ = P("v.pre_ln.bias", false);
    post_ln_w_ = P("v.post_ln.weight", false);
    post_ln_b_ = P("v.post_ln.bias", false);
    mm0_w_ = P("mm.0.weight");
    mm1_w_ = P("mm.1.weight");
    mm2_w_ = P("mm.2.weight");
    if (!patch_w0_ || !pos_embd_ || !mm0_w_ || !mm1_w_ || !mm2_w_)
        return "mmproj missing required patch/pos/mm tensors";

    layers_.resize(n_layer_);
    for (int il = 0; il < n_layer_; ++il) {
        Layer& l = layers_[il];
        auto B = [&](const char* suf, bool req = true) {
            return P("v.blk." + std::to_string(il) + "." + suf, req);
        };
        l.ln1_w = B("ln1.weight");
        l.ln1_b = B("ln1.bias", false);
        l.wq_w = B("attn_q.weight");
        l.wq_b = B("attn_q.bias", false);
        l.wk_w = B("attn_k.weight");
        l.wk_b = B("attn_k.bias", false);
        l.wv_w = B("attn_v.weight");
        l.wv_b = B("attn_v.bias", false);
        l.wo_w = B("attn_out.weight");
        l.wo_b = B("attn_out.bias", false);
        l.ln2_w = B("ln2.weight");
        l.ln2_b = B("ln2.bias", false);
        l.up_w = B("ffn_up.weight");
        l.up_b = B("ffn_up.bias", false);
        l.down_w = B("ffn_down.weight");
        l.down_b = B("ffn_down.bias", false);
        if (!l.ln1_w || !l.wq_w || !l.wk_w || !l.wv_w || !l.wo_w || !l.ln2_w || !l.up_w || !l.down_w)
            return "mmproj missing weights at v.blk." + std::to_string(il);
    }

    wbuf_ = ggml_backend_alloc_ctx_tensors(wctx_, dev_);
    if (!wbuf_) return "cannot allocate mmproj weights on backend";
    ggml_backend_buffer_set_usage(wbuf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return "cannot open " + path;
    const size_t data_off = gguf_get_data_offset(gguf_);
    std::vector<uint8_t> stage(32u << 20);
    size_t total = 0;
    for (ggml_tensor* t = ggml_get_first_tensor(wctx_); t; t = ggml_get_next_tensor(wctx_, t)) {
        const int64_t tid = gguf_find_tensor(gguf_, ggml_get_name(t));
        const size_t off = data_off + gguf_get_tensor_offset(gguf_, tid);
        const size_t nb = ggml_nbytes(t);
        if (stage.size() < nb) stage.resize(nb);
        if (::pread(fd, stage.data(), nb, (off_t) off) != (ssize_t) nb) {
            ::close(fd);
            return "short read of mmproj tensor " + std::string(ggml_get_name(t));
        }
        ggml_backend_tensor_set(t, stage.data(), 0, nb);
        total += nb;
    }
    ::close(fd);
    loaded_ = true;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "glimmer-vision: %d layers, embd %d, proj %d, patch %d, merge %d; %.2f GiB on %s in %.1f ms\n",
                 n_layer_, n_embd_, proj_dim_, patch_size_, merge_size_, total / 1073741824.0,
                 ggml_backend_name(dev_), ms);
    return "";
}

int VisionEncoder::encode_rgb(const uint8_t* rgb, int w, int h, std::vector<float>& out, std::string& err) {
    if (!loaded_) { err = "vision encoder not loaded"; return -1; }
    const int mult = patch_size_ * merge_size_;
    if (w <= 0 || h <= 0 || (w % mult) != 0 || (h % mult) != 0) {
        err = "image size " + std::to_string(w) + "x" + std::to_string(h) +
              " must be a positive multiple of " + std::to_string(mult);
        return -1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int grid_w = w / patch_size_;
    const int grid_h = h / patch_size_;
    const int n_tok = grid_w * grid_h;
    const int ds = merge_size_;
    const int n_out = (grid_w / ds) * (grid_h / ds);
    const int pgrid = (int) std::round(std::sqrt((double) pos_embd_->ne[1]));

    // ---- Prepare sparse window grouping, 2D RoPE positions, block-diagonal window mask, pixel-shuffle perm
    const int nwin_h = (grid_h + pgrid - 1) / pgrid;
    const int nwin_w = (grid_w + pgrid - 1) / pgrid;
    std::vector<int32_t> sp_perm;
    sp_perm.reserve(n_tok);
    std::vector<int> sp_slens;
    for (int wy = 0; wy < nwin_h; ++wy) {
        for (int wx = 0; wx < nwin_w; ++wx) {
            int cnt = 0;
            for (int hh = 0; hh < pgrid; ++hh) {
                for (int ww = 0; ww < pgrid; ++ww) {
                    const int gy = wy * pgrid + hh;
                    const int gx = wx * pgrid + ww;
                    if (gy < grid_h && gx < grid_w) {
                        sp_perm.push_back(gy * grid_w + gx);
                        ++cnt;
                    }
                }
            }
            if (cnt > 0) sp_slens.push_back(cnt);
        }
    }
    std::vector<int32_t> rpos_w(n_tok), rpos_h(n_tok), inv_perm(n_tok);
    for (int i = 0; i < n_tok; ++i) {
        const int orig = sp_perm[i];
        rpos_w[i] = (orig % grid_w) + 1;
        rpos_h[i] = (orig / grid_w) + 1;
        inv_perm[orig] = i;
    }
    std::vector<ggml_fp16_t> sp_mask((size_t) n_tok * n_tok, ggml_fp32_to_fp16(-INFINITY));
    const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
    {
        int off = 0;
        for (int s : sp_slens) {
            for (int a = 0; a < s; ++a)
                for (int b = 0; b < s; ++b)
                    sp_mask[(size_t) (off + a) * n_tok + (off + b)] = f16_zero;
            off += s;
        }
    }
    std::vector<int32_t> ds_perm;
    ds_perm.reserve(n_tok);
    for (int oy = 0; oy < grid_h / ds; ++oy)
        for (int ox = 0; ox < grid_w / ds; ++ox)
            for (int ry = 0; ry < ds; ++ry)
                for (int rx = 0; rx < ds; ++rx)
                    ds_perm.push_back((oy * ds + ry) * grid_w + (ox * ds + rx));

    // Planar RGB float [w, h, 3] normalized with mean/std
    std::vector<float> img_f32((size_t) w * h * 3);
    const size_t plane = (size_t) w * h;
    for (size_t i = 0; i < plane; ++i) {
        img_f32[0 * plane + i] = (rgb[3 * i + 0] / 255.0f - img_mean_[0]) / img_std_[0];
        img_f32[1 * plane + i] = (rgb[3 * i + 1] / 255.0f - img_mean_[1]) / img_std_[1];
        img_f32[2 * plane + i] = (rgb[3 * i + 2] / 255.0f - img_mean_[2]) / img_std_[2];
    }

    // ---- Build ggml graph
    const size_t max_nodes = (size_t) n_layer_ * 64 + 512;
    ggml_init_params gip = {
        ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false),
        nullptr, true
    };
    ggml_context* c = ggml_init(gip);
    ggml_cgraph* gf = ggml_new_graph_custom(c, max_nodes, false);

    ggml_tensor* inp_raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, w, h, 3);
    ggml_tensor* t_pos_w = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok);
    ggml_tensor* t_pos_h = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok);
    ggml_tensor* t_sp_perm = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok);
    ggml_tensor* t_inv_perm = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok);
    ggml_tensor* t_ds_perm = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok);
    ggml_tensor* t_sp_mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_tok, n_tok);
    for (ggml_tensor* t : {inp_raw, t_pos_w, t_pos_h, t_sp_perm, t_inv_perm, t_ds_perm, t_sp_mask})
        ggml_set_input(t);

    // Patchify (temporal merge of patch_w0 + patch_w1 for still image)
    ggml_tensor* x = ggml_conv_2d(c, patch_w0_, inp_raw, patch_size_, patch_size_, 0, 0, 1, 1);
    if (patch_w1_) {
        ggml_tensor* x1 = ggml_conv_2d(c, patch_w1_, inp_raw, patch_size_, patch_size_, 0, 0, 1, 1);
        x = ggml_add(c, x, x1);
    }
    x = ggml_reshape_2d(c, x, n_tok, n_embd_);
    x = ggml_cont(c, ggml_transpose(c, x));  // [n_embd, n_tok]

    // Bilinear-resized learned positional embedding
    // mmproj-Muse-Glimmer-1.5 has projector_type "muse-glimmer": swap_pos_wh = true
    ggml_tensor* pe = ggml_reshape_3d(c, pos_embd_, n_embd_, pgrid, pgrid);
    pe = ggml_permute(c, pe, 2, 0, 1, 3);  // [pgrid, pgrid, n_embd]
    pe = ggml_interpolate(c, pe, grid_h, grid_w, n_embd_, 1, GGML_SCALE_MODE_BILINEAR);
    pe = ggml_permute(c, pe, 1, 2, 0, 3);  // [n_embd, grid_h, grid_w]
    pe = ggml_cont_2d(c, pe, n_embd_, n_tok);
    x = ggml_add(c, x, pe);

    // Sparse window grouping
    x = ggml_get_rows(c, x, t_sp_perm);

    // Pre-LN
    if (pre_ln_w_) x = layer_norm(c, x, pre_ln_w_, pre_ln_b_, eps_);

    const float kq_scale = 1.0f / std::sqrt((float) head_dim_);
    for (int il = 0; il < n_layer_; ++il) {
        const Layer& l = layers_[il];
        ggml_tensor* inp = x;
        ggml_tensor* cur = layer_norm(c, inp, l.ln1_w, l.ln1_b, eps_);

        ggml_tensor* q = ggml_reshape_3d(c, linear(c, l.wq_w, l.wq_b, cur), head_dim_, n_head_, n_tok);
        ggml_tensor* k = ggml_reshape_3d(c, linear(c, l.wk_w, l.wk_b, cur), head_dim_, n_head_, n_tok);
        ggml_tensor* v = ggml_reshape_3d(c, linear(c, l.wv_w, l.wv_b, cur), head_dim_, n_head_, n_tok);

        q = rope_2d(c, q, t_pos_w, t_pos_h, rope_theta_);
        k = rope_2d(c, k, t_pos_w, t_pos_h, rope_theta_);

        q = ggml_permute(c, q, 0, 2, 1, 3);  // [D, n_tok, H]
        k = ggml_permute(c, k, 0, 2, 1, 3);
        v = ggml_permute(c, v, 0, 2, 1, 3);

        const bool is_global = (il == n_layer_ - 1) || ((il + 1) % sparse_factor_ == 0);
        ggml_tensor* attn = ggml_flash_attn_ext(c, q, k, v, is_global ? nullptr : t_sp_mask, kq_scale, 0.0f, 0.0f);
        attn = ggml_reshape_2d(c, attn, n_embd_, n_tok);
        attn = linear(c, l.wo_w, l.wo_b, attn);

        ggml_tensor* ffn_in = ggml_add(c, attn, inp);
        cur = layer_norm(c, ffn_in, l.ln2_w, l.ln2_b, eps_);
        cur = ggml_gelu_erf(c, linear(c, l.up_w, l.up_b, cur));
        cur = linear(c, l.down_w, l.down_b, cur);
        x = ggml_add(c, cur, ffn_in);
    }

    if (post_ln_w_) x = layer_norm(c, x, post_ln_w_, post_ln_b_, eps_);
    x = ggml_get_rows(c, x, t_inv_perm);

    // 2x2 pixel-shuffle downsample: gather spatial neighbors -> [n_embd * 4, n_out]
    x = ggml_get_rows(c, x, t_ds_perm);
    x = ggml_reshape_3d(c, x, n_embd_, ds * ds, n_out);
    x = ggml_cont(c, ggml_permute(c, x, 1, 0, 2, 3));
    x = ggml_reshape_2d(c, x, (int64_t) n_embd_ * ds * ds, n_out);

    // 3-layer GELU-erf adapter MLP -> [proj_dim, n_out]
    x = ggml_gelu_erf(c, ggml_mul_mat(c, mm0_w_, x));
    x = ggml_gelu_erf(c, ggml_mul_mat(c, mm1_w_, x));
    x = ggml_mul_mat(c, mm2_w_, x);
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);

    std::vector<ggml_backend_t> bks;
    bks.push_back(dev_);
    if (dev_ != cpu_) bks.push_back(cpu_);
    ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), max_nodes, false, false);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        ggml_backend_sched_free(sched);
        ggml_free(c);
        err = "cannot allocate vision graph";
        return -1;
    }

    ggml_backend_tensor_set(inp_raw, img_f32.data(), 0, img_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_pos_w, rpos_w.data(), 0, rpos_w.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_pos_h, rpos_h.data(), 0, rpos_h.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_sp_perm, sp_perm.data(), 0, sp_perm.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_inv_perm, inv_perm.data(), 0, inv_perm.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_ds_perm, ds_perm.data(), 0, ds_perm.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_sp_mask, sp_mask.data(), 0, sp_mask.size() * sizeof(ggml_fp16_t));

    const ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_backend_sched_free(sched);
        ggml_free(c);
        err = "vision graph compute failed";
        return -1;
    }

    const size_t base = out.size();
    out.resize(base + (size_t) n_out * proj_dim_);
    ggml_backend_tensor_get(x, out.data() + base, 0, (size_t) n_out * proj_dim_ * sizeof(float));

    ggml_backend_sched_free(sched);
    ggml_free(c);

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "glimmer-vision: encoded %dx%d -> %d tokens in %.1f ms\n", w, h, n_out, ms);
    return n_out;
}

}  // namespace almond::glimmer
