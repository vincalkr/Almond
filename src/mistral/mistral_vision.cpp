#include "mistral_vision.hpp"

#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace almond::mistral {

namespace {

uint32_t g_u32(gguf_context* g, const char* k1, const char* k2, uint32_t def) {
    int64_t id = gguf_find_key(g, k1);
    if (id < 0 && k2) id = gguf_find_key(g, k2);
    return id >= 0 ? gguf_get_val_u32(g, id) : def;
}

float g_f32(gguf_context* g, const char* k1, const char* k2, float def) {
    int64_t id = gguf_find_key(g, k1);
    if (id < 0 && k2) id = gguf_find_key(g, k2);
    return id >= 0 ? gguf_get_val_f32(g, id) : def;
}

int32_t round_half_even(double x) {
    const double f = std::floor(x);
    const double d = x - f;
    if (d > 0.5) return (int32_t) (f + 1.0);
    if (d < 0.5) return (int32_t) f;
    const int64_t fi = (int64_t) f;
    return (int32_t) ((fi & 1) ? fi + 1 : fi);
}

struct AreaTap { int32_t idx; float wt; };
struct AreaAxis {
    std::vector<int32_t> off;
    std::vector<AreaTap> taps;
};

AreaAxis build_area_axis(int32_t src_n, int32_t dst_n) {
    AreaAxis ax;
    ax.off.resize((size_t) dst_n + 1);
    const double scale = (double) src_n / (double) dst_n;
    const double inv_scale = (double) dst_n / (double) src_n;
    if (src_n >= dst_n) {
        for (int32_t d = 0; d < dst_n; ++d) {
            ax.off[(size_t) d] = (int32_t) ax.taps.size();
            const double s0 = (double) d * scale;
            const double s1 = std::min((double) src_n, (double) (d + 1) * scale);
            const int32_t i0 = std::max<int32_t>(0, (int32_t) std::floor(s0));
            const int32_t i1 = std::min<int32_t>(src_n, (int32_t) std::ceil(s1));
            const double inv_span = 1.0 / std::max(1e-12, s1 - s0);
            for (int32_t s = i0; s < i1; ++s) {
                const double lo = std::max(s0, (double) s);
                const double hi = std::min(s1, (double) (s + 1));
                const double w = hi - lo;
                if (w > 1e-12) ax.taps.push_back({s, (float) (w * inv_span)});
            }
        }
    } else {
        for (int32_t d = 0; d < dst_n; ++d) {
            ax.off[(size_t) d] = (int32_t) ax.taps.size();
            int32_t sx = (int32_t) std::floor((double) d * scale);
            double fx = (double) (d + 1) - (double) (sx + 1) * inv_scale;
            fx = fx <= 0.0 ? 0.0 : fx - std::floor(fx);
            if (sx < 0) { sx = 0; fx = 0.0; }
            if (sx >= src_n - 1) { sx = src_n - 1; fx = 0.0; }
            if (fx <= 0.0) {
                ax.taps.push_back({sx, 1.0f});
            } else {
                ax.taps.push_back({sx, (float) (1.0 - fx)});
                ax.taps.push_back({sx + 1, (float) fx});
            }
        }
    }
    ax.off[(size_t) dst_n] = (int32_t) ax.taps.size();
    return ax;
}

std::vector<float> resize_area_f32(const uint8_t* rgb, int sw, int sh, int dw, int dh) {
    std::vector<float> out((size_t) dh * dw * 3u, 0.0f);
    if (sw == dw && sh == dh) {
        for (size_t i = 0; i < out.size(); ++i) out[i] = (float) rgb[i];
        return out;
    }
    const AreaAxis ax_x = build_area_axis(sw, dw);
    const AreaAxis ax_y = build_area_axis(sh, dh);
    std::vector<float> tmp((size_t) sh * dw * 3u, 0.0f);
    for (int sy = 0; sy < sh; ++sy) {
        const uint8_t* srow = rgb + (size_t) sy * sw * 3u;
        float* trow = tmp.data() + (size_t) sy * dw * 3u;
        for (int dx = 0; dx < dw; ++dx) {
            float r = 0, g = 0, b = 0;
            for (int ti = ax_x.off[dx]; ti < ax_x.off[dx + 1]; ++ti) {
                const auto& tp = ax_x.taps[ti];
                const uint8_t* px = srow + (size_t) tp.idx * 3u;
                r += tp.wt * (float) px[0];
                g += tp.wt * (float) px[1];
                b += tp.wt * (float) px[2];
            }
            trow[dx * 3 + 0] = r;
            trow[dx * 3 + 1] = g;
            trow[dx * 3 + 2] = b;
        }
    }
    for (int dy = 0; dy < dh; ++dy) {
        float* drow = out.data() + (size_t) dy * dw * 3u;
        for (int ti = ax_y.off[dy]; ti < ax_y.off[dy + 1]; ++ti) {
            const auto& tp = ax_y.taps[ti];
            const float* trow = tmp.data() + (size_t) tp.idx * dw * 3u;
            for (size_t k = 0; k < (size_t) dw * 3u; ++k) drow[k] += tp.wt * trow[k];
        }
    }
    return out;
}

template <class T>
T read_le(const uint8_t* p) {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

ggml_tensor* rms(ggml_context* c, ggml_tensor* x, ggml_tensor* w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

// Pixtral 2D interleaved RoPE: first hd/2 dims use row with even freqs[2k], second hd/2 dims use col with odd freqs[2k+1]
ggml_tensor* pixtral_rope_2d(ggml_context* c, ggml_tensor* x, ggml_tensor* pos_h, ggml_tensor* pos_w, float theta) {
    const int64_t D = x->ne[0], H = x->ne[1], T = x->ne[2];
    const int64_t half = D / 2;
    const size_t es = ggml_element_size(x);
    ggml_tensor* lo = ggml_cont(c, ggml_view_3d(c, x, half, H, T, x->nb[1], x->nb[2], 0));
    ggml_tensor* hi = ggml_cont(c, ggml_view_3d(c, x, half, H, T, x->nb[1], x->nb[2], (size_t) half * es));
    const float odd_scale = std::pow(theta, -2.0f / (float) D);
    lo = ggml_rope_ext(c, lo, pos_h, nullptr, (int) half, 0, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    hi = ggml_rope_ext(c, hi, pos_w, nullptr, (int) half, 0, 0, theta, odd_scale, 0.0f, 1.0f, 0.0f, 0.0f);
    return ggml_concat(c, lo, hi, 0);
}

}  // namespace

VisionEncoder::~VisionEncoder() {
    if (wbuf_) ggml_backend_buffer_free(wbuf_);
    if (wctx_) ggml_free(wctx_);
    if (meta_) ggml_free(meta_);
    if (gguf_) gguf_free(gguf_);
    if (cpu_) ggml_backend_free(cpu_);
}

std::string VisionEncoder::load(const std::string& path, int n_threads) {
    const auto t0 = std::chrono::steady_clock::now();
    n_threads_ = std::max(1, n_threads);
    gguf_init_params gp = {true, &meta_};
    gguf_ = gguf_init_from_file(path.c_str(), gp);
    if (!gguf_) return "cannot open mmproj " + path;

    n_layer_ = (int) g_u32(gguf_, "clip.vision.block_count", "nemochonk.vision_encoder.num_hidden_layers", 24);
    n_embd_ = (int) g_u32(gguf_, "clip.vision.embedding_length", "nemochonk.vision_encoder.hidden_size", 1024);
    n_ff_ = (int) g_u32(gguf_, "clip.vision.feed_forward_length", "nemochonk.vision_encoder.intermediate_size", 4096);
    n_head_ = (int) g_u32(gguf_, "clip.vision.attention.head_count", "nemochonk.vision_encoder.num_attention_heads", 16);
    if (n_layer_ <= 0 || n_embd_ <= 0 || n_head_ <= 0 || (n_embd_ % n_head_) != 0)
        return "invalid mmproj layer/embedding/head metadata";
    head_dim_ = n_embd_ / n_head_;
    patch_size_ = (int) g_u32(gguf_, "clip.vision.patch_size", "nemochonk.vision_encoder.patch_size", 14);
    merge_size_ = (int) g_u32(gguf_, "clip.vision.spatial_merge_size", "nemochonk.vision_encoder.spatial_merge_size", 2);
    max_image_size_ = (int) g_u32(gguf_, "nemochonk.vision_encoder.max_image_size", "clip.vision.image_size", 1540);
    if (patch_size_ <= 0 || merge_size_ <= 0 || max_image_size_ <= 0)
        return "invalid mmproj patch/merge/image_size metadata";
    n_out_ = (int) g_u32(gguf_, "clip.vision.projection_dim", nullptr, 3072);
    eps_ = g_f32(gguf_, "clip.vision.attention.layer_norm_epsilon", nullptr, 1e-5f);
    rope_theta_ = g_f32(gguf_, "clip.vision.rope.freq_base", "nemochonk.vision_encoder.rope_theta", 10000.0f);
    {
        const int64_t mid = gguf_find_key(gguf_, "clip.vision.image_mean");
        if (mid >= 0 && gguf_get_arr_n(gguf_, mid) >= 3) {
            const float* a = (const float*) gguf_get_arr_data(gguf_, mid);
            for (int i = 0; i < 3; ++i) mean_[i] = a[i];
        }
        const int64_t sid = gguf_find_key(gguf_, "clip.vision.image_std");
        if (sid >= 0 && gguf_get_arr_n(gguf_, sid) >= 3) {
            const float* a = (const float*) gguf_get_arr_data(gguf_, sid);
            for (int i = 0; i < 3; ++i) std_[i] = a[i];
        }
        const int64_t gid = gguf_find_key(gguf_, "nemochonk.vision_encoder.projector_gelu_tanh_approximate");
        if (gid >= 0) gelu_tanh_ = gguf_get_val_bool(gguf_, gid);
    }

    ggml_init_params ip = {ggml_tensor_overhead() * (size_t) (n_layer_ * 12 + 32), nullptr, true};
    wctx_ = ggml_init(ip);
    auto P2 = [&](const std::string& a, const std::string& b, bool req = true) -> ggml_tensor* {
        (void) req;
        ggml_tensor* t = ggml_get_tensor(meta_, a.c_str());
        if (!t && !b.empty()) t = ggml_get_tensor(meta_, b.c_str());
        if (!t) return nullptr;
        ggml_tensor* d = (ggml_n_dims(t) == 1 && (t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F16))
                             ? ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, t->ne[0])
                             : ggml_dup_tensor(wctx_, t);
        ggml_set_name(d, t->name);
        return d;
    };

    patch_w_ = P2("v.patch_embd.weight", "vision.patch_conv.weight");
    pre_ln_ = P2("v.pre_ln.weight", "vision.ln_pre.weight");
    pre_proj_norm_ = P2("mm.input_norm.weight", "vision.pre_proj_norm.weight", false);
    patch_merger_ = P2("mm.patch_merger.weight", "vision.patch_merger.weight", false);
    mm1_w_ = P2("mm.1.weight", "vision.adapter.0.weight");
    mm1_b_ = P2("mm.1.bias", "vision.adapter.0.bias", false);
    mm2_w_ = P2("mm.2.weight", "vision.adapter.2.weight");
    mm2_b_ = P2("mm.2.bias", "vision.adapter.2.bias", false);
    if (!patch_w_ || !pre_ln_ || !mm1_w_ || !mm2_w_) return "mmproj missing required patch/ln/adapter tensors";

    layers_.resize(n_layer_);
    for (int il = 0; il < n_layer_; ++il) {
        Layer& l = layers_[il];
        const std::string v = "v.blk." + std::to_string(il) + ".";
        const std::string alt = "vision.blk." + std::to_string(il) + ".";
        l.ln1 = P2(v + "ln1.weight", alt + "attn_norm.weight");
        l.wq = P2(v + "attn_q.weight", alt + "attn_q.weight");
        l.wk = P2(v + "attn_k.weight", alt + "attn_k.weight");
        l.wv = P2(v + "attn_v.weight", alt + "attn_v.weight");
        l.wo = P2(v + "attn_out.weight", alt + "attn_output.weight");
        l.ln2 = P2(v + "ln2.weight", alt + "ffn_norm.weight");
        l.w1 = P2(v + "ffn_gate.weight", alt + "ffn_gate.weight");
        l.w2 = P2(v + "ffn_down.weight", alt + "ffn_down.weight");
        l.w3 = P2(v + "ffn_up.weight", alt + "ffn_up.weight");
        if (!l.ln1 || !l.wq || !l.wk || !l.wv || !l.wo || !l.ln2 || !l.w1 || !l.w2 || !l.w3)
            return "mmproj missing layer weights at blk " + std::to_string(il);
    }

    cpu_ = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu_, n_threads_);
    wbuf_ = ggml_backend_alloc_ctx_tensors(wctx_, cpu_);
    if (!wbuf_) return "cannot allocate mmproj CPU buffer";

    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return "cannot open " + path;
    const size_t data_off = gguf_get_data_offset(gguf_);
    size_t total = 0;
    for (ggml_tensor* t = ggml_get_first_tensor(wctx_); t; t = ggml_get_next_tensor(wctx_, t)) {
        const char* tname = ggml_get_name(t);
        const ggml_tensor* mt = ggml_get_tensor(meta_, tname);
        const int64_t tid = gguf_find_tensor(gguf_, tname);
        const size_t off = data_off + gguf_get_tensor_offset(gguf_, tid);
        const size_t src_nb = ggml_nbytes(mt);
        if (mt->type != t->type && t->type == GGML_TYPE_F32) {
            std::vector<uint16_t> raw(src_nb / 2);
            if (::pread(fd, raw.data(), src_nb, (off_t) off) != (ssize_t) src_nb) {
                ::close(fd);
                return "short read of mmproj tensor " + std::string(tname);
            }
            float* dst = (float*) t->data;
            for (size_t i = 0; i < raw.size(); ++i) {
                if (mt->type == GGML_TYPE_BF16) {
                    const uint32_t bits = (uint32_t) raw[i] << 16;
                    std::memcpy(&dst[i], &bits, 4);
                } else {
                    dst[i] = ggml_fp16_to_fp32(raw[i]);
                }
            }
            total += src_nb;
        } else {
            const size_t nb = ggml_nbytes(t);
            if (::pread(fd, t->data, nb, (off_t) off) != (ssize_t) nb) {
                ::close(fd);
                return "short read of mmproj tensor " + std::string(tname);
            }
            total += nb;
        }
    }
    ::close(fd);
    loaded_ = true;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "mistral-vision: Pixtral %dL embd %d -> %d (patch %d, merge %d); %.2f GiB on CPU (%dT) in %.1f ms\n",
                 n_layer_, n_embd_, n_out_, patch_size_, merge_size_, total / 1073741824.0, n_threads_, ms);
    return "";
}

bool VisionEncoder::parse_mmi1(const std::string& path, std::vector<Mmi1Picture>& out, std::string& err) {
    out.clear();
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { err = "cannot open MMI1 file " + path; return false; }
    std::fseek(fp, 0, SEEK_END);
    const long sz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (sz < 8 || sz > (256L << 20)) { std::fclose(fp); err = "invalid MMI1 file size"; return false; }
    std::vector<uint8_t> buf((size_t) sz);
    if (std::fread(buf.data(), 1, buf.size(), fp) != buf.size()) { std::fclose(fp); err = "short read MMI1"; return false; }
    std::fclose(fp);

    if (std::memcmp(buf.data(), "MMI1", 4) != 0) { err = "bad MMI1 magic"; return false; }
    const int32_t count = read_le<int32_t>(buf.data() + 4);
    if (count < 0 || count > 64) { err = "bad MMI1 picture count"; return false; }
    size_t off = 8;
    for (int i = 0; i < count; ++i) {
        if (off + 16 > buf.size()) { err = "truncated MMI1 picture header"; return false; }
        Mmi1Picture pic;
        pic.start = read_le<int64_t>(buf.data() + off);
        pic.width = read_le<int32_t>(buf.data() + off + 8);
        pic.height = read_le<int32_t>(buf.data() + off + 12);
        off += 16;
        if (pic.start < 0 || pic.width <= 0 || pic.height <= 0 || pic.width > 16384 || pic.height > 16384) {
            err = "invalid MMI1 start/dimensions";
            return false;
        }
        const size_t px = (size_t) pic.width * pic.height * 3u;
        if (off + px > buf.size()) { err = "truncated MMI1 pixel payload"; return false; }
        pic.rgb.assign(buf.data() + off, buf.data() + off + px);
        off += px;
        out.push_back(std::move(pic));
    }
    return true;
}

bool VisionEncoder::encode(const Mmi1Picture& pic, VisionEncoded& out, std::string& err) {
    if (!loaded_) { err = "vision encoder not loaded"; return false; }
    const auto t0 = std::chrono::steady_clock::now();

    // Target size matching Pixtral / Mistral v15 processor
    const int factor = patch_size_ * merge_size_;
    int w = pic.width, h = pic.height;
    const double ratio = std::max((double) h / max_image_size_, (double) w / max_image_size_);
    if (ratio > 1.0) {
        w = std::max(1, round_half_even((double) w / ratio));
        h = std::max(1, round_half_even((double) h / ratio));
    }
    const int nx = (w - 1) / factor + 1;
    const int ny = (h - 1) / factor + 1;
    const int dst_w = nx * factor;
    const int dst_h = ny * factor;

    // Exact INTER_AREA float32 resize -> normalize to CHW [dst_w, dst_h, 3]
    const std::vector<float> resized = resize_area_f32(pic.rgb.data(), pic.width, pic.height, dst_w, dst_h);
    const size_t plane = (size_t) dst_w * dst_h;
    std::vector<float> chw(plane * 3u);
    for (size_t i = 0; i < plane; ++i) {
        chw[0 * plane + i] = (resized[3 * i + 0] / 255.0f - mean_[0]) / std_[0];
        chw[1 * plane + i] = (resized[3 * i + 1] / 255.0f - mean_[1]) / std_[1];
        chw[2 * plane + i] = (resized[3 * i + 2] / 255.0f - mean_[2]) / std_[2];
    }

    const int pw = dst_w / patch_size_;
    const int ph = dst_h / patch_size_;
    const int N = ph * pw;
    const int N_m = ny * nx;
    const int m2 = merge_size_ * merge_size_;

    std::vector<int32_t> pos_h(N), pos_w(N);
    for (int pr = 0; pr < ph; ++pr)
        for (int pc = 0; pc < pw; ++pc) {
            pos_h[pr * pw + pc] = pr;
            pos_w[pr * pw + pc] = pc;
        }

    // Gather indices for 2x2 patch merger: for merged cell (rm, cm), spatial offsets (dr, dc)
    std::vector<int32_t> merge_idx((size_t) N_m * m2);
    for (int rm = 0; rm < ny; ++rm)
        for (int cm = 0; cm < nx; ++cm)
            for (int dr = 0; dr < merge_size_; ++dr)
                for (int dc = 0; dc < merge_size_; ++dc)
                    merge_idx[(rm * nx + cm) * m2 + dr * merge_size_ + dc] =
                        (rm * merge_size_ + dr) * pw + (cm * merge_size_ + dc);

    const size_t max_nodes = (size_t) n_layer_ * 64 + 256;
    ggml_init_params gip = {
        ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false),
        nullptr, true
    };
    ggml_context* c = ggml_init(gip);
    ggml_cgraph* gf = ggml_new_graph_custom(c, max_nodes, false);

    ggml_tensor* inp_raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, dst_w, dst_h, 3);
    ggml_tensor* t_ph = ggml_new_tensor_1d(c, GGML_TYPE_I32, N);
    ggml_tensor* t_pw = ggml_new_tensor_1d(c, GGML_TYPE_I32, N);
    ggml_tensor* t_midx = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t) N_m * m2);
    for (ggml_tensor* t : {inp_raw, t_ph, t_pw, t_midx}) ggml_set_input(t);

    // Patch conv2d: patch_w_ is [ps, ps, 3, n_embd] (GGUF CLIP conv2d layout) or [3*ps*ps, n_embd]
    ggml_tensor* x = nullptr;
    if (ggml_n_dims(patch_w_) == 4) {
        x = ggml_conv_2d(c, patch_w_, inp_raw, patch_size_, patch_size_, 0, 0, 1, 1);
        x = ggml_reshape_2d(c, x, N, n_embd_);
        x = ggml_cont(c, ggml_transpose(c, x));  // [n_embd, N]
    } else {
        // Fallback: [3*ps*ps, n_embd] matmul after im2col
        ggml_tensor* p4 = ggml_reshape_4d(c, patch_w_, patch_size_, patch_size_, 3, n_embd_);
        x = ggml_conv_2d(c, p4, inp_raw, patch_size_, patch_size_, 0, 0, 1, 1);
        x = ggml_reshape_2d(c, x, N, n_embd_);
        x = ggml_cont(c, ggml_transpose(c, x));
    }
    x = rms(c, x, pre_ln_, eps_);

    const float attn_scale = 1.0f / std::sqrt((float) head_dim_);
    for (int il = 0; il < n_layer_; ++il) {
        const Layer& l = layers_[il];
        ggml_tensor* cur = rms(c, x, l.ln1, eps_);
        ggml_tensor* q = ggml_reshape_3d(c, ggml_mul_mat(c, l.wq, cur), head_dim_, n_head_, N);
        ggml_tensor* k = ggml_reshape_3d(c, ggml_mul_mat(c, l.wk, cur), head_dim_, n_head_, N);
        ggml_tensor* v = ggml_reshape_3d(c, ggml_mul_mat(c, l.wv, cur), head_dim_, n_head_, N);
        q = pixtral_rope_2d(c, q, t_ph, t_pw, rope_theta_);
        k = pixtral_rope_2d(c, k, t_ph, t_pw, rope_theta_);

        q = ggml_permute(c, q, 0, 2, 1, 3);
        k = ggml_permute(c, k, 0, 2, 1, 3);
        v = ggml_permute(c, v, 0, 2, 1, 3);
        ggml_tensor* attn = ggml_flash_attn_ext(c, q, k, v, nullptr, attn_scale, 0.0f, 0.0f);
        attn = ggml_mul_mat(c, l.wo, ggml_reshape_2d(c, attn, n_embd_, N));
        x = ggml_add(c, attn, x);

        cur = rms(c, x, l.ln2, eps_);
        cur = ggml_mul_mat(c, l.w2, ggml_swiglu_split(c, ggml_mul_mat(c, l.w1, cur), ggml_mul_mat(c, l.w3, cur)));
        x = ggml_add(c, cur, x);
    }

    if (pre_proj_norm_) x = rms(c, x, pre_proj_norm_, eps_);

    // 2x2 patch merger: channel-major [m2, n_embd, N_m] -> [n_embd * m2, N_m] -> [n_embd, N_m]
    if (merge_size_ > 1 && patch_merger_) {
        x = ggml_get_rows(c, x, t_midx);                        // [n_embd, N_m * m2]
        x = ggml_reshape_3d(c, x, n_embd_, m2, N_m);            // [d, s, o]
        x = ggml_cont(c, ggml_permute(c, x, 1, 0, 2, 3));       // [s, d, o] -> channel-outer (d * m2 + s)
        x = ggml_reshape_2d(c, x, (int64_t) n_embd_ * m2, N_m);
        x = ggml_mul_mat(c, patch_merger_, x);                  // [n_embd, N_m]
    }

    // 2-layer GELU adapter -> [n_out, N_m]
    x = ggml_mul_mat(c, mm1_w_, x);
    if (mm1_b_) x = ggml_add(c, x, mm1_b_);
    x = gelu_tanh_ ? ggml_gelu(c, x) : ggml_gelu_erf(c, x);
    x = ggml_mul_mat(c, mm2_w_, x);
    if (mm2_b_) x = ggml_add(c, x, mm2_b_);
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);

    ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu_, nullptr, 1, max_nodes, false, false);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        ggml_backend_sched_free(sched);
        ggml_free(c);
        err = "cannot allocate Pixtral CPU graph";
        return false;
    }

    std::memcpy(inp_raw->data, chw.data(), chw.size() * sizeof(float));
    std::memcpy(t_ph->data, pos_h.data(), pos_h.size() * sizeof(int32_t));
    std::memcpy(t_pw->data, pos_w.data(), pos_w.size() * sizeof(int32_t));
    std::memcpy(t_midx->data, merge_idx.data(), merge_idx.size() * sizeof(int32_t));

    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_sched_free(sched);
        ggml_free(c);
        err = "Pixtral CPU compute failed";
        return false;
    }

    out.nx = nx;
    out.ny = ny;
    out.n_embd = n_out_;
    out.embd.resize((size_t) N_m * n_out_);
    std::memcpy(out.embd.data(), x->data, out.embd.size() * sizeof(float));

    ggml_backend_sched_free(sched);
    ggml_free(c);

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "mistral-vision: encoded %dx%d -> %dx%d (%d patches -> %d tokens) in %.1f ms\n",
                 pic.width, pic.height, dst_w, dst_h, N, N_m, ms);
    return true;
}

}  // namespace almond::mistral
