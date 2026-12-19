// src/llama_bridge/almond_llama.cpp - almond-llama: Almond serve-protocol engine over latest llama.cpp
// (build-llama-latest/llama.cpp) for architectures not yet in build-hip-fused/almond-engine, notably:
//   - Muse Glimmer 1.5 (muse-glimmer + DFlash2 speculative decoding + vision via GENI/SVE1)
//   - Mistral 5 Nano / NemoChonk-95B-A7B (nemochonk + MTP speculative decoding + MoE GPU cache + vision)
//
// Speaks the exact Almond serve protocol (INFO, READY, GEN, GENI, RESUME, PP, T, DONE, SAVE, RESTORE,
// CONVCLEAR, STOP, QUIT) plus --score / --dump-logits for exact PPL and KL reference checks.
#include "llama.h"
#include "common.h"
#include "speculative.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

#ifndef ALMOND_VERSION
#define ALMOND_VERSION "llama-latest"
#endif

namespace {

struct LineQueue {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> q;
    bool closed = false;
    std::atomic<bool> stop{false};

    void run() {
        char * line = nullptr;
        size_t cap = 0;
        ssize_t n;
        while ((n = getline(&line, &cap, stdin)) >= 0) {
            std::string s(line, (size_t) n);
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
            if (s == "STOP") { stop = true; continue; }
            const bool is_quit = (s == "QUIT");
            {
                std::lock_guard<std::mutex> lk(mu);
                q.push_back(std::move(s));
            }
            cv.notify_one();
            if (is_quit) break;
        }
        std::free(line);
        std::lock_guard<std::mutex> lk(mu);
        closed = true;
        cv.notify_one();
    }

    bool pop(std::string & s) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return closed || !q.empty(); });
        if (q.empty()) return false;
        s = std::move(q.front());
        q.pop_front();
        return true;
    }
};

bool parse_ids(const std::string & s, std::vector<llama_token> & out) {
    out.clear();
    const char * p = s.c_str();
    while (*p) {
        char * e = nullptr;
        const long long v = std::strtoll(p, &e, 10);
        if (e == p) return false;
        out.push_back((llama_token) v);
        p = e;
        if (*p == ',') ++p;
        else if (*p) return false;
    }
    return !out.empty();
}

void say(const char * fmt, ...) __attribute__((format(printf, 1, 2)));
void say(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::fflush(stdout);
}

struct Sampling {
    float temp = 0.0f, top_p = 1.0f, min_p = 0.0f, rep = 1.0f, freq = 0.0f, pres = 0.0f;
    int top_k = 0, last_n = 64;
    uint64_t seed = 0;
};

llama_token sample_token(const float * logits, int64_t V, const Sampling & s,
                         const std::vector<llama_token> & hist, std::mt19937_64 & rng) {
    std::vector<float> l(logits, logits + V);
    if (s.rep != 1.0f || s.freq != 0.0f || s.pres != 0.0f) {
        std::unordered_map<llama_token, int> cnt;
        const size_t from = s.last_n > 0 && hist.size() > (size_t) s.last_n ? hist.size() - (size_t) s.last_n : 0;
        for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
        for (const auto & [t, c] : cnt) {
            if (t < 0 || t >= V) continue;
            float & x = l[(size_t) t];
            if (s.rep != 1.0f) x = x > 0 ? x / s.rep : x * s.rep;
            x -= s.freq * (float) c + s.pres;
        }
    }
    if (s.temp <= 0.0f) return (llama_token) (std::max_element(l.begin(), l.end()) - l.begin());
    std::vector<int32_t> idx((size_t) V);
    for (int64_t i = 0; i < V; ++i) idx[(size_t) i] = (int32_t) i;
    const size_t cut = std::min<size_t>(s.top_k > 0 ? (size_t) s.top_k : (size_t) V, 4096);
    std::partial_sort(idx.begin(), idx.begin() + (ptrdiff_t) cut, idx.end(),
                      [&](int32_t a, int32_t b) { return l[(size_t) a] > l[(size_t) b]; });
    const size_t k = cut;
    const float mx = l[(size_t) idx[0]];
    std::vector<double> p(k);
    for (size_t i = 0; i < k; ++i) p[i] = std::exp((double) (l[(size_t) idx[i]] - mx) / s.temp);
    size_t keep = k;
    if (s.min_p > 0.0f) {
        for (size_t i = 0; i < k; ++i) {
            if (p[i] < s.min_p * p[0]) { keep = std::max<size_t>(1, i); break; }
        }
    }
    if (s.top_p < 1.0f) {
        double acc = 0, tot = 0;
        for (size_t i = 0; i < keep; ++i) tot += p[i];
        for (size_t i = 0; i < keep; ++i) {
            acc += p[i];
            if (acc >= s.top_p * tot) { keep = i + 1; break; }
        }
    }
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng), acc = 0;
    for (size_t i = 0; i < keep; ++i) {
        acc += p[i];
        if (r <= acc) return idx[i];
    }
    return idx[0];
}

// Parse almond-vision SVE1 binary file and map image runs in `ids` to float32 embedding row pointers.
bool load_image_rows(const std::string & file, const std::vector<std::string> & ikeys,
                     int n_embd, int image_tok, const std::vector<llama_token> & ids,
                     std::vector<int64_t> & cache_keys, std::vector<float> & buf,
                     std::vector<const float *> & rows, std::string & err) {
    FILE * fp = std::fopen(file.c_str(), "rb");
    if (!fp) { err = "cannot open embeddings file " + file; return false; }
    struct Rec { int32_t n; size_t row0; uint64_t h; };
    std::vector<Rec> recs;
    buf.clear();
    for (;;) {
        int32_t hd[5];
        if (std::fread(hd, 4, 5, fp) != 5) break;
        if (std::memcmp(hd, "SVE1", 4) != 0 || hd[4] != n_embd || hd[1] <= 0) {
            std::fclose(fp);
            err = "embeddings file is not SVE1 for n_embd=" + std::to_string(n_embd) + " (got " + std::to_string(hd[4]) + ")";
            return false;
        }
        const size_t row0 = buf.size() / (size_t) n_embd;
        buf.resize(buf.size() + (size_t) hd[1] * (size_t) n_embd);
        if (std::fread(buf.data() + row0 * (size_t) n_embd, 4, (size_t) hd[1] * (size_t) n_embd, fp) != (size_t) hd[1] * (size_t) n_embd) {
            std::fclose(fp);
            err = "embeddings file truncated";
            return false;
        }
        uint64_t h = 1469598103934665603ull;
        if (recs.size() < ikeys.size()) {
            for (char ch : ikeys[recs.size()]) h = (h ^ (uint8_t) ch) * 1099511628211ull;
        } else {
            const uint8_t * b = (const uint8_t *) (buf.data() + row0 * (size_t) n_embd);
            for (size_t i = 0; i < (size_t) hd[1] * (size_t) n_embd * 4; i += 61) h = (h ^ b[i]) * 1099511628211ull;
        }
        recs.push_back({hd[1], row0, h});
    }
    std::fclose(fp);
    rows.assign(ids.size(), nullptr);
    cache_keys.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) cache_keys[i] = (int64_t) ids[i];
    size_t k = 0;
    for (size_t i = 0; i < ids.size();) {
        if (image_tok < 0 || ids[i] != image_tok) { ++i; continue; }
        size_t j = i;
        while (j < ids.size() && ids[j] == image_tok) ++j;
        if (k >= recs.size() || (size_t) recs[k].n != j - i) {
            err = "image placeholder run " + std::to_string(k + 1) + " length " + std::to_string(j - i) +
                  " does not match SVE1 record";
            return false;
        }
        for (size_t t = 0; t < j - i; ++t) {
            rows[i + t] = buf.data() + (recs[k].row0 + t) * (size_t) n_embd;
            cache_keys[i + t] = -(int64_t) (((recs[k].h ^ (t * 0x9e3779b97f4a7c15ull)) & 0x7fffffffffffffffull) | 1ull);
        }
        ++k;
        i = j;
    }
    if (k != recs.size()) {
        err = "image record count mismatch (" + std::to_string(k) + " vs " + std::to_string(recs.size()) + ")";
        return false;
    }
    return true;
}

ggml_backend_buffer_type_t resolve_buft(const std::string & name) {
    if (name == "CPU" || name == "cpu") return ggml_backend_cpu_buffer_type();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
    if (dev) return ggml_backend_dev_buffer_type(dev);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (std::string(ggml_backend_dev_name(d)) == name) return ggml_backend_dev_buffer_type(d);
    }
    return nullptr;
}

struct Engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_batch = 512;
    int n_embd = 0;
    int64_t n_vocab = 0;
    bool has_spec = false;
    common_speculative * spec = nullptr;
    llama_context * ctx_dft = nullptr;
    int n_draft = 0;
    float draft_max_temp = 0.0f;
    std::string spec_name;
    common_batch cb;
    std::vector<llama_token> hist;
    std::vector<int64_t> hist_keys;   // negative hashes for image rows, token id for text tokens
    struct Ckpt { size_t n; std::vector<uint8_t> data; };
    std::deque<Ckpt> ckpts;
    static constexpr size_t kMaxCkpt = 4;
    long long n_drafted = 0, n_accepted = 0;
    bool spec_ok = true;

    int64_t n_ctx() const { return llama_n_ctx(ctx); }

    void clear() {
        llama_memory_clear(llama_get_memory(ctx), true);
        if (ctx_dft) llama_memory_clear(llama_get_memory(ctx_dft), true);
        hist.clear();
        hist_keys.clear();
        ckpts.clear();
        spec_ok = true;
    }

    double save_ckpt() {
        const auto t0 = std::chrono::steady_clock::now();
        if (!ckpts.empty() && ckpts.back().n == hist.size()) return 0.0;
        const auto fl = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        const size_t sz = llama_state_seq_get_size_ext(ctx, 0, fl);
        if (sz == 0) return 0.0;  // pure KV-only model (no recurrent/SWA partial state needed)
        Ckpt c{hist.size(), std::vector<uint8_t>(sz)};
        if (llama_state_seq_get_data_ext(ctx, c.data.data(), c.data.size(), 0, fl) != c.data.size()) return -1.0;
        while (ckpts.size() >= kMaxCkpt) ckpts.pop_front();
        ckpts.push_back(std::move(c));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    size_t restore_prefix(size_t same, size_t limit) {
        const size_t target = std::min(same, limit);
        if (target == 0) { clear(); return 0; }
        // Try direct KV truncation first if model supports arbitrary seq_rm
        if (llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            if (llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) target, -1)) {
                if (ctx_dft) llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, (llama_pos) target, -1);
                hist.resize(target);
                hist_keys.resize(target);
                return target;
            }
        }
        while (!ckpts.empty() && ckpts.back().n > target) ckpts.pop_back();
        if (ckpts.empty() || ckpts.back().n == 0) { clear(); return 0; }
        const Ckpt & c = ckpts.back();
        const auto fl = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        if (llama_state_seq_set_data_ext(ctx, c.data.data(), c.data.size(), 0, fl) != c.data.size()) {
            clear();
            return 0;
        }
        llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) c.n, -1);
        if (ctx_dft) llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, (llama_pos) c.n, -1);
        hist.resize(c.n);
        hist_keys.resize(c.n);
        return c.n;
    }

    void cut(size_t n) {
        llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) n, -1);
        if (ctx_dft) llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, (llama_pos) n, -1);
        hist.resize(n);
        hist_keys.resize(n);
    }

    bool run_tokens(const llama_token * ids, int n, bool all_logits, std::string & err) {
        cb.clear();
        for (int i = 0; i < n; ++i) {
            cb.add(ids[i], (llama_pos) (hist.size() + i), 0, all_logits || i == n - 1);
        }
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, cb.get());
        if (rc != 0) { err = "llama_process failed (" + std::to_string(rc) + ")"; return false; }
        if (spec && spec_ok && !common_speculative_process(spec, cb)) {
            spec_ok = false;
        }
        for (int i = 0; i < n; ++i) {
            hist.push_back(ids[i]);
            hist_keys.push_back((int64_t) ids[i]);
        }
        return true;
    }

    bool run_mixed(const llama_token * ids, const int64_t * keys, const float * const * embds,
                   int n, bool last_logits, std::string & err) {
        // Split into contiguous pure-token or pure-embedding runs (required by MTP ASSERT_EMBD_OR_TOKEN)
        for (int at = 0; at < n;) {
            const bool is_e = (embds && embds[at] != nullptr);
            int len = 1;
            while (at + len < n && len < n_batch && ((embds && embds[at + len] != nullptr) == is_e)) ++len;
            const bool is_last_run = (at + len == n) && last_logits;
            cb.clear();
            for (int i = 0; i < len; ++i) {
                const llama_pos p = (llama_pos) (hist.size() + i);
                const bool out = is_last_run && (i == len - 1);
                if (is_e) {
                    llama_pos pos_arr[GGML_MROPE_SECTIONS] = {p, p, p, p};
                    cb.add_embd({embds[at + i], 1, (size_t) n_embd}, pos_arr, 0, out);
                } else {
                    cb.add(ids[at + i], p, 0, out);
                }
            }
            const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, cb.get());
            if (rc != 0) { err = "llama_process (mixed) failed (" + std::to_string(rc) + ")"; return false; }
            if (spec && spec_ok && !common_speculative_process(spec, cb)) {
                spec_ok = false;
            }
            for (int i = 0; i < len; ++i) {
                hist.push_back(ids[at + i]);
                hist_keys.push_back(keys ? keys[at + i] : (int64_t) ids[at + i]);
            }
            at += len;
        }
        return true;
    }

    bool decode_prompt_chunk(const llama_token * ids, const int64_t * keys, const float * const * embds,
                             int n, bool need_logits, std::vector<float> & lg, std::string & err) {
        for (int at = 0; at < n;) {
            const int m = std::min(n_batch, n - at);
            const bool is_last = (at + m == n) && need_logits;
            const bool ok = embds
                ? run_mixed(ids + at, keys ? keys + at : nullptr, embds + at, m, is_last, err)
                : run_tokens(ids + at, m, false, err);
            if (!ok) return false;
            at += m;
        }
        if (need_logits) {
            const float * l0 = llama_get_logits_ith(ctx, -1);
            if (!l0) { err = "llama_get_logits_ith returned null"; return false; }
            lg.assign(l0, l0 + n_vocab);
        }
        return true;
    }
};

}  // namespace

int main(int argc, char ** argv) {
    std::string path, draft_path, spec_type_str, draft_split_str, model_tag = "llama";
    int n_ctx = 262144, gpu = 0, ubatch = 512, n_batch = 2048, n_threads = 0, ngl = -1;
    int ncmoe = 0, moe_cache_mib = 0, draft_max = 0, draft_ngl = 999, draft_gpu = -1;
    int image_tok = 200092;  // Muse Glimmer <|patch|> default; override with --image-token
    float moe_cache_cpu_share = 0.0f, draft_max_temp = 0.0f;
    bool split_layer = false, split_row = false, split_tensor = false, kv_q8 = false, kv_bf16 = false, swa_full = false;
    bool no_mmap = false, use_mlock = false, serve = false;
    std::vector<float> tensor_split;
    std::vector<std::string> ot_specs;
    std::vector<int> eos;
    Sampling defaults;
    std::string score_file, dump_file;
    int n_dump = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "-m") path = next();
        else if (a == "-c" || a == "--ctx" || a == "--max-context") n_ctx = std::atoi(next());
        else if (a == "--vision") {}
        else if (a == "--vram-reserve-mib" || a == "--layer-split") (void) next();
        else if (a == "--tp") { split_tensor = true; split_layer = false; split_row = false; }
        else if (a == "--gpu") gpu = std::atoi(next());
        else if (a == "--gpus") {
            const char * s = next();
            if (std::strchr(s, ',')) split_layer = true;
            else gpu = std::atoi(s);
        } else if (a == "--split") {
            const std::string m = next();
            if (m == "tensor") { split_tensor = true; split_layer = false; split_row = false; }
            else if (m == "row") { split_row = true; split_layer = false; split_tensor = false; }
            else if (m == "layer") { split_layer = true; split_row = false; split_tensor = false; }
            else if (m == "none") { split_layer = false; split_row = false; split_tensor = false; }
        } else if (a == "--tensor-split") {
            const std::string s = next();
            size_t p = 0;
            while (p < s.size()) {
                size_t c = s.find(',', p);
                if (c == std::string::npos) c = s.size();
                tensor_split.push_back((float) std::atof(s.substr(p, c - p).c_str()));
                p = c + 1;
            }
            if (tensor_split.size() > 1 && !split_row && !split_tensor) split_layer = true;
        }
        else if (a == "--ubatch") ubatch = std::atoi(next());
        else if (a == "--batch") n_batch = std::atoi(next());
        else if (a == "--threads" || a == "-t") n_threads = std::atoi(next());
        else if (a == "--ngl" || a == "-ngl") ngl = std::atoi(next());
        else if (a == "--ncmoe" || a == "-ncmoe") ncmoe = std::atoi(next());
        else if (a == "--moe-cache-mib") moe_cache_mib = std::atoi(next());
        else if (a == "--moe-cache-cpu-share") moe_cache_cpu_share = (float) std::atof(next());
        else if (a == "-ot" || a == "--override-tensor") ot_specs.push_back(next());
        else if (a == "--kv-q8") kv_q8 = true;
        else if (a == "--kv-bf16") kv_bf16 = true;
        else if (a == "--swa-full") swa_full = true;
        else if (a == "--no-mmap") no_mmap = true;
        else if (a == "--mlock") use_mlock = true;
        else if (a == "--serve") serve = true;
        else if (a == "--glimmer") model_tag = "glimmer";
        else if (a == "--mistral-nano") model_tag = "mistral-nano";
        else if (a == "--model-tag") model_tag = next();
        else if (a == "--image-token") image_tok = std::atoi(next());
        else if (a == "--spec-type") spec_type_str = next();
        else if (a == "--draft" || a == "-md") draft_path = next();
        else if (a == "--draft-max") draft_max = std::atoi(next());
        else if (a == "--draft-ngl") draft_ngl = std::atoi(next());
        else if (a == "--draft-gpu") draft_gpu = std::atoi(next());
        else if (a == "--draft-split") draft_split_str = next();
        else if (a == "--draft-max-temp") draft_max_temp = (float) std::atof(next());
        else if (a == "--eos") eos.push_back(std::atoi(next()));
        else if (a == "--temp") defaults.temp = (float) std::atof(next());
        else if (a == "--top-p") defaults.top_p = (float) std::atof(next());
        else if (a == "--top-k") defaults.top_k = std::atoi(next());
        else if (a == "--min-p") defaults.min_p = (float) std::atof(next());
        else if (a == "--score") score_file = next();
        else if (a == "--dump-logits") { dump_file = next(); n_dump = std::atoi(next()); }
        else { std::fprintf(stderr, "almond-llama: unknown argument %s\n", a.c_str()); return 2; }
    }

    if (!score_file.empty()) serve = true;
    if (path.empty() || !serve) {
        std::fprintf(stderr, "usage: almond-llama -m MODEL.gguf [-c N] [--gpu N | --gpus 0,1] [--kv-q8] [--draft FILE --spec-type TYPE] --serve\n");
        return 2;
    }

    llama_backend_init();

    // Build tensor buffer type overrides (-ncmoe and -ot)
    std::list<std::string> ot_storage;
    std::vector<llama_model_tensor_buft_override> overrides;
    if (ncmoe > 0) {
        llm_add_n_cpu_ffn_overrides(ncmoe, LLM_FFN_EXPS_REGEX, overrides);
    }
    for (const auto & spec : ot_specs) {
        const size_t eq = spec.find('=');
        if (eq == std::string::npos) {
            std::fprintf(stderr, "almond-llama: bad -ot spec (need REGEX=BUFT): %s\n", spec.c_str());
            return 2;
        }
        ot_storage.push_back(spec.substr(0, eq));
        const std::string bname = spec.substr(eq + 1);
        ggml_backend_buffer_type_t buft = resolve_buft(bname);
        if (!buft) {
            std::fprintf(stderr, "almond-llama: unknown buffer type '%s' in -ot %s\n", bname.c_str(), spec.c_str());
            return 2;
        }
        overrides.push_back({ot_storage.back().c_str(), buft});
    }
    if (!overrides.empty()) overrides.push_back({nullptr, nullptr});

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    mp.split_mode = split_tensor ? LLAMA_SPLIT_MODE_TENSOR : (split_row ? LLAMA_SPLIT_MODE_ROW : (split_layer ? LLAMA_SPLIT_MODE_LAYER : LLAMA_SPLIT_MODE_NONE));
    mp.main_gpu = gpu;
    if (no_mmap && use_mlock) mp.load_mode = LLAMA_LOAD_MODE_MLOCK;
    else if (no_mmap) mp.load_mode = LLAMA_LOAD_MODE_NONE;
    else if (use_mlock) mp.load_mode = LLAMA_LOAD_MODE_MMAP_MLOCK;
    if (!tensor_split.empty()) mp.tensor_split = tensor_split.data();
    if (!overrides.empty()) mp.tensor_buft_overrides = overrides.data();

    Engine eng;
    eng.model = llama_model_load_from_file(path.c_str(), mp);
    if (!eng.model) { std::fprintf(stderr, "almond-llama: cannot load %s\n", path.c_str()); return 1; }

    // Resolve speculative type if draft provided
    common_speculative_type stype = COMMON_SPECULATIVE_TYPE_NONE;
    if (!draft_path.empty() && spec_type_str != "none") {
        if (!spec_type_str.empty()) {
            stype = common_speculative_type_from_name(spec_type_str);
        } else {
            auto inferred = common_speculative_types_from_gguf(draft_path);
            if (!inferred.empty()) stype = inferred.front();
        }
        if (stype == COMMON_SPECULATIVE_TYPE_NONE) {
            std::fprintf(stderr, "almond-llama: could not determine --spec-type for %s\n", draft_path.c_str());
            return 1;
        }
        if (draft_max <= 0) {
            draft_max = (stype == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 || stype == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) ? 15 : 3;
        }
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n_ctx;
    cp.n_batch = (uint32_t) std::max(n_batch, ubatch);
    cp.n_ubatch = (uint32_t) ubatch;
    cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.swa_full = swa_full;
    if (n_threads > 0) { cp.n_threads = n_threads; cp.n_threads_batch = n_threads; }
    if (kv_q8) { cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_Q8_0; }
    else if (kv_bf16) { cp.type_k = GGML_TYPE_BF16; cp.type_v = GGML_TYPE_BF16; }
    if (moe_cache_mib > 0) {
        cp.moe_cache_size = (size_t) moe_cache_mib * 1024ull * 1024ull;
        cp.moe_cache_cpu_share = moe_cache_cpu_share;
    }
    if (stype != COMMON_SPECULATIVE_TYPE_NONE) {
        cp.n_rs_seq = (uint32_t) (draft_max + 1);
        const auto lim = common_speculative_get_output_limits((int32_t) cp.n_batch, 1, draft_max);
        cp.n_outputs_max = (uint32_t) std::max(lim.total, 0);
        cp.n_outputs_max_per_seq = (uint32_t) std::max(lim.per_seq, 0);
    }

    eng.ctx = llama_init_from_model(eng.model, cp);
    if (!eng.ctx) { std::fprintf(stderr, "almond-llama: cannot create context\n"); return 1; }
    eng.cb = common_batch(eng.ctx);

    common_speculative_init_result_ptr spec_init;
    common_params P;
    if (stype != COMMON_SPECULATIVE_TYPE_NONE) {
        P.model.path = path;
        P.n_ctx = (int32_t) cp.n_ctx;
        P.n_batch = (int32_t) cp.n_batch;
        P.n_ubatch = (int32_t) cp.n_ubatch;
        P.n_parallel = 1;
        P.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        P.swa_full = swa_full;
        if (kv_q8) { P.cache_type_k = GGML_TYPE_Q8_0; P.cache_type_v = GGML_TYPE_Q8_0; }
        else if (kv_bf16) { P.cache_type_k = GGML_TYPE_BF16; P.cache_type_v = GGML_TYPE_BF16; }
        P.main_gpu = draft_gpu >= 0 ? draft_gpu : gpu;
        P.split_mode = mp.split_mode;
        if (draft_split_str == "none") P.split_mode = LLAMA_SPLIT_MODE_NONE;
        else if (draft_split_str == "layer") P.split_mode = LLAMA_SPLIT_MODE_LAYER;
        else if (draft_split_str == "tensor") P.split_mode = LLAMA_SPLIT_MODE_TENSOR;
        P.speculative.types = {stype};
        P.speculative.draft.mparams.path = draft_path;
        P.speculative.draft.n_max = draft_max;
        P.speculative.draft.n_gpu_layers = draft_ngl;
        P.speculative.draft.probabilistic = false;
        [&](auto & d) {
            if constexpr (requires { d.ctx_paired; }) { d.ctx_paired = true; }
        }(P.speculative.draft);
        common_params pd = common_base_params_to_speculative(P);
        spec_init = common_speculative_init_from_params(pd, eng.model, eng.ctx);
        P.speculative.draft.ctx_tgt = eng.ctx;
        P.speculative.draft.ctx_dft = spec_init ? spec_init->context() : nullptr;
        eng.ctx_dft = P.speculative.draft.ctx_dft;
        try {
            eng.spec = common_speculative_init(P.speculative, 1);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "almond-llama: speculative init failed: %s\n", e.what());
            return 1;
        }
        if (!eng.spec || !eng.ctx_dft) {
            std::fprintf(stderr, "almond-llama: cannot initialize drafter %s\n", draft_path.c_str());
            return 1;
        }
        eng.has_spec = true;
        eng.n_draft = draft_max;
        eng.draft_max_temp = draft_max_temp;
        eng.spec_name = common_speculative_type_to_str(stype);
    }

    eng.vocab = llama_model_get_vocab(eng.model);
    eng.n_vocab = llama_vocab_n_tokens(eng.vocab);
    eng.n_embd = llama_model_n_embd(eng.model);
    eng.n_batch = (int) cp.n_batch;
    if (eos.empty()) {
        eos.push_back(llama_vocab_eos(eng.vocab));
        const llama_token eot = llama_vocab_eot(eng.vocab);
        if (eot >= 0 && eot != eos[0]) eos.push_back(eot);
    }

    // --score mode: exact PPL + TOP1 + optional F32 logit dump
    if (!score_file.empty()) {
        std::vector<llama_token> t;
        { FILE * f = std::fopen(score_file.c_str(), "r"); int v; while (f && std::fscanf(f, "%d", &v) == 1) t.push_back(v); if (f) std::fclose(f); }
        if ((int64_t) t.size() > eng.n_ctx()) t.resize((size_t) eng.n_ctx());
        double nll = 0;
        int n = 0;
        std::vector<int> top1;
        const size_t first = t.size() / 2;
        FILE * df = dump_file.empty() ? nullptr : std::fopen(dump_file.c_str(), "wb");
        int dumped = 0;
        for (size_t at = 0; at + 1 < t.size();) {
            const int m = (int) std::min<size_t>((size_t) eng.n_batch, t.size() - 1 - at);
            std::string err;
            if (!eng.run_tokens(t.data() + at, m, true, err)) {
                std::fprintf(stderr, "almond-llama: score failed: %s\n", err.c_str());
                return 1;
            }
            for (int i = 0; i < m; ++i) {
                const float * l = llama_get_logits_ith(eng.ctx, i);
                const float mx = *std::max_element(l, l + eng.n_vocab);
                double z = 0;
                for (int64_t j = 0; j < eng.n_vocab; ++j) z += std::exp((double) l[j] - mx);
                top1.push_back((int) (std::max_element(l, l + eng.n_vocab) - l));
                if (at + i >= first) { nll -= (double) l[t[at + i + 1]] - mx - std::log(z); ++n; }
                if (df && at + i >= first && dumped < n_dump) { std::fwrite(l, 4, (size_t) eng.n_vocab, df); ++dumped; }
            }
            at += (size_t) m;
        }
        if (df) std::fclose(df);
        std::printf("SCORE ppl=%.4f scored=%d tokens=%zu\nTOP1", std::exp(nll / std::max(1, n)), n, t.size());
        for (int v : top1) std::printf(" %d", v);
        std::printf("\n");
        return 0;
    }

    LineQueue lq;
    std::thread rd([&] { lq.run(); });
    rd.detach();
    std::mt19937_64 rng(std::random_device{}());

    say("INFO engine=%s model=%s context=%lld mtp=%d spec=%s\n",
        ALMOND_VERSION, model_tag.c_str(), (long long) eng.n_ctx(),
        eng.has_spec ? eng.n_draft : 0, eng.has_spec ? eng.spec_name.c_str() : "none");
    say("READY %lld stop\n", (long long) eng.n_ctx());

    std::string line;
    while (lq.pop(line)) {
        if (line.empty()) continue;
        if (line == "QUIT") break;
        if (line == "CONVCLEAR") { eng.clear(); say("CLEARED 0 0\n"); continue; }
        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            const bool save = line[0] == 'S';
            const std::string file = line.substr(save ? 5 : 8);
            const auto t0 = std::chrono::steady_clock::now();
            size_t bytes = 0;
            if (save) {
                bytes = llama_state_seq_save_file(eng.ctx, file.c_str(), 0, eng.hist.data(), eng.hist.size());
            } else {
                std::vector<llama_token> t((size_t) eng.n_ctx());
                size_t n = 0;
                eng.clear();
                bytes = llama_state_seq_load_file(eng.ctx, file.c_str(), 0, t.data(), t.size(), &n);
                if (bytes) {
                    eng.hist.assign(t.begin(), t.begin() + (ptrdiff_t) n);
                    eng.hist_keys.resize(n);
                    for (size_t i = 0; i < n; ++i) eng.hist_keys[i] = (int64_t) eng.hist[i];
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (bytes) say("%s %zu %zu %.1f\n", save ? "SAVED" : "RESTORED", eng.hist.size(), bytes, ms);
            else { if (!save) eng.clear(); say("SERR %s 0 llama_state_seq_%s_file failed\n", save ? "write" : "read", save ? "save" : "load"); }
            continue;
        }

        const bool geni = line.rfind("GENI ", 0) == 0;
        if (geni) line = "GEN " + line.substr(5);
        if (line.rfind("GEN ", 0) != 0) { say("ERR unknown command\n"); continue; }

        std::vector<std::string> f;
        for (size_t i = 4; i < line.size();) {
            size_t j = line.find(' ', i);
            if (j == std::string::npos) j = line.size();
            if (j > i) f.push_back(line.substr(i, j - i));
            i = j + 1;
        }
        std::vector<llama_token> ids;
        if (f.size() < (geni ? 3u : 2u) || !parse_ids(f.back(), ids)) {
            say("ERR bad GEN line\n");
            continue;
        }
        const int max_new = std::max(1, std::atoi(f[0].c_str()));
        std::string efile;
        size_t key_end = f.size() - 1;
        if (geni) {
            efile = f[f.size() - 2];
            key_end = f.size() - 2;
        }
        Sampling s = defaults;
        std::vector<std::string> ikeys;
        for (size_t i = 1; i < key_end; ++i) {
            const size_t eq = f[i].find('=');
            if (eq == std::string::npos) continue;
            const std::string k = f[i].substr(0, eq);
            const std::string val = f[i].substr(eq + 1);
            if (k == "img_keys") {
                size_t p = 0;
                while (p < val.size()) {
                    size_t c = val.find(',', p);
                    if (c == std::string::npos) c = val.size();
                    ikeys.push_back(val.substr(p, c - p));
                    p = c + 1;
                }
                continue;
            }
            const double x = std::atof(val.c_str());
            if (k == "temperature") s.temp = (float) x;
            else if (k == "top_p") s.top_p = (float) x;
            else if (k == "top_k") s.top_k = (int) x;
            else if (k == "min_p") s.min_p = (float) x;
            else if (k == "penalty_repeat") s.rep = (float) x;
            else if (k == "penalty_freq") s.freq = (float) x;
            else if (k == "penalty_present") s.pres = (float) x;
            else if (k == "penalty_last_n") s.last_n = (int) x;
            else if (k == "seed") s.seed = (uint64_t) x;
        }
        if (s.seed) rng.seed(s.seed);
        if ((int64_t) ids.size() + 1 > eng.n_ctx()) {
            say("ERR prompt (%zu tokens) exceeds context (%lld)\n", ids.size(), (long long) eng.n_ctx());
            continue;
        }

        std::vector<int64_t> keys;
        std::vector<float> embd_buf;
        std::vector<const float *> embd_rows;
        std::string err;
        if (geni) {
            if (!load_image_rows(efile, ikeys, eng.n_embd, image_tok, ids, keys, embd_buf, embd_rows, err)) {
                say("ERR %s\n", err.c_str());
                continue;
            }
        } else {
            keys.resize(ids.size());
            for (size_t i = 0; i < ids.size(); ++i) keys[i] = (int64_t) ids[i];
        }

        lq.stop = false;
        size_t keep = 0;
        if (!eng.hist_keys.empty() && eng.hist_keys.size() < keys.size() &&
            std::equal(eng.hist_keys.begin(), eng.hist_keys.end(), keys.begin())) {
            keep = eng.hist_keys.size();
        } else {
            size_t same = 0;
            while (same < eng.hist_keys.size() && same < keys.size() && eng.hist_keys[same] == keys[same]) ++same;
            keep = eng.restore_prefix(same, ids.size() - 1);
            if (keep > 0) say("INFO prefix restored at %zu (shared %zu)\n", keep, same);
        }
        if (keep > 0) say("RESUME %zu\n", keep);

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> lg;
        bool ok = true, cancelled = false;
        const size_t chunk = (size_t) eng.n_batch;
        for (size_t at = keep; at < ids.size();) {
            const size_t n = std::min(chunk, ids.size() - at);
            const bool is_last = (at + n == ids.size());
            if (!eng.decode_prompt_chunk(ids.data() + at, keys.data() + at,
                                         geni ? embd_rows.data() + at : nullptr,
                                         (int) n, is_last, lg, err)) {
                ok = false;
                break;
            }
            at += n;
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            say("PP %zu %zu %.0f %.1f\n", at, ids.size(), ms, (double) (at - keep) / std::max(ms, 1e-3) * 1000.0);
            if (lq.stop && at < ids.size()) { cancelled = true; break; }
        }
        const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!ok) { eng.clear(); say("ERR %s\n", err.c_str()); continue; }
        if (!cancelled && !lq.stop) eng.save_ckpt();
        if (cancelled || lq.stop) {
            eng.clear();
            say("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu\n", ids.size(), pp_ms, keep);
            continue;
        }

        const auto t1 = std::chrono::steady_clock::now();
        int produced = 0;
        std::string finish = "length";
        std::vector<llama_token> hist_toks(eng.hist);
        auto emit = [&](llama_token y) {
            say("T %d\n", y);
            ++produced;
            hist_toks.push_back(y);
            if (std::find(eos.begin(), eos.end(), y) != eos.end()) { finish = "stop"; return false; }
            if (produced >= max_new) return false;
            if (lq.stop) { finish = "cancel"; return false; }
            return true;
        };

        llama_token y = sample_token(lg.data(), eng.n_vocab, s, hist_toks, rng);
        bool more = emit(y);

        long long drafted = 0, accepted = 0;
        const bool use_spec = eng.spec && eng.spec_ok && more && (eng.draft_max_temp <= 0.0f || s.temp <= eng.draft_max_temp);
        if (use_spec) {
            common_speculative_begin(eng.spec, 0, eng.hist);
            const auto seq_rm_type = common_context_can_seq_rm(eng.ctx);
            const bool need_spec_ckpt = (seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL);
            std::vector<uint8_t> spec_ckpt;
            llama_tokens draft;
            while (more) {
                const size_t base = eng.hist.size();
                if ((int64_t) base + 1 > eng.n_ctx()) break;
                int n_max = (int) std::min<int64_t>({(int64_t) eng.n_draft, eng.n_ctx() - (int64_t) base - 2,
                                                     (int64_t) (max_new - produced - 1)});
                draft.clear();
                if (n_max > 0) {
                    auto & dp = common_speculative_get_draft_params(eng.spec, 0);
                    dp.drafting = true;
                    dp.n_max = n_max;
                    dp.pos0 = (llama_pos) base;
                    dp.id_last = y;
                    dp.prompt = &eng.hist;
                    dp.result = &draft;
                    dp.result_q = nullptr;
                    dp.temp = s.temp;
                    dp.seed = s.seed ? (uint32_t) s.seed : LLAMA_DEFAULT_SEED;
                    common_speculative_draft(eng.spec);
                    if ((int) draft.size() > n_max) draft.resize((size_t) n_max);
                    if (eng.ctx_dft) llama_memory_seq_rm(llama_get_memory(eng.ctx_dft), 0, (llama_pos) base, -1);
                }
                if (need_spec_ckpt && !draft.empty()) {
                    const auto fl = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
                    const size_t sz = llama_state_seq_get_size_ext(eng.ctx, 0, fl);
                    spec_ckpt.resize(sz);
                    if (sz > 0) llama_state_seq_get_data_ext(eng.ctx, spec_ckpt.data(), sz, 0, fl);
                }
                std::vector<llama_token> b(1, y);
                b.insert(b.end(), draft.begin(), draft.end());
                if (!eng.run_tokens(b.data(), (int) b.size(), true, err)) { ok = false; break; }
                size_t kept = 0;
                for (size_t i = 0; i < b.size(); ++i) {
                    const float * l = llama_get_logits_ith(eng.ctx, (int32_t) i);
                    y = sample_token(l, eng.n_vocab, s, hist_toks, rng);
                    more = emit(y);
                    kept = i + 1;
                    if (!more || i == draft.size() || y != draft[i]) break;
                }
                drafted += (long long) draft.size();
                accepted += (long long) (kept - 1);
                common_speculative_accept(eng.spec, 0, (uint16_t) (kept - 1));
                if (base + kept < eng.hist.size()) {
                    if (!need_spec_ckpt && llama_memory_seq_rm(llama_get_memory(eng.ctx), 0, (llama_pos) (base + kept), -1)) {
                        if (eng.ctx_dft) llama_memory_seq_rm(llama_get_memory(eng.ctx_dft), 0, (llama_pos) (base + kept), -1);
                        eng.hist.resize(base + kept);
                        eng.hist_keys.resize(base + kept);
                    } else {
                        // Recurrent model (e.g. NemoChonk GDP) cannot partial-rm: restore checkpoint at `base` and replay `kept` tokens
                        const auto fl = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
                        if (!spec_ckpt.empty()) {
                            llama_state_seq_set_data_ext(eng.ctx, spec_ckpt.data(), spec_ckpt.size(), 0, fl);
                        }
                        llama_memory_seq_rm(llama_get_memory(eng.ctx), 0, (llama_pos) base, -1);
                        if (eng.ctx_dft) llama_memory_seq_rm(llama_get_memory(eng.ctx_dft), 0, (llama_pos) base, -1);
                        eng.hist.resize(base);
                        eng.hist_keys.resize(base);
                        if (more && !eng.run_tokens(b.data(), (int) kept, false, err)) { ok = false; break; }
                    }
                }
            }
            eng.n_drafted += drafted;
            eng.n_accepted += accepted;
            if (drafted > 0) say("INFO %s drafted=%lld accepted=%lld\n", eng.spec_name.c_str(), drafted, accepted);
            more = false;
        }

        while (more) {
            if ((int64_t) eng.hist.size() + 1 > eng.n_ctx()) break;
            if (!eng.run_tokens(&y, 1, false, err)) { ok = false; break; }
            const float * l = llama_get_logits_ith(eng.ctx, -1);
            y = sample_token(l, eng.n_vocab, s, hist_toks, rng);
            more = emit(y);
        }

        const double gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        if (!ok) { eng.clear(); say("ERR %s\n", err.c_str()); continue; }
        say("DONE %d %zu %.1f %.1f %s %lld %lld %zu\n",
            produced, ids.size(), pp_ms, gen_ms, finish.c_str(), drafted, accepted, keep);
    }

    if (eng.spec) common_speculative_free(eng.spec);
    llama_free(eng.ctx);
    llama_model_free(eng.model);
    llama_backend_free();
    return 0;
}
