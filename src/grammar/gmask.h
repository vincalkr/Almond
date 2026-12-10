// Grammar-constrained sampling for Almond's engines: a GBNF grammar (src/grammar/gbnf.cpp, llama.cpp's core) over
// a GGUF's byte-level BPE vocabulary.  The engine picks a token as it always does; when the grammar does not allow
// it, the row is masked (every token the grammar rejects at -inf) and the token is picked again from it.  Sampling
// then draws from the masked distribution exactly (rejection, then a draw from the rest); greedy takes the best
// allowed token.  The end-of-generation tokens are allowed only where the grammar is complete.
#pragma once

#include "gbnf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "gguf.h"

// Each token's bytes, decoded once from the GGUF (tokenizer.ggml.tokens, GPT-2 byte-level BPE).  Control tokens
// have no text (the grammar never matches them); user-defined ones (<think>, <tool_call>) their literal text.
struct GrammarVocab {
    std::vector<std::string> piece;
    std::vector<std::vector<uint32_t>> cps;   // the pieces' code points (0-terminated) from a clean UTF-8 state
    std::vector<llama_partial_utf8> part;
    bool ok = false;

    void load(const gguf_context* gg) {
        const int64_t id = gguf_find_key(gg, "tokenizer.ggml.tokens");
        if (id < 0) return;
        const int64_t tid = gguf_find_key(gg, "tokenizer.ggml.token_type");
        const size_t n = gguf_get_arr_n(gg, id);
        // GPT-2's bytes_to_unicode, inverted: printable bytes stand for themselves, the rest are 256 + k
        std::vector<int> u2b(512, -1);
        int k = 0;
        for (int b = 0; b < 256; ++b) {
            const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            u2b[keep ? b : 256 + k++] = b;
        }
        piece.assign(n, std::string());
        cps.assign(n, {});
        part.assign(n, {0, 0});
        for (size_t i = 0; i < n; ++i) {
            const char* t = gguf_get_arr_str(gg, id, i);
            const int type = tid >= 0 ? ((const int32_t*) gguf_get_arr_data(gg, tid))[i] : 1;
            std::string out;
            if (type == 3) {
                // control: no text
            } else if (type == 4) {
                out = t;
            } else {
                auto dec = llama_grammar_decode_utf8(t, {0, 0});
                bool good = true;
                for (size_t j = 0; j + 1 < dec.first.size(); ++j) {
                    const uint32_t c = dec.first[j];
                    if (c >= u2b.size() || u2b[c] < 0) { good = false; break; }
                    out.push_back((char) u2b[c]);
                }
                if (!good) out = t;   // not byte-level: the text as it is
            }
            // a piece with a NUL byte (the byte token 0) would read as an empty text, which every grammar state
            // takes: such tokens are never allowed (as llama.cpp does)
            if (out.find('\0') != std::string::npos) out.clear();
            piece[i] = out;
            if (!out.empty()) {
                auto d = llama_grammar_decode_utf8(out, {0, 0});
                cps[i] = std::move(d.first);
                part[i] = d.second;
            }
        }
        ok = true;
    }
};

struct GrammarMask {
    std::unique_ptr<llama_grammar> g;
    const GrammarVocab* voc = nullptr;
    std::vector<int32_t> eos;
    int64_t masks = 0;        // rows masked (the pick was not allowed)
    double mask_ms = 0;

    bool init(const std::string& gbnf, const GrammarVocab& v, const std::vector<int32_t>& eos_ids) {
        g.reset(llama_grammar_init_impl(gbnf.c_str(), "root"));
        voc = &v;
        eos = eos_ids;
        masks = 0;
        mask_ms = 0;
        return g != nullptr;
    }
    int32_t wait = -1;        // >= 0: the grammar starts after this token (the end of the thinking)
    explicit operator bool() const { return g != nullptr; }
    bool active() const { return g != nullptr && wait < 0; }
    void reset() { g.reset(); }
    bool complete() const {
        for (const auto& s : g->stacks)
            if (s.empty()) return true;
        return false;
    }
    bool is_eos(int32_t t) const { return std::find(eos.begin(), eos.end(), t) != eos.end(); }

    // the candidate list of tokens [ids], their code points from the grammar's current UTF-8 state
    void candidates(const int32_t* ids, size_t n, llama_grammar_candidates& c,
                    std::vector<std::pair<std::vector<uint32_t>, llama_partial_utf8>>& tmp) const {
        const bool clean = g->partial_utf8.n_remain == 0;
        c.clear();
        tmp.clear();
        tmp.reserve(n);
        c.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const int32_t t = ids[i];
            if (t < 0 || (size_t) t >= voc->piece.size() || voc->piece[t].empty()) continue;
            const uint32_t* cp;
            llama_partial_utf8 pu;
            if (clean) {
                cp = voc->cps[t].data();
                pu = voc->part[t];
            } else {
                tmp.push_back(llama_grammar_decode_utf8(voc->piece[t], g->partial_utf8));
                cp = tmp.back().first.data();
                pu = tmp.back().second;
            }
            c.push_back({i, cp, pu, t, llama_grammar_is_opaque(*g, t)});
        }
    }

    bool allows(int32_t t) const {
        if (is_eos(t)) return complete();
        if (t < 0 || (size_t) t >= voc->piece.size() || voc->piece[t].empty()) return false;
        if (g->partial_utf8.n_remain < 0) return false;
        llama_grammar_candidates c;
        std::vector<std::pair<std::vector<uint32_t>, llama_partial_utf8>> tmp;
        candidates(&t, 1, c, tmp);
        if (c.empty()) return false;
        if (c[0].partial_utf8.n_remain < 0) return false;
        return llama_grammar_reject_all(*g->rules, g->stacks, c).empty();
    }

    // every token the grammar does not allow at -inf
    void mask(float* row, int V) {
        const auto t0 = std::chrono::steady_clock::now();
        ++masks;
        std::vector<char> ok((size_t) V, 0);
        std::vector<int32_t> ids;
        ids.reserve((size_t) V);
        for (int i = 0; i < V; ++i)
            if ((size_t) i < voc->piece.size() && !voc->piece[i].empty()) ids.push_back(i);
        llama_grammar_candidates c;
        std::vector<std::pair<std::vector<uint32_t>, llama_partial_utf8>> tmp;
        candidates(ids.data(), ids.size(), c, tmp);
        for (const auto& x : c)
            if (x.partial_utf8.n_remain >= 0) ok[(size_t) x.id] = 1;
        if (!g->stacks.empty())
            for (const auto& r : llama_grammar_reject_all(*g->rules, g->stacks, c)) ok[(size_t) r.id] = 0;
        if (complete())
            for (int32_t e : eos)
                if (e >= 0 && e < V) ok[(size_t) e] = 1;
        bool any = false;
        for (int i = 0; i < V; ++i) {
            if (!ok[(size_t) i]) row[i] = -INFINITY;
            else any = true;
        }
        // nothing allowed (a grammar that cannot continue): end the answer rather than sample from -inf
        if (!any && !eos.empty() && eos[0] < V) row[eos[0]] = 0.0f;
        mask_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    void accept(int32_t t) {
        if (is_eos(t)) return;
        if (t < 0 || (size_t) t >= voc->piece.size()) return;
        llama_grammar_accept_piece(*g, voc->piece[t]);
    }
};
