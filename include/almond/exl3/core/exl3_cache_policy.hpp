#pragma once

// Model-agnostic EXL3 expert cache policy helpers (CPU-only, zero HIP dependency).
// Reusable across any EXL3 MoE engine:
//   - Greedy cross-layer slot allocation under a fixed per-card VRAM budget
//   - Decayed-frequency (LFU-aware) victim selection with admission & stale guards
//   - Atomic routes profile load / merge-save ("<header>\n<c0 c1 ...>\n...")

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace almond::exl3::cache {

struct SlotPlan {
    std::vector<int> counts;                 // resident slot count per layer on this card
    std::vector<std::vector<int>> order;     // expert indices ordered hottest-first per layer
    int min_count = 0;
    int total_used = 0;
};

// Allocate `total_slots` resident experts across `n_layers` (each having `n_expert` experts)
// greedily by usage counts `prof[l][e]`, honoring `[min_per_layer, max_per_layer]`.
// If `prof` is missing or empty for a layer, its experts keep natural index order.
inline SlotPlan allocate_slots_global(const std::vector<std::vector<long>> & prof,
                                      int n_layers, int n_expert, int total_slots,
                                      int min_per_layer = 0, int max_per_layer = -1) {
    SlotPlan out;
    if (n_layers <= 0 || n_expert <= 0) return out;
    if (max_per_layer < 0 || max_per_layer > n_expert) max_per_layer = n_expert;
    min_per_layer = std::max(0, std::min(min_per_layer, max_per_layer));
    total_slots = std::max(0, std::min(total_slots, n_layers * max_per_layer));

    out.counts.assign((size_t) n_layers, min_per_layer);
    out.order.resize((size_t) n_layers);
    for (int l = 0; l < n_layers; ++l) {
        auto & ord = out.order[(size_t) l];
        ord.resize((size_t) n_expert);
        for (int e = 0; e < n_expert; ++e) ord[(size_t) e] = e;
        if (l < (int) prof.size() && (int) prof[(size_t) l].size() == n_expert) {
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                return prof[(size_t) l][(size_t) a] > prof[(size_t) l][(size_t) b];
            });
        }
    }

    int rem = total_slots - n_layers * min_per_layer;
    if (rem > 0) {
        struct Cand {
            long score;
            int layer;
            int rank;
        };
        std::vector<Cand> cands;
        cands.reserve((size_t) n_layers * (size_t) (max_per_layer - min_per_layer));
        for (int l = 0; l < n_layers; ++l) {
            const bool has_p = l < (int) prof.size() && (int) prof[(size_t) l].size() == n_expert;
            for (int r = min_per_layer; r < max_per_layer; ++r) {
                const int e = out.order[(size_t) l][(size_t) r];
                const long sc = has_p ? prof[(size_t) l][(size_t) e] : 0L;
                cands.push_back({ sc, l, r });
            }
        }
        // Tie-break deterministically by rank (spreads evenly across layers when counts tie), then layer.
        std::stable_sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.rank != b.rank) return a.rank < b.rank;
            return a.layer < b.layer;
        });
        for (int i = 0; i < rem && i < (int) cands.size(); ++i) {
            out.counts[(size_t) cands[(size_t) i].layer]++;
        }
    }

    out.min_count = out.counts[0];
    out.total_used = 0;
    for (int c : out.counts) {
        out.min_count = std::min(out.min_count, c);
        out.total_used += c;
    }
    return out;
}

// Compute the best per-layer global slot plan under a hard VRAM slot ceiling `room_slots`,
// accounting for double-buffered prompt prefetch: `sum(counts) + 2 * (n_expert - min(counts)) <= room_slots`.
inline SlotPlan allocate_slots_global_with_prefetch(const std::vector<std::vector<long>> & prof,
                                                    int n_layers, int n_expert, int64_t room_slots,
                                                    bool prefetch) {
    if (!prefetch || n_layers <= 0 || room_slots <= 0) {
        const int cap = (int) std::min<int64_t>((int64_t) n_layers * n_expert, std::max<int64_t>(0, room_slots));
        return allocate_slots_global(prof, n_layers, n_expert, cap, 0, n_expert);
    }
    if (room_slots >= (int64_t) n_layers * n_expert) {
        return allocate_slots_global(prof, n_layers, n_expert, n_layers * n_expert, n_expert, n_expert);
    }
    // Search the uniform baseline `u` and allow cross-layer skew above `min_per` while checking the exact budget.
    // Because prefetch uses 2 * (n_expert - min_count), fixing min_count = m leaves
    // budget = room_slots - 2 * (n_expert - m). Try candidate floors around the uniform floor.
    const int u = (int) std::max<int64_t>(0, std::min<int64_t>(n_expert, n_layers > 2 ? (room_slots - 2LL * n_expert) / (n_layers - 2) : 0));
    SlotPlan best;
    long best_score = -1;
    const int m_lo = std::max(0, u - 64);
    const int m_hi = std::min(n_expert, u + 1);
    for (int m = m_lo; m <= m_hi; ++m) {
        const int64_t total = room_slots - 2LL * (n_expert - m);
        if (total < (int64_t) m * n_layers) continue;
        SlotPlan p = allocate_slots_global(prof, n_layers, n_expert,
                                           (int) std::min<int64_t>(total, (int64_t) n_layers * n_expert),
                                           m, n_expert);
        if ((int64_t) p.total_used + 2LL * (n_expert - p.min_count) > room_slots) continue;
        long score = 0;
        for (int l = 0; l < n_layers; ++l) {
            if (l >= (int) prof.size() || (int) prof[(size_t) l].size() != n_expert) continue;
            for (int r = 0; r < p.counts[(size_t) l]; ++r) {
                score += prof[(size_t) l][(size_t) p.order[(size_t) l][(size_t) r]];
            }
        }
        if (score > best_score) {
            best_score = score;
            best = std::move(p);
        }
    }
    if (best.counts.empty()) {
        best = allocate_slots_global(prof, n_layers, n_expert, u * n_layers, u, u);
    }
    return best;
}

// Per-layer decayed-frequency tracker for LFU-aware expert eviction with admission & stale guards.
struct FrequencyCache {
    std::vector<uint32_t> freq;
    uint32_t decay_steps = 256;
    uint64_t stale_steps = 256;
    uint64_t step_count = 0;

    void init(int n_expert, uint32_t decay = 256, uint64_t stale = 256) {
        freq.assign((size_t) std::max(0, n_expert), 0u);
        decay_steps = decay > 0 ? decay : 256u;
        stale_steps = stale;
        step_count = 0;
    }

    // Seed initial decayed frequencies from a usage profile (normalized to small integers).
    void seed_from_profile(const std::vector<long> & prof_row, uint32_t max_seed = 16) {
        if (freq.empty() || prof_row.size() != freq.size() || max_seed == 0) return;
        long mx = 0;
        for (long v : prof_row) mx = std::max(mx, v);
        if (mx <= 0) return;
        for (size_t e = 0; e < freq.size(); ++e) {
            if (prof_row[e] <= 0) continue;
            const uint32_t s = (uint32_t) ((prof_row[e] * (long) max_seed) / mx);
            freq[e] = std::max<uint32_t>(1u, s);
        }
    }

    void on_step() {
        ++step_count;
        if (decay_steps > 0 && (step_count % decay_steps) == 0) {
            for (uint32_t & v : freq) v >>= 1;
        }
    }

    void record(int e) {
        if (e >= 0 && (size_t) e < freq.size()) {
            if (freq[(size_t) e] < UINT32_MAX) freq[(size_t) e]++;
        }
    }

    // Returns resident slot index to evict for missed expert `missed_e`, or -1 if admission is declined.
    // A resident slot is eligible only if `slot_used[q] + guard < tick`.
    // Admission is granted when `freq[missed_e] > freq[victim_e]` OR the victim has gone unused for `stale_steps`.
    int pick_victim(int missed_e, const std::vector<int> & slot_e, const std::vector<uint64_t> & slot_used,
                    uint64_t tick, uint64_t guard) const {
        if (slot_e.empty() || slot_e.size() != slot_used.size()) return -1;
        int best_idx = -1;
        uint32_t best_freq = UINT32_MAX;
        uint64_t best_used = UINT64_MAX;
        for (size_t q = 0; q < slot_used.size(); ++q) {
            if (slot_used[q] + guard >= tick) continue;
            const int ev = slot_e[q];
            const uint32_t fq = (ev >= 0 && (size_t) ev < freq.size()) ? freq[(size_t) ev] : 0u;
            if (best_idx < 0 || fq < best_freq || (fq == best_freq && slot_used[q] < best_used)) {
                best_idx = (int) q;
                best_freq = fq;
                best_used = slot_used[q];
            }
        }
        if (best_idx < 0) return -1;
        const uint32_t mf = (missed_e >= 0 && (size_t) missed_e < freq.size()) ? freq[(size_t) missed_e] : 0u;
        const bool is_stale = stale_steps > 0 && tick > best_used && (tick - best_used) >= stale_steps;
        if (mf > best_freq || is_stale) return best_idx;
        return -1;
    }
};

// Load a text routes profile (`<header>\n<count_0 count_1 ...>\n...`).
inline bool load_routes_profile(const std::string & path, int n_expert,
                                std::vector<std::vector<long>> & out, std::string & err) {
    out.clear();
    FILE * f = std::fopen(path.c_str(), "r");
    if (!f) { err = "cannot open the expert profile " + path; return false; }
    char line[1 << 14];
    if (!std::fgets(line, sizeof line, f)) {
        std::fclose(f);
        return true;
    }
    while (std::fgets(line, sizeof line, f)) {
        std::vector<long> v;
        v.reserve((size_t) n_expert);
        char * q = line;
        for (int e = 0; e < n_expert; ++e) {
            char * end = nullptr;
            const long val = std::strtol(q, &end, 10);
            if (end == q) break;
            v.push_back(std::max(0L, val));
            q = end;
        }
        if ((int) v.size() == n_expert) out.push_back(std::move(v));
    }
    std::fclose(f);
    return true;
}

// Atomically save `counts[layer][expert]` in routes profile format, merging onto any existing file at `path`.
inline bool save_routes_profile_merged(const std::string & path, const std::string & header,
                                       int n_expert, const std::vector<std::vector<long>> & delta) {
    if (path.empty() || delta.empty() || n_expert <= 0) return false;
    std::vector<std::vector<long>> merged = delta;
    std::vector<std::vector<long>> existing;
    std::string ignored;
    if (load_routes_profile(path, n_expert, existing, ignored) && existing.size() == delta.size()) {
        for (size_t l = 0; l < delta.size(); ++l) {
            if (existing[l].size() != (size_t) n_expert || merged[l].size() != (size_t) n_expert) continue;
            for (int e = 0; e < n_expert; ++e) merged[l][(size_t) e] += existing[l][(size_t) e];
        }
    }
    const std::string tmp = path + ".tmp";
    FILE * f = std::fopen(tmp.c_str(), "w");
    if (!f) return false;
    std::fprintf(f, "%s\n", header.c_str());
    for (const auto & row : merged) {
        for (size_t e = 0; e < row.size(); ++e) {
            std::fprintf(f, e ? " %ld" : "%ld", row[e]);
        }
        std::fputc('\n', f);
    }
    const bool ok = std::fclose(f) == 0;
    return ok && std::rename(tmp.c_str(), path.c_str()) == 0;
}

}  // namespace almond::exl3::cache
