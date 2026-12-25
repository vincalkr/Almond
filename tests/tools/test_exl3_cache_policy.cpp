// Standalone CPU unit test for include/almond/exl3/core/exl3_cache_policy.hpp
#include "almond/exl3/core/exl3_cache_policy.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <vector>

int main() {
    using namespace almond::exl3::cache;

    // 1. Greedy cross-layer allocation respects budget and favors hotter layer.
    {
        std::vector<std::vector<long>> prof = {
            { 100, 90, 80, 10 },
            { 50, 2, 1, 0 },
        };
        SlotPlan p = allocate_slots_global(prof, 2, 4, 4, 1, 4);
        assert(p.total_used == 4);
        assert(p.counts[0] == 3);
        assert(p.counts[1] == 1);
        assert(p.order[0][0] == 0 && p.order[0][1] == 1 && p.order[0][2] == 2);
        assert(p.order[1][0] == 0);
    }

    // 2. Prefetch-aware allocation preserves exact VRAM invariant: sum(counts) + 2*(NE - min_count) <= room.
    {
        const int L = 10, NE = 64;
        std::vector<std::vector<long>> prof(L, std::vector<long>(NE, 0));
        for (int l = 0; l < L; ++l) {
            for (int e = 0; e < NE; ++e) {
                prof[l][e] = (l < 3 ? 100L : 20L) * (NE - e);
            }
        }
        const int64_t room = 320;
        SlotPlan p = allocate_slots_global_with_prefetch(prof, L, NE, room, true);
        assert(!p.counts.empty());
        assert((int64_t) p.total_used + 2LL * (NE - p.min_count) <= room);
        assert(p.counts[0] >= p.counts[L - 1]);
    }

    // 3. FrequencyCache protects hot experts against 1-time misses, admits repeated misses, and overrides stale slots.
    {
        FrequencyCache fc;
        fc.init(8, /*decay=*/16, /*stale=*/10);
        // Expert 0 and 1 are hot (freq 5), expert 2 is warm (freq 2).
        for (int i = 0; i < 5; ++i) { fc.record(0); fc.record(1); }
        fc.record(2); fc.record(2);
        std::vector<int> slot_e = { 0, 1, 2 };
        std::vector<uint64_t> slot_used = { 9, 9, 8 };
        // Cold 1-time miss (expert 5, freq 1) must NOT evict expert 2 (freq 2) at tick 10.
        fc.record(5);
        assert(fc.pick_victim(5, slot_e, slot_used, 10, 0) == -1);
        // Second and third miss (freq 3 > 2) DOES evict expert 2 (slot 2).
        fc.record(5);
        fc.record(5);
        assert(fc.pick_victim(5, slot_e, slot_used, 10, 0) == 2);
        // Stale expert (unused >= 10 ticks) gets evicted even on a 1-time miss.
        fc.record(6);
        assert(fc.pick_victim(6, slot_e, slot_used, 20, 0) == 2);
        // Guard blocks slots used too recently.
        slot_used = { 19, 19, 19 };
        assert(fc.pick_victim(5, slot_e, slot_used, 20, 2) == -1);
        // Decay halves frequencies.
        for (int i = 0; i < 16; ++i) fc.on_step();
        assert(fc.freq[0] == 2);
    }

    // 4. Atomic save + merge profile round-trip.
    {
        const std::string path = (std::filesystem::temp_directory_path() / "almond_exl3_prof_test.txt").string();
        std::filesystem::remove(path);
        std::vector<std::vector<long>> d1 = { { 1, 2, 3, 4 }, { 5, 6, 7, 8 } };
        std::vector<std::vector<long>> d2 = { { 10, 0, 1, 0 }, { 0, 2, 0, 3 } };
        assert(save_routes_profile_merged(path, "test-header-v1", 4, d1));
        assert(save_routes_profile_merged(path, "test-header-v1", 4, d2));
        std::vector<std::vector<long>> loaded;
        std::string err;
        assert(load_routes_profile(path, 4, loaded, err));
        assert(loaded.size() == 2);
        assert(loaded[0][0] == 11 && loaded[0][1] == 2 && loaded[0][2] == 4 && loaded[0][3] == 4);
        assert(loaded[1][0] == 5 && loaded[1][1] == 8 && loaded[1][2] == 7 && loaded[1][3] == 11);
        std::filesystem::remove(path);
    }

    std::printf("exl3_cache_policy tests: OK\n");
    return 0;
}
