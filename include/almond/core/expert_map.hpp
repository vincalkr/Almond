// ALMOND_EXPERT_MAP: the routed experts' sources, per layer and expert, as the file ./almond --monitor draws (key e).
// Each engine counts, where it already decides where an expert is served from, one route per (layer, expert, source)
// into its own arrays, only with the variable set; after a request it hands its layers to write_expert_map, which
// writes the JSON beside `path` and renames it over (a reader never sees half a file).
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <vector>

namespace almond {

/// The file ALMOND_EXPERT_MAP names, or nullptr when it is unset, empty or "0" (the configuration's switch: a path
/// turns the map on, "" or "0" off).
inline const char* expert_map_path() {
    const char* p = std::getenv("ALMOND_EXPERT_MAP");
    return p == nullptr || *p == 0 || (p[0] == '0' && p[1] == 0) ? nullptr : p;
}

inline bool expert_map_on() {
    static const bool on = expert_map_path() != nullptr;
    return on;
}

struct ExpertMapLayer {
    int layer = -1, card = -1;
    std::string resident;                     // '1' per expert held in VRAM now, '0' otherwise (empty: not known)
    std::vector<const uint32_t*> n;           // per source (as `sources`): n_expert route counts
};

inline std::mutex& expert_map_mutex() {
    static std::mutex mu;
    return mu;
}

inline bool write_expert_map(const std::string& path, const char* engine, int n_expert,
                             const std::vector<std::string>& sources, const std::vector<ExpertMapLayer>& layers) {
    std::lock_guard<std::mutex> lk(expert_map_mutex());   // the periodic thread and the after-answer write
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (f == nullptr) return false;
    std::fprintf(f, "{\"engine\":\"%s\",\"time\":%lld,\"experts\":%d,\"sources\":[", engine, (long long) std::time(nullptr),
                 n_expert);
    for (size_t s = 0; s < sources.size(); ++s) std::fprintf(f, "%s\"%s\"", s ? "," : "", sources[s].c_str());
    std::fputs("],\"layers\":[", f);
    for (size_t i = 0; i < layers.size(); ++i) {
        const ExpertMapLayer& L = layers[i];
        std::fprintf(f, "%s{\"layer\":%d,\"card\":%d,\"resident\":\"%s\"", i ? "," : "", L.layer, L.card, L.resident.c_str());
        for (size_t s = 0; s < sources.size() && s < L.n.size(); ++s) {
            std::fprintf(f, ",\"%s\":[", sources[s].c_str());
            for (int e = 0; e < n_expert; ++e) std::fprintf(f, e ? ",%u" : "%u", L.n[s] ? L.n[s][e] : 0u);
            std::fputc(']', f);
        }
        std::fputc('}', f);
    }
    std::fputs("]}\n", f);
    const bool ok = std::fclose(f) == 0;
    return ok && std::rename(tmp.c_str(), path.c_str()) == 0;
}

/// After an answer: `write` now, and from the first call on also every ALMOND_EXPERT_MAP_EVERY seconds (default 2;
/// 0: only after answers) on a thread of its own, so the map follows a long generation. `write` reads the engine's
/// counters while its threads add to them (a count off by one in a snapshot); it must stay valid until exit.
inline void expert_map_live(std::function<bool()> write) {
    write();
    static std::once_flag once;
    std::call_once(once, [&write] {
        const char* ev = std::getenv("ALMOND_EXPERT_MAP_EVERY");
        const double every = ev ? std::atof(ev) : 2.0;
        if (every <= 0.0) return;
        static std::atomic<bool> stop{false};
        static std::thread th;
        th = std::thread([w = write, every] {
            const auto dt = std::chrono::milliseconds((long long) (every * 1000.0));
            while (!stop.load()) {
                for (auto t = std::chrono::steady_clock::now() + dt;
                     !stop.load() && std::chrono::steady_clock::now() < t;)
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                if (!stop.load()) w();
            }
        });
        std::atexit([] {
            stop.store(true);
            if (th.joinable()) th.join();
        });
    });
}

}  // namespace almond
