// ALMOND_EXPERT_MAP: the routed experts' sources, per layer and expert, as the file ./almond --monitor draws (key e).
// Each engine counts, where it already decides where an expert is served from, one route per (layer, expert, source)
// into its own arrays, only with the variable set; after a request it hands its layers to write_expert_map, which
// writes the JSON beside `path` and renames it over (a reader never sees half a file).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <vector>

namespace almond {

inline bool expert_map_on() {
    static const bool on = std::getenv("ALMOND_EXPERT_MAP") != nullptr;
    return on;
}

struct ExpertMapLayer {
    int layer = -1, card = -1;
    std::string resident;                     // '1' per expert held in VRAM now, '0' otherwise (empty: not known)
    std::vector<const uint32_t*> n;           // per source (as `sources`): n_expert route counts
};

inline bool write_expert_map(const std::string& path, const char* engine, int n_expert,
                             const std::vector<std::string>& sources, const std::vector<ExpertMapLayer>& layers) {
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

}  // namespace almond
