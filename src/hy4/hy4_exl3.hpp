// src/hy4/hy4_exl3.hpp - Hy4-flash routed experts from an EXL3 pack (0xBakeer's exllamav3 3.0 bpw), run by the Strata
// fork's EXL3 kernels through ggml_ext_moe (--exl3-experts, opt-in; docs/hy4/EXL3_STRATA.md). Built only when CMake is
// given ALMOND_STRATA_DIR (the fork's sources and its built libstrata_hy4_grouped.a); otherwise open() says so.
#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace hy4x {

struct Exl3Experts;

/// The pack at dir (its model.safetensors.index.json); nullptr and err when it cannot be read or the build lacks EXL3.
Exl3Experts * exl3_open(const std::string & dir, std::string & err);
/// One layer's n_expert routed experts uploaded to the current HIP device; bytes gets what they took.
bool exl3_load_layer(Exl3Experts * x, int layer, int n_expert, size_t & bytes, std::string & err);
/// Bytes a layer's n_expert experts take on a card (their trellis and scales, from the pack's headers).
uint64_t exl3_layer_bytes(Exl3Experts * x, int layer, int n_expert);
/// Every listed (layer, HIP device) from the pack with a per-expert VRAM cache: the 512 experts of each layer in
/// pinned host RAM, the most-used ones (profile: lines of 512 counts from first_moe; empty = expert order) resident on
/// the layer's card in what is left above budget[device] bytes, the rest copied in when a step routes to them. prefetch (--exl3-prefetch):
/// two buffers for every non-resident expert of a layer, taken from the resident slots; a prompt step copies the next
/// layer's while the current one computes.
bool exl3_load_cached(Exl3Experts * x, const std::vector<std::pair<int, int>> & layer_dev, int first_moe,
                      const std::string & profile, const std::map<int, size_t> & budget, bool prefetch, std::string & err);
void * exl3_user_cached(Exl3Experts * x, int layer);
void exl3_cache_stats(Exl3Experts * x);
/// The ggml_ext_moe function and its user pointer for a loaded layer.
ggml_ext_moe_fn exl3_fn();
void * exl3_user(Exl3Experts * x, int layer);
/// Calls that took each path, for the log.
void exl3_stats(Exl3Experts * x, long & decode_calls, long & batch_calls);
void exl3_close(Exl3Experts * x);

}  // namespace hy4x
