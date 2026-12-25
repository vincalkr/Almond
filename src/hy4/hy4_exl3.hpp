// src/hy4/hy4_exl3.hpp - Hy4-flash routed experts from an EXL3 pack (0xBakeer's exllamav3 3.0 bpw), run by the EXL3
// kernels in src/exl3 through ggml_ext_moe (--exl3-experts, opt-in; docs/hy4/EXL3.md). Built with ALMOND_EXL3 (the
// default); without it open() says so.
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
/// Resident VRAM expert count and footprint in MiB across all cached layers (0 when uncached).
void exl3_cache_summary(Exl3Experts * x, int64_t & slots, int64_t & cache_mib);
/// ALMOND_EXPERT_MAP set: every cached layer's routes per expert since the start, served from a resident VRAM slot or
/// copied from pinned RAM, and which experts are resident now, as JSON to `path` (written beside it, then renamed);
/// false without the variable or without a cached layer.
bool exl3_expert_map(Exl3Experts * x, const std::string & path);
/// --kv-lend: the tail of a KV cache on `device` (rows of row_bytes) becomes resident expert slots of that card's layers
/// until the context reaches it; false when the card has no layer that copies experts in.
bool exl3_kv_lend(Exl3Experts * x, int device, void * base, size_t row_bytes, int64_t rows);
/// Before a step that reads KV rows [0, rows): gives back the lent slots that start below `rows` (zeroed), takes back
/// the ones above it; the lent slots alive.
int64_t exl3_kv_need(Exl3Experts * x, int64_t rows);
/// The ggml_ext_moe function and its user pointer for a loaded layer.
ggml_ext_moe_fn exl3_fn();
void * exl3_user(Exl3Experts * x, int layer);
/// Calls that took each path, for the log.
void exl3_stats(Exl3Experts * x, long & decode_calls, long & batch_calls);
void exl3_close(Exl3Experts * x);

/// --exl3-dense (with -m DIR): one dense trunk linear in its EXL3 trellis on a card, run through ggml_ext_moe as one
/// expert of weight 1 a token: 1-8 tokens through the multi-row trellis GEMV, more through a reconstruction to fp16
/// and a hipBLAS GEMM.
struct DenseHost {
    const uint16_t * trellis = nullptr, * suh = nullptr, * svh = nullptr;
    int ki = 0, nj = 0, bits = 0, cb = 2, out = 0;
};
/// The linear uploaded to `device` (its ggml_ext_moe user pointer), nullptr and err when it cannot be.
void * exl3_dense_upload(int device, const DenseHost & h, std::string & err);
/// The scratch a device's prompt calls need, before any graph capture: the largest reconstruction (in * nj * 16
/// values) and the largest prompt step (max_in * max_nt fp16 inputs); and the GEMV's workspace for each shape.
bool exl3_dense_reserve(int device, int64_t max_recon, int64_t max_in, int64_t max_nt, std::string & err, int64_t max_wide);
ggml_ext_moe_fn exl3_dense_fn();

}  // namespace hy4x
