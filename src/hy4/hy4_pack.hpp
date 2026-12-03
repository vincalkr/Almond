// src/hy4/hy4_pack.hpp - Hy4-flash from the EXL3 pack directory alone (docs/hy4/EXL3_NATIVE_PLAN.md, phase A; opt-in:
// `--hy4 -m DIR` with the pack's directory). The pack reader (src/exl3/hy4/pack_reader.hpp) gives every
// trunk weight; this builds, in anonymous memory (a memfd, nothing written to disk), a GGUF image of the trunk that the
// engine opens as it opens a file: the metadata of a GGUF of the same model (the MTP block's, which the pack lacks and
// is downloaded anyway) plus the pack's Engram token map, the EXL3 linears reconstructed and quantized to Q8_0, the
// other tensors as the pack stores them. The routed experts stay in the pack (--exl3-experts DIR), and the Engram rows
// are read from the pack's ring tables. Built with ALMOND_EXL3 (the default).
#pragma once

#include <cstdint>
#include <string>

namespace hy4p {

struct Pack;

/// One trunk linear kept in the pack's trellis (--exl3-dense): host pointers into the pack's mapping.
struct PackLinear {
    const uint16_t * trellis = nullptr, * suh = nullptr, * svh = nullptr;
    int ki = 0, nj = 0, bits = 0, cb = 2, out = 0;   // in = ki * 16 inputs, out logical outputs (<= nj * 16)
    uint64_t bytes = 0;                              // trellis + scales
    int layer = -1;
};

/// Opens the pack at dir and builds the trunk image; meta_gguf gives the model's metadata. dense_exl3: the trunk's EXL3
/// linears (but the head) stay in the pack (pack_linear) instead of going into the image as Q8_0. nullptr and err on
/// failure.
Pack * pack_open(const std::string & dir, const std::string & meta_gguf, bool verbose, std::string & err,
                 bool dense_exl3 = false);
/// The trunk linear `name` (the GGUF's name) when it stayed in the pack, else nullptr.
const PackLinear * pack_linear(const Pack * p, const std::string & name);
/// Every linear that stayed in the pack, by name.
void pack_linears(const Pack * p, void (*fn)(const std::string & name, const PackLinear & l, void * ud), void * ud);
/// The image as a path GgufFile can open (/proc/self/fd/N), valid while the pack is open.
std::string pack_gguf_path(const Pack * p);
/// Engram row `id` (the GGUF's global row: module offsets from ple.head_offsets) into out[dim], from the module's ring.
/// The rows are in the checkpoint's own scale, about 0.005 of the GGUF's FP8 rows' (EXL3_NATIVE_PLAN.md); scale
/// multiplies them (HY4_ENGRAM_RING_SCALE).
bool pack_engram_row(const Pack * p, uint64_t id, float * out, int dim, float scale);
/// Bytes of the image, for the log.
uint64_t pack_image_bytes(const Pack * p);
void pack_close(Pack * p);

}  // namespace hy4p
