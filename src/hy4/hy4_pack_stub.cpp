// src/hy4/hy4_pack_stub.cpp - hy4_pack.hpp in a build without EXL3 (-DALMOND_EXL3=OFF): -m DIR says so.
#include "hy4_pack.hpp"

namespace hy4p {
struct Pack {};
Pack * pack_open(const std::string &, const std::string &, bool, std::string & err, bool) {
    err = "-m DIR (an EXL3 pack) needs a build with ALMOND_EXL3=ON (docs/hy4/EXL3_NATIVE_PLAN.md)";
    return nullptr;
}
std::string pack_gguf_path(const Pack *) { return {}; }
const PackLinear * pack_linear(const Pack *, const std::string &) { return nullptr; }
void pack_linears(const Pack *, void (*)(const std::string &, const PackLinear &, void *), void *) {}
bool pack_engram_row(const Pack *, uint64_t, float *, int, float) { return false; }
uint64_t pack_image_bytes(const Pack *) { return 0; }
void pack_close(Pack *) {}
}  // namespace hy4p
