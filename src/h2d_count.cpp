// ALMOND_H2D_COUNTER=<file>: the bytes this process copies host -> card, for ./almond --monitor's PCIe graph.
//
// An RX 7900 XTX reports no PCIe traffic (amd-smi 27.2 / ROCm 10.2: CURRENT_BANDWIDTH_* N/A; the kernel has no
// pcie_bw for it; its gpu_metrics v1.3 has no bandwidth field), so the engine counts its own copies.  The HIP copy
// calls are defined here, in the executable: every engine in almond-engine (and ggml, linked statically) calls these,
// which add the bytes of a host -> device copy to a uint64 in a shared file and call HIP's own (dlsym RTLD_NEXT).
// The server reads the file every second.  Not counted: copies of kind hipMemcpyDefault, and the card reading pinned
// host memory itself (zero-copy, no copy call).  Without the variable each call only checks one pointer.
#include <hip/hip_runtime_api.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

std::atomic<uint64_t>* open_counter() {
    const char* path = std::getenv("ALMOND_H2D_COUNTER");
    if (path == nullptr || *path == 0 || (path[0] == '0' && path[1] == 0)) return nullptr;   // "" / "0": off
    const int fd = ::open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return nullptr;
    void* p = MAP_FAILED;
    if (::ftruncate(fd, 4096) == 0) p = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    return p == MAP_FAILED ? nullptr : static_cast<std::atomic<uint64_t>*>(p);
}

std::atomic<uint64_t>* counter() {
    static std::atomic<uint64_t>* c = open_counter();
    return c;
}

inline void add(hipMemcpyKind kind, size_t n) {
    if (kind != hipMemcpyHostToDevice) return;
    if (std::atomic<uint64_t>* c = counter()) c->fetch_add(n, std::memory_order_relaxed);
}

template <class F>
F real(const char* name) {
    return reinterpret_cast<F>(::dlsym(RTLD_NEXT, name));
}

}  // namespace

extern "C" {

hipError_t hipMemcpy(void* dst, const void* src, size_t n, hipMemcpyKind kind) {
    using F = hipError_t (*)(void*, const void*, size_t, hipMemcpyKind);
    static const F f = real<F>("hipMemcpy");
    add(kind, n);
    return f(dst, src, n, kind);
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t n, hipMemcpyKind kind, hipStream_t s) {
    using F = hipError_t (*)(void*, const void*, size_t, hipMemcpyKind, hipStream_t);
    static const F f = real<F>("hipMemcpyAsync");
    add(kind, n);
    return f(dst, src, n, kind, s);
}

hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                            hipMemcpyKind kind, hipStream_t s) {
    using F = hipError_t (*)(void*, size_t, const void*, size_t, size_t, size_t, hipMemcpyKind, hipStream_t);
    static const F f = real<F>("hipMemcpy2DAsync");
    add(kind, width * height);
    return f(dst, dpitch, src, spitch, width, height, kind, s);
}

}  // extern "C"
