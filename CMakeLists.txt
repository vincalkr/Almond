# Almond - a multi-model engine for MoE and dense models (DeepSeek-V4.1-Flash in src/ds41, GLM in src/glm, Qwen3.8-Flash-Next
# in src/qwen, the dense Qwen3.8-27B in src/qwen35) and the few libraries it links.
#
# Of the libraries this tree started from, exactly the objects ds41_generate links remain (traced with -Wl,--trace on
# 2026-10-18): the VRAM expert cache and VMM, pinned host memory, the CPU expert kernels, the HIP MMVQ / IQ kernels and
# ggml's MMQ instances for the prompt path.  The flags below are the ones those files were built with in the full
# tree, so the engine binary is the same.
#
# Build (AMD, ROCm; ggml comes prebuilt from third_party/llama.cpp/build-hip, see docs/ds4/AMD_HIP_NOTES.md):
#   cmake -S . -B build-hip-fused -DCMAKE_BUILD_TYPE=Release -DALMOND_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
#     -DALMOND_GGML_DIR=$PWD/third_party/llama.cpp -DALMOND_GGML_PREBUILT=$PWD/third_party/llama.cpp/build-hip \
#     -DALMOND_DSV41_HC_MIX=ON -DALMOND_DSV41_FQ_OP=ON
#   cmake --build build-hip-fused --target ds41_generate -j   (the executable: almond-engine)
cmake_minimum_required(VERSION 3.24)
project(almond VERSION 0.1.41 LANGUAGES CXX)
add_compile_definitions(ALMOND_VERSION="${PROJECT_VERSION}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(ALMOND_ENABLE_HIP "Build for wave32 AMD GPUs (gfx1100 validated)" ON)
option(ALMOND_PREFILL_MMQ "ggml's MMQ kernels for the prompt path's experts" ON)
option(ALMOND_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)
option(ALMOND_WERROR "Treat compiler warnings as errors" OFF)
set(ALMOND_GGML_DIR "" CACHE PATH "the llama.cpp checkout ggml comes from (third_party/llama.cpp, with tools/v41/ggml patches)")
set(ALMOND_GGML_PREBUILT "" CACHE PATH "an existing ggml build directory of ALMOND_GGML_DIR: link its ggml")
if(NOT ALMOND_ENABLE_HIP)
  message(FATAL_ERROR "Almond builds the HIP engine only (no CUDA or CPU-only path)")
endif()
if(NOT ALMOND_GGML_DIR OR NOT ALMOND_GGML_PREBUILT)
  message(FATAL_ERROR "set ALMOND_GGML_DIR and ALMOND_GGML_PREBUILT (third_party/llama.cpp and its build-hip)")
endif()

include(cmake/hip_backend.cmake)
set(_almond_gpu_runtime_target almond_hip_runtime)
set(_almond_gpu_include_directories ${ALMOND_HIP_COMPAT_INCLUDE_DIR})

# ggml's MMQ host API spelling (see src/prefill/moe_mmq.cu: ALMOND_MMQ_PREC_SRC1)
function(almond_mmq_api_version target mmq_dir)
  if(EXISTS "${mmq_dir}/mmq.cuh")
    file(READ "${mmq_dir}/mmq.cuh" _almond_mmq_h)
    if(_almond_mmq_h MATCHES "const ggml_prec prec_src1")
      target_compile_definitions(${target} PRIVATE ALMOND_MMQ_PREC_SRC1=1)
    endif()
  endif()
endfunction()

# ggml_backend_cuda_context has CUDA-graph members when ggml-hip was built with GGML_HIP_GRAPHS, and in almond-engine
# its destructor is ggml-hip's: every MMQ library that creates one (DeepSeek's, GLM's, Qwen's) must give it the same
# layout (without it the object was 4,336 bytes where ggml-hip's destructor reads 4,400)
function(almond_ggml_layout target)
  file(STRINGS "${ALMOND_GGML_PREBUILT}/CMakeCache.txt" _almond_hip_graphs REGEX "^GGML_HIP_GRAPHS:BOOL=ON$")
  if(_almond_hip_graphs)
    target_compile_definitions(${target} PRIVATE GGML_HIP_GRAPHS=1)
  endif()
endfunction()
add_library(almond_warnings INTERFACE)
target_compile_options(almond_warnings INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall> $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(ALMOND_WERROR)
  target_compile_options(almond_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Werror> $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

# the GGUF reader and scalar dequantizers (header-only)
add_library(almond_artifact INTERFACE)
target_include_directories(almond_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(almond_artifact INTERFACE almond_warnings)
add_library(almond_plan INTERFACE)
target_include_directories(almond_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(almond_plan INTERFACE almond_warnings)

# ---- ggml (prebuilt from third_party/llama.cpp) ----
enable_language(C)
find_package(Threads REQUIRED)
set(GGML_NATIVE ON CACHE BOOL "" FORCE)
include(${CMAKE_CURRENT_SOURCE_DIR}/tools/v41/cmake/ggml_prebuilt.cmake)

# ---- almond_core: pinned host memory, the memory probe ----
add_library(almond_core STATIC src/core/pinned.cu src/platform/memory.cpp)
target_include_directories(almond_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(almond_core PUBLIC almond_plan almond_warnings ${_almond_gpu_runtime_target})

# ---- almond_kernels: the HIP MMVQ and IQ expert kernels ----
add_library(almond_kernels STATIC src/kernels/cuda/iq_kernels.cu src/kernels/cuda/native_mmvq.cu)
target_include_directories(almond_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(almond_kernels PRIVATE third_party/ggml)
target_link_libraries(almond_kernels PUBLIC almond_artifact almond_core almond_warnings ${_almond_gpu_runtime_target})

# ---- almond_kernels_cpu: the CPU expert kernels and their thread pool ----
add_library(almond_kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp src/kernels/cpu/expert_layout.cpp
            src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
            src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/kq_avx2.cpp src/kernels/cpu/ptq1_0.cpp)
target_include_directories(almond_kernels_cpu PUBLIC include PRIVATE third_party/ggml)
set(_almond_avx512 "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mbmi2;-mf16c;-mfma")
set_source_files_properties(src/kernels/cpu/expert.cpp src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_almond_avx512}")
set_source_files_properties(src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/kq_avx2.cpp
                            PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
# AVX-VNNI copies of the AVX-2 kernels (target("avxvnni") per function, taken where cpu_avxvnni_ok())
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
check_cxx_source_compiles([=[
#include <immintrin.h>
__attribute__((target("avxvnni")))
static __m256i dots(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_dpwssd_avx_epi32(a, a, b), a, b); }
int main() {
    volatile int x = 1;
    return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] ALMOND_HAVE_AVXVNNI_INTRINSICS)
unset(CMAKE_REQUIRED_FLAGS)
if(ALMOND_HAVE_AVXVNNI_INTRINSICS)
  set_property(SOURCE src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/iq_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ALMOND_AVXVNNI=1)
endif()
target_link_libraries(almond_kernels_cpu PUBLIC ggml-cpu ggml-base)
target_compile_definitions(almond_kernels_cpu PUBLIC ALMOND_NATIVE_EXPERTS=1)

# ---- almond_engine: the VRAM expert cache and VMM ----
add_library(almond_engine STATIC src/core/expert_cache.cpp src/core/vmm.cpp)
target_include_directories(almond_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(almond_engine PUBLIC almond_core almond_kernels almond_kernels_cpu ${_almond_gpu_runtime_target})

# ---- almond_mmq: ggml's MMQ kernels for the prompt path's experts (pinned ggml tree, compiled as HIP) ----
if(ALMOND_PREFILL_MMQ)
  set(_almond_gg "${ALMOND_GGML_DIR}/ggml")
  set(_almond_mmq "${_almond_gg}/src/ggml-cuda")
  set(_almond_mmq_sources src/prefill/moe_mmq.cu src/prefill/ggml_cuda_host.cu "${_almond_mmq}/quantize.cu")
  # q2_k / q3_k / iq1_s: the opt-in ALMOND_MMQ_Q3K / ALMOND_MMQ_IQ1S (src/prefill/moe_mmq.cu)
  foreach(_t IN ITEMS q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0 q2_k q3_k iq1_s)
    list(APPEND _almond_mmq_sources "${_almond_mmq}/template-instances/mmq-instance-${_t}.cu")
  endforeach()
  set_source_files_properties(${_almond_mmq_sources} PROPERTIES LANGUAGE HIP)
  add_library(almond_mmq STATIC ${_almond_mmq_sources})
  target_include_directories(almond_mmq PRIVATE "${_almond_gg}/include" "${_almond_gg}/src" "${_almond_mmq}"
                                        PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  almond_mmq_api_version(almond_mmq "${_almond_mmq}")
  almond_ggml_layout(almond_mmq)
  target_compile_definitions(almond_mmq PRIVATE GGML_USE_HIP=1)
  target_link_libraries(almond_mmq PUBLIC ggml-base hip::host roc::hipblas)
endif()

# ---- the DeepSeek-V4.1 engine ----
include(${CMAKE_CURRENT_SOURCE_DIR}/src/ds41/v41_engine.cmake)

# GLM-5.3-Flash (src/glm: docs/ENGINE_PLAN.md) -> almond-glm
add_subdirectory(src/glm)
add_subdirectory(src/qwen)

# One executable (docs/ENGINE_PLAN.md, step 3): DeepSeek's engine target with GLM's path linked in (glm_program, its
# usage requirements kept out: each tree force-includes its own hip_compat/cuda_runtime.h), src/engine_main.cpp picks
# the path from the arguments
if(TARGET ds41_generate)
  add_library(glm_program STATIC src/glm/program/generate.cpp)
  target_include_directories(glm_program PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/glm/include/almond/glm/hip_compat)
  target_compile_definitions(glm_program PRIVATE ALMOND_VERSION="${PROJECT_VERSION}")
  target_link_libraries(glm_program PUBLIC glm_engine glm_prefill glm_spec glm_hip_runtime)
  target_sources(ds41_generate PRIVATE src/engine_main.cpp)
  # ALMOND_H2D_COUNTER: the host -> card bytes every engine copies, for the monitor (the cards report no PCIe traffic)
  target_sources(ds41_generate PRIVATE src/h2d_count.cpp)
  set_source_files_properties(src/h2d_count.cpp PROPERTIES LANGUAGE HIP)
  target_link_libraries(ds41_generate PRIVATE ${CMAKE_DL_LIBS})
  target_link_libraries(ds41_generate PRIVATE "$<LINK_ONLY:glm_program>")
  # Qwen3.8-Flash-Next's path (src/qwen), the same way: its own forced hip_compat/cuda_runtime.h, linked in only
  add_library(qwen_program STATIC src/qwen/program/generate.cpp)
  target_include_directories(qwen_program PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/qwen/include/almond/qwen/hip_compat)
  target_compile_definitions(qwen_program PRIVATE ALMOND_VERSION="${PROJECT_VERSION}")
  target_link_libraries(qwen_program PUBLIC qwen_engine qwen_prefill qwen_spec qwen_hip_runtime)
  target_link_libraries(ds41_generate PRIVATE "$<LINK_ONLY:qwen_program>")
  # the dense Qwen3.8-27B path (src/qwen35, GGUF architecture qwen35): ggml graphs on the prebuilt ggml / ggml-hip
  add_library(qwen35_program STATIC src/qwen35/qwen35.cpp src/grammar/gbnf.cpp)
  target_compile_definitions(qwen35_program PRIVATE ALMOND_VERSION="${PROJECT_VERSION}")
  target_link_libraries(qwen35_program PUBLIC ggml ggml-base)
  target_link_libraries(ds41_generate PRIVATE "$<LINK_ONLY:qwen35_program>")
  # Muse Glimmer 1.5 path (src/glimmer, GGUF architecture muse-glimmer): SWA+NoPE dense + DFlash2 + ViT
  add_library(glimmer_program STATIC src/glimmer/glimmer.cpp src/glimmer/glimmer_vision.cpp)
  target_compile_definitions(glimmer_program PRIVATE ALMOND_VERSION="${PROJECT_VERSION}")
  target_link_libraries(glimmer_program PUBLIC ggml ggml-base)
  target_link_libraries(ds41_generate PRIVATE "$<LINK_ONLY:glimmer_program>")
  # Mistral 5 Nano path (src/mistral, GGUF architecture nemochonk): 3-stream HC + GDP P=3 + Sparse MQA + MXFP4 MoE + MTP + Pixtral ViT
  set_source_files_properties(src/mistral/mistral_kernels.cu PROPERTIES LANGUAGE HIP)
  # Enable AVX-512 VNNI for Mistral's CPU MoE pool when supported by the build host (override with -DALMOND_MISTRAL_AVX512=ON/OFF)
  set(ALMOND_MISTRAL_AVX512 "AUTO" CACHE STRING "AVX-512 VNNI for mistral_cpu_moe.cpp (AUTO, ON, OFF)")
  set(_almond_mistral_use_avx512 FALSE)
  if(ALMOND_MISTRAL_AVX512 STREQUAL "ON")
    set(_almond_mistral_use_avx512 TRUE)
  elseif(ALMOND_MISTRAL_AVX512 STREQUAL "AUTO" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$" AND EXISTS "/proc/cpuinfo")
    file(READ "/proc/cpuinfo" _almond_cpuinfo)
    if(_almond_cpuinfo MATCHES "[ \t]avx512f[ \t\r\n]" AND _almond_cpuinfo MATCHES "[ \t]avx512bw[ \t\r\n]" AND _almond_cpuinfo MATCHES "[ \t]avx512_vnni[ \t\r\n]")
      set(_almond_mistral_use_avx512 TRUE)
    endif()
  endif()
  if(_almond_mistral_use_avx512)
    set(_almond_mistral_flags "-mavx512f;-mavx512bw;-mavx512vnni;-mavx512vl;-mavx512dq;-mf16c;-mfma")
    if(EXISTS "/proc/cpuinfo")
      file(READ "/proc/cpuinfo" _almond_cpuinfo_bf16)
      if(_almond_cpuinfo_bf16 MATCHES "[ \t]avx512_bf16[ \t\r\n]")
        set(_almond_mistral_flags "${_almond_mistral_flags};-mavx512bf16")
        message(STATUS "Mistral CPU MoE: AVX-512 VNNI + BF16 enabled")
      else()
        message(STATUS "Mistral CPU MoE: AVX-512 VNNI enabled")
      endif()
    else()
      message(STATUS "Mistral CPU MoE: AVX-512 VNNI enabled")
    endif()
    set_source_files_properties(src/mistral/mistral_cpu_moe.cpp PROPERTIES COMPILE_OPTIONS "${_almond_mistral_flags}")
  else()
    message(STATUS "Mistral CPU MoE: scalar fallback (no AVX-512 VNNI)")
  endif()
  add_library(mistral_program STATIC
      src/mistral/mistral_model.cpp
      src/mistral/mistral_cpu_moe.cpp
      src/mistral/mistral_vision.cpp
      src/mistral/mistral_kernels.cu
      src/mistral/mistral_engine.cpp)
  target_compile_definitions(mistral_program PRIVATE ALMOND_VERSION="${PROJECT_VERSION}")
  target_include_directories(mistral_program PRIVATE "${ALMOND_GGML_DIR}/ggml/src")
  target_link_libraries(mistral_program PUBLIC ggml ggml-base hip::host roc::hipblas Threads::Threads)
  target_link_libraries(ds41_generate PRIVATE "$<LINK_ONLY:mistral_program>")
  # Hy4-flash path (src/hy4, GGUF architecture hy_v4_flash): the engine on the cards (hy4_engine.cpp), its serve
  # protocol, and the CPU reference blocks with their tests (docs/hy4/GGUF_NOTES.md)
  add_library(hy4_program STATIC src/hy4/hy4_generate.cpp src/hy4/hy4_graph.cpp src/hy4/hy4_hc.cpp src/hy4/hy4_attn.cpp src/hy4/hy4_moe.cpp src/hy4/hy4_layer.cpp src/hy4/hy4_forward.cpp src/hy4/hy4_engine.cpp src/hy4/hy4_serve.cpp)
  target_include_directories(hy4_program PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4)
  target_compile_definitions(hy4_program PRIVATE ALMOND_VERSION="${PROJECT_VERSION}")
  target_link_libraries(hy4_program PUBLIC almond_artifact ggml ggml-base)
  # EXL3 (opt-in at run time: --exl3-experts, -m DIR with a pack): the kernels, the CPU decode and the pack reader in
  # src/exl3 (MIT, src/exl3/LICENSE), built with ALMOND_EXL3 (the default); OFF leaves the engine without them
  option(ALMOND_EXL3 "Build the EXL3 kernels and pack reader (src/exl3)" ON)
  add_library(hy4_exl3 STATIC src/hy4/hy4_exl3.cu)
  target_include_directories(hy4_exl3 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4)
  target_link_libraries(hy4_exl3 PUBLIC ggml-base ${_almond_gpu_runtime_target})
  if(ALMOND_EXL3)
    find_package(hipblas REQUIRED)
    find_package(rocblas REQUIRED)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    find_package(Threads REQUIRED)
    set(_exl3_inc ${CMAKE_CURRENT_SOURCE_DIR}/include)
    # the GPU kernels: CUDA spellings through the HIP shim, force-included as the original build did
    add_library(almond_exl3_gpu STATIC src/exl3/gpu/exl3.cu)
    set_source_files_properties(src/exl3/gpu/exl3.cu PROPERTIES LANGUAGE HIP)
    target_include_directories(almond_exl3_gpu BEFORE PUBLIC ${_exl3_inc}/almond/exl3/hip_compat ${_exl3_inc})
    target_compile_definitions(almond_exl3_gpu PUBLIC ALMOND_EXL3_USE_HIP=1 ALMOND_EXL3_WMMA_GFX11=1
                               "ALMOND_EXL3_HIP_ARCHS=\"${CMAKE_HIP_ARCHITECTURES}\"")
    target_link_libraries(almond_exl3_gpu PUBLIC hip::host roc::hipblas roc::rocblas)
    # the CPU decode and expert tier: their per-function ISA attributes, no global -mavx2
    add_library(almond_exl3_cpu STATIC src/exl3/cpu/exl3.cpp src/exl3/cpu/exl3_moe.cpp)
    target_include_directories(almond_exl3_cpu PUBLIC ${_exl3_inc})
    target_link_libraries(almond_exl3_cpu PUBLIC Threads::Threads)
    # the pack reader and the trunk image (-m DIR)
    add_library(hy4_pack STATIC src/hy4/hy4_pack.cpp src/exl3/hy4/pack_reader.cpp)
    target_compile_definitions(hy4_pack PRIVATE ALMOND_EXL3_HY4_EXL3=1)
    target_include_directories(hy4_pack PRIVATE ${_exl3_inc} ${CMAKE_CURRENT_SOURCE_DIR}/src/exl3/hy4)
    target_link_libraries(hy4_pack PUBLIC ggml-base almond_exl3_cpu OpenMP::OpenMP_CXX)
    target_compile_definitions(hy4_exl3 PRIVATE ALMOND_HY4_EXL3=1)
    target_include_directories(hy4_exl3 PRIVATE ${_exl3_inc})
    target_link_libraries(hy4_exl3 PUBLIC almond_exl3_gpu hy4_pack)
  else()
    target_sources(hy4_exl3 PRIVATE src/hy4/hy4_pack_stub.cpp)
  endif()
  target_link_libraries(hy4_program PUBLIC hy4_exl3)
  target_link_libraries(ds41_generate PRIVATE "$<LINK_ONLY:hy4_program>")
  add_executable(test_hy4_engram src/hy4/test_hy4_engram.cpp)
  target_include_directories(test_hy4_engram PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4)
  target_link_libraries(test_hy4_engram PRIVATE hy4_program)
  add_executable(test_hy4_graph src/hy4/test_hy4_graph.cpp)
  target_include_directories(test_hy4_graph PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4)
  target_link_libraries(test_hy4_graph PRIVATE hy4_program)
  add_executable(test_hy4_hc src/hy4/test_hy4_hc.cpp)
  target_include_directories(test_hy4_hc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4)
  target_link_libraries(test_hy4_hc PRIVATE hy4_program)
  add_executable(test_hy4_attn src/hy4/test_hy4_attn.cpp)
  target_include_directories(test_hy4_attn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4)
  target_link_libraries(test_hy4_attn PRIVATE hy4_program)
  add_executable(test_hy4_forward src/hy4/test_hy4_forward.cpp)
  target_include_directories(test_hy4_forward PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4)
  target_link_libraries(test_hy4_forward PRIVATE hy4_program)
  add_executable(test_hy4_layer src/hy4/test_hy4_layer.cpp)
  target_include_directories(test_hy4_layer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4)
  target_link_libraries(test_hy4_layer PRIVATE hy4_program)
  add_executable(test_hy4_moe src/hy4/test_hy4_moe.cpp)
  target_include_directories(test_hy4_moe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4)
  target_link_libraries(test_hy4_moe PRIVATE hy4_program)
  # the dense Q8_0 mat-vec on its own, so a kernel variant is read in seconds instead of a model load
  add_executable(bench_hy4_q8 src/hy4/bench_hy4_q8.cpp)
  target_link_libraries(bench_hy4_q8 PRIVATE ggml ggml-base)
  # and the host->card copy paths the expert staging uses, likewise on their own
  add_executable(bench_hy4_copy src/hy4/bench_hy4_copy.cu)
  target_link_libraries(bench_hy4_copy PRIVATE ${_almond_gpu_runtime_target})
  add_executable(test_hy4_attn_multi src/hy4/test_hy4_attn_multi.cpp)
  target_include_directories(test_hy4_attn_multi PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4)
  target_link_libraries(test_hy4_attn_multi PRIVATE hy4_program)
  set_target_properties(ds41_generate PROPERTIES OUTPUT_NAME almond-engine)
endif()
