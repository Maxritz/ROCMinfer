cmake_minimum_required(VERSION 3.24)

# RocmInfer: AMD-native LLM inference engine for ROCm/HIP on RDNA2-class GPUs.
# Every target is explicit; nothing is discovered at runtime except the device.

set(ROCM_PATH "C:/Rocm10" CACHE PATH "ROCm installation root")
set(ROCMINFER_GPU_ARCHS "gfx1031" CACHE STRING "HIP offload architectures")

# ROCm ships its own clang; use it for C++ and for HIP sources (compiled with -x hip).
if(EXISTS "${ROCM_PATH}")
  set(CMAKE_CXX_COMPILER "${ROCM_PATH}/lib/llvm/bin/clang++.exe" CACHE FILEPATH "C++ compiler")
  set(CMAKE_C_COMPILER "${ROCM_PATH}/lib/llvm/bin/clang.exe" CACHE FILEPATH "C compiler")
  list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")
endif()

# Windows resource compiler (Windows SDK), required when the C/C++ compiler is Clang.
if(WIN32 AND NOT CMAKE_RC_COMPILER)
  file(GLOB _rocminfer_rc_candidates "C:/Program Files (x86)/Windows Kits/10/bin/*/x64/rc.exe")
  if(_rocminfer_rc_candidates)
    list(SORT _rocminfer_rc_candidates)
    list(GET _rocminfer_rc_candidates -1 _rocminfer_rc)
    set(CMAKE_RC_COMPILER "${_rocminfer_rc}" CACHE FILEPATH "Windows resource compiler")
  endif()
endif()

project(rocminfer LANGUAGES C CXX)

# The runtime uses std::getenv for its documented ROCMINFER_RDNA2_* policy switches.
# MSVC/clang-cl deprecate getenv via _CRT_INSECURE_DEPRECATE; disable that non-standard
# warning so the build is warning-clean without rewriting every policy lookup.
add_compile_definitions(_CRT_SECURE_NO_WARNINGS)

find_package(Threads REQUIRED)
# Vendored xgrammar: grammar compilation for constrained decoding.
add_subdirectory(third_party/xgrammar)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(ROCMINFER_BUILD_TESTS "Build the test executables" ON)
option(ROCMINFER_WERROR "Treat warnings as errors" OFF)
option(ROCMINFER_HIP_OFFLOAD_LTO "Enable HIP device link-time optimization (slow on Windows)" OFF)
option(ROCMINFER_USE_ROCBLAS "Link rocBLAS for dense GEMM dispatch" OFF)
option(ROCMINFER_USE_HIPBLASLT "Link hipBLASLt for dense GEMM dispatch" OFF)
option(ROCMINFER_USE_HIPCUB "Use hipCUB for device reductions" OFF)
option(ROCMINFER_USE_ROCRAND "Use rocRAND for sampling" OFF)

# llama-jinja: pure C++ Jinja engine used by the ported text frontend.
add_library(rocminfer_jinja
  third_party/llama-jinja/jinja/json.cpp
  third_party/llama-jinja/jinja/lexer.cpp
  third_party/llama-jinja/jinja/parser.cpp
  third_party/llama-jinja/jinja/runtime.cpp
  third_party/llama-jinja/jinja/string.cpp
  third_party/llama-jinja/jinja/unicode.cpp
  third_party/llama-jinja/jinja/value.cpp
)
target_include_directories(rocminfer_jinja PUBLIC third_party/llama-jinja)
target_include_directories(rocminfer_jinja PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
# MSVC has no localtime_r; the shim maps it (same one the ported engine uses).
if(WIN32)
  target_compile_options(rocminfer_jinja PRIVATE
    -include "${CMAKE_CURRENT_SOURCE_DIR}/src/text/win_time_shim.h")
endif()

# utf8proc: pure C unicode tables used by the ported text frontend.
add_library(rocminfer_utf8proc third_party/utf8proc/utf8proc.c)
target_include_directories(rocminfer_utf8proc PUBLIC third_party/utf8proc)
target_compile_definitions(rocminfer_utf8proc PUBLIC UTF8PROC_STATIC)
# llama-jinja calls utf8proc_*; link it so the static library's `dllimport` declarations
# resolve to the bundled utf8proc definitions instead of emitting LNK4217 warnings.
target_link_libraries(rocminfer_jinja PUBLIC rocminfer_utf8proc)

# libmdbx: embedded key-value store (LMDB successor) for the Model Intelligence
# Profile and adaptive state. Vendored single-file amalgamation.
add_library(rocminfer_mdbx third_party/libmdbx/mdbx.c)
target_include_directories(rocminfer_mdbx PUBLIC third_party/libmdbx)
target_compile_definitions(rocminfer_mdbx PUBLIC MDBX_BUILDING_LIBRARY=1)
# libmdbx emits a #pragma message ("Build flags undefined. Please use correct build script")
# unless a build-flags string literal is compiled in; provide the RocmInfer CMake build tag.
target_compile_definitions(rocminfer_mdbx PRIVATE "MDBX_BUILD_FLAGS=\"rocminfer-cmake\"")
if(WIN32)
  target_link_libraries(rocminfer_mdbx PUBLIC ws2_32 advapi32 ntdll)
endif()

set(ROCMINFER_HIP_FLAGS
    "-x;hip;--offload-arch=${ROCMINFER_GPU_ARCHS}"
    "--rocm-path=${ROCM_PATH}"
    "--rocm-device-lib-path=${ROCM_PATH}/lib/llvm/amdgcn/bitcode")
if(ROCMINFER_HIP_OFFLOAD_LTO)
  list(APPEND ROCMINFER_HIP_FLAGS "-foffload-lto=full")
else()
  # ROCm's Windows HIP driver can otherwise invoke a full device LTO link even
  # when the cache says LTO is off. Make the default explicit on every HIP TU.
  list(APPEND ROCMINFER_HIP_FLAGS "-fno-offload-lto")
endif()

find_library(ROCMINFER_AMD_HIP64 amdhip64 HINTS "${ROCM_PATH}/lib" REQUIRED)

# The Q8 tuning module is intentionally a standalone gfx1031 code object: it
# must be loadable through hipModuleLoad and must not be hidden inside the main
# DLL's HIP fat binary. Build it from source on every clean/current build so a
# changed kernel can never silently benchmark against a stale HSACO.
if("gfx1031" IN_LIST ROCMINFER_GPU_ARCHS)
  # Visual Studio's generated custom-build rules can substitute the MSVC
  # frontend for CMAKE_CXX_COMPILER here, even when ROCm clang++ was selected
  # for the project. Resolve and invoke the ROCm driver explicitly: cl.exe
  # accepts neither -x hip nor the AMD offload options and silently emits no
  # HSACO input for the next bundler step.
  find_program(ROCMINFER_HIP_CLANG NAMES clang++.exe clang++
    HINTS "${ROCM_PATH}/lib/llvm/bin" REQUIRED)
  find_program(ROCMINFER_CLANG_OFFLOAD_BUNDLER clang-offload-bundler.exe
    HINTS "${ROCM_PATH}/lib/llvm/bin" REQUIRED)
  set(ROCMINFER_Q8_HSACO_BUNDLE
      "${CMAKE_CURRENT_BINARY_DIR}/rocminfer_q8_gfx1031.bundle")
  set(ROCMINFER_Q8_HSACO
      "${CMAKE_CURRENT_BINARY_DIR}/rocminfer_q8_gfx1031.hsaco")
  add_custom_command(
    OUTPUT "${ROCMINFER_Q8_HSACO}"
    BYPRODUCTS "${ROCMINFER_Q8_HSACO_BUNDLE}"
    COMMAND "${ROCMINFER_HIP_CLANG}"
      -x hip --offload-device-only --offload-arch=gfx1031
      "--rocm-path=${ROCM_PATH}"
      "--rocm-device-lib-path=${ROCM_PATH}/lib/llvm/amdgcn/bitcode"
      -O3 -std=c++20 -D__HIP_PLATFORM_AMD__=1
      "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
      "-I${CMAKE_CURRENT_SOURCE_DIR}/src"
      "-I${ROCM_PATH}/include"
      -c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/q8_hsaco_kernels.hip"
      -o "${ROCMINFER_Q8_HSACO_BUNDLE}"
    COMMAND "${ROCMINFER_CLANG_OFFLOAD_BUNDLER}"
      -unbundle -type=o
      -targets=hipv4-amdgcn-amd-amdhsa--gfx1031
      "-input=${ROCMINFER_Q8_HSACO_BUNDLE}"
      "-output=${ROCMINFER_Q8_HSACO}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/q8_hsaco_kernels.hip"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/ggml_quant.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/device_math.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/core/trace_device.cuh"
    COMMENT "Building standalone gfx1031 Q8 HSACO (device LTO not used)"
    VERBATIM)
  add_custom_target(rocminfer_q8_hsaco DEPENDS "${ROCMINFER_Q8_HSACO}")
endif()

# A stale HIP runtime in System32 can shadow ROCm's; stage the runtime DLLs next
# to each executable so the built binary always runs against the ROCm it linked.
function(rocminfer_stage_runtime target)
  if(TARGET rocminfer_q8_hsaco)
    add_dependencies(${target} rocminfer_q8_hsaco)
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              "${ROCMINFER_Q8_HSACO}" "$<TARGET_FILE_DIR:${target}>/")
  endif()
  foreach(_dll amdhip64_7.dll amd_comgr.dll rocm_kpack.dll)
    if(EXISTS "${ROCM_PATH}/bin/${_dll}")
      add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ROCM_PATH}/bin/${_dll}" "$<TARGET_FILE_DIR:${target}>/")
    endif()
  endforeach()
endfunction()

# Core: device, streams, memory tiers, tracing. No model knowledge.
add_library(rocminfer_core
  src/core/device.cpp
  src/core/trace.cpp
  src/core/fill.hip
  src/core/trace_probe.hip
)
target_include_directories(rocminfer_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
  "${ROCM_PATH}/include"
)
target_link_libraries(rocminfer_core PUBLIC "${ROCMINFER_AMD_HIP64}")
target_compile_definitions(rocminfer_core PUBLIC
  ROCMINFER_ROCM_ROOT_STRING="${ROCM_PATH}"
  __HIP_PLATFORM_AMD__=1
)
# HIP translation units are ordinary C++ sources compiled with -x hip.
set_source_files_properties(src/core/fill.hip src/core/trace_probe.hip PROPERTIES
  LANGUAGE CXX
  COMPILE_OPTIONS "${ROCMINFER_HIP_FLAGS}")
if(ROCMINFER_WERROR)
  target_compile_options(rocminfer_core PRIVATE -Werror)
endif()

# Optional ROCm math backends, linked only when the option is on so the default
# build stays self-contained and every dependency is explicit.
if(ROCMINFER_USE_ROCBLAS)
  target_link_directories(rocminfer_core PUBLIC "${ROCM_PATH}/lib")
  target_link_libraries(rocminfer_core PUBLIC rocblas)
  target_compile_definitions(rocminfer_core PUBLIC ROCMINFER_HAS_ROCBLAS=1)
endif()
if(ROCMINFER_USE_HIPBLASLT)
  find_path(HIPBLASLT_INCLUDE_DIR hipblaslt/hipblaslt.h HINTS "${ROCM_PATH}/include")
  find_library(HIPBLASLT_LIBRARY hipblaslt HINTS "${ROCM_PATH}/lib")
  if(HIPBLASLT_INCLUDE_DIR AND HIPBLASLT_LIBRARY)
    target_include_directories(rocminfer_core PUBLIC "${HIPBLASLT_INCLUDE_DIR}")
    target_link_libraries(rocminfer_core PUBLIC "${HIPBLASLT_LIBRARY}")
    target_compile_definitions(rocminfer_core PUBLIC ROCMINFER_HAS_HIPBLASLT=1)
  else()
    message(WARNING "hipBLASLt requested but not found under ${ROCM_PATH}")
  endif()
endif()
if(ROCMINFER_USE_HIPCUB)
  target_link_libraries(rocminfer_core PUBLIC hipcub)
  target_compile_definitions(rocminfer_core PUBLIC ROCMINFER_HAS_HIPCUB=1)
endif()
if(ROCMINFER_USE_ROCRAND)
  target_link_libraries(rocminfer_core PUBLIC rocrand)
  target_compile_definitions(rocminfer_core PUBLIC ROCMINFER_HAS_ROCRAND=1)
endif()

# Artifact: GGUF framing and metadata. No HIP dependency.
add_library(rocminfer_artifact
  src/artifact/gguf.cpp
  src/artifact/mapped_file.cpp
  src/artifact/ds_io.cpp
)
target_include_directories(rocminfer_artifact PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
)

# Text frontend: tokenizer and chat templates. Pure host code.
file(GLOB ROCMINFER_TEXT_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/text/*.cpp")
add_library(rocminfer_text ${ROCMINFER_TEXT_SOURCES})
target_include_directories(rocminfer_text PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/xgrammar/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/xgrammar/cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/xgrammar/3rdparty/dlpack/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama-jinja")
target_include_directories(rocminfer_text PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
)
target_link_libraries(rocminfer_text PUBLIC rocminfer_artifact rocminfer_jinja rocminfer_utf8proc)
file(GLOB ROCMINFER_CLANG_RT2 "${ROCM_PATH}/lib/llvm/lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib")
if(ROCMINFER_CLANG_RT2)
  target_link_libraries(rocminfer_text PUBLIC ${ROCMINFER_CLANG_RT2})
endif()

add_executable(rocminfer_tokenize tools/tokenize.cpp)
target_link_libraries(rocminfer_tokenize PRIVATE rocminfer_text)

# First end-to-end executable of the new tree: prompt text -> generated text.
add_executable(rocminfer_run tools/run.cpp)
target_link_libraries(rocminfer_run PRIVATE rocminfer_engine)
rocminfer_stage_runtime(rocminfer_run)

# Offline lossless trellis tile retiling tool (V3 §3).
# Retiles trellis-coded expert tiles from word-major to lane-major layout
# for better GPU memory coalescing. Lossless — round-trip verified.
add_executable(rocminfer_retile tools/retile.cpp)
target_include_directories(rocminfer_retile PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")

# Kernel test harness: plugs into each HIP kernel, measures timing, bandwidth,
# and TOPS/TFLOPS with HIP events. Standalone — no model required.
add_executable(rocminfer_bench_h2d tools/bench_h2d.cpp)
target_link_libraries(rocminfer_bench_h2d PRIVATE rocminfer_engine)

add_executable(rocminfer_bench_kernel tools/bench_kernel.cpp)
target_link_libraries(rocminfer_bench_kernel PRIVATE rocminfer_engine)
target_include_directories(rocminfer_bench_kernel PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
rocminfer_stage_runtime(rocminfer_bench_kernel)

# Performance chase harness: roofline model, parameter sweeps, A/B env-var
# comparison, and kernel ranking by distance from the device's theoretical peak.
# Used to systematically chase optimization headroom. Standalone — no model.
add_executable(rocminfer_perf_chase tools/perf_chase.cpp)
target_link_libraries(rocminfer_perf_chase PRIVATE rocminfer_engine)
target_include_directories(rocminfer_perf_chase PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
rocminfer_stage_runtime(rocminfer_perf_chase)

# End-to-end A/B comparison: runs the full engine with env=0 vs env=1 to
# measure the real tok/s impact of runtime-level optimization knobs (attention
# modes, KV strategies, MoE policies). Requires a model file.
add_executable(rocminfer_perf_ab tools/perf_ab.cpp)
target_link_libraries(rocminfer_perf_ab PRIVATE rocminfer_engine)
rocminfer_stage_runtime(rocminfer_perf_ab)

# OpenAI/Anthropic-compatible server over the engine.
add_library(rocminfer_httplib INTERFACE)
target_include_directories(rocminfer_httplib INTERFACE third_party/cpp-httplib)
add_executable(rocminfer_serve tools/serve.cpp)
target_link_libraries(rocminfer_serve PRIVATE rocminfer_engine rocminfer_httplib)
target_link_libraries(rocminfer_serve PRIVATE ws2_32)
rocminfer_stage_runtime(rocminfer_serve)

# RocmInfer engine is now the composition of the migrated layers.
add_library(rocminfer_engine INTERFACE)
target_link_libraries(rocminfer_engine INTERFACE
  rocminfer_core
  rocminfer_artifact
  rocminfer_ops
  rocminfer_runtime
  rocminfer_families
  rocminfer_adaptive
  rocminfer_text
  rocminfer_utf8proc
  rocminfer_jinja
  rocminfer_xgrammar
  Threads::Threads
  "${ROCMINFER_AMD_HIP64}")
target_include_directories(rocminfer_engine INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
  "${ROCM_PATH}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/xgrammar/cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson")
target_compile_definitions(rocminfer_engine INTERFACE
  ROCMINFER_ROCM_ROOT_STRING="${ROCM_PATH}"
  __HIP_PLATFORM_AMD__=1)
if(WIN32)
  target_compile_definitions(rocminfer_engine INTERFACE _DLL _MT)
  target_compile_options(rocminfer_engine INTERFACE -Xclang --dependent-lib=msvcrt)
endif()
file(GLOB ROCMINFER_CLANG_RT "${ROCM_PATH}/lib/llvm/lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib")
if(ROCMINFER_CLANG_RT)
  target_link_libraries(rocminfer_engine INTERFACE ${ROCMINFER_CLANG_RT})
endif()

# Unified verification / benchmark harness (docs/HARNESS_GAP_MAP.md, HARNESS_SPEC Rev 0.3).
# Compiled as HIP because it contains the calibration kernels.
add_executable(rocminfer_harness tools/harness.cpp)
target_link_libraries(rocminfer_harness PRIVATE rocminfer_engine)
target_include_directories(rocminfer_harness PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
set_source_files_properties(tools/harness.cpp PROPERTIES
  LANGUAGE CXX
  COMPILE_OPTIONS "${ROCMINFER_HIP_FLAGS}")
rocminfer_stage_runtime(rocminfer_harness)

if(ROCMINFER_BUILD_TESTS)
  enable_testing()
  add_executable(rocminfer_test_device tests/core/test_device.cpp)
  target_link_libraries(rocminfer_test_device PRIVATE rocminfer_core)
  rocminfer_stage_runtime(rocminfer_test_device)
  add_test(NAME core_device COMMAND rocminfer_test_device)

  add_executable(rocminfer_test_trace tests/core/test_trace.cpp)
  target_link_libraries(rocminfer_test_trace PRIVATE rocminfer_core)
  rocminfer_stage_runtime(rocminfer_test_trace)
  add_test(NAME core_trace COMMAND rocminfer_test_trace)

  add_executable(rocminfer_test_gguf tests/artifact/test_gguf.cpp)
  target_link_libraries(rocminfer_test_gguf PRIVATE rocminfer_artifact)
  add_test(NAME artifact_gguf COMMAND rocminfer_test_gguf)

  add_executable(rocminfer_test_tokenizer tests/text/test_tokenizer.cpp)
  target_link_libraries(rocminfer_test_tokenizer PRIVATE rocminfer_text)
  add_test(NAME text_tokenizer COMMAND rocminfer_test_tokenizer)

  add_executable(rocminfer_test_grammar tests/text/test_grammar.cpp)
  target_link_libraries(rocminfer_test_grammar PRIVATE rocminfer_engine)
  target_include_directories(rocminfer_test_grammar PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/xgrammar/include")
  add_test(NAME text_grammar COMMAND rocminfer_test_grammar)

  add_executable(rocminfer_test_unicode tests/text/test_unicode.cpp)
  target_link_libraries(rocminfer_test_unicode PRIVATE rocminfer_text)
  add_test(NAME text_unicode COMMAND rocminfer_test_unicode)

  # SieveTok fast-path correctness test (validates whole-token lookup == BPE merges).
  add_executable(rocminfer_test_tokenizer_fast_path tests/text/test_tokenizer_fast_path.cpp)
  target_link_libraries(rocminfer_test_tokenizer_fast_path PRIVATE rocminfer_text)
  add_test(NAME text_tokenizer_fast_path COMMAND rocminfer_test_tokenizer_fast_path)

  add_executable(rocminfer_test_jinja tests/text/test_jinja.cpp)
  target_link_libraries(rocminfer_test_jinja PRIVATE rocminfer_text)
  add_test(NAME text_jinja COMMAND rocminfer_test_jinja)

  add_executable(rocminfer_test_chat_template tests/text/test_chat_template.cpp)
  target_link_libraries(rocminfer_test_chat_template PRIVATE rocminfer_text)
  add_test(NAME text_chat_template COMMAND rocminfer_test_chat_template)

  add_executable(rocminfer_test_adaptive tests/adaptive/test_adaptive.cpp)
  target_link_libraries(rocminfer_test_adaptive PRIVATE rocminfer_adaptive
    "C:/Rocm10/lib/llvm/lib/clang/24/lib/windows/clang_rt.builtins-x86_64.lib")
  target_include_directories(rocminfer_test_adaptive PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/libmdbx"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
  rocminfer_stage_runtime(rocminfer_test_adaptive)
  add_test(NAME adaptive COMMAND rocminfer_test_adaptive)

  add_executable(rocminfer_test_riscv tests/adaptive/test_riscv.cpp)
  target_link_libraries(rocminfer_test_riscv PRIVATE rocminfer_adaptive)
  target_include_directories(rocminfer_test_riscv PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
  rocminfer_stage_runtime(rocminfer_test_riscv)
  add_test(NAME riscv COMMAND rocminfer_test_riscv)
endif()

# Adaptive self-improving inference plane (observation, MIP, ARLS, AIRS, URIM, MERM, KIAE, IVAC).
file(GLOB ROCMINFER_ADAPTIVE_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/adaptive/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/adaptive/*/*.cpp")
add_library(rocminfer_adaptive ${ROCMINFER_ADAPTIVE_SOURCES})
target_include_directories(rocminfer_adaptive PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
  third_party
)
target_link_libraries(rocminfer_adaptive PUBLIC rocminfer_core rocminfer_mdbx rocminfer_artifact)
target_include_directories(rocminfer_adaptive PUBLIC third_party/libmdbx)

# MoE streaming components: exact expert layout/store, bounded residency policy and
# event-gated prefill staging. Pure C++/HIP; no sidecar format.
file(GLOB ROCMINFER_MOE_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/moe/*.cpp")
add_library(rocminfer_moe ${ROCMINFER_MOE_SOURCES})
target_include_directories(rocminfer_moe PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
)
target_link_libraries(rocminfer_moe PUBLIC rocminfer_core rocminfer_artifact rocminfer_ops)

# Families: one directory per model family.
file(GLOB ROCMINFER_FAMILIES_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/families/*/*.cpp")
add_library(rocminfer_families ${ROCMINFER_FAMILIES_SOURCES}
  src/families/registry.cpp)
target_include_directories(rocminfer_families PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
)
target_link_libraries(rocminfer_families PUBLIC rocminfer_core rocminfer_artifact rocminfer_runtime)

# Runtime: weight cache, envelope planner, batching, family dispatch.
file(GLOB ROCMINFER_RUNTIME_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/*.cpp")
add_library(rocminfer_runtime ${ROCMINFER_RUNTIME_SOURCES})
target_include_directories(rocminfer_runtime PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
)
target_link_libraries(rocminfer_runtime PUBLIC rocminfer_core rocminfer_artifact rocminfer_ops rocminfer_adaptive rocminfer_moe)

# Ops: closed mathematical kernels over the type registry.
file(GLOB ROCMINFER_OPS_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/*.hip")
# This source is compiled once by the device-only HSACO rule above, not again
# into rocminfer_ops; runtime dispatch loads the standalone code object.
list(FILTER ROCMINFER_OPS_SOURCES EXCLUDE REGEX "/q8_hsaco_kernels\\.hip$")
add_library(rocminfer_ops ${ROCMINFER_OPS_SOURCES})
target_include_directories(rocminfer_ops PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
)
target_link_libraries(rocminfer_ops PUBLIC rocminfer_core)
foreach(_ops_src IN LISTS ROCMINFER_OPS_SOURCES)
  if(_ops_src MATCHES "\\.hip$")
    set_source_files_properties(${_ops_src} PROPERTIES
      LANGUAGE CXX
      COMPILE_OPTIONS "${ROCMINFER_HIP_FLAGS}")
  endif()
endforeach()

if(ROCMINFER_BUILD_TESTS)
  add_executable(rocminfer_test_types tests/ops/test_types.cpp)
  target_link_libraries(rocminfer_test_types PRIVATE rocminfer_ops rocminfer_artifact)
  add_test(NAME ops_types COMMAND rocminfer_test_types)

  add_executable(rocminfer_test_quant_coverage tests/ops/test_quant_coverage.cpp)
  target_link_libraries(rocminfer_test_quant_coverage PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_quant_coverage)
  add_test(NAME ops_quant_coverage COMMAND rocminfer_test_quant_coverage)

  add_executable(rocminfer_test_rdna2_gemv_probe tests/ops/test_rdna2_gemv_probe.hip)
  target_link_libraries(rocminfer_test_rdna2_gemv_probe PRIVATE rocminfer_core)
  set_source_files_properties(tests/ops/test_rdna2_gemv_probe.hip PROPERTIES
    LANGUAGE CXX COMPILE_OPTIONS "${ROCMINFER_HIP_FLAGS}")
  rocminfer_stage_runtime(rocminfer_test_rdna2_gemv_probe)
  add_test(NAME ops_rdna2_gemv_probe COMMAND rocminfer_test_rdna2_gemv_probe)

  add_executable(rocminfer_test_rdna2_wgp_local_scmu tests/ops/test_rdna2_wgp_local_scmu.hip)
  target_link_libraries(rocminfer_test_rdna2_wgp_local_scmu PRIVATE rocminfer_core)
  set_source_files_properties(tests/ops/test_rdna2_wgp_local_scmu.hip PROPERTIES
    LANGUAGE CXX COMPILE_OPTIONS "${ROCMINFER_HIP_FLAGS}")
  rocminfer_stage_runtime(rocminfer_test_rdna2_wgp_local_scmu)
  add_test(NAME ops_rdna2_wgp_local_scmu COMMAND rocminfer_test_rdna2_wgp_local_scmu)
  set_tests_properties(ops_rdna2_wgp_local_scmu PROPERTIES TIMEOUT 60)

  add_executable(rocminfer_test_q8_tiled tests/ops/test_q8_tiled.cpp)
  target_link_libraries(rocminfer_test_q8_tiled PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_q8_tiled)
  add_test(NAME ops_q8_tiled COMMAND rocminfer_test_q8_tiled)

  add_executable(rocminfer_test_attention_oracles tests/ops/test_attention_oracles.cpp)
  target_link_libraries(rocminfer_test_attention_oracles PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_attention_oracles)
  add_test(NAME ops_attention_oracles COMMAND rocminfer_test_attention_oracles)

  add_executable(rocminfer_test_grouped_moe_oracles tests/ops/test_grouped_moe_oracles.cpp)
  target_link_libraries(rocminfer_test_grouped_moe_oracles PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_grouped_moe_oracles)
  add_test(NAME ops_grouped_moe_oracles COMMAND rocminfer_test_grouped_moe_oracles)

  add_executable(rocminfer_test_adapter tests/harness/test_adapter.cpp)
  target_link_libraries(rocminfer_test_adapter PRIVATE rocminfer_ops)
  target_include_directories(rocminfer_test_adapter PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
  rocminfer_stage_runtime(rocminfer_test_adapter)

  add_executable(rocminfer_test_matmul_oracles tests/ops/test_matmul_oracles.cpp)
  target_link_libraries(rocminfer_test_matmul_oracles PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_matmul_oracles)
  add_test(NAME ops_matmul_oracles COMMAND rocminfer_test_matmul_oracles)

  add_executable(rocminfer_test_batch_invariance tests/ops/test_batch_invariance.cpp)
  target_link_libraries(rocminfer_test_batch_invariance PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_batch_invariance)
  add_test(NAME ops_batch_invariance COMMAND rocminfer_test_batch_invariance)
  set_tests_properties(ops_batch_invariance PROPERTIES TIMEOUT 60)

  # Neutrino/Fermion trellis HIP regression: batched-vs-single expert matmul,
  # ordered route reduction, and legacy atomic-scatter drift. Keep a timeout so
  # a driver/kernel regression cannot leave CTest waiting indefinitely.
  add_executable(rocminfer_test_trellis_batch tests/ops/test_trellis_batch.cpp)
  target_link_libraries(rocminfer_test_trellis_batch PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_trellis_batch)
  add_test(NAME ops_trellis_batch COMMAND rocminfer_test_trellis_batch)
  set_tests_properties(ops_trellis_batch PROPERTIES TIMEOUT 60)

  # Neutrino native-bit attention/output matrix primitive; verifies the packed
  # NF3/NF4/NF5 word layout and per-group scales against a scalar oracle.
  add_executable(rocminfer_test_inkling_nf tests/ops/test_inkling_nf.cpp)
  target_link_libraries(rocminfer_test_inkling_nf PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_inkling_nf)
  add_test(NAME ops_inkling_nf COMMAND rocminfer_test_inkling_nf)
  set_tests_properties(ops_inkling_nf PROPERTIES TIMEOUT 60)

  add_executable(rocminfer_bench_matmul_dispatch tests/ops/bench_matmul_dispatch.cpp)
  target_link_libraries(rocminfer_bench_matmul_dispatch PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_bench_matmul_dispatch)

  add_executable(rocminfer_test_kernel_policy tests/ops/test_kernel_policy.cpp)
  target_include_directories(rocminfer_test_kernel_policy PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
  add_test(NAME ops_kernel_policy COMMAND rocminfer_test_kernel_policy)

  add_executable(rocminfer_test_moe_streaming tests/moe/test_moe_streaming.cpp)
  target_link_libraries(rocminfer_test_moe_streaming PRIVATE rocminfer_moe)
  target_include_directories(rocminfer_test_moe_streaming PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
  rocminfer_stage_runtime(rocminfer_test_moe_streaming)
  add_test(NAME moe_streaming COMMAND rocminfer_test_moe_streaming)

  add_executable(rocminfer_test_tiered_cache tests/moe/test_tiered_cache.cpp)
  target_link_libraries(rocminfer_test_tiered_cache PRIVATE rocminfer_moe)
  target_include_directories(rocminfer_test_tiered_cache PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
  rocminfer_stage_runtime(rocminfer_test_tiered_cache)
  add_test(NAME moe_tiered_cache COMMAND rocminfer_test_tiered_cache)

  # Trellis decode correctness oracle (V3 §10 stop/go gate).
  # CPU-only: validates the Fermion/Neutrino-2 trellis code decoder against an
  # independent reference. No HIP dependency — includes ggml_host.h inline.
  add_executable(rocminfer_test_trellis_decode tests/ops/test_trellis_decode.cpp)
  target_include_directories(rocminfer_test_trellis_decode PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
  add_test(NAME ops_trellis_decode COMMAND rocminfer_test_trellis_decode)

  # CPU-only stored-block dequant/dot consistency oracle. Catches host decoder
  # layout drift without requiring a GPU or allocating a model-sized FP32 copy.
  add_executable(rocminfer_test_host_dequant tests/ops/test_host_dequant.cpp)
  target_include_directories(rocminfer_test_host_dequant PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
  add_test(NAME ops_host_dequant COMMAND rocminfer_test_host_dequant)

  add_test(NAME pure_rocm COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_pure_rocm.cmake)
endif()




