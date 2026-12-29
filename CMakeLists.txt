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

option(ROCMINFER_BUILD_TESTS "Build the test executables and benchmarks" OFF)
option(ROCMINFER_WERROR "Treat warnings as errors" OFF)
option(ROCMINFER_USE_ROCBLAS "Link rocBLAS for dense GEMM dispatch" OFF)
option(ROCMINFER_USE_HIPBLASLT "Link hipBLASLt for dense GEMM dispatch" OFF)
option(ROCMINFER_USE_HIPCUB "Use hipCUB for device reductions" OFF)
option(ROCMINFER_USE_ROCRAND "Use rocRAND for sampling" OFF)
# HIP device LTO is intentionally disabled for this ABI/module build. FORCE also
# clears a stale ON value from build directories configured by earlier revisions.
set(ROCMINFER_HIP_OFFLOAD_LTO OFF CACHE BOOL "HIP device LTO is disabled" FORCE)
set(ROCMINFER_HIP_OPT_LEVEL "3" CACHE STRING "HIP optimization level (1, 2 or 3)")
set_property(CACHE ROCMINFER_HIP_OPT_LEVEL PROPERTY STRINGS 1 2 3)
if(NOT ROCMINFER_HIP_OPT_LEVEL MATCHES "^[123]$")
  message(FATAL_ERROR "ROCMINFER_HIP_OPT_LEVEL must be 1, 2 or 3")
endif()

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
    "--rocm-device-lib-path=${ROCM_PATH}/lib/llvm/amdgcn/bitcode"
    "-O${ROCMINFER_HIP_OPT_LEVEL}"
    "-fno-offload-lto")

find_library(ROCMINFER_AMD_HIP64 amdhip64 HINTS "${ROCM_PATH}/lib" REQUIRED)

# A stale HIP runtime in System32 can shadow ROCm's; stage the runtime DLLs next
# to each executable so the built binary always runs against the ROCm it linked.
function(rocminfer_stage_runtime target)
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
if(ROCMINFER_BUILD_TESTS)
  enable_testing()
  add_executable(rocminfer_test_device tests/core/test_device.cpp)
  target_link_libraries(rocminfer_test_device PRIVATE rocminfer_core)
  rocminfer_stage_runtime(rocminfer_test_device)
  add_test(NAME core_device COMMAND rocminfer_test_device)
  set_tests_properties(core_device PROPERTIES RUN_SERIAL TRUE TIMEOUT 60)

  add_executable(rocminfer_test_trace tests/core/test_trace.cpp)
  target_link_libraries(rocminfer_test_trace PRIVATE rocminfer_core)
  rocminfer_stage_runtime(rocminfer_test_trace)
  add_test(NAME core_trace COMMAND rocminfer_test_trace)

  add_executable(rocminfer_test_gguf tests/artifact/test_gguf.cpp)
  target_link_libraries(rocminfer_test_gguf PRIVATE rocminfer_artifact)
  add_test(NAME artifact_gguf COMMAND rocminfer_test_gguf)

  add_executable(rocminfer_test_mapped_file tests/artifact/test_mapped_file.cpp)
  target_link_libraries(rocminfer_test_mapped_file PRIVATE rocminfer_artifact)
  add_test(NAME artifact_mapped_file COMMAND rocminfer_test_mapped_file)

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
list(FILTER ROCMINFER_OPS_SOURCES EXCLUDE REGEX "/q8_hsaco\\.cpp$")
list(FILTER ROCMINFER_OPS_SOURCES EXCLUDE REGEX "/q8_hsaco_kernels\\.hip$")
add_library(rocminfer_q8_hsaco_runtime src/ops/q8_hsaco.cpp)
target_include_directories(rocminfer_q8_hsaco_runtime PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
)
target_link_libraries(rocminfer_q8_hsaco_runtime PUBLIC rocminfer_core)
add_library(rocminfer_ops ${ROCMINFER_OPS_SOURCES})
target_include_directories(rocminfer_ops PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
)
target_link_libraries(rocminfer_ops PUBLIC rocminfer_core rocminfer_q8_hsaco_runtime)
foreach(_ops_src IN LISTS ROCMINFER_OPS_SOURCES)
  if(_ops_src MATCHES "\\.hip$")
    set_source_files_properties(${_ops_src} PROPERTIES
      LANGUAGE CXX
      COMPILE_OPTIONS "${ROCMINFER_HIP_FLAGS}")
  endif()
endforeach()

# Keep frequently tuned Q8 kernels in a standalone gfx1031 code object. They
# are loaded through HIP's module API, isolating kernel edits from the large TU.
if(ROCMINFER_GPU_ARCHS STREQUAL "gfx1031")
  set(ROCMINFER_Q8_HSACO "${CMAKE_CURRENT_BINARY_DIR}/rocminfer_q8_gfx1031.hsaco")
  set(ROCMINFER_Q8_OFFLOAD_BUNDLE "${CMAKE_CURRENT_BINARY_DIR}/rocminfer_q8_gfx1031.bundle")
  add_custom_command(
    OUTPUT "${ROCMINFER_Q8_HSACO}"
    COMMAND "${CMAKE_CXX_COMPILER}"
            -x hip --offload-device-only
            "--offload-arch=${ROCMINFER_GPU_ARCHS}"
            "--rocm-path=${ROCM_PATH}"
            "--rocm-device-lib-path=${ROCM_PATH}/lib/llvm/amdgcn/bitcode"
            "-O${ROCMINFER_HIP_OPT_LEVEL}" -std=c++20
            "-I${CMAKE_CURRENT_SOURCE_DIR}/src"
            "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-I${ROCM_PATH}/include"
            -c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/q8_hsaco_kernels.hip"
            -o "${ROCMINFER_Q8_OFFLOAD_BUNDLE}"
    COMMAND "${ROCM_PATH}/lib/llvm/bin/clang-offload-bundler.exe"
            --unbundle --type=o
            --targets=hipv4-amdgcn-amd-amdhsa--gfx1031
            "--input=${ROCMINFER_Q8_OFFLOAD_BUNDLE}"
            "--output=${ROCMINFER_Q8_HSACO}"
    BYPRODUCTS "${ROCMINFER_Q8_OFFLOAD_BUNDLE}"
    DEPENDS
      src/ops/q8_hsaco_kernels.hip
      src/ops/ggml_quant.cuh
      src/ops/device_math.cuh
      src/core/trace_device.cuh
      src/core/trace_slot.h
    COMMENT "Compiling standalone gfx1031 Q8 HSACO"
    VERBATIM)
  add_custom_target(rocminfer_q8_hsaco_artifact DEPENDS "${ROCMINFER_Q8_HSACO}")
  function(rocminfer_stage_q8_hsaco target)
    add_dependencies(${target} rocminfer_q8_hsaco_artifact)
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              "${ROCMINFER_Q8_HSACO}" "$<TARGET_FILE_DIR:${target}>/rocminfer_q8_gfx1031.hsaco")
  endfunction()
else()
  function(rocminfer_stage_q8_hsaco target)
  endfunction()
endif()
rocminfer_stage_q8_hsaco(rocminfer_run)
rocminfer_stage_q8_hsaco(rocminfer_serve)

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
  set_tests_properties(ops_rdna2_gemv_probe PROPERTIES RUN_SERIAL TRUE TIMEOUT 60)

  add_executable(rocminfer_test_rdna2_wgp_local_scmu tests/ops/test_rdna2_wgp_local_scmu.hip)
  target_link_libraries(rocminfer_test_rdna2_wgp_local_scmu PRIVATE rocminfer_core)
  set_source_files_properties(tests/ops/test_rdna2_wgp_local_scmu.hip PROPERTIES
    LANGUAGE CXX COMPILE_OPTIONS "${ROCMINFER_HIP_FLAGS}")
  rocminfer_stage_runtime(rocminfer_test_rdna2_wgp_local_scmu)
  add_test(NAME ops_rdna2_wgp_local_scmu COMMAND rocminfer_test_rdna2_wgp_local_scmu)
  set_tests_properties(ops_rdna2_wgp_local_scmu PROPERTIES RUN_SERIAL TRUE TIMEOUT 60)

  add_executable(rocminfer_test_q8_tiled tests/ops/test_q8_tiled.cpp)
  target_link_libraries(rocminfer_test_q8_tiled PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_q8_tiled)
  add_test(NAME ops_q8_tiled COMMAND rocminfer_test_q8_tiled)
  set_tests_properties(ops_q8_tiled PROPERTIES RUN_SERIAL TRUE TIMEOUT 120)

  add_executable(rocminfer_test_q8_i8_matmul tests/ops/test_q8_i8_matmul.cpp)
  target_link_libraries(rocminfer_test_q8_i8_matmul PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_q8_i8_matmul)
  rocminfer_stage_q8_hsaco(rocminfer_test_q8_i8_matmul)
  add_test(NAME ops_q8_i8_matmul COMMAND rocminfer_test_q8_i8_matmul)
  set_tests_properties(ops_q8_i8_matmul PROPERTIES RUN_SERIAL TRUE TIMEOUT 120)

  add_executable(rocminfer_test_inkling_dspark_mix tests/ops/test_inkling_dspark_mix.cpp)
  target_link_libraries(rocminfer_test_inkling_dspark_mix PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_inkling_dspark_mix)
  add_test(NAME ops_inkling_dspark_mix COMMAND rocminfer_test_inkling_dspark_mix)
  set_tests_properties(ops_inkling_dspark_mix PROPERTIES RUN_SERIAL TRUE TIMEOUT 60)

  add_executable(rocminfer_test_attention_oracles tests/ops/test_attention_oracles.cpp)
  target_link_libraries(rocminfer_test_attention_oracles PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_attention_oracles)
  add_test(NAME ops_attention_oracles COMMAND rocminfer_test_attention_oracles)
  set_tests_properties(ops_attention_oracles PROPERTIES RUN_SERIAL TRUE TIMEOUT 120)

  add_executable(rocminfer_test_grouped_moe_oracles tests/ops/test_grouped_moe_oracles.cpp)
  target_link_libraries(rocminfer_test_grouped_moe_oracles PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_grouped_moe_oracles)
  add_test(NAME ops_grouped_moe_oracles COMMAND rocminfer_test_grouped_moe_oracles)
  set_tests_properties(ops_grouped_moe_oracles PROPERTIES RUN_SERIAL TRUE TIMEOUT 120)

  add_executable(rocminfer_test_matmul_oracles tests/ops/test_matmul_oracles.cpp)
  target_link_libraries(rocminfer_test_matmul_oracles PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_matmul_oracles)
  add_test(NAME ops_matmul_oracles COMMAND rocminfer_test_matmul_oracles)
  set_tests_properties(ops_matmul_oracles PROPERTIES RUN_SERIAL TRUE TIMEOUT 120)

  add_executable(rocminfer_test_batch_invariance tests/ops/test_batch_invariance.cpp)
  target_link_libraries(rocminfer_test_batch_invariance PRIVATE rocminfer_ops)
  rocminfer_stage_runtime(rocminfer_test_batch_invariance)
  add_test(NAME ops_batch_invariance COMMAND rocminfer_test_batch_invariance)
  set_tests_properties(ops_batch_invariance PROPERTIES RUN_SERIAL TRUE TIMEOUT 120)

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

  add_executable(rocminfer_test_host_cache_budget tests/runtime/test_host_cache_budget.cpp)
  target_include_directories(rocminfer_test_host_cache_budget PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
  add_test(NAME runtime_host_cache_budget COMMAND rocminfer_test_host_cache_budget)

  add_executable(rocminfer_test_cpu_pool tests/runtime/test_cpu_pool.cpp)
  target_include_directories(rocminfer_test_cpu_pool PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
  add_test(NAME runtime_cpu_pool COMMAND rocminfer_test_cpu_pool)

  add_executable(rocminfer_test_sampler tests/runtime/test_sampler.cpp)
  target_include_directories(rocminfer_test_sampler PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
  add_test(NAME runtime_sampler COMMAND rocminfer_test_sampler)

  add_executable(rocminfer_test_host_q8_pair tests/ops/test_host_q8_pair.cpp)
  target_include_directories(rocminfer_test_host_q8_pair PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
  if(ROCMINFER_CLANG_RT)
    target_link_libraries(rocminfer_test_host_q8_pair PRIVATE ${ROCMINFER_CLANG_RT})
  endif()
  add_test(NAME ops_host_q8_pair COMMAND rocminfer_test_host_q8_pair)

  # Trellis decode correctness oracle (V3 §10 stop/go gate).
  # CPU-only: validates the Fermion/Neutrino-2 trellis code decoder against an
  # independent reference. No HIP dependency — includes ggml_host.h inline.
  add_executable(rocminfer_test_trellis_decode tests/ops/test_trellis_decode.cpp)
  target_include_directories(rocminfer_test_trellis_decode PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
  add_test(NAME ops_trellis_decode COMMAND rocminfer_test_trellis_decode)

  # GPU regression for the packed Neutrino trellis operators: the same rows must
  # produce the same output whether evaluated alone or in a token/route batch.
  add_executable(rocminfer_test_trellis_batch tests/ops/test_trellis_batch.cpp)
  target_link_libraries(rocminfer_test_trellis_batch PRIVATE rocminfer_ops)
  add_test(NAME ops_trellis_batch COMMAND rocminfer_test_trellis_batch)

  add_test(NAME pure_rocm COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_pure_rocm.cmake)
endif()




