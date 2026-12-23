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
    -include "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/text/win_time_shim.h")
endif()

# utf8proc: pure C unicode tables used by the ported text frontend.
add_library(rocminfer_utf8proc third_party/utf8proc/utf8proc.c)
target_include_directories(rocminfer_utf8proc PUBLIC third_party/utf8proc)
target_compile_definitions(rocminfer_utf8proc PUBLIC UTF8PROC_STATIC)

set(ROCMINFER_HIP_FLAGS
    "-x;hip;--offload-arch=${ROCMINFER_GPU_ARCHS}"
    "--rocm-path=${ROCM_PATH}"
    "--rocm-device-lib-path=${ROCM_PATH}/lib/llvm/amdgcn/bitcode")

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
set_source_files_properties(src/core/fill.hip PROPERTIES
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
)
target_include_directories(rocminfer_artifact PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
)

# Text frontend: tokenizer and chat templates. Pure host code.
add_library(rocminfer_text
  src/text/tokenizer.cpp
  src/text/unicode.cpp
  src/text/jinja.cpp
  src/text/json.cpp
  src/text/chat.cpp
)
target_include_directories(rocminfer_text PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
)
target_link_libraries(rocminfer_text PUBLIC rocminfer_artifact)

add_executable(rocminfer_tokenize tools/tokenize.cpp)
target_link_libraries(rocminfer_tokenize PRIVATE rocminfer_text)

# First end-to-end executable of the new tree: prompt text -> generated text.
add_executable(rocminfer_run tools/run.cpp)
target_link_libraries(rocminfer_run PRIVATE rocminfer_engine)
rocminfer_stage_runtime(rocminfer_run)

# OpenAI/Anthropic-compatible server over the engine.
add_library(rocminfer_httplib INTERFACE)
target_include_directories(rocminfer_httplib INTERFACE third_party/cpp-httplib)
add_executable(rocminfer_serve tools/serve.cpp)
target_link_libraries(rocminfer_serve PRIVATE rocminfer_engine rocminfer_httplib)
target_link_libraries(rocminfer_serve PRIVATE ws2_32)
rocminfer_stage_runtime(rocminfer_serve)

# Ported RDNA2 engine: the verified working implementation, namespace
# rocminfer::engine. It keeps its internal structure under src/engine and is
# folded into the proper layers stage by stage (docs/MIGRATION-PLAN.md).
file(GLOB_RECURSE ROCMINFER_ENGINE_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/*.hip")
add_library(rocminfer_engine ${ROCMINFER_ENGINE_SOURCES})
target_link_libraries(rocminfer_engine PUBLIC rocminfer_utf8proc)
target_link_libraries(rocminfer_engine PUBLIC rocminfer_jinja)
target_include_directories(rocminfer_engine PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
  "${ROCM_PATH}/include"
)
target_link_libraries(rocminfer_engine PUBLIC "${ROCMINFER_AMD_HIP64}")
# Constrained decoding: xgrammar's compiler plus its internal headers.
target_include_directories(rocminfer_engine PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/xgrammar/cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson")
target_link_libraries(rocminfer_engine PUBLIC rocminfer_xgrammar Threads::Threads)
# clang's compiler-rt builtins (__cpu_model, 128-bit division helpers).
file(GLOB ROCMINFER_CLANG_RT "${ROCM_PATH}/lib/llvm/lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib")
if(ROCMINFER_CLANG_RT)
  target_link_libraries(rocminfer_engine PUBLIC ${ROCMINFER_CLANG_RT})
endif()
target_compile_definitions(rocminfer_engine PUBLIC
  ROCMINFER_ROCM_ROOT_STRING="${ROCM_PATH}"
  NINFER_ROCM_ROOT_STRING="${ROCM_PATH}"
  __HIP_PLATFORM_AMD__=1
)
# The MSVC C library headers expect the CRT linkage macros when compiled by clang.
if(WIN32)
  target_compile_definitions(rocminfer_engine PUBLIC _DLL _MT)
  target_compile_options(rocminfer_engine PUBLIC -Xclang --dependent-lib=msvcrt)
endif()
foreach(_eng_src IN LISTS ROCMINFER_ENGINE_SOURCES)
  if(_eng_src MATCHES "\\.hip$")
    set_source_files_properties(${_eng_src} PROPERTIES
      LANGUAGE CXX
      COMPILE_OPTIONS "${ROCMINFER_HIP_FLAGS}")
  endif()
endforeach()

if(ROCMINFER_BUILD_TESTS)
  enable_testing()
  add_executable(rocminfer_test_device tests/core/test_device.cpp)
  target_link_libraries(rocminfer_test_device PRIVATE rocminfer_core)
  rocminfer_stage_runtime(rocminfer_test_device)
  add_test(NAME core_device COMMAND rocminfer_test_device)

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

  add_executable(rocminfer_test_jinja tests/text/test_jinja.cpp)
  target_link_libraries(rocminfer_test_jinja PRIVATE rocminfer_text)
  add_test(NAME text_jinja COMMAND rocminfer_test_jinja)

  add_executable(rocminfer_test_chat_template tests/text/test_chat_template.cpp)
  target_link_libraries(rocminfer_test_chat_template PRIVATE rocminfer_text)
  add_test(NAME text_chat_template COMMAND rocminfer_test_chat_template)
endif()

# Ops: closed mathematical kernels over the type registry.
add_library(rocminfer_ops
  src/ops/types.cpp
)
target_include_directories(rocminfer_ops PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  src
)
target_link_libraries(rocminfer_ops PUBLIC rocminfer_core)

if(ROCMINFER_BUILD_TESTS)
  add_executable(rocminfer_test_types tests/ops/test_types.cpp)
  target_link_libraries(rocminfer_test_types PRIVATE rocminfer_ops)
  add_test(NAME ops_types COMMAND rocminfer_test_types)
  add_test(NAME pure_rocm COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_pure_rocm.cmake)
endif()





