# Native RDNA2/HIP backend libraries (Windows x86_64, gfx1031).
add_library(ninfer_rdna2_text STATIC
  text/gguf_tokenizer.cpp
  ${PROJECT_SOURCE_DIR}/src/text/tokenizer.cpp
  ${PROJECT_SOURCE_DIR}/src/text/unicode.cpp
  ${PROJECT_SOURCE_DIR}/src/text/jinja.cpp
  ${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c
  ${PROJECT_SOURCE_DIR}/third_party/llama-jinja/jinja/json.cpp
  ${PROJECT_SOURCE_DIR}/third_party/llama-jinja/jinja/lexer.cpp
  ${PROJECT_SOURCE_DIR}/third_party/llama-jinja/jinja/parser.cpp
  ${PROJECT_SOURCE_DIR}/third_party/llama-jinja/jinja/runtime.cpp
  ${PROJECT_SOURCE_DIR}/third_party/llama-jinja/jinja/string.cpp
  ${PROJECT_SOURCE_DIR}/third_party/llama-jinja/jinja/value.cpp
  ${PROJECT_SOURCE_DIR}/third_party/llama-jinja/jinja/unicode.cpp)
ninfer_rdna2_internal_includes(ninfer_rdna2_text)
target_compile_definitions(ninfer_rdna2_text PRIVATE UTF8PROC_STATIC _CRT_SECURE_NO_WARNINGS)
target_include_directories(ninfer_rdna2_text PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party
  ${PROJECT_SOURCE_DIR}/third_party/llama-jinja)
if(WIN32)
  set_source_files_properties(${PROJECT_SOURCE_DIR}/third_party/llama-jinja/jinja/value.cpp
    PROPERTIES COMPILE_OPTIONS "-include;${CMAKE_CURRENT_SOURCE_DIR}/text/win_time_shim.h")
endif()
if(CMAKE_C_COMPILER_ID MATCHES "Clang")
  set_source_files_properties(${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c
    PROPERTIES COMPILE_OPTIONS "-w")
endif()

add_library(ninfer_rdna2_engine SHARED
  artifact/gguf.cpp
  artifact/mapped_file.cpp
  core/device.cpp
  core/trace.cpp
  core/trace_probe.hip
  models/qwen35/gguf_model.cpp
  ops/linear_ptq.hip
  ops/linear_a16fast.hip
  ops/linear_a8.hip
  ops/producer_fused.hip
  ops/ggml_ops.hip
  ops/ds41_ops.hip
  ops/qwen4_ops.hip
  ops/qwen35_ops.hip
  ops/extra_ops.hip
  ops/inkling2_ops.hip
  ops/dflash2_ops.hip
  ops/ds4_mtp_ops.hip
  ops/hy4_ops.hip
  runtime/engine.cpp
  runtime/gguf_runtime.cpp)
ninfer_rdna2_internal_includes(ninfer_rdna2_engine)
set_target_properties(ninfer_rdna2_engine PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
target_include_directories(ninfer_rdna2_engine PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ninfer_rdna2_engine PRIVATE ninfer_rdna2_text ninfer::rdna2_hip)
# The shared library needs runtime DLL staging wherever it is loaded from.
foreach(_dll IN LISTS NINFER_RDNA2_RUNTIME_DLL_NAMES)
  add_custom_command(TARGET ninfer_rdna2_engine POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${NINFER_ROCM_ROOT}/bin/${_dll}" "$<TARGET_FILE_DIR:ninfer_rdna2_engine>/${_dll}"
    VERBATIM)
endforeach()
