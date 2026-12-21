# Native ROCm/HIP RDNA2 backend (Windows x86_64, gfx1031). This branch never loads
# CUDAToolkit, nvcc, CUDA headers, or the upstream CUDA ops/models sources.
if(DEFINED ENV{ROCM_PATH} AND NOT DEFINED NINFER_ROCM_ROOT)
  set(NINFER_ROCM_ROOT "$ENV{ROCM_PATH}" CACHE PATH "ROCm installation root")
endif()
if(NOT DEFINED NINFER_ROCM_ROOT OR NINFER_ROCM_ROOT STREQUAL "")
  set(NINFER_ROCM_ROOT "C:/Rocm10" CACHE PATH "ROCm installation root")
endif()
file(TO_CMAKE_PATH "${NINFER_ROCM_ROOT}" NINFER_ROCM_ROOT)
if(NOT EXISTS "${NINFER_ROCM_ROOT}/lib/amdhip64.lib")
  message(FATAL_ERROR "NINFER_ROCM_ROOT='${NINFER_ROCM_ROOT}' lacks lib/amdhip64.lib")
endif()
if(NOT EXISTS "${NINFER_ROCM_ROOT}/lib/llvm/bin/llvm-readelf.exe")
  message(FATAL_ERROR "NINFER_ROCM_ROOT='${NINFER_ROCM_ROOT}' lacks llvm-readelf.exe")
endif()

set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Windows HIP SDK: use one clang driver for C/C++/HIP. Keep IEEE semantics; contractions are
# explicit and recorded in the trace. No fast-math.
set(NINFER_RDNA2_COMPILE_OPTIONS
  -O3
  -fno-fast-math
  -ffp-contract=on)
if(MSVC OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:-O3>" "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>"
    "$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=on>"
    "$<$<COMPILE_LANGUAGE:C>:-O3>" "$<$<COMPILE_LANGUAGE:C>:-fno-fast-math>"
    "$<$<COMPILE_LANGUAGE:HIP>:-O3>" "$<$<COMPILE_LANGUAGE:HIP>:-fno-fast-math>"
    "$<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=on>")
endif()
add_compile_definitions(NINFER_ROCM_ROOT_STRING="${NINFER_ROCM_ROOT}")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")

# Runtime import libraries: one HIP runtime, no CUDA.
add_library(ninfer::rdna2_hip INTERFACE IMPORTED GLOBAL)
target_include_directories(ninfer::rdna2_hip INTERFACE
  "${NINFER_ROCM_ROOT}/include")
target_link_libraries(ninfer::rdna2_hip INTERFACE
  "${NINFER_ROCM_ROOT}/lib/amdhip64.lib")
file(GLOB _rdna2_clang_builtins
  "${NINFER_ROCM_ROOT}/lib/llvm/lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib")
if(_rdna2_clang_builtins)
  list(GET _rdna2_clang_builtins 0 _rdna2_clang_builtins_lib)
  target_link_libraries(ninfer::rdna2_hip INTERFACE "${_rdna2_clang_builtins_lib}")
endif()
target_compile_definitions(ninfer::rdna2_hip INTERFACE
  __HIP_PLATFORM_AMD__=1)
target_link_directories(ninfer::rdna2_hip INTERFACE "${NINFER_ROCM_ROOT}/lib")

# Copy the needed ROCm runtime DLLs next to every produced executable. Windows resolves DLLs
# from the executable directory before PATH; tests must not depend on cwd/PATH.
set(NINFER_RDNA2_RUNTIME_DLL_NAMES
  amdhip64_7.dll
  amd_comgr.dll
  rocm_kpack.dll)
foreach(_dll IN LISTS NINFER_RDNA2_RUNTIME_DLL_NAMES)
  if(NOT EXISTS "${NINFER_ROCM_ROOT}/bin/${_dll}")
    message(FATAL_ERROR "missing runtime DLL ${NINFER_ROCM_ROOT}/bin/${_dll}")
  endif()
endforeach()
function(ninfer_rdna2_stage_runtime target)
  foreach(_dll IN LISTS NINFER_RDNA2_RUNTIME_DLL_NAMES)
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${NINFER_ROCM_ROOT}/bin/${_dll}" "$<TARGET_FILE_DIR:${target}>/${_dll}"
      VERBATIM)
  endforeach()
endfunction()

function(ninfer_rdna2_internal_includes target)
  target_include_directories(${target} PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
    "${PROJECT_BINARY_DIR}/generated")
endfunction()

add_subdirectory(src/rdna2)
if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests/rdna2)
endif()
if(NINFER_BUILD_APPS)
  add_subdirectory(apps/rdna2)
endif()
