# Fails if any source file references CUDA or NVIDIA. RocmInfer is ROCm-only by
# contract (docs/ARCHITECTURE.md): no CUDA language, headers, runtimes or
# libraries may enter the tree.
#
# Usage: cmake -DSRC=<project root> -P check_pure_rocm.cmake
if(NOT DEFINED SRC)
  message(FATAL_ERROR "check_pure_rocm: SRC is not set")
endif()

file(GLOB_RECURSE _files
  "${SRC}/src/*"
  "${SRC}/tools/*"
  "${SRC}/tests/*"
  "${SRC}/cmake/*"
  "${SRC}/CMakeLists.txt")
set(_bad "")
foreach(_f IN LISTS _files)
  # The checker itself names the forbidden patterns.
  if(_f MATCHES "check_pure_rocm\\.cmake$")
    continue()
  endif()
  get_filename_component(_ext "${_f}" EXT)
  if(NOT _ext MATCHES "^\\.(cpp|h|hip|cuh|cmake)$" AND NOT _f MATCHES "CMakeLists\\.txt$")
    continue()
  endif()
  file(READ "${_f}" _content)
  string(TOLOWER "${_content}" _lower)
  foreach(_pat cuda nvidia nvcc cublas cudnn)
    string(FIND "${_lower}" "${_pat}" _pos)
    if(_pos GREATER -1)
      get_filename_component(_rel "${_f}" NAME)
      list(APPEND _bad "${_rel}: contains '${_pat}'")
    endif()
  endforeach()
endforeach()
if(_bad)
  foreach(_b IN LISTS _bad)
    message(SEND_ERROR "${_b}")
  endforeach()
  message(FATAL_ERROR "RocmInfer must stay pure ROCm: remove the CUDA/NVIDIA references above.")
endif()
message(STATUS "pure ROCm check: OK")
