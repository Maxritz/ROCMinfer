#pragma once
#include <hip/hip_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace rocminfer {

[[noreturn]] inline void throw_hip(hipError_t error, const char* expr, const char* file, int line) {
    throw std::runtime_error(std::string("HIP error ") + std::to_string(int(error)) + " (" +
                             hipGetErrorName(error) + ") at " + file + ":" +
                             std::to_string(line) + " in " + expr + ": " +
                             hipGetErrorString(error));
}

} // namespace rocminfer

#define ROCMINFER_HIP_CHECK(expr)                                                          \
    do {                                                                                \
        ::hipError_t _rocminfer_hip_error = (expr);                                      \
        if (_rocminfer_hip_error != ::hipSuccess) {                                      \
            ::rocminfer::throw_hip(_rocminfer_hip_error, #expr, __FILE__, __LINE__);      \
        }                                                                               \
    } while (0)
