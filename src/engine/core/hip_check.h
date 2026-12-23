#pragma once
#include <hip/hip_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace rocminfer::engine {

[[noreturn]] inline void throw_hip(hipError_t error, const char* expr, const char* file, int line) {
    throw std::runtime_error(std::string("HIP error ") + std::to_string(int(error)) + " (" +
                             hipGetErrorName(error) + ") at " + file + ":" +
                             std::to_string(line) + " in " + expr + ": " +
                             hipGetErrorString(error));
}

} // namespace rocminfer::engine

#define NINFER_HIP_CHECK(expr)                                                          \
    do {                                                                                \
        ::hipError_t _ninfer_hip_error = (expr);                                        \
        if (_ninfer_hip_error != ::hipSuccess) {                                        \
            ::rocminfer::engine::throw_hip(_ninfer_hip_error, #expr, __FILE__, __LINE__);   \
        }                                                                               \
    } while (0)
