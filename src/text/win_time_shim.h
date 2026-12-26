#pragma once
#ifdef _WIN32
#include <ctime>
static inline struct tm* rocminfer_localtime_r(const std::time_t* t, struct tm* out) {
    return localtime_s(out, t) == 0 ? out : nullptr;
}
#define localtime_r rocminfer_localtime_r
#endif
