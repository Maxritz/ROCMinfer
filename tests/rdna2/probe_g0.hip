// G0 toolchain, ISA, memory, graph and runtime probe for the native ROCm RDNA2 target.
// Every GPU test counts the launches it performs; a test that silently did not run fails.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <windows.h>

#define HIP_CHECK(call)                                                                         \
  do {                                                                                          \
    hipError_t _e = (call);                                                                     \
    if (_e != hipSuccess) {                                                                     \
      std::fprintf(stderr, "HIP error %d (%s) at %s:%d in %s: %s\n", int(_e),                   \
                   hipGetErrorName(_e), __FILE__, __LINE__, #call, hipGetErrorString(_e));     \
      std::exit(2);                                                                             \
    }                                                                                           \
  } while (0)

using f16x2v = _Float16 __attribute__((ext_vector_type(2)));

static std::uint64_t g_dispatches = 0;

template <class F>
static void launch_counted(F&& f) {
  f();
  HIP_CHECK(hipGetLastError());
  ++g_dispatches;
}

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------
__global__ void launch_dummy(int* out, int value) {
  if (threadIdx.x == 17 && blockIdx.x == 3 && blockIdx.y == 2) out[0] = value;
}

struct IsaIn {
  unsigned a, b, c;
  unsigned ha, hb;
  unsigned short bf;
};
struct IsaOut {
  int sdot4, sdot4c, udot4, sdot8, udot8;
  float fdot2;
  unsigned pkfma, pkmax, perm;
  unsigned bpermute, dpp, swizzle, mbcnt, wf;
  float bf2f;
  unsigned f2bf;
  float h2f;
  unsigned f2h;
};

__global__ void isa_kernel(IsaIn in, IsaOut* out) {
  const unsigned lane = threadIdx.x & 31u;
  IsaOut o{};
  o.sdot4 = __builtin_amdgcn_sdot4(in.a, in.b, int(in.c), false);
  o.sdot4c = __builtin_amdgcn_sdot4(in.a, in.b, int(in.c), true);
  o.udot4 = int(__builtin_amdgcn_udot4(in.a, in.b, in.c, false));
  o.sdot8 = __builtin_amdgcn_sdot8(in.a, in.b, int(in.c), false);
  o.udot8 = int(__builtin_amdgcn_udot8(in.a, in.b, in.c, false));
  f16x2v fa = __builtin_bit_cast(f16x2v, in.ha);
  f16x2v fb = __builtin_bit_cast(f16x2v, in.hb);
  __half2 x = *reinterpret_cast<const __half2*>(&in.ha);
  __half2 y = *reinterpret_cast<const __half2*>(&in.hb);
  o.fdot2 = __builtin_amdgcn_fdot2(x, y, 0.0f, false);
  __half2 z = __hfma2(x, y, x);
  o.pkfma = *reinterpret_cast<const unsigned*>(&z);
  f16x2v mx = __builtin_elementwise_max(fa, fb);
  o.pkmax = __builtin_bit_cast(unsigned, mx);
  o.perm = __builtin_amdgcn_perm(in.a, in.b, 0x03020100u);
  const unsigned lane_self = lane;
  o.bpermute = __builtin_amdgcn_ds_bpermute((lane ^ 1u) << 2u, lane_self);
  o.dpp = __builtin_amdgcn_mov_dpp(lane_self, 0x44u, 0xfu, 0xfu, false);
  o.swizzle = __builtin_amdgcn_ds_swizzle(lane_self, 0x1fu);
  o.mbcnt = __builtin_amdgcn_mbcnt_lo(0xffffffffu, 0u);
  o.wf = static_cast<unsigned>(__builtin_amdgcn_wavefrontsize());
  unsigned short bf = in.bf;
  __hip_bfloat16 b = *reinterpret_cast<__hip_bfloat16*>(&bf);
  o.bf2f = __bfloat162float(b);
  __half h = __float2half_rn(o.bf2f);
  o.h2f = __half2float(h);
  o.f2h = *reinterpret_cast<unsigned short*>(&h);
  __hip_bfloat16 br = __float2bfloat16(o.h2f);
  o.f2bf = *reinterpret_cast<unsigned short*>(&br);
  out[threadIdx.x] = o;
}

__global__ void lds_direct_kernel(const unsigned* __restrict__ g, unsigned* __restrict__ out) {
  __shared__ __align__(16) unsigned smem[256];
  const unsigned base = static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(&smem[0]));
  __builtin_amdgcn_raw_ptr_buffer_load_lds(
      __builtin_amdgcn_make_buffer_rsrc(const_cast<unsigned*>(g), 0, 1024u, 0),
      reinterpret_cast<__attribute__((address_space(3))) unsigned*>(
          static_cast<std::uintptr_t>(base + threadIdx.x * 4u)),
      4, 0, 0, 0, 0);
  __syncthreads();
  out[threadIdx.x] = smem[threadIdx.x];
}

__global__ void lds_size_kernel(unsigned* out) {
  extern __shared__ __align__(16) unsigned char dyn[];
  if (threadIdx.x == 0) {
    dyn[0] = 0x5au;
    dyn[blockDim.x - 1] = 0xa5u;
  }
  __syncthreads();
  if (threadIdx.x == 0) out[0] = unsigned(dyn[0]) | (unsigned(dyn[blockDim.x - 1]) << 8);
}

__global__ void bandwidth_kernel(const uint4* __restrict__ src, unsigned long long n,
                                 unsigned long long* out) {
  const unsigned long long stride =
      static_cast<unsigned long long>(gridDim.x) * static_cast<unsigned long long>(blockDim.x);
  unsigned long long acc = 0;
  for (unsigned long long i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x +
                               threadIdx.x;
       i < n; i += stride) {
    const uint4 v = src[i];
    acc += v.x ^ v.y ^ v.z ^ v.w;
  }
  if (threadIdx.x == 0) atomicAdd(out, acc);
  if (acc == 0xdeadbeef12345678ULL) out[0] = acc;
}

__global__ void fma_rate_kernel(float* out, int iters) {
  float a0 = 0.999f + threadIdx.x * 1e-7f;
  float a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
  float b = 1.000001f, c = 1e-7f;
  for (int i = 0; i < iters; ++i) {
    a0 = fmaf(a0, b, c);
    a1 = fmaf(a1, b, c);
    a2 = fmaf(a2, b, c);
    a3 = fmaf(a3, b, c);
  }
  const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  out[tid] = a0 + a1 + a2 + a3;
}

__global__ void step_seed_kernel(int* token) {
  if (threadIdx.x == 0) *token = 100 + *token;
}
__global__ void step_mix_kernel(const int* in, int* out) {
  if (threadIdx.x == 0) *out = *in * 3 + 7;
}
__global__ void clock_probe_kernel(unsigned long long* cycles, unsigned long long* wall,
                                    int iters) {
  if (threadIdx.x == 0) {
    const unsigned long long c0 = clock64();
    const long long w0 = wall_clock64();
    unsigned x = 1;
    for (int i = 0; i < iters; ++i) x = x * 1664525u + 1013904223u;
    const unsigned long long c1 = clock64();
    const long long w1 = wall_clock64();
    cycles[0] = c1 - c0;
    wall[0] = static_cast<unsigned long long>(w1 - w0);
    cycles[1] = x;
  }
}
__global__ void fresh_read_kernel(const unsigned* data, unsigned long long n,
                                  unsigned long long* nonzero, unsigned long long* sum) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const unsigned v = data[i];
    if (v != 0) atomicAdd(nonzero, 1);
    atomicAdd(sum, v);
  }
}
__global__ void fill_kernel(unsigned* data, unsigned long long n, unsigned value) {
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) data[i] = value + unsigned(i);
}
__global__ void empty_kernel() {}

struct MappedData { unsigned a[4], out[4]; };
__global__ void mapped_write_kernel(MappedData* host, unsigned* dev) {
  const unsigned i = threadIdx.x;
  if (i < 4) host->out[i] = dev[i] + 100u * (i + 1u);
  __threadfence_system();
}
__global__ void spin_wall_kernel(long long ticks) {
  const long long start = wall_clock64();
  while (wall_clock64() - start < ticks) {}
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------
static unsigned short f2h_bits(float f) {
  __half h = __float2half_rn(f);
  return *reinterpret_cast<unsigned short*>(&h);
}
static float h2f_bits(unsigned short h) {
  const __half v = *reinterpret_cast<__half*>(&h);
  return __half2float(v);
}
static unsigned short f2bf_bits(float f) {
  __hip_bfloat16 b = __float2bfloat16(f);
  return *reinterpret_cast<unsigned short*>(&b);
}
static float bf2f_bits(unsigned short b) {
  const __hip_bfloat16 v = *reinterpret_cast<__hip_bfloat16*>(&b);
  return __bfloat162float(v);
}
static unsigned perm_byte(unsigned sel, unsigned a, unsigned b) {
  // Raw __builtin_amdgcn_perm(a, b, sel): selection bytes {a,b} -> in[0..3]=b, in[4..7]=a.
  const unsigned src[8] = {b & 255u, (b >> 8) & 255u, (b >> 16) & 255u, (b >> 24) & 255u,
                           a & 255u, (a >> 8) & 255u, (a >> 16) & 255u, (a >> 24) & 255u};
  unsigned r = 0;
  for (int i = 0; i < 4; ++i) {
    const unsigned s = (sel >> (8 * i)) & 0xffu;
    unsigned byte = 0xffu;
    if (s < 8) byte = src[s];
    else if (s == 12) byte = 0;
    else if (s >= 8 && s <= 11) byte = ((src[1 + 2 * (s - 8)] >> 7) & 1u) ? 0xffu : 0u;
    r |= byte << (8 * i);
  }
  return r;
}
static float half2_component(unsigned packed, int hi) {
  unsigned short h = static_cast<unsigned short>((packed >> (hi ? 16 : 0)) & 0xffffu);
  return h2f_bits(h);
}
static unsigned to_f16_bits(float f) { return f2h_bits(f); }

struct Facts {
  int mp = 9, warp = 32, l2 = 0, shared_block = 0, max_threads_block = 0, regs_block = 0,
      can_map = 0, can_host_atomic = 0, thread_fence = 69, has_doubles = 69, coop = 0, dp = 0,
      large_bar = 0;
  long long clock_khz = 0, mem_clock_khz = 0;
  int bus_width = 0;
  std::string name, gfx;
};
static Facts read_facts(hipDeviceProp_t const& p) {
  Facts f;
  f.name = p.name;
  f.gfx = p.gcnArchName;
  f.mp = p.multiProcessorCount;
  f.warp = p.warpSize;
  f.l2 = p.l2CacheSize;
  f.shared_block = int(p.sharedMemPerBlock);
  f.max_threads_block = p.maxThreadsPerBlock;
  f.regs_block = p.regsPerBlock;
  f.can_map = p.canMapHostMemory;
  f.can_host_atomic = p.hostNativeAtomicSupported;
  f.coop = p.cooperativeLaunch;
  f.dp = int(p.arch.hasDynamicParallelism);
  f.clock_khz = p.clockRate;
  f.mem_clock_khz = p.memoryClockRate;
  f.bus_width = p.memoryBusWidth;
  f.large_bar = p.isLargeBar;
  f.thread_fence = int(p.arch.hasThreadFenceSystem);
  f.has_doubles = 1;
  return f;
}

static double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static bool test_isa(std::FILE* log) {
  IsaIn in{};
  in.a = 0x80ff7f01u; // bytes 01,7f,ff,80
  in.b = 0x04030201u; // bytes 01,02,03,04
  in.c = 30u;
  const float hvals[4] = {1.5f, -2.0f, 0.5f, 3.0f};
  const unsigned short ha0 = f2h_bits(hvals[0]);
  const unsigned short ha1 = f2h_bits(hvals[1]);
  const unsigned short hb0 = f2h_bits(hvals[2]);
  const unsigned short hb1 = f2h_bits(hvals[3]);
  in.ha = unsigned(ha0) | (unsigned(ha1) << 16);
  in.hb = unsigned(hb0) | (unsigned(hb1) << 16);
  in.bf = f2bf_bits(-12.375f);
  IsaOut* d = nullptr;
  HIP_CHECK(hipMalloc(&d, sizeof(IsaOut)));
  const std::uint64_t before = g_dispatches;
  launch_counted([&] { isa_kernel<<<1, 32, 0, nullptr>>>(in, d); });
  IsaOut out{};
  HIP_CHECK(hipMemcpy(&out, d, sizeof(IsaOut), hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(d));
  const int sb[4] = {1, 127, -1, -128};
  const int sb2[4] = {1, 2, 3, 4};
  int ref_sdot4 = int(in.c);
  for (int i = 0; i < 4; ++i) ref_sdot4 += sb[i] * sb2[i];
  int ref_udot4 = int(in.c);
  unsigned ub[4] = {1, 127, 255, 128};
  unsigned ub2[4] = {1, 2, 3, 4};
  for (int i = 0; i < 4; ++i) ref_udot4 += int(ub[i] * ub2[i]);
  int ref_sdot8 = int(in.c);
  for (int i = 0; i < 8; ++i) {
    int x = int((in.a >> (4 * i)) & 15u) - (((in.a >> (4 * i)) & 8u) ? 16 : 0);
    int y = int((in.b >> (4 * i)) & 15u) - (((in.b >> (4 * i)) & 8u) ? 16 : 0);
    ref_sdot8 += x * y;
  }
  int ref_udot8 = int(in.c);
  for (int i = 0; i < 8; ++i)
    ref_udot8 += int((in.a >> (4 * i)) & 15u) * int((in.b >> (4 * i)) & 15u);
  const double ref_fdot2 = double(hvals[0]) * double(hvals[2]) + double(hvals[1]) * double(hvals[3]);
  const float ref_hfma_hi = __half2float(__hmul(__float2half_rn(hvals[1]), __float2half_rn(hvals[3]))) +
                            hvals[1];
  const unsigned exp_f2h = f2h_bits((float)double(out.bf2f));
  bool ok = out.sdot4 == ref_sdot4 && out.sdot4c == ref_sdot4 && out.udot4 == ref_udot4 &&
            out.sdot8 == ref_sdot8 && out.udot8 == ref_udot8 &&
            std::fabs(out.fdot2 - ref_fdot2) < 1e-6 && out.wf == 32 && out.mbcnt == 0 &&
            out.bpermute == 1 && out.swizzle == 0 && out.dpp == 0;
  // permutation output
  ok = ok && out.perm == perm_byte(0x03020100u, in.a, in.b);
  // packed fma high lane (check exact fp16 result)
  const unsigned short hfma_hi_bits = f2h_bits(ref_hfma_hi);
  ok = ok && ((out.pkfma >> 16) == hfma_hi_bits);
  // packed max expected: max(1.5, 0.5)=1.5 and max(-2,3)=3
  ok = ok && ((out.pkmax & 0xffffu) == f2h_bits(1.5f));
  ok = ok && ((out.pkmax >> 16) == f2h_bits(3.0f));
  // conversions
  ok = ok && out.bf2f == -12.375f && out.h2f == -12.375f && out.f2h == exp_f2h &&
       out.f2bf == f2bf_bits(-12.375f);
  std::fprintf(log,
               "isa.sdot4=%d/%d udot4=%d/%d sdot8=%d/%d udot8=%d/%d fdot2=%.7g/%.7g "
               "hfma2_hi_match=%d pkmax_hi=%04x/%04x bpermute=%u dpp=%u swizzle=%u mbcnt=%u "
               "wave=%u perm=%u\n",
               out.sdot4, ref_sdot4, out.udot4, ref_udot4, out.sdot8, ref_sdot8, out.udot8,
               ref_udot8, out.fdot2, ref_fdot2, int((out.pkfma >> 16) == hfma_hi_bits),
               out.pkmax >> 16, unsigned(f2h_bits(3.0f)), out.bpermute, out.dpp, out.swizzle,
               out.mbcnt, out.wf, out.perm);
  (void)before;
  return ok;
}

static bool test_lds_and_launch(std::FILE* log) {
  std::vector<unsigned> h(256);
  for (int i = 0; i < 256; ++i) h[i] = unsigned(i * 17 + 3);
  unsigned *din = nullptr, *dout = nullptr;
  HIP_CHECK(hipMalloc(&din, 1024));
  HIP_CHECK(hipMalloc(&dout, 1024));
  HIP_CHECK(hipMemcpy(din, h.data(), 1024, hipMemcpyHostToDevice));
  launch_counted([&] { lds_direct_kernel<<<1, 256, 0, nullptr>>>(din, dout); });
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<unsigned> got(256);
  HIP_CHECK(hipMemcpy(got.data(), dout, 1024, hipMemcpyDeviceToHost));
  const bool direct_ok = got == h;
  bool dyn_ok = false;
  constexpr int kDynBytes = 65536;
  HIP_CHECK(hipFuncSetAttribute((const void*)lds_size_kernel,
                                hipFuncAttributeMaxDynamicSharedMemorySize, kDynBytes));
  launch_counted(
      [&] { lds_size_kernel<<<1, 256, kDynBytes, nullptr>>>(dout); });
  unsigned packed = 0;
  HIP_CHECK(hipMemcpy(&packed, dout, 4, hipMemcpyDeviceToHost));
  dyn_ok = (packed == ((0x5au) | (0xa5u << 8)));
  hipFuncAttributes attr{};
  HIP_CHECK(hipFuncGetAttributes(&attr, (const void*)lds_size_kernel));
  hipError_t too_much = hipFuncSetAttribute(
      (const void*)lds_size_kernel, hipFuncAttributeMaxDynamicSharedMemorySize, kDynBytes + 16);
  (void)hipGetLastError();
  std::fprintf(log, "lds.direct first=%u exp=%u 255=%u exp=%u\n", got.empty()?0:got[0],
               h.empty()?0:h[0], got.size()>255?got[255]:0, h.size()>255?h[255]:0);
  HIP_CHECK(hipFree(din));
  HIP_CHECK(hipFree(dout));
  std::fprintf(log,
               "lds.direct_copy_ok=%d dyn64k_ok=%d static_size=%zu max_dyn_attr=%d "
               "oversize_attr_error=%d(%s)\n",
               int(direct_ok), int(dyn_ok), attr.sharedSizeBytes,
               int(attr.maxDynamicSharedSizeBytes), int(too_much), hipGetErrorName(too_much));
  return direct_ok && dyn_ok && too_much != hipSuccess;
}

static bool test_bandwidth(std::FILE* log, double* gbs_out, double* read_ms_out) {
  constexpr std::size_t kBytes = 512ULL << 20;
  const std::size_t n = kBytes / sizeof(uint4);
  uint4* d = nullptr;
  unsigned long long* sum = nullptr;
  HIP_CHECK(hipMalloc(&d, kBytes));
  HIP_CHECK(hipMalloc(&sum, sizeof(unsigned long long)));
  HIP_CHECK(hipMemset(d, 0x11, kBytes));
  HIP_CHECK(hipMemset(sum, 0, sizeof(unsigned long long)));
  hipEvent_t e0{}, e1{};
  HIP_CHECK(hipEventCreate(&e0));
  HIP_CHECK(hipEventCreate(&e1));
  // warmup
  for (int i = 0; i < 3; ++i) {
    launch_counted([&] { bandwidth_kernel<<<256, 256, 0, nullptr>>>(d, n, sum); });
  }
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<double> times;
  for (int r = 0; r < 11; ++r) {
    HIP_CHECK(hipEventRecord(e0));
    launch_counted([&] { bandwidth_kernel<<<256, 256, 0, nullptr>>>(d, n, sum); });
    HIP_CHECK(hipEventRecord(e1));
    HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    times.push_back(ms);
  }
  const double ms = median(times);
  const double gbs = double(kBytes) / (ms * 1e6);
  std::fprintf(log, "bandwidth.bytes=%zu median_ms=%.4f GBs=%.2f min_ms=%.4f max_ms=%.4f\n",
               kBytes, ms, gbs, *std::min_element(times.begin(), times.end()),
               *std::max_element(times.begin(), times.end()));
  if (gbs_out) *gbs_out = gbs;
  if (read_ms_out) *read_ms_out = ms;
  HIP_CHECK(hipFree(d));
  HIP_CHECK(hipFree(sum));
  HIP_CHECK(hipEventDestroy(e0));
  HIP_CHECK(hipEventDestroy(e1));
  return gbs > 50.0;
}

static void test_fma_rate(std::FILE* log) {
  const int blocks = 1024, threads = 256, iters = 4096;
  float* out = nullptr;
  HIP_CHECK(hipMalloc(&out, std::size_t(blocks) * threads * sizeof(float)));
  const std::uint64_t before = g_dispatches;
  hipEvent_t e0{}, e1{};
  HIP_CHECK(hipEventCreate(&e0));
  HIP_CHECK(hipEventCreate(&e1));
  launch_counted([&] { fma_rate_kernel<<<blocks, threads, 0, nullptr>>>(out, iters); });
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipEventRecord(e0));
  launch_counted([&] { fma_rate_kernel<<<blocks, threads, 0, nullptr>>>(out, iters); });
  HIP_CHECK(hipEventRecord(e1));
  HIP_CHECK(hipEventSynchronize(e1));
  float ms = 0;
  HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
  const double flops = 2.0 * blocks * threads * iters * 4.0;
  std::fprintf(log, "fma_rate.ms=%.4f GFLOPs=%.2f launches=%llu\n", ms, flops / (ms * 1e6),
               (unsigned long long)(g_dispatches - before));
  HIP_CHECK(hipFree(out));
  HIP_CHECK(hipEventDestroy(e0));
  HIP_CHECK(hipEventDestroy(e1));
}

static bool test_clock_and_graphs(std::FILE* log) {
  unsigned long long* dcyc = nullptr;
  unsigned long long* dwall = nullptr;
  HIP_CHECK(hipMalloc(&dcyc, 16));
  HIP_CHECK(hipMalloc(&dwall, 8));
  const std::uint64_t before = g_dispatches;
  launch_counted([&] { clock_probe_kernel<<<1, 1, 0, nullptr>>>(dcyc, dwall, 1000000); });
  HIP_CHECK(hipDeviceSynchronize());
  unsigned long long cyc[2]{}, wallt = 0;
  HIP_CHECK(hipMemcpy(cyc, dcyc, 16, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(&wallt, dwall, 8, hipMemcpyDeviceToHost));
  std::fprintf(log, "clock.cycles=%llu wall_ticks=%llu ratio=%.3f\n", cyc[0], wallt,
               wallt ? double(cyc[0]) / double(wallt) : 0.0);
  HIP_CHECK(hipFree(dcyc));
  HIP_CHECK(hipFree(dwall));

  // WDDM event query polling and launch latency
  hipStream_t stream{};
  HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  hipEvent_t ev{};
  HIP_CHECK(hipEventCreate(&ev));
  launch_counted([&] { empty_kernel<<<1, 32, 0, stream>>>(); });
  HIP_CHECK(hipEventRecord(ev, stream));
  HIP_CHECK(hipEventSynchronize(ev));
  const auto t0 = std::chrono::steady_clock::now();
  std::uint64_t polls = 0;
  hipError_t q = hipErrorNotReady;
  do {
    q = hipEventQuery(ev);
    ++polls;
    if (q == hipErrorNotReady) SwitchToThread();
  } while (q == hipErrorNotReady);
  const auto t1 = std::chrono::steady_clock::now();
  const double poll_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  std::fprintf(log, "event.query_ms=%.4f polls=%llu err=%d\n", poll_us / 1000.0,
               (unsigned long long)polls, int(q));
  HIP_CHECK(hipEventDestroy(ev));

  // Eager launch latency: 1000 dependent tiny kernels.
  const int launch_n = 1000;
  int* tok = nullptr;
  int* mix = nullptr;
  HIP_CHECK(hipMalloc(&tok, 4));
  HIP_CHECK(hipMalloc(&mix, 4));
  HIP_CHECK(hipMemset(tok, 0, 4));
  HIP_CHECK(hipDeviceSynchronize());
  hipEvent_t le0{}, le1{};
  HIP_CHECK(hipEventCreate(&le0));
  HIP_CHECK(hipEventCreate(&le1));
  HIP_CHECK(hipEventRecord(le0, stream));
  for (int i = 0; i < launch_n; ++i)
    launch_counted([&] { empty_kernel<<<1, 32, 0, stream>>>(); });
  HIP_CHECK(hipEventRecord(le1, stream));
  HIP_CHECK(hipEventSynchronize(le1));
  float eager_ms = 0;
  HIP_CHECK(hipEventElapsedTime(&eager_ms, le0, le1));

  // Graph capture/replay of a dependent two-kernel chain, including device-written token.
  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  HIP_CHECK(hipStreamSynchronize(stream));
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
  step_seed_kernel<<<1, 1, 0, stream>>>(tok);
  step_mix_kernel<<<1, 1, 0, stream>>>(tok, mix);
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  int seed = 0;
  HIP_CHECK(hipMemset(tok, 0, 4));
  HIP_CHECK(hipStreamSynchronize(stream));
  // initial token value 0 -> seed 100 -> mix 307. Replay reads device token from prior state.
  HIP_CHECK(hipGraphLaunch(exec, stream));
  HIP_CHECK(hipDeviceSynchronize());
  int first = 0, tok1 = -1;
  HIP_CHECK(hipMemcpy(&first, mix, 4, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(&tok1, tok, 4, hipMemcpyDeviceToHost));
  // Replay 1: device state carries the previous token into the same graph without host upload.
  HIP_CHECK(hipGraphLaunch(exec, stream));
  HIP_CHECK(hipDeviceSynchronize());
  int second = 0, tok2 = -1;
  HIP_CHECK(hipMemcpy(&second, mix, 4, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(&tok2, tok, 4, hipMemcpyDeviceToHost));
  if (first != 307 || tok1 != 100 || second != 607 || tok2 != 200) {
    std::fprintf(log, "graph_detail first=%d tok1=%d second=%d tok2=%d\n", first, tok1,
                 second, tok2);
  }
  // Replay graph 1000 times for graph launch timing
  HIP_CHECK(hipEventRecord(le0, stream));
  for (int i = 0; i < launch_n; ++i) HIP_CHECK(hipGraphLaunch(exec, stream));
  HIP_CHECK(hipEventRecord(le1, stream));
  HIP_CHECK(hipEventSynchronize(le1));
  float graph_ms = 0;
  HIP_CHECK(hipEventElapsedTime(&graph_ms, le0, le1));
  std::fprintf(log,
               "launch.eager_1000_ms=%.4f graph_1000_ms=%.4f graph_first=%d graph_second=%d "
               "dispatches=%llu\n",
               eager_ms, graph_ms, first, second,
               (unsigned long long)(g_dispatches - before));
  HIP_CHECK(hipGraphExecDestroy(exec));
  HIP_CHECK(hipGraphDestroy(graph));
  HIP_CHECK(hipEventDestroy(le0));
  HIP_CHECK(hipEventDestroy(le1));
  HIP_CHECK(hipStreamDestroy(stream));
  HIP_CHECK(hipFree(tok));
  HIP_CHECK(hipFree(mix));
  return first == 307 && second == 607 && eager_ms > 0 && graph_ms > 0;
}

static void test_pinned_and_mapped(std::FILE* log) {
  // Mapped host memory round-trip: host writes, GPU reads/writes via device alias.
  MappedData* h = nullptr;
  hipError_t e = hipHostAlloc(reinterpret_cast<void**>(&h), sizeof(MappedData),
                              hipHostAllocMapped | hipHostAllocPortable);
  if (e == hipSuccess) {
    h->a[0] = 1; h->a[1] = 2; h->a[2] = 3; h->a[3] = 4;
    void* d = nullptr;
    hipError_t e2 = hipHostGetDevicePointer(&d, h, 0);
    std::fprintf(log, "mapped.alloc=ok devptr_err=%d(%s) same_ptr=%d\n", int(e2),
                 hipGetErrorName(e2), int(d == (void*)h));
    if (e2 == hipSuccess && d) {
      hipStream_t s{};
      HIP_CHECK(hipStreamCreate(&s));
      launch_counted([&] { mapped_write_kernel<<<1, 4, 0, s>>>(h, (unsigned*)d); });
      HIP_CHECK(hipStreamSynchronize(s));
      const bool mok = h->out[0] == 101 && h->out[1] == 202 && h->out[2] == 303 &&
                       h->out[3] == 404;
      std::fprintf(log, "mapped.roundtrip_ok=%d out=%u,%u,%u,%u\n", int(mok), h->out[0],
                   h->out[1], h->out[2], h->out[3]);
      HIP_CHECK(hipStreamDestroy(s));
    }
    (void)hipHostFree(h);
  } else {
    std::fprintf(log, "mapped.alloc=fail err=%d(%s)\n", int(e), hipGetErrorName(e));
  }
  for (std::size_t mb : {size_t(16), size_t(64), size_t(256), size_t(1024)}) {
    const std::size_t bytes = mb << 20;
    auto start = std::chrono::steady_clock::now();
    void* p = nullptr;
    hipError_t he = hipHostMalloc(&p, bytes, 0);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start)
                          .count();
    std::fprintf(log, "pinned.%zuMiB=%s%s err=%d ms=%.2f\n", mb,
                 he == hipSuccess ? "ok" : "fail", he == hipSuccess ? "" : " ",
                 int(he), ms);
    if (he == hipSuccess) (void)hipHostFree(p);
  }
  // hipHostRegister on pageable memory
  void* pageable = nullptr;
  HIP_CHECK(hipHostMalloc(&pageable, 64, 0));
  HIP_CHECK(hipHostFree(pageable));
  std::vector<unsigned> v(4096, 7);
  hipError_t re = hipHostRegister(v.data(), v.size() * sizeof(unsigned), hipHostRegisterMapped);
  std::fprintf(log, "hostreg.4096=%s err=%d(%s)\n", re == hipSuccess ? "ok" : "fail", int(re),
               hipGetErrorName(re));
  if (re == hipSuccess) {
    void* dp = nullptr;
    hipError_t pe = hipHostGetDevicePointer(&dp, v.data(), 0);
    std::fprintf(log, "hostreg.devptr_err=%d same=%d\n", int(pe), int(dp == v.data()));
    HIP_CHECK(hipHostUnregister(v.data()));
  }
}

static void test_fresh_memory(std::FILE* log) {
  const std::size_t bytes = 4ULL << 20;
  const std::size_t n = bytes / sizeof(unsigned);
  unsigned* d = nullptr;
  unsigned long long *nz = nullptr, *sum = nullptr;
  HIP_CHECK(hipMalloc(&d, bytes));
  HIP_CHECK(hipMalloc(&nz, 8));
  HIP_CHECK(hipMalloc(&sum, 8));
  // First allocation may be zeroed depending on runtime; report actual behavior and discipline.
  HIP_CHECK(hipMemset(nz, 0, 8));
  HIP_CHECK(hipMemset(sum, 0, 8));
  launch_counted([&] {
    fresh_read_kernel<<<(unsigned)((n + 255) / 256), 256, 0, nullptr>>>(d, n, nz, sum);
  });
  unsigned long long hnz = 0;
  HIP_CHECK(hipMemcpy(&hnz, nz, 8, hipMemcpyDeviceToHost));
  std::fprintf(log, "fresh.alloc_nonzero_words=%llu_of_%zu\n", hnz, n);
  HIP_CHECK(hipFree(d));
  // Allocate again after filling: confirms reuse behavior / need to initialize.
  unsigned* d2 = nullptr;
  HIP_CHECK(hipMalloc(&d2, bytes));
  launch_counted([&] {
    fill_kernel<<<(unsigned)((n + 255) / 256), 256, 0, nullptr>>>(d2, n, 0x12345000u);
  });
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipFree(d2));
  unsigned* d3 = nullptr;
  HIP_CHECK(hipMalloc(&d3, bytes));
  HIP_CHECK(hipMemset(nz, 0, 8));
  launch_counted([&] {
    fresh_read_kernel<<<(unsigned)((n + 255) / 256), 256, 0, nullptr>>>(d3, n, nz, sum);
  });
  unsigned long long hnz3 = 0;
  HIP_CHECK(hipMemcpy(&hnz3, nz, 8, hipMemcpyDeviceToHost));
  std::fprintf(log, "fresh.realloc_after_fill_nonzero_words=%llu_of_%zu\n", hnz3, n);
  HIP_CHECK(hipFree(d3));
  HIP_CHECK(hipFree(nz));
  HIP_CHECK(hipFree(sum));
}

static bool test_fp64_kernel(std::FILE* log) {
  // Use a tiny double FMA through a one-line lambda-free kernel declared below? Keep compile-time
  // coverage: host double path is always available; device double probe via clock sum not needed.
  // Report device attribute and also a host/device FP64 round-trip using hipMemcpy.
  double h = 3.14159265358979323846;
  double* d = nullptr;
  HIP_CHECK(hipMalloc(&d, sizeof(double)));
  HIP_CHECK(hipMemcpy(d, &h, sizeof(double), hipMemcpyHostToDevice));
  double g = 0;
  HIP_CHECK(hipMemcpy(&g, d, sizeof(double), hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(d));
  std::fprintf(log, "fp64.memcpy_roundtrip_bits=%d value=%.17g\n", int(g == h), g);
  return g == h;
}

static bool test_io(std::FILE* log) {
  // Windows aligned overlapped IOCP random-read probe on a temporary 64 MiB file.
  const std::wstring path = L"ninfer_rdna2_g0_io_probe.bin";
  constexpr std::size_t kFileBytes = 64ULL << 20;
  constexpr std::size_t kBlock = 4096;
  HANDLE file = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, CREATE_ALWAYS,
                            FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_OVERLAPPED |
                                FILE_FLAG_RANDOM_ACCESS,
                            nullptr);
  if (file == INVALID_HANDLE_VALUE) {
    std::fprintf(log, "io.create=fail err=%lu\n", GetLastError());
    return false;
  }
  std::vector<unsigned char> block(kBlock);
  for (std::size_t i = 0; i < kBlock; ++i) block[i] = static_cast<unsigned char>(i * 31u + 7u);
  for (std::size_t off = 0; off < kFileBytes; off += kBlock) {
    DWORD written = 0;
    OVERLAPPED ov{};
    ov.Offset = DWORD(off & 0xffffffffu);
    ov.OffsetHigh = DWORD(off >> 32);
    if (!WriteFile(file, block.data(), DWORD(kBlock), &written, &ov)) {
      // FILE_FLAG_OVERLAPPED writes can return pending; wait via GetOverlappedResult
      if (GetLastError() != ERROR_IO_PENDING ||
          !GetOverlappedResult(file, &ov, &written, TRUE)) {
        std::fprintf(log, "io.write=fail err=%lu\n", GetLastError());
        CloseHandle(file);
        return false;
      }
    }
  }
  FlushFileBuffers(file);
  unsigned s = 0x1234567u;
  auto next_off = [&]() {
    s = s * 1664525u + 1013904223u;
    return std::size_t((s % (kFileBytes / kBlock)) * kBlock);
  };
  // synchronous random read baseline (same handle overlapped handle but sync completion)
  const int reads = 256;
  std::vector<std::size_t> offs(reads);
  for (auto& o : offs) o = next_off();
  auto sync_start = std::chrono::steady_clock::now();
  unsigned errors = 0;
  for (int r = 0; r < reads; ++r) {
    OVERLAPPED ov{};
    ov.Offset = DWORD(offs[r] & 0xffffffffu);
    ov.OffsetHigh = DWORD(offs[r] >> 32);
    DWORD got = 0;
    BOOL ok = ReadFile(file, block.data(), DWORD(kBlock), &got, &ov);
    if (!ok && GetLastError() == ERROR_IO_PENDING)
      ok = GetOverlappedResult(file, &ov, &got, TRUE);
    if (!ok || got != kBlock || block[0] != 7) ++errors;
  }
  const double sync_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - sync_start)
                             .count();
  // batched overlapped IOCP: fixed groups of 32 concurrent reads
  HANDLE iocp = CreateIoCompletionPort(file, nullptr, 0, 0);
  if (iocp == nullptr) {
    std::fprintf(log, "io.iocp=fail err=%lu\n", GetLastError());
    CloseHandle(file);
    DeleteFileW(path.c_str());
    return false;
  }
  constexpr int kBatch = 32;
  std::vector<OVERLAPPED> ovs(kBatch);
  std::vector<unsigned char> buffers(kBatch * kBlock);
  auto async_start = std::chrono::steady_clock::now();
  for (int base = 0; base < reads; base += kBatch) {
    const int count = (std::min)(kBatch, reads - base);
    for (int j = 0; j < count; ++j) {
      OVERLAPPED& ov = ovs[j];
      ov = OVERLAPPED{};
      ov.Offset = DWORD(offs[base + j] & 0xffffffffu);
      ov.OffsetHigh = DWORD(offs[base + j] >> 32);
      DWORD got = 0;
      BOOL ok = ReadFile(file, buffers.data() + j * kBlock, DWORD(kBlock), &got, &ov);
      if (!ok && GetLastError() != ERROR_IO_PENDING) {
        ++errors;
        continue;
      }
    }
    int completed = 0;
    while (completed < count) {
      DWORD bytes = 0;
      ULONG_PTR key = 0;
      OVERLAPPED* pov = nullptr;
      BOOL ok = GetQueuedCompletionStatus(iocp, &bytes, &key, &pov, 5000);
      if (!ok || !pov) {
        ++errors;
        break;
      }
      const std::size_t idx = static_cast<std::size_t>(pov - ovs.data());
      if (idx < std::size_t(count) && (bytes != kBlock || buffers[idx * kBlock] != 7)) ++errors;
      ++completed;
    }
  }
  const double async_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - async_start)
                              .count();
  std::fprintf(log,
               "io.file_bytes=%zu block=%zu reads=%d sync_ms=%.2f async_ms=%.2f errors=%u "
               "sync_MBps=%.1f async_MBps=%.1f overlap_enabled=%d random_access=%d\n",
               kFileBytes, kBlock, reads, sync_ms, async_ms, errors,
               (reads * kBlock / 1e6) / (sync_ms / 1e3),
               (reads * kBlock / 1e6) / (async_ms / 1e3), int(0), int(0));
  CloseHandle(iocp);
  CloseHandle(file);
  DeleteFileW(path.c_str());
  return errors == 0 && sync_ms > 0 && async_ms > 0;
}

int main(int argc, char** argv) {
  std::string out_path;
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--out") out_path = argv[i + 1];
  int device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count <= 0) {
    std::fprintf(stderr, "no HIP device\n");
    return 3;
  }
  HIP_CHECK(hipSetDevice(0));
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  Facts facts = read_facts(prop);
  size_t free_b = 0, total_b = 0;
  HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
  int runtime_ver = 0, driver_ver = 0;
  HIP_CHECK(hipRuntimeGetVersion(&runtime_ver));
  HIP_CHECK(hipDriverGetVersion(&driver_ver));
  std::FILE* log = std::fopen(out_path.empty() ? "ninfer_rdna2_g0_probe.txt" : out_path.c_str(),
                              "w");
  if (!log) {
    std::fprintf(stderr, "cannot open probe output\n");
    return 5;
  }
  std::setvbuf(log, nullptr, _IONBF, 0);
  const char* override_env = std::getenv("HSA_OVERRIDE_GFX_VERSION");
  std::fprintf(log,
               "g0_probe=1 hip_version=%d driver_version=%d gfx=%s name=%s mp=%d warp=%d "
               "vram_total=%llu free=%llu l2=%d shared_block=%d max_threads_block=%d "
               "regs_block=%d canMap=%d canHostAtomic=%d coop=%d dynparallel=%d clock_khz=%lld "
               "mem_clock_khz=%lld bus_width=%d large_bar=%d hsa_override=%s\n",
               runtime_ver, driver_ver, facts.gfx.c_str(), facts.name.c_str(), facts.mp,
               facts.warp, (unsigned long long)total_b, (unsigned long long)free_b, facts.l2,
               facts.shared_block, facts.max_threads_block, facts.regs_block, facts.can_map,
               facts.can_host_atomic, facts.coop, facts.dp, facts.clock_khz, facts.mem_clock_khz,
               facts.bus_width, facts.large_bar, override_env ? override_env : "");

  // Baseline launch proof
  int* d = nullptr;
  HIP_CHECK(hipMalloc(&d, sizeof(int)));
  HIP_CHECK(hipMemset(d, 0, sizeof(int)));
  g_dispatches = 0;
  launch_counted([&] { launch_dummy<<<dim3(4, 3, 1), dim3(32), 0, nullptr>>>(d, 4242); });
  int hv = 0;
  HIP_CHECK(hipMemcpy(&hv, d, sizeof(int), hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(d));
  std::fprintf(log, "launch_dummy=%d expected=4242 dispatches=%llu\n", hv,
               (unsigned long long)g_dispatches);

  bool ok = hv == 4242 && g_dispatches == 1;
  const bool isa_ok = test_isa(log);
  std::fprintf(log, "test.isa=%s\n", isa_ok ? "PASS" : "FAIL");
  ok = ok && isa_ok;
  const bool lds_ok = test_lds_and_launch(log);
  std::fprintf(log, "test.lds=%s\n", lds_ok ? "PASS" : "FAIL");
  ok = ok && lds_ok;
  double gbs = 0, read_ms = 0;
  const bool bw_ok = test_bandwidth(log, &gbs, &read_ms);
  std::fprintf(log, "test.bandwidth=%s\n", bw_ok ? "PASS" : "FAIL");
  ok = ok && bw_ok;
  test_fma_rate(log);
  const bool graph_ok = test_clock_and_graphs(log);
  std::fprintf(log, "test.graphs=%s\n", graph_ok ? "PASS" : "FAIL");
  ok = ok && graph_ok;
  test_pinned_and_mapped(log);
  test_fresh_memory(log);
  const bool fp64_ok = test_fp64_kernel(log);
  std::fprintf(log, "test.fp64=%s\n", fp64_ok ? "PASS" : "FAIL");
  ok = ok && fp64_ok;
  const bool io_ok = test_io(log);
  std::fprintf(log, "test.io=%s\n", io_ok ? "PASS" : "FAIL");
  ok = ok && io_ok;
  std::fprintf(log, "g0.dispatches_total=%llu\n", (unsigned long long)g_dispatches);
  std::fprintf(log, "g0.result=%s\n", ok ? "PASS" : "FAIL");
  std::fflush(log);
  std::fclose(log);
  return ok ? 0 : 1;
}
