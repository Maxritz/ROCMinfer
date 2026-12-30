#include "artifact/ds_io.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace rocminfer::artifact {
namespace {

// ---------------------------------------------------------------------------
// Hand-declared DirectStorage 1.x COM interfaces. Method order matches
// dstorage.h 1.4 exactly (the three IUnknown methods first for every
// interface). DSTORAGE_REQUEST layout likewise copied; the static_assert
// guards against a header/ABI drift.
// ---------------------------------------------------------------------------

using Hr = long; // HRESULT

struct DsUnknown { // IUnknown
    virtual Hr STDMETHODCALLTYPE QueryInterface(const void*, void**) = 0;
    virtual unsigned long STDMETHODCALLTYPE AddRef() = 0;
    virtual unsigned long STDMETHODCALLTYPE Release() = 0;
};

struct DsFile : DsUnknown { // IDStorageFile
    virtual void STDMETHODCALLTYPE Close() = 0;
    virtual void STDMETHODCALLTYPE GetFileInformation(void* info) = 0;
};

struct DsStatusArray : DsUnknown { // IDStorageStatusArray
    virtual bool STDMETHODCALLTYPE IsComplete(unsigned int index) = 0;
    virtual Hr STDMETHODCALLTYPE GetHResult(unsigned int index) = 0;
};

struct DsQueue : DsUnknown { // IDStorageQueue
    virtual void STDMETHODCALLTYPE EnqueueRequest(const void* request) = 0;
    virtual void STDMETHODCALLTYPE EnqueueStatus(void* statusArray,
                                                 unsigned int index) = 0;
    virtual void STDMETHODCALLTYPE EnqueueSignal(void* fence,
                                                 unsigned long long value) = 0;
    virtual void STDMETHODCALLTYPE Submit() = 0;
    virtual void STDMETHODCALLTYPE CancelRequestsWithTag(
        unsigned long long mask, unsigned long long value) = 0;
    virtual void STDMETHODCALLTYPE Close() = 0;
    virtual void* STDMETHODCALLTYPE GetErrorEvent() = 0;
    virtual void STDMETHODCALLTYPE RetrieveErrorRecord(void* record) = 0;
    virtual Hr STDMETHODCALLTYPE Query(void* desc) = 0;
};

struct DsFactory : DsUnknown { // IDStorageFactory
    virtual Hr STDMETHODCALLTYPE CreateQueue(const void* desc, const void* riid,
                                             void** ppv) = 0;
    virtual Hr STDMETHODCALLTYPE OpenFile(const wchar_t* path, const void* riid,
                                          void** ppv) = 0;
    virtual Hr STDMETHODCALLTYPE CreateStatusArray(unsigned int capacity,
                                                   const char* name,
                                                   const void* riid,
                                                   void** ppv) = 0;
    virtual void STDMETHODCALLTYPE SetDebugFlags(unsigned int flags) = 0;
    virtual Hr STDMETHODCALLTYPE SetStagingBufferSize(unsigned int size) = 0;
};

// DSTORAGE_REQUEST (dstorage.h 1.4): Options(16), Source union (FILE variant
// {ptr, offset, size} = 24 with tail padding), Destination union (MEMORY
// variant {ptr, size} = 16), UncompressedSize(4)+pad(4), CancellationTag(8),
// Name(8) = 80 bytes total, natural 8-alignment.
struct DsRequestOptions {
    unsigned long long words[2]; // left all-zero: FILE->MEMORY, no compression
};
struct DsRequest {
    DsRequestOptions options;      // 16
    const void* source;            // 8  : Source.File.Source
    unsigned long long source_off; // 8  : Source.File.Offset
    unsigned int source_size;      // 4  : Source.File.Size
    unsigned int source_pad;       // 4  : union tail padding
    void* destination;             // 8  : Destination.Memory.Buffer
    unsigned int destination_size; // 4  : Destination.Memory.Size
    unsigned int destination_pad;  // 4  : union tail padding
    unsigned int uncompressed;     // 4  : UncompressedSize
    unsigned int pad0;             // 4  : padding to 8-align CancellationTag
    unsigned long long tag;        // 8  : CancellationTag
    const char* name;              // 8  : Name
};
static_assert(sizeof(DsRequest) == 80, "DSTORAGE_REQUEST layout drifted");

struct DsQueueDesc {
    int source_type;        // 0 = DSTORAGE_REQUEST_SOURCE_FILE
    unsigned short capacity;
    signed char priority;   // 0 = DSTORAGE_PRIORITY_NORMAL
    const char* name;
    void* device;           // nullptr -> MEMORY destinations, no D3D12 device
};

constexpr unsigned int kDsMaxRequestBytes = 32u << 20; // unpaged destination cap
constexpr unsigned short kDsQueueCapacity = 4096;      // <= DSTORAGE_MAX_QUEUE_CAPACITY (0x2000)

using DStorageGetFactoryFn = Hr(WINAPI*)(const void* riid, void** ppv);

// IIDs copied from dstorage.h DECLARE_INTERFACE_IID_ declarations.
// IID_IDStorageFactory {6924ea0c-c3cd-4826-b10a-f64f4ed927c1}
constexpr unsigned char kFactoryIid[16] = {0x0c, 0xea, 0x24, 0x69, 0xcd, 0xc3,
                                           0x26, 0x48, 0xb1, 0x0a, 0xf6, 0x4f,
                                           0x4e, 0xd9, 0x27, 0xc1};
// IID_IDStorageFile {5de95e7b-955a-4868-a73c-243b29f4b8da}
constexpr unsigned char kFileIid[16] = {0x7b, 0x5e, 0xe9, 0x5d, 0x5a, 0x95,
                                        0x68, 0x48, 0xa7, 0x3c, 0x24, 0x3b,
                                        0x29, 0xf4, 0xb8, 0xda};
// IID_IDStorageQueue {cfdbd83f-9e06-4fda-8ea5-69042137f49b}
constexpr unsigned char kQueueIid[16] = {0x3f, 0xd8, 0xdb, 0xcf, 0x06, 0x9e,
                                         0xda, 0x4f, 0x8e, 0xa5, 0x69, 0x04,
                                         0x21, 0x37, 0xf4, 0x9b};
// IID_IDStorageStatusArray {82397587-7cd5-453b-a02e-31379bd64656}
constexpr unsigned char kStatusIid[16] = {0x87, 0x75, 0x39, 0x82, 0xd5, 0x7c,
                                          0x3b, 0x45, 0xa0, 0x2e, 0x31, 0x37,
                                          0x9b, 0xd6, 0x46, 0x56};

std::runtime_error ds_fail(const std::string& what, Hr hr) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), " (hr=0x%08lX)", static_cast<unsigned long>(hr));
    return std::runtime_error("DsIo: " + what + " failed" + buf);
}

// One-shot DirectStorage bootstrap: LoadLibrary -> factory -> queue -> status
// array. Returns true on success. Called under SEH from register_file; the
// 1.4.0-preview1 redistributable has been observed to fault inside
// DStorageSetConfigurationCore, which this isolates from the engine.

} // namespace

struct DsIo::Impl {
    HMODULE mod = nullptr;
    DStorageGetFactoryFn get_factory = nullptr;
    DsFactory* factory = nullptr;
    DsQueue* queue = nullptr;
    DsStatusArray* status = nullptr;

    struct Shard {
        DsFile* file = nullptr;
    };
    std::vector<Shard> slots; // id -> shard; freed ids recycled

    Stats stats;
    std::mutex submit_mu; // serializes Enqueue*/Submit/IsComplete waves
    bool dead = false;    // a wave failed hard; stop using DS this process

    ~Impl() { release(); }

    void release() noexcept {
        if (queue) queue->Release();
        if (status) status->Release();
        for (auto& s : slots)
            if (s.file) s.file->Release();
        if (factory) factory->Release();
        if (mod) FreeLibrary(mod);
        queue = nullptr;
        status = nullptr;
        slots.clear();
        factory = nullptr;
        mod = nullptr;
    }

    // A hard DS failure marks the runtime dead so later batches stop
    // attempting DS (and stop paying wave-fallback double reads).
    void mark_dead(const char* what, Hr hr) {
        char buf[48];
        std::snprintf(buf, sizeof(buf), "hr=0x%08lX", static_cast<unsigned long>(hr));
        std::fprintf(stderr, "[ds] %s failed (%s); falling back to overlapped IO\n",
                     what, buf);
        dead = true;
    }

    // One-shot DirectStorage bootstrap: LoadLibrary -> factory -> queue ->
    // status array. Returns true on success. Called under SEH from
    // register_file; the 1.4.0-preview1 redistributable has been observed to
    // fault inside DStorageSetConfigurationCore, which this isolates.
    static bool bootstrap(Impl* p) {
        p->mod = LoadLibraryW(L"dstorage.dll");
        if (!p->mod) {
            // Silent: DS is optional and the dlls are not deployed by default;
            // the overlapped Windows path serves all reads.
            return false;
        }
        p->get_factory = reinterpret_cast<DStorageGetFactoryFn>(
            reinterpret_cast<void*>(GetProcAddress(p->mod, "DStorageGetFactory")));
        if (!p->get_factory) {
            std::fprintf(stderr, "[ds] disabled: DStorageGetFactory missing\n");
            return false;
        }
        Hr hr = 0;
        if (std::getenv("ROCMINFER_DS_TRACE"))
            std::fprintf(stderr, "[ds-step] calling get_factory\n");
        hr = p->get_factory(kFactoryIid, reinterpret_cast<void**>(&p->factory));
        if (std::getenv("ROCMINFER_DS_TRACE"))
            std::fprintf(stderr, "[ds-step] get_factory hr=0x%08lX factory=%p\n",
                         static_cast<unsigned long>(hr),
                         reinterpret_cast<void*>(p->factory));
        if (FAILED(hr)) {
            std::fprintf(stderr, "[ds] disabled: DStorageGetFactory hr=0x%08lX\n",
                         static_cast<unsigned long>(hr));
            return false;
        }
        // The preview core faults probing BypassIO on some NVMe driver stacks
        // (observed CreateQueue hr=0x8CBA6970). Set the configuration BEFORE
        // any queue exists: disable BypassIO, GPU decompression and telemetry
        // (we read raw GGUF, never compressed). DStorageSetConfiguration is a
        // global export, loaded dynamically too. Field order from dstorage.h:
        // NumSubmitThreads, NumBuiltInCpuDecompressionThreads, ForceMappingLayer,
        // DisableBypassIO, DisableTelemetry, DisableGpuDecompressionMetacommand,
        // DisableGpuDecompression.
        using DStorageSetConfigurationFn = Hr(WINAPI*)(const void*);
        if (const auto set_cfg = reinterpret_cast<DStorageSetConfigurationFn>(
                reinterpret_cast<void*>(GetProcAddress(p->mod,
                                                       "DStorageSetConfiguration")))) {
            struct DsConfiguration {
                unsigned int num_submit_threads;          // UINT32 NumSubmitThreads (0 = default)
                int num_cpu_decompression_threads;        // INT32 NumBuiltInCpuDecompressionThreads (0)
                int force_mapping_layer;                  // BOOL
                int disable_bypass_io;                    // BOOL
                int disable_telemetry;                    // BOOL
                int disable_gpu_decompression_metacommand;// BOOL
                int disable_gpu_decompression;            // BOOL
            } cfg{};
            cfg.num_cpu_decompression_threads = 0;
            cfg.disable_bypass_io = 1;
            cfg.disable_telemetry = 1;
            cfg.disable_gpu_decompression_metacommand = 1;
            cfg.disable_gpu_decompression = 1;
            // ROCMINFER_DS_SETCONFIG=0 skips this call (crash localisation).
            if (std::getenv("ROCMINFER_DS_TRACE"))
                std::fprintf(stderr, "[ds-step] calling set_config\n");
            if (!std::getenv("ROCMINFER_DS_NOSETCONFIG")) (void)set_cfg(&cfg);
            if (std::getenv("ROCMINFER_DS_TRACE"))
                std::fprintf(stderr, "[ds-step] set_config done\n");
        }
        // FILE -> MEMORY queue with a null device: kernel-mode IO, no D3D12
        // object, no Agility DLL, nothing the GPU stack touches.
        DsQueueDesc desc{};
        desc.source_type = 0;
        desc.capacity = kDsQueueCapacity;
        desc.priority = 0;
        desc.name = "rocminfer-expert-io";
        desc.device = nullptr;
        if (std::getenv("ROCMINFER_DS_TRACE"))
            std::fprintf(stderr, "[ds-step] calling CreateQueue\n");
        hr = p->factory->CreateQueue(&desc, kQueueIid,
                                     reinterpret_cast<void**>(&p->queue));
        if (std::getenv("ROCMINFER_DS_TRACE"))
            std::fprintf(stderr, "[ds-step] CreateQueue hr=0x%08lX\n",
                         static_cast<unsigned long>(hr));
        if (FAILED(hr)) {
            std::fprintf(stderr, "[ds] disabled: CreateQueue hr=0x%08lX\n",
                         static_cast<unsigned long>(hr));
            return false;
        }
        if (std::getenv("ROCMINFER_DS_TRACE"))
            std::fprintf(stderr, "[ds-step] calling CreateStatusArray\n");
        hr = p->factory->CreateStatusArray(kDsQueueCapacity,
                                           "rocminfer-expert-status", kStatusIid,
                                           reinterpret_cast<void**>(&p->status));
        if (std::getenv("ROCMINFER_DS_TRACE"))
            std::fprintf(stderr, "[ds-step] CreateStatusArray hr=0x%08lX\n",
                         static_cast<unsigned long>(hr));
        if (FAILED(hr)) {
            std::fprintf(stderr, "[ds] disabled: CreateStatusArray hr=0x%08lX\n",
                         static_cast<unsigned long>(hr));
            return false;
        }
        return true;
    }
};


DsIo& DsIo::instance() {
    static DsIo io;
    return io;
}

DsIo::~DsIo() {
    delete impl_;
    impl_ = nullptr;
}

bool DsIo::enabled() const noexcept {
    Impl* p = impl_;
    if (!p) return false;
    std::lock_guard<std::mutex> lk(p->submit_mu);
    return !p->dead;
}

int DsIo::register_file(const std::filesystem::path& path) noexcept {
    Impl* p = impl_;
    if (!p) {
        // Lazily bring up the DS runtime on first registration.
        const char* env = std::getenv("ROCMINFER_DS");
        if (!env || !*env || *env == '0') return -1;
        try {
            p = new Impl();
            // The 1.4.0-preview1 redistributable crashes (AV inside
            // DStorageSetConfigurationCore) on some systems during factory
            // creation. Run the whole bootstrap on a detached thread with a
            // hard timeout and SEH: any crash or hang degrades to the
            // overlapped path instead of killing the engine.
            auto bootstrap = [p]() -> int {
                __try {
                    return Impl::bootstrap(p) ? 1 : 0;
                } __except (EXCEPTION_EXECUTE_HANDLER) {
                    std::fprintf(stderr,
                                 "[ds] disabled: exception 0x%08lX in DirectStorage "
                                 "bootstrap (preview redistributable?); using overlapped "
                                 "IO\n",
                                 static_cast<unsigned long>(GetExceptionCode()));
                    return 0;
                }
            };
            std::future<int> result = std::async(std::launch::async, bootstrap);
            if (result.wait_for(std::chrono::seconds(3)) != std::future_status::ready) {
                std::fprintf(stderr, "[ds] disabled: DirectStorage bootstrap timed out; "
                                     "using overlapped IO\n");
                delete p;
                return -1;
            }
            if (result.get() != 1) {
                delete p;
                return -1;
            }
            impl_ = p;
        } catch (...) {
            return -1;
        }
    }

    if (!p->factory) return -1;
    // Registering a file after a hard failure keeps the fallback working.
    if (p->dead) return -1;

    std::lock_guard<std::mutex> lk(p->submit_mu);
    int id = -1;
    for (std::size_t i = 0; i < p->slots.size(); ++i) {
        if (!p->slots[i].file) { id = static_cast<int>(i); break; }
    }
    if (id < 0) {
        if (p->slots.size() >= 64) return -1;
        id = static_cast<int>(p->slots.size());
        p->slots.emplace_back();
    }
    const std::wstring w = path.wstring();
    DsFile* file = nullptr;
    const Hr hr = p->factory->OpenFile(w.c_str(), kFileIid,
                                       reinterpret_cast<void**>(&file));
    if (FAILED(hr)) {
        ++p->stats.file_failures;
        std::fprintf(stderr, "[ds] OpenFile failed hr=0x%08lX for '%ls'\n",
                     static_cast<unsigned long>(hr), w.c_str());
        return -1;
    }
    p->slots[static_cast<std::size_t>(id)].file = file;
    return id;
}

void DsIo::unregister_file(int id) noexcept {
    Impl* p = impl_;
    if (!p || id < 0 || static_cast<std::size_t>(id) >= p->slots.size()) return;
    std::lock_guard<std::mutex> lk(p->submit_mu);
    if (p->slots[static_cast<std::size_t>(id)].file) {
        p->slots[static_cast<std::size_t>(id)].file->Release();
        p->slots[static_cast<std::size_t>(id)].file = nullptr;
    }
}

DsIo::Stats DsIo::stats() const {
    Stats out;
    if (impl_) {
        std::lock_guard<std::mutex> lk(impl_->submit_mu);
        out = impl_->stats;
    }
    return out;
}

void DsIo::read_batch(int file_id, const DsReadRequest* requests, int count,
                      const std::function<void(const DsReadRequest&)>& fallback_fn) {
    if (count <= 0) return;
    if (!requests) throw std::invalid_argument("DsIo: null read_batch request");
    Impl* p = impl_;
    DsFile* file = nullptr;
    if (!p || p->dead || file_id < 0 ||
        static_cast<std::size_t>(file_id) >= p->slots.size()) {
        for (int i = 0; i < count; ++i) fallback_fn(requests[i]);
        return;
    }
    file = p->slots[static_cast<std::size_t>(file_id)].file;
    if (!file) {
        for (int i = 0; i < count; ++i) fallback_fn(requests[i]);
        return;
    }

    // Collect DS-eligible requests; oversize ones go straight to the fallback.
    std::vector<const DsReadRequest*> ds_reqs;
    ds_reqs.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        const DsReadRequest& r = requests[i];
        if (r.bytes == 0) continue;
        if (r.bytes > kDsMaxRequestBytes) {
            ++p->stats.fallbacks;
            fallback_fn(r);
            continue;
        }
        ds_reqs.push_back(&r);
    }
    if (ds_reqs.empty()) return;

    std::lock_guard<std::mutex> submit_lk(p->submit_mu);
    DsQueue* q = p->queue;
    DsStatusArray* st = p->status;

    std::size_t done = 0;
    while (done < ds_reqs.size()) {
        const std::size_t wave =
            std::min<std::size_t>(ds_reqs.size() - done, kDsQueueCapacity);
        for (std::size_t k = 0; k < wave; ++k) {
            const DsReadRequest& r = *ds_reqs[done + k];
            DsRequest req{};
            req.source = file;
            req.source_off = r.offset;
            req.source_size = static_cast<unsigned int>(r.bytes);
            req.destination = r.dst;
            req.destination_size = static_cast<unsigned int>(r.bytes);
            req.uncompressed = static_cast<unsigned int>(r.bytes);
            q->EnqueueRequest(&req);
        }
        q->EnqueueStatus(st, 0);
        q->Submit();
        ++p->stats.batches;
        p->stats.requests += wave;
        while (!st->IsComplete(0)) std::this_thread::yield();
        const Hr hr = st->GetHResult(0);
        if (FAILED(hr)) {
            // Whole wave back to the overlapped path: it rewrites every
            // destination buffer in full, so partial DS writes are safe.
            p->stats.requests -= wave;
            p->mark_dead("DirectStorage wave", hr);
            for (std::size_t k = 0; k < wave; ++k) {
                ++p->stats.fallbacks;
                fallback_fn(*ds_reqs[done + k]);
            }
        } else {
            for (std::size_t k = 0; k < wave; ++k)
                p->stats.bytes += ds_reqs[done + k]->bytes;
        }
        done += wave;
    }
}

} // namespace rocminfer::artifact

#else // !defined(_WIN32)

namespace rocminfer::artifact {

DsIo& DsIo::instance() {
    static DsIo io;
    return io;
}
DsIo::~DsIo() = default;
bool DsIo::enabled() const noexcept { return false; }
int DsIo::register_file(const std::filesystem::path&) noexcept { return -1; }
void DsIo::unregister_file(int) noexcept {}
DsIo::Stats DsIo::stats() const { return {}; }
void DsIo::read_batch(int, const DsReadRequest* requests, int count,
                      const std::function<void(const DsReadRequest&)>& fallback_fn) {
    for (int i = 0; i < count; ++i) fallback_fn(requests[i]);
}

} // namespace rocminfer::artifact

#endif
