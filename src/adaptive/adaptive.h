#pragma once
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <queue>
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <functional>
#include "adaptive/routing_store.h"

namespace rocminfer::adaptive {

// ---------- Capability manifest ----------
enum class CapabilityState { Supported, SupportedWithConstraints, Experimental, Unsupported };
struct Capability { std::string name; CapabilityState state = CapabilityState::Unsupported; std::string note; };
struct CapabilityManifest {
    std::string model_fingerprint;
    std::string arch;
    std::vector<Capability> caps;
    std::string to_json() const;
};

// ---------- Observed ops / routing ----------
struct ObservedOp {
    std::string op;
    int tokens = 0;
    double host_ms = 0.0;
    double device_ms = 0.0;
    std::uint64_t launches = 0;
    std::vector<int> expert_ids; // MoE
    std::vector<float> router_scores;
    int layer = -1;
};
// Trivially copyable routing record: enqueued from the decode hot path with no
// allocation, no std::string, no per-event std::vector.
struct RoutingEvent {
    int layer = -1;
    int n = 0;
    int ids[32] = {};
    float scores[32] = {};
};
class Observer {
public:
    static constexpr std::size_t kMaxBuffer = 4096;
    static constexpr int kMaxRouteIds = 32;
    static constexpr std::size_t kRouteRing = 2048;
    void record(const ObservedOp& o);
    void record_routing(int layer, const std::vector<int>& experts, const std::vector<float>& scores);
    // Hot-path variant of the above: bounded ring, overwrites the oldest entry,
    // allocation-free, single uncontended lock.
    void record_routing_pod(const RoutingEvent& e);
    void record_dense_activation(int layer, const std::vector<float>& summary);
    std::vector<ObservedOp> snapshot() const;
    void clear();
    std::size_t size() const;
    std::size_t routing_size() const;
    // Sum of per-expert routing counts observed so far, indexed [layer][expert]
    // for layers < max_layers and experts < max_experts. Drains nothing; used to
    // materialise the MIP profile at finalize time.
    void routing_counts(std::vector<std::vector<int>>& out, int max_layers, int max_experts) const;
private:
    mutable std::mutex mu_;
    std::vector<ObservedOp> buf_;
    std::size_t buf_head_ = 0;
    std::vector<RoutingEvent> route_;
    std::size_t route_head_ = 0;
    std::size_t route_count_ = 0;
};

// ---------- MIP ----------
struct KernelStat {
    std::string name;
    std::uint64_t launches = 0;
    double device_ms = 0.0;
    double host_ms = 0.0;
    std::uint64_t bytes = 0;
};
struct TaskProfile {
    std::string task;
    double weight = 1.0;
    std::map<int, std::vector<double>> expert_usage; // layer -> expert counts
};
struct MIP {
    std::string model_id;
    std::string model_fingerprint;
    std::string arch;
    std::uint64_t params = 0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    double reward = 0.0;
    std::vector<KernelStat> kernels;
    std::vector<TaskProfile> tasks;
    std::map<std::string, std::string> metadata;
    std::uint64_t schema_version = 2;
    RoutingProfile routing;
    bool save_json(const std::string& path) const;
    bool save_mdbx(const std::string& path) const;
    static bool load_json(const std::string& path, MIP& out);
    static bool load_mdbx(const std::string& path, MIP& out);
};

// ---------- AIRS ----------
enum class ErrorClass { Numerical, Routing, Quality, Performance, Memory, IO, Backend, Unknown };
struct ErrorRecord {
    std::string event_id;
    std::string signature_id;
    std::string model_fingerprint;
    ErrorClass cls = ErrorClass::Unknown;
    std::string message;
    std::string context; // redacted
    std::string backend;
    int layer = -1;
    int expert = -1;
    std::uint64_t ts = 0;
    std::string research_status = "new";
    std::vector<std::string> candidate_fixes;
    bool verified = false;
};
class AIRS {
public:
    std::string report(const ErrorRecord& e); // returns signature_id
    std::vector<ErrorRecord> records() const;
    std::vector<ErrorRecord> by_signature(const std::string& sig) const;
    bool save(const std::string& path) const;
    void clear();
private:
    mutable std::mutex mu_;
    std::vector<ErrorRecord> records_;
    std::map<std::string, int> sig_counts_;
};

// ---------- URIM ----------
class URIM {
public:
    struct Budget { std::uint64_t vram = 0, host = 0, nvme = 0, cpu_threads = 0; };
    struct Usage { std::uint64_t vram = 0, host = 0, nvme = 0; };
    URIM(Budget b) : budget_(b) {}
    bool reserve_vram(std::uint64_t bytes);
    bool reserve_host(std::uint64_t bytes);
    bool reserve_nvme(std::uint64_t bytes);
    void release_vram(std::uint64_t bytes);
    void release_host(std::uint64_t bytes);
    // Set absolute usage (for telemetry sync from cache stats at inference
    // boundaries). Clamps to budget. Not for per-token use.
    void set_vram_usage(std::uint64_t bytes);
    void set_host_usage(std::uint64_t bytes);
    Budget budget() const { return budget_; }
    Usage used() const { return used_; }
    double vram_pressure() const;
    // Reconfigure the budget with measured device facts. URIM is not movable
    // (it holds a mutex), so reset in place under the lock.
    void reconfigure(Budget b) {
        std::lock_guard<std::mutex> lk(mu_);
        budget_ = b;
        used_ = Usage{};
        backpressure_ = false;
    }
    void set_backpressure(bool on) { backpressure_ = on; }
    bool backpressure() const { return backpressure_; }
private:
    Budget budget_;
    Usage used_{};
    bool backpressure_ = false;
    std::mutex mu_;
};

// ---------- MERM ----------
class MERM {
public:
    static constexpr std::size_t kMaxPrefetchQueue = 4096;
    MERM();
    struct ResidencyInfo { bool resident = false; std::uint64_t last_use = 0; double load_cost_ms = 0; double reuse = 0; };
    void touch(int layer, int expert, double load_cost_ms = 0);
    bool resident(int layer, int expert) const;
    void evict(int layer, int expert);
    void prefetch_hint(int layer, const std::vector<int>& experts);
    // Allocation-free hot-path variant: bounded ring, overwrites the oldest hint.
    void prefetch_hint_ids(int layer, const int* experts, int n);
    std::vector<int> pending_prefetch() const;
    std::uint64_t hits() const { return hits_; }
    std::uint64_t misses() const { return misses_; }
    std::uint64_t wasted_prefetch() const { return wasted_; }
    void record_wasted(int n) { wasted_ += n; }
private:
    mutable std::mutex mu_;
    std::map<std::pair<int,int>, ResidencyInfo> info_;
    std::vector<int> prefetch_queue_; // fixed-size ring
    std::size_t prefetch_head_ = 0;
    std::size_t prefetch_count_ = 0;
    std::uint64_t hits_ = 0, misses_ = 0, wasted_ = 0;
    std::uint64_t clock_ = 0;
};

// ---------- KIAE ----------
struct KernelCandidate { std::string name; double tok_s = 0.0; bool correct = true; std::string hw; };
class KIAE {
public:
    void add(const KernelCandidate& c);
    std::string best() const; // correctness-first
    bool validate(const std::string& name) const;
    const std::vector<KernelCandidate>& candidates() const { return cands_; }
    void invalidate_hw(const std::string& hw);
private:
    mutable std::mutex mu_;
    std::vector<KernelCandidate> cands_;
};

// ---------- IVAC ----------
class IVAC {
public:
    struct CheckResult { bool ok = true; std::string kind; double max_err = 0.0; };
    CheckResult check_f32(const std::vector<float>& a, const std::vector<float>& b, double tol);
    CheckResult check_quant(const std::string& type, const std::vector<std::uint8_t>& q,
                           const std::vector<float>& ref, double tol);
    bool verify(const MIP& a, const MIP& b, double tol = 1e-3);
    const std::vector<std::string>& failures() const { return failures_; }
private:
    std::vector<std::string> failures_;
};

// ---------- ARLS reward ----------
struct RewardComponents {
    double correctness = 0.0;
    double numerical = 0.0;
    double reliability = 0.0;
    double latency = 0.0;
    double throughput = 0.0;
    double memory = 0.0;
    double routing = 0.0;
    double verification = 0.0;
    double combined() const;
};
class ARLS {
public:
    RewardComponents compute(const MIP& m, const Observer& obs) const;
    double reward(const MIP& m, const Observer& obs) const { return compute(m, obs).combined(); }
    // causal credit: only credit experts with attribution evidence
    void credit_expert(int layer, int expert, double delta, const std::string& evidence);
    std::map<std::pair<int,int>, double> credits() const { return credits_; }
private:
    mutable std::mutex mu_;
    std::map<std::pair<int,int>, double> credits_;
};

// ---------- Event system ----------
struct Event {
    std::string type;
    std::string schema_version = "1";
    std::string model_fingerprint;
    std::uint64_t ts = 0;
    std::string source;
    std::string correlation_id;
    std::string payload; // JSON
};
class EventBus {
public:
    using Handler = std::function<void(const Event&)>;
    void subscribe(const std::string& type, Handler h);
    void publish(const Event& e);
    std::size_t queue_size() const;
private:
    mutable std::mutex mu_;
    std::map<std::string, std::vector<Handler>> handlers_;
    std::queue<Event> queue_;
};

// ---------- Async worker (non-blocking learning) ----------
// Small fixed pool so background aggregation/sidecar work really runs on the
// CPU cores the user reserved for inference support, and never on the decode
// hot path. Threads = clamp(hardware_concurrency - 2, 1, 4).
class AsyncWorker {
public:
    explicit AsyncWorker(int threads = 0);
    ~AsyncWorker();
    void submit(std::function<void()> task);
    void stop();
    int threads() const { return static_cast<int>(threads_.size()); }
    std::size_t queued() const;
private:
    void loop();
    std::vector<std::thread> threads_;
    std::deque<std::function<void()>> tasks_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
};

// ---------- Orchestrator ----------
class AdaptiveEngine {
public:
    // Flat, bounded priority table: one relaxed atomic per (layer, expert).
    static constexpr int kMaxLayers = 160;
    static constexpr int kMaxExperts = 512;
    AdaptiveEngine(const std::string& model_id, const std::string& arch,
                   const std::string& fingerprint = "");
    ~AdaptiveEngine();
    CapabilityManifest& manifest() { return manifest_; }
    Observer& observer() { return obs_; }
    MIP& mip() { return mip_; }
    AIRS& airs() { return airs_; }
    URIM& urim() { return urim_; }
    MERM& merm() { return merm_; }
    KIAE& kiae() { return kiae_; }
    IVAC& ivac() { return ivac_; }
    ARLS& arls() { return arls_; }
    EventBus& events() { return events_; }
    AsyncWorker& worker() { return worker_; }
    // Hot-load existing profile (JSON sidecar / MDBX) at runtime. Best-effort.
    bool load_hot(const std::string& path_prefix);
    // Record actual MoE routing decision (selected expert IDs). Updates observer,
    // MERM prefetch hints and per-layer expert counts. Allocation-free and
    // lock-free on the counter path, so it is safe to call per layer per token.
    void record_routing(int layer, const int* experts, int n, const float* scores = nullptr);
    // Priority score for an expert given persisted/runtime stats (higher = prefetch first).
    // Lock-free relaxed atomic load; 0 when unknown or out of range.
    int expert_priority(int layer, int expert) const;
    // Mira per-layer hot-set (arXiv:2609.38090): returns the top-K expert IDs for
    // `layer` by observed routing count, descending. Lock-free reads of the
    // routing counters. Empty when no routing has been observed for that layer.
    // The sibling engine measured the hottest ~6 experts/layer (2.3% of slots)
    // carrying 42% of all acquires — protecting them from eviction is cheap and
    // high-value. The runtime calls this periodically to set_protected() on the
    // returned experts (ROCMINFER_RDNA2_HOT_SET=K).
    std::vector<int> hot_experts(int layer, int k) const;
    // Materialise live routing counters into mip_.tasks[0].expert_usage so the
    // profile, JSON sidecar and MDBX store all agree. Called from finalize().
    void flush_routing_stats();
    // Add a per-layer expert histogram produced on the device (see
    // ggml::route_histogram_i32). Lock-free; used to observe routing on the
    // device-routed fast path without any host sync.
    void add_routing_counts(int layer, const std::uint32_t* counts, int n);
    // AIRS error reporting: submit a structured error record. Deduplicates by
    // signature (class + message prefix). Returns the signature_id. The runtime
    // calls this from NaN/overflow detection points, allocation failures and
    // route-validation failures. Publishes an ErrorDetected event.
    std::string report_error(ErrorClass cls, const std::string& message,
                             int layer = -1, int expert = -1,
                             const std::string& context = "");
    // URIM resource telemetry: update VRAM/host usage from cache stats. Called
    // at inference boundaries (not per token). Returns vram_pressure() [0,1]
    // for the runtime to consult before admission/eviction decisions.
    double update_resource_usage(std::uint64_t vram_used, std::uint64_t host_used);
    // Publish a typed event (InferenceStarted, InferenceCompleted, etc.) with
    // the model fingerprint and a JSON payload string.
    void publish_event(const std::string& type, const std::string& payload = "");
    // Set URIM budget from device facts (called once at model load).
    void configure_urim(std::uint64_t vram_total, std::uint64_t host_total,
                        std::uint64_t nvme_total = 0, int cpu_threads = 4);
    // IVAC correctness verification: compares two float vectors (device vs host
    // MoE output) and reports failures to AIRS when max error exceeds tolerance.
    // Returns the max absolute error, or -1 when vectors are empty/mismatched.
    double verify_output(int layer, const float* host, const float* dev, std::size_t count,
                         double tol = 1e-3);
    void finalize(const std::string& out_path);
    void inspect_model(const CapabilityManifest& m);
private:
    struct alignas(64) CounterSlot {
        std::atomic<int> v{0};
        CounterSlot() = default;
        CounterSlot(const CounterSlot&) = delete;
        CounterSlot& operator=(const CounterSlot&) = delete;
    };
    CounterSlot& counter(int layer, int expert) {
        return counters_[static_cast<std::size_t>(layer) * kMaxExperts + static_cast<std::size_t>(expert)];
    }
    const CounterSlot& counter(int layer, int expert) const {
        return counters_[static_cast<std::size_t>(layer) * kMaxExperts + static_cast<std::size_t>(expert)];
    }
    std::string model_id_;
    CapabilityManifest manifest_;
    MIP mip_;
    Observer obs_;
    AIRS airs_;
    URIM urim_;
    MERM merm_;
    KIAE kiae_;
    IVAC ivac_;
    ARLS arls_;
    EventBus events_;
    AsyncWorker worker_;
    // Live routing counters (lock-free) + one-time factory descriptor for the
    // lazily materialised MIP task row, so finalize never needs the hot path.
    std::vector<CounterSlot> counters_;
    std::atomic<char> task_row_ready_{0};
    mutable std::mutex mu_;
};

} // namespace rocminfer::adaptive