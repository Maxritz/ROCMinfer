#include "adaptive/adaptive.h"
#include "mdbx.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <sstream>
#include <chrono>
#include <string>
#include <algorithm>
#include <utility>
#include <filesystem>
#include <limits>
#include <functional>
#include <condition_variable>
#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

namespace rocminfer::adaptive {

static std::string escape(const std::string& s) {
    std::string r;
    for (char c : s) {
        if (c == '"') r += "\\\"";
        else if (c == '\\') r += "\\\\";
        else if (c == '\n') r += "\\n";
        else r += c;
    }
    return r;
}

// ---------- CapabilityManifest ----------
std::string CapabilityManifest::to_json() const {
    std::ostringstream o;
    o << "{\"fingerprint\":\"" << escape(model_fingerprint) << "\",\"arch\":\"" << escape(arch) << "\",\"caps\":[";
    for (std::size_t i = 0; i < caps.size(); ++i) {
        const char* st = caps[i].state == CapabilityState::Supported ? "supported"
            : caps[i].state == CapabilityState::SupportedWithConstraints ? "supported_with_constraints"
            : caps[i].state == CapabilityState::Experimental ? "experimental" : "unsupported";
        o << "{\"name\":\"" << escape(caps[i].name) << "\",\"state\":\"" << st << "\",\"note\":\"" << escape(caps[i].note) << "\"}";
        if (i + 1 < caps.size()) o << ",";
    }
    o << "]}";
    return o.str();
}

// ---------- Observer ----------
// O(1) bounded ring: once full, the oldest entry is overwritten in place. No
// erase(begin()) and no shifting of 4096 entries per recorded op.
void Observer::record(const ObservedOp& o) {
    std::lock_guard<std::mutex> lk(mu_);
    if (buf_.size() < kMaxBuffer) {
        buf_.push_back(o);
    } else {
        buf_[buf_head_] = o;
        buf_head_ = (buf_head_ + 1) % kMaxBuffer;
    }
}
void Observer::record_routing(int layer, const std::vector<int>& experts, const std::vector<float>& scores) {
    RoutingEvent e;
    e.layer = layer;
    e.n = static_cast<int>(std::min<std::size_t>(experts.size(), kMaxRouteIds));
    for (int i = 0; i < e.n; ++i) {
        e.ids[i] = experts[static_cast<std::size_t>(i)];
        if (static_cast<std::size_t>(i) < scores.size()) e.scores[i] = scores[static_cast<std::size_t>(i)];
    }
    record_routing_pod(e);
}
void Observer::record_routing_pod(const RoutingEvent& e) {
    std::lock_guard<std::mutex> lk(mu_);
    if (route_.size() < kRouteRing) {
        route_.push_back(e);
    } else {
        route_[route_head_] = e;
        route_head_ = (route_head_ + 1) % kRouteRing;
    }
    ++route_count_;
}
void Observer::record_dense_activation(int layer, const std::vector<float>& summary) {
    ObservedOp o;
    o.op = "dense_activation";
    o.layer = layer;
    o.tokens = (int)summary.size();
    record(o);
}
std::vector<ObservedOp> Observer::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<ObservedOp> out;
    out.reserve(buf_.size() + route_.size());
    if (buf_.size() < kMaxBuffer) {
        out.insert(out.end(), buf_.begin(), buf_.end());
    } else {
        out.insert(out.end(), buf_.begin() + static_cast<std::ptrdiff_t>(buf_head_), buf_.end());
        out.insert(out.end(), buf_.begin(), buf_.begin() + static_cast<std::ptrdiff_t>(buf_head_));
    }
    auto emit = [&out](const RoutingEvent& e) {
        ObservedOp o;
        o.op = "routing";
        o.layer = e.layer;
        o.tokens = 1;
        o.expert_ids.assign(e.ids, e.ids + e.n);
        o.router_scores.assign(e.scores, e.scores + e.n);
        out.push_back(std::move(o));
    };
    if (route_.size() < kRouteRing) {
        for (const auto& e : route_) emit(e);
    } else {
        for (std::size_t i = 0; i < route_.size(); ++i)
            emit(route_[(route_head_ + i) % kRouteRing]);
    }
    return out;
}
void Observer::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    buf_.clear();
    buf_head_ = 0;
    route_.clear();
    route_head_ = 0;
    route_count_ = 0;
}
std::size_t Observer::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return buf_.size() + route_.size();
}
std::size_t Observer::routing_size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return route_.size();
}
void Observer::routing_counts(std::vector<std::vector<int>>& out, int max_layers, int max_experts) const {
    std::lock_guard<std::mutex> lk(mu_);
    out.assign(static_cast<std::size_t>(std::max(0, max_layers)), {});
    for (const auto& e : route_) {
        if (e.layer < 0 || e.layer >= max_layers) continue;
        auto& v = out[static_cast<std::size_t>(e.layer)];
        for (int i = 0; i < e.n; ++i) {
            const int id = e.ids[i];
            if (id < 0 || id >= max_experts) continue;
            if (static_cast<std::size_t>(id) >= v.size()) v.resize(static_cast<std::size_t>(id) + 1, 0);
            v[static_cast<std::size_t>(id)] += 1;
        }
    }
}

// ---------- MIP ----------
namespace {
std::string mip_basename(const std::string& value) {
    // Handle both POSIX and Windows separators explicitly: the profile may
    // carry a path produced on Windows while this runs on Linux (or vice
    // versa), and std::filesystem::path only understands the native one.
    const std::size_t cut = value.find_last_of("/\\");
    std::string base = cut == std::string::npos ? value : value.substr(cut + 1);
    if (base.empty()) base = value;
    if (base.size() > 128) base.resize(128);
    return base;
}
RoutingProfile mip_to_profile(const MIP& mip) {
    RoutingProfile p = mip.routing;
    p.schema = 2;
    p.fingerprint = mip.model_fingerprint;
    p.arch = mip.arch;
    if (p.model.empty()) p.model = mip_basename(mip.model_id);
    if (p.purpose.empty()) p.purpose = "chat";
    p.prefill_tok_s = mip.prefill_tok_s;
    p.decode_tok_s = mip.decode_tok_s;
    p.reward = mip.reward;
    if (p.top_n < 1) p.top_n = RoutingProfile::kDefaultTopN;
    RoutingStore::derive(p);
    return p;
}
void profile_to_mip(const RoutingProfile& p, MIP& mip) {
    mip.routing = p;
    mip.schema_version = 2;
    if (!p.model.empty()) mip.model_id = p.model;
    mip.model_fingerprint = p.fingerprint;
    mip.arch = p.arch;
    mip.prefill_tok_s = p.prefill_tok_s;
    mip.decode_tok_s = p.decode_tok_s;
    mip.reward = p.reward;
}
} // namespace

bool MIP::save_json(const std::string& path) const {
    RoutingProfile p = mip_to_profile(*this);
    return RoutingStore::export_json(path, p, nullptr);
}
bool MIP::save_mdbx(const std::string& path) const {
    RoutingProfile p = mip_to_profile(*this);
    return RoutingStore::save_mdbx(path, p, nullptr);
}
bool MIP::load_mdbx(const std::string& path, MIP& out) {
    RoutingProfile p;
    if (!RoutingStore::load_mdbx(path, p, nullptr)) return false;
    profile_to_mip(p, out);
    return true;
}
bool MIP::load_json(const std::string& path, MIP& out) {
    RoutingProfile p;
    if (!RoutingStore::import_json(path, p, nullptr)) return false;
    profile_to_mip(p, out);
    return true;
}

// ---------- AIRS ----------
std::string AIRS::report(const ErrorRecord& e) {
    std::lock_guard<std::mutex> lk(mu_);
    ErrorRecord r = e;
    if (r.event_id.empty()) r.event_id = "evt_" + std::to_string(records_.size());
    if (r.signature_id.empty()) {
        // simple signature: class + message prefix
        std::string sig = std::to_string((int)r.cls) + ":" + r.message.substr(0, 40);
        r.signature_id = sig;
    }
    if (r.ts == 0) r.ts = (std::uint64_t)std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    records_.push_back(r);
    sig_counts_[r.signature_id]++;
    return r.signature_id;
}
std::vector<ErrorRecord> AIRS::records() const {
    std::lock_guard<std::mutex> lk(mu_);
    return records_;
}
std::vector<ErrorRecord> AIRS::by_signature(const std::string& sig) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<ErrorRecord> out;
    for (auto& r : records_) if (r.signature_id == sig) out.push_back(r);
    return out;
}
bool AIRS::save(const std::string& path) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::ofstream f(path);
    if (!f) return false;
    f << "[\n";
    for (std::size_t i = 0; i < records_.size(); ++i) {
        const char* cls = records_[i].cls == ErrorClass::Numerical ? "numerical"
            : records_[i].cls == ErrorClass::Routing ? "routing"
            : records_[i].cls == ErrorClass::Quality ? "quality"
            : records_[i].cls == ErrorClass::Performance ? "performance"
            : records_[i].cls == ErrorClass::Memory ? "memory"
            : records_[i].cls == ErrorClass::IO ? "io"
            : records_[i].cls == ErrorClass::Backend ? "backend" : "unknown";
        f << "  {\"event_id\":\"" << escape(records_[i].event_id) << "\",\"signature_id\":\""
           << escape(records_[i].signature_id) << "\",\"cls\":\"" << cls
           << "\",\"message\":\"" << escape(records_[i].message)
           << "\",\"context\":\"" << escape(records_[i].context)
           << "\",\"backend\":\"" << escape(records_[i].backend)
           << "\",\"layer\":" << records_[i].layer << ",\"expert\":" << records_[i].expert
           << ",\"verified\":" << (records_[i].verified ? "true" : "false")
           << ",\"ts\":" << records_[i].ts << "}";
        if (i + 1 < records_.size()) f << ",";
        f << "\n";
    }
    f << "]\n";
    return true;
}
void AIRS::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    records_.clear();
    sig_counts_.clear();
}

// ---------- URIM ----------
bool URIM::reserve_vram(std::uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (used_.vram + bytes > budget_.vram) return false;
    used_.vram += bytes;
    return true;
}
bool URIM::reserve_host(std::uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (used_.host + bytes > budget_.host) return false;
    used_.host += bytes;
    return true;
}
bool URIM::reserve_nvme(std::uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (used_.nvme + bytes > budget_.nvme && budget_.nvme > 0) return false;
    used_.nvme += bytes;
    return true;
}
void URIM::release_vram(std::uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (used_.vram >= bytes) used_.vram -= bytes; else used_.vram = 0;
}
void URIM::release_host(std::uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (used_.host >= bytes) used_.host -= bytes; else used_.host = 0;
}
void URIM::set_vram_usage(std::uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    used_.vram = std::min(bytes, budget_.vram);
}
void URIM::set_host_usage(std::uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    used_.host = std::min(bytes, budget_.host);
}
double URIM::vram_pressure() const {
    if (budget_.vram == 0) return 0.0;
    return (double)used_.vram / (double)budget_.vram;
}

// ---------- MERM ----------
void MERM::touch(int layer, int expert, double load_cost_ms) {
    std::lock_guard<std::mutex> lk(mu_);
    auto key = std::make_pair(layer, expert);
    auto it = info_.find(key);
    if (it != info_.end() && it->second.resident) { ++hits_; it->second.last_use = ++clock_; it->second.reuse += 1; return; }
    ResidencyInfo ri; ri.resident = true; ri.last_use = ++clock_; ri.load_cost_ms = load_cost_ms; ri.reuse = 1;
    info_[key] = ri;
    ++misses_;
}
bool MERM::resident(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = info_.find(std::make_pair(layer, expert));
    return it != info_.end() && it->second.resident;
}
void MERM::evict(int layer, int expert) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = info_.find(std::make_pair(layer, expert));
    if (it != info_.end()) it->second.resident = false;
}
MERM::MERM() {
    prefetch_queue_.assign(kMaxPrefetchQueue, -1);
}
void MERM::prefetch_hint(int layer, const std::vector<int>& experts) {
    prefetch_hint_ids(layer, experts.data(), static_cast<int>(experts.size()));
}
void MERM::prefetch_hint_ids(int layer, const int* experts, int n) {
    if (!experts || n <= 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (int i = 0; i < n; ++i) {
        const int e = experts[i];
        if (e < 0) continue;
        prefetch_queue_[prefetch_head_] = layer * 1000000 + e;
        prefetch_head_ = (prefetch_head_ + 1) % kMaxPrefetchQueue;
        if (prefetch_count_ < kMaxPrefetchQueue) ++prefetch_count_;
    }
}
std::vector<int> MERM::pending_prefetch() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<int> out;
    out.reserve(prefetch_count_);
    for (std::size_t i = 0; i < prefetch_count_; ++i) {
        const std::size_t idx =
            (prefetch_head_ + kMaxPrefetchQueue - prefetch_count_ + i) % kMaxPrefetchQueue;
        out.push_back(prefetch_queue_[idx]);
    }
    return out;
}

// ---------- KIAE ----------
void KIAE::add(const KernelCandidate& c) {
    std::lock_guard<std::mutex> lk(mu_);
    cands_.push_back(c);
}
std::string KIAE::best() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::string b;
    double best = -1;
    for (auto& c : cands_) {
        if (c.correct && c.tok_s > best) { best = c.tok_s; b = c.name; }
    }
    return b;
}
bool KIAE::validate(const std::string& name) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& c : cands_) if (c.name == name) return c.correct;
    return false;
}
void KIAE::invalidate_hw(const std::string& hw) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& c : cands_) if (c.hw == hw) c.correct = false;
}

// ---------- IVAC ----------
IVAC::CheckResult IVAC::check_f32(const std::vector<float>& a, const std::vector<float>& b, double tol) {
    CheckResult r;
    r.kind = "f32";
    if (a.size() != b.size()) { r.ok = false; r.max_err = 1e9; return r; }
    double mx = 0;
    for (std::size_t i = 0; i < a.size(); ++i) mx = std::max(mx, (double)std::fabs(a[i] - b[i]));
    r.max_err = mx;
    r.ok = mx <= tol;
    return r;
}
IVAC::CheckResult IVAC::check_quant(const std::string& type, const std::vector<std::uint8_t>& q,
                                    const std::vector<float>& ref, double tol) {
    CheckResult r;
    r.kind = "quant:" + type;
    // scaffold: just size check
    r.ok = !q.empty() && !ref.empty();
    r.max_err = 0.0;
    return r;
}
bool IVAC::verify(const MIP& a, const MIP& b, double tol) {
    failures_.clear();
    if (std::fabs(a.prefill_tok_s - b.prefill_tok_s) > std::max(1.0, a.prefill_tok_s * tol))
        failures_.push_back("prefill mismatch");
    if (std::fabs(a.decode_tok_s - b.decode_tok_s) > std::max(1.0, a.decode_tok_s * tol))
        failures_.push_back("decode mismatch");
    if (a.model_fingerprint != b.model_fingerprint && !a.model_fingerprint.empty() && !b.model_fingerprint.empty())
        failures_.push_back("fingerprint mismatch");
    return failures_.empty();
}

// ---------- ARLS ----------
double RewardComponents::combined() const {
    // correctness and verification cannot be compensated by performance
    if (correctness < 0.5 || verification < 0.5) return 0.0;
    return correctness * 0.25 + numerical * 0.15 + reliability * 0.15 +
           latency * 0.1 + throughput * 0.1 + memory * 0.1 + routing * 0.05 + verification * 0.1;
}
RewardComponents ARLS::compute(const MIP& m, const Observer& obs) const {
    RewardComponents r;
    r.correctness = 1.0; // assumed if IVAC passed; updated externally
    r.numerical = 1.0;
    r.reliability = 1.0;
    // normalize throughput to a soft scale
    r.throughput = std::min(1.0, m.decode_tok_s / 1000.0);
    r.latency = std::min(1.0, m.prefill_tok_s / 5000.0);
    r.memory = 0.8;
    r.routing = 0.8;
    r.verification = 1.0;
    // penalty for excessive launches
    double launches = 0;
    for (auto& o : obs.snapshot()) launches += (double)o.launches;
    if (launches > 1e6) r.throughput *= 0.9;
    return r;
}
void ARLS::credit_expert(int layer, int expert, double delta, const std::string& evidence) {
    std::lock_guard<std::mutex> lk(mu_);
    credits_[std::make_pair(layer, expert)] += delta;
}

// ---------- EventBus ----------
void EventBus::subscribe(const std::string& type, Handler h) {
    std::lock_guard<std::mutex> lk(mu_);
    handlers_[type].push_back(h);
}
void EventBus::publish(const Event& e) {
    std::lock_guard<std::mutex> lk(mu_);
    queue_.push(e);
    auto it = handlers_.find(e.type);
    if (it != handlers_.end()) {
        for (auto& h : it->second) h(e);
    }
    // also "all" subscribers
    auto it2 = handlers_.find("*");
    if (it2 != handlers_.end()) for (auto& h : it2->second) h(e);
}
std::size_t EventBus::queue_size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return queue_.size();
}

// ---------- AsyncWorker ----------
AsyncWorker::AsyncWorker(int threads) {
    if (threads <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        threads = static_cast<int>(hc > 2 ? std::min<unsigned>(hc - 2, 4) : 1);
    }
    threads_.reserve(static_cast<std::size_t>(threads));
    for (int i = 0; i < threads; ++i)
        threads_.emplace_back([this]() { loop(); });
}
AsyncWorker::~AsyncWorker() { stop(); }
void AsyncWorker::loop() {
    while (true) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this]() { return stop_ || !tasks_.empty(); });
            if (stop_ && tasks_.empty()) return;
            task = std::move(tasks_.front());
            tasks_.pop_front();
        }
        try { task(); } catch (...) {}
    }
}
void AsyncWorker::submit(std::function<void()> task) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        tasks_.push_back(std::move(task));
    }
    cv_.notify_one();
}
std::size_t AsyncWorker::queued() const {
    std::lock_guard<std::mutex> lk(mu_);
    return tasks_.size();
}
void AsyncWorker::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : threads_)
        if (t.joinable()) t.join();
    threads_.clear();
}

// ---------- AdaptiveEngine ----------
AdaptiveEngine::AdaptiveEngine(const std::string& model_id, const std::string& arch,
                               const std::string& fingerprint)
    : model_id_(model_id), urim_({ (12ull<<30), (32ull<<30), (256ull<<30), 4 }),
      counters_(static_cast<std::size_t>(kMaxLayers) * kMaxExperts) {
    mip_.model_id = model_id;
    mip_.model_fingerprint = fingerprint.empty() ? model_id : fingerprint;
    mip_.arch = arch;
    manifest_.model_fingerprint = mip_.model_fingerprint;
    manifest_.arch = arch;
}
AdaptiveEngine::~AdaptiveEngine() { worker_.stop(); }
void AdaptiveEngine::inspect_model(const CapabilityManifest& m) {
    manifest_ = m;
    // publish event
    Event e; e.type = "CapabilityManifestCreated"; e.model_fingerprint = m.model_fingerprint;
    e.source = "adaptive"; e.payload = m.to_json();
    events_.publish(e);
}
void AdaptiveEngine::flush_routing_stats() {
    // Materialise the live lock-free counters into mip_.tasks[0].expert_usage.
    // Called at finalize time only; the hot path never touches mip_ or mu_.
    std::vector<std::vector<int>> live;
    const int layers = kMaxLayers;
    live.assign(static_cast<std::size_t>(layers), {});
    bool any = false;
    for (int l = 0; l < layers; ++l) {
        auto& row = live[static_cast<std::size_t>(l)];
        for (int e = 0; e < kMaxExperts; ++e) {
            const int v = counter(l, e).v.load(std::memory_order_relaxed);
            if (v == 0) continue;
            if (static_cast<std::size_t>(e) >= row.size())
                row.resize(static_cast<std::size_t>(e) + 1, 0);
            row[static_cast<std::size_t>(e)] = v;
            any = true;
        }
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (mip_.tasks.empty()) {
        TaskProfile tp; tp.task = "runtime"; tp.weight = 1.0;
        mip_.tasks.push_back(tp);
    }
    auto& usage = mip_.tasks[0].expert_usage;
    for (int l = 0; l < layers; ++l) {
        const auto& row = live[static_cast<std::size_t>(l)];
        if (row.empty()) continue;
        auto& dst = usage[l];
        if (dst.size() < row.size()) dst.resize(row.size(), 0.0);
        // Counters already include any hot-loaded profile, so overwrite (idempotent
        // if finalize is called more than once).
        for (std::size_t e = 0; e < row.size(); ++e)
            dst[e] = static_cast<double>(row[e]);
    }
    (void)any;
}
void AdaptiveEngine::finalize(const std::string& out_path) {
    flush_routing_stats();
    mip_.reward = arls_.reward(mip_, obs_);
    RewardComponents rc = arls_.compute(mip_, obs_);
    mip_.metadata["reward_combined"] = std::to_string(rc.combined());
    mip_.metadata["reward_correctness"] = std::to_string(rc.correctness);
    mip_.metadata["reward_throughput"] = std::to_string(rc.throughput);

    const std::string mdbx_path = out_path + ".mdbx";
    RoutingProfile prof;
    bool have = RoutingStore::load(out_path, mdbx_path, prof, nullptr);
    const std::string fp =
        mip_.model_fingerprint.empty() ? model_id_ : mip_.model_fingerprint;
    if (have && !prof.fingerprint.empty() && !fp.empty() && prof.fingerprint != fp) {
        // Different model content behind the same path: never merge profiles.
        have = false;
    }
    if (!have) {
        prof = RoutingProfile{};
        prof.fingerprint = fp;
        prof.arch = mip_.arch;
        prof.purpose = "chat";
        prof.model = mip_basename(mip_.model_id.empty() ? model_id_ : mip_.model_id);
        prof.top_n = RoutingProfile::kDefaultTopN;
    }
    // GenericRuntime persists exact route counts via save_route_profile(); those
    // are authoritative. Only synthesize rows here when no routing profile exists
    // yet (for example an AdaptiveEngine-only caller/test).
    if (!prof.has_routing()) {
        int max_l = -1, max_e = -1;
        for (int l = 0; l < kMaxLayers; ++l) {
            for (int e = 0; e < kMaxExperts; ++e) {
                if (counter(l, e).v.load(std::memory_order_relaxed) > 0) {
                    if (l > max_l) max_l = l;
                    if (e > max_e) max_e = e;
                }
            }
        }
        if (max_l >= 0 && max_e >= 0) {
            prof.layers = std::max(prof.layers, max_l + 1);
            prof.experts = std::max(prof.experts, max_e + 1);
            prof.resize_rows();
            for (int l = 0; l <= max_l; ++l) {
                for (int e = 0; e <= max_e; ++e) {
                    const int c = counter(l, e).v.load(std::memory_order_relaxed);
                    if (c > 0) {
                        prof.counts[static_cast<std::size_t>(l)]
                                   [static_cast<std::size_t>(e)] =
                            static_cast<std::uint32_t>(c);
                    }
                }
            }
        }
    }
    prof.fingerprint = fp;
    if (!mip_.arch.empty()) prof.arch = mip_.arch;
    if (prof.model.empty())
        prof.model = mip_basename(mip_.model_id.empty() ? model_id_ : mip_.model_id);
    if (mip_.prefill_tok_s > 0.0) prof.prefill_tok_s = mip_.prefill_tok_s;
    if (mip_.decode_tok_s > 0.0) prof.decode_tok_s = mip_.decode_tok_s;
    prof.reward = mip_.reward;
    // GenericRuntime::save_route_profile() already bumped the generation for a
    // run that produced routing counts; only bump when this finalize created or
    // refreshed the routing data itself.
    if (!have || !prof.has_routing()) ++prof.generation;
    RoutingStore::save(out_path, mdbx_path, prof, nullptr);
    profile_to_mip(prof, mip_);
    if (!prof.model.empty()) {
        mip_.model_id = prof.model;
        model_id_ = prof.model;
    }
    airs_.save(out_path + ".airs.json");
    Event e;
    e.type = "ModelProfileExported";
    e.model_fingerprint = prof.fingerprint;
    e.source = "adaptive";
    e.payload = "{\"path\":\"" + mip_basename(out_path) + "\"}";
    events_.publish(e);
}

void AdaptiveEngine::record_routing(int layer, const int* experts, int n, const float* scores) {
    if (!experts || n <= 0) return;
    // Hot path: no allocation, no map, no shared AdaptiveEngine mutex.
    RoutingEvent ev;
    ev.layer = layer;
    ev.n = std::min(n, Observer::kMaxRouteIds);
    for (int i = 0; i < ev.n; ++i) {
        const int e = experts[i];
        ev.ids[i] = e;
        ev.scores[i] = scores ? scores[i] : 0.0f;
        if (e >= 0 && e < kMaxExperts && layer >= 0 && layer < kMaxLayers)
            counter(layer, e).v.fetch_add(1, std::memory_order_relaxed);
    }
    obs_.record_routing_pod(ev);
    merm_.prefetch_hint_ids(layer, experts, n);
}

int AdaptiveEngine::expert_priority(int layer, int expert) const {
    if (layer < 0 || layer >= kMaxLayers || expert < 0 || expert >= kMaxExperts) return 0;
    return counter(layer, expert).v.load(std::memory_order_relaxed);
}

std::vector<int> AdaptiveEngine::hot_experts(int layer, int k) const {
    std::vector<int> result;
    if (layer < 0 || layer >= kMaxLayers || k <= 0) return result;
    // Collect (count, expert) pairs for this layer via lock-free relaxed loads.
    std::vector<std::pair<int, int>> scored;
    scored.reserve(64);
    for (int e = 0; e < kMaxExperts; ++e) {
        const int v = counter(layer, e).v.load(std::memory_order_relaxed);
        if (v > 0) scored.emplace_back(v, e);
    }
    if (scored.empty()) return result;
    // Partial sort: top-K by count descending. We only need K elements, so
    // std::nth_element + sort the first K is O(n) + O(k log k).
    const int kk = std::min(k, static_cast<int>(scored.size()));
    if (kk < static_cast<int>(scored.size())) {
        std::nth_element(scored.begin(), scored.begin() + kk, scored.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
    }
    std::sort(scored.begin(), scored.begin() + kk,
              [](const auto& a, const auto& b) { return a.first > b.first; });
    result.reserve(static_cast<std::size_t>(kk));
    for (int i = 0; i < kk; ++i) result.push_back(scored[static_cast<std::size_t>(i)].second);
    return result;
}

void AdaptiveEngine::add_routing_counts(int layer, const std::uint32_t* counts, int n) {
    if (!counts || n <= 0 || layer < 0 || layer >= kMaxLayers) return;
    const int lim = std::min(n, kMaxExperts);
    for (int e = 0; e < lim; ++e) {
        if (counts[e] == 0) continue;
        counter(layer, e).v.fetch_add(static_cast<int>(counts[e]), std::memory_order_relaxed);
    }
}

std::string AdaptiveEngine::report_error(ErrorClass cls, const std::string& message,
                                         int layer, int expert,
                                         const std::string& context) {
    ErrorRecord r;
    r.cls = cls;
    r.message = message;
    r.layer = layer;
    r.expert = expert;
    r.context = context;
    r.backend = mip_.arch;
    r.model_fingerprint = mip_.model_fingerprint;
    const std::string sig = airs_.report(r);
    // Publish an ErrorDetected event so any subscriber (e.g. a future AIRS
    // research worker) is notified without polling.
    Event e;
    e.type = "ErrorDetected";
    e.model_fingerprint = mip_.model_fingerprint;
    e.source = "airs";
    e.payload = "{\"signature\":\"" + sig + "\",\"class\":" +
                std::to_string(static_cast<int>(cls)) +
                ",\"layer\":" + std::to_string(layer) +
                ",\"expert\":" + std::to_string(expert) + "}";
    events_.publish(e);
    return sig;
}

double AdaptiveEngine::update_resource_usage(std::uint64_t vram_used,
                                             std::uint64_t host_used) {
    // Update URIM usage from cache telemetry. Called at inference boundaries,
    // not per token. Returns vram_pressure() [0,1] for the runtime to consult
    // before admission/eviction decisions. Backpressure is set when pressure
    // exceeds 0.9 so the runtime can prefer eviction over admission.
    urim_.set_vram_usage(vram_used);
    urim_.set_host_usage(host_used);
    const double pressure = urim_.vram_pressure();
    urim_.set_backpressure(pressure > 0.9);
    return pressure;
}

void AdaptiveEngine::publish_event(const std::string& type, const std::string& payload) {
    Event e;
    e.type = type;
    e.model_fingerprint = mip_.model_fingerprint;
    e.source = "runtime";
    e.payload = payload;
    events_.publish(e);
}

void AdaptiveEngine::configure_urim(std::uint64_t vram_total, std::uint64_t host_total,
                                    std::uint64_t nvme_total, int cpu_threads) {
    // Replace the default budget with measured device facts. URIM holds a mutex,
    // so it is not move-assignable — reconfigure it in place.
    URIM::Budget b;
    b.vram = vram_total;
    b.host = host_total;
    b.nvme = nvme_total > 0 ? nvme_total : (256ull << 30);
    b.cpu_threads = cpu_threads;
    urim_.reconfigure(b);
}

double AdaptiveEngine::verify_output(int layer, const float* host, const float* dev,
                                      std::size_t count, double tol) {
    if (!host || !dev || count == 0) return -1.0;
    std::vector<float> a(host, host + count);
    std::vector<float> b(dev, dev + count);
    IVAC::CheckResult r = ivac_.check_f32(a, b, tol);
    if (!r.ok) {
        // Report to AIRS: device output diverged from host reference.
        report_error(ErrorClass::Numerical,
                     "MoE device-vs-host divergence max_err=" + std::to_string(r.max_err),
                     layer, -1);
    }
    return r.max_err;
}

bool AdaptiveEngine::load_hot(const std::string& path_prefix) {
    RoutingProfile prof;
    if (!RoutingStore::load(path_prefix, path_prefix + ".mdbx", prof, nullptr)) return false;
    // Import lifecycle guard: do not merge mismatched model identity/schema.
    if (!prof.fingerprint.empty() && !mip_.model_fingerprint.empty() &&
        prof.fingerprint != mip_.model_fingerprint) {
        return false;
    }
    if (!prof.arch.empty() && !mip_.arch.empty() && prof.arch != mip_.arch) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    profile_to_mip(prof, mip_);
    if (!prof.model.empty()) mip_.model_id = prof.model;
    for (auto& c : counters_) c.v.store(0, std::memory_order_relaxed);
    for (int l = 0; l < prof.layers && l < kMaxLayers; ++l) {
        if (static_cast<std::size_t>(l) >= prof.counts.size()) break;
        const auto& row = prof.counts[static_cast<std::size_t>(l)];
        for (int e = 0; e < prof.experts && e < kMaxExperts; ++e) {
            if (static_cast<std::size_t>(e) >= row.size()) break;
            const std::uint32_t c = row[static_cast<std::size_t>(e)];
            if (c == 0) continue;
            const int iv = static_cast<int>(std::min<std::uint32_t>(
                c, static_cast<std::uint32_t>(std::numeric_limits<int>::max())));
            counter(l, e).v.store(iv, std::memory_order_relaxed);
        }
    }
    if (mip_.tasks.empty() && prof.layers > 0 && prof.experts > 0) {
        TaskProfile tp;
        tp.task = "runtime";
        for (int l = 0; l < prof.layers; ++l) {
            if (static_cast<std::size_t>(l) >= prof.counts.size()) break;
            const auto& row = prof.counts[static_cast<std::size_t>(l)];
            std::vector<double> vals(row.begin(), row.end());
            tp.expert_usage[l] = std::move(vals);
        }
        mip_.tasks.push_back(std::move(tp));
    }
    mip_.metadata["hot_loaded"] = "1";
    mip_.metadata["import_source"] = mip_basename(path_prefix);
    return true;
}

} // namespace rocminfer::adaptive
