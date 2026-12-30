import io

path = 'src/runtime/gguf_runtime_impl.h'
src = open(path, encoding='utf-8').read()

old = """                    if (std::getenv("ROCMINFER_RDNA2_PREFILL_PREISSUE") && !order.empty()) {
                        cache->prefetch_experts_async(l, order.data(), nullptr,
                                                      static_cast<int>(order.size()));
                    }"""

new = """                    // Pump re-verdict 2026-12-31: the old net-loss mechanism (bounded-tier
                    // eviction before reuse) is gone when the host tier holds the whole
                    // expert set. With ReBAR zero-copy the pre-issued bytes are ALSO the
                    // serving bytes (no second upload), so the pump runs by default under
                    // that capacity condition and stays off otherwise.
                    const bool pump_capacity_ok =
                        cache->host_zero_copy_enabled() && cache->host_covers_all_experts();
                    if ((std::getenv("ROCMINFER_RDNA2_PREFILL_PREISSUE") || pump_capacity_ok) &&
                        !order.empty()) {
                        cache->prefetch_experts_async(l, order.data(), nullptr,
                                                      static_cast<int>(order.size()));
                    }"""

n = src.count(old)
assert n == 2, n
src = src.replace(old, new)
with io.open(path, 'w', encoding='utf-8', newline='') as f:
    f.write(src)
print('patched', n, 'sites')
