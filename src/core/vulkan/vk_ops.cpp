#include "core/vulkan/vk_ops.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace rocminfer::vk {
namespace {

// Shared 64-byte push-constant block (see vk_ops.h).
struct Push {
    std::uint32_t w[16] = {};
};

constexpr std::uint32_t kWorkgroupSize = 64;
constexpr std::uint32_t kMaxWorkgroups = 1024;

std::uint32_t ceil_div(std::uint32_t a, std::uint32_t b) { return (a + b - 1) / b; }

std::uint32_t grid_for(std::uint32_t elems) {
    const std::uint32_t g = ceil_div(elems, kWorkgroupSize);
    return g == 0 ? 1 : (g > kMaxWorkgroups ? kMaxWorkgroups : g);
}

// Sub-view of a buffer starting `byte_off` bytes in. `byte_len == 0` spans
// the remainder of the allocation; otherwise the range is clamped to the
// allocation (weight tensors bind exactly their own size, keeping descriptor
// ranges inside maxStorageBufferRange even for views into the pinned pool).
Binding sub_binding(const Buffer& b, std::uint32_t byte_off, std::uint32_t byte_len = 0) {
    MemView v = b.view();
    if (byte_off > v.bytes) throw std::runtime_error("Vulkan ops: binding offset out of range");
    v.offset += byte_off;
    v.bytes -= byte_off;
    if (byte_len != 0 && byte_len < v.bytes) v.bytes = byte_len;
    return Binding{v};
}

Binding sub_binding_f(const Buffer& b, std::uint32_t float_off) {
    return sub_binding(b, float_off * 4u);
}

// Runs one dispatch of `shader` and waits for completion.
void run(Runtime& rt, const std::string& shader, std::uint32_t gx, std::uint32_t gy,
         const Push& push, const Binding* bindings, std::uint32_t nbindings) {
    if (gx == 0 || gy == 0) return;
    VkPipeline pipe = rt.pipelines().get(shader);
    CommandStream& cs = rt.stream();
    cs.begin();
    cs.dispatch(pipe, gx, gy, 1, push.w, VkDeviceSize(sizeof(Push)), bindings, nbindings);
    cs.end_submit_wait();
}

std::string gemv_name(const QuantInfo& qi) { return std::string("gemv_") + qi.suffix; }
std::string dequant_name(const QuantInfo& qi) { return std::string("dequant_") + qi.suffix; }

} // namespace

bool vk_quant_info(std::uint32_t ggml_type, QuantInfo& out) {
    switch (ggml_type) {
    case 0: out = {"f32", 32, 128}; return true;    // 32-elem tiles of 4 B
    case 1: out = {"f16", 32, 64}; return true;     // 32-elem tiles of 2 B
    case 2: out = {"q4_0", 32, 18}; return true;
    case 6: out = {"q5_0", 32, 22}; return true;
    case 7: out = {"q5_1", 32, 24}; return true;
    case 8: out = {"q8_0", 32, 34}; return true;
    case 11: out = {"q3_k", 256, 110}; return true;
    case 12: out = {"q4_k", 256, 144}; return true;
    case 13: out = {"q5_k", 256, 176}; return true;
    case 14: out = {"q6_k", 256, 210}; return true;
    case 20: out = {"iq4_nl", 32, 18}; return true;
    case 30: out = {"bf16", 32, 64}; return true;   // 32-elem tiles of 2 B
    case 39: out = {"mxfp4", 32, 17}; return true;
    default: return false;
    }
}

std::uint64_t vk_row_bytes(std::uint32_t ggml_type, std::uint32_t in_dim) {
    QuantInfo qi;
    if (!vk_quant_info(ggml_type, qi) || qi.block_elems == 0) return 0;
    if (in_dim % qi.block_elems != 0) return 0;
    return std::uint64_t(in_dim / qi.block_elems) * qi.block_bytes;
}

std::uint32_t fbits(float f) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

void op_gemv(Runtime& rt, const QuantInfo& qi, const Buffer& w, std::uint32_t w_byte_off,
             std::uint32_t rows, std::uint32_t in_dim, std::uint32_t row_stride_bytes,
             const Buffer& x, std::uint32_t x_float_off, std::uint32_t tokens, const Buffer& y,
             std::uint32_t y_float_off) {
    if (rows == 0 || tokens == 0) return;
    Push push{};
    // The descriptor is bound at the tensor offset, so the shader base is 0.
    push.w[0] = 0; // p0.x weight base byte offset (within the binding)
    push.w[1] = in_dim;     // p0.y
    push.w[2] = rows;       // p0.z
    push.w[4] = in_dim / qi.block_elems; // p1.x blocks per row
    push.w[5] = qi.block_bytes;          // p1.y
    push.w[6] = row_stride_bytes;        // p1.z
    push.w[7] = qi.block_elems;          // p1.w
    const std::uint32_t w_bytes = std::uint32_t(std::uint64_t(rows) * row_stride_bytes);
    const Binding bindings[3] = {sub_binding(w, w_byte_off, w_bytes),
                                 sub_binding_f(x, x_float_off),
                                 sub_binding_f(y, y_float_off)};
    const std::uint32_t gx = ceil_div(rows, kWorkgroupSize);
    run(rt, gemv_name(qi), gx > kMaxWorkgroups ? kMaxWorkgroups : gx, tokens, push, bindings, 3);
}

void op_dequant_one(Runtime& rt, const QuantInfo& qi, const Buffer& w, std::uint32_t w_byte_off,
                    std::uint32_t elems, std::uint32_t row_stride_bytes, const Buffer& y,
                    std::uint32_t y_float_off) {
    Push push{};
    push.w[0] = 0; // descriptor bound at the row
    push.w[1] = elems;
    push.w[4] = elems / qi.block_elems;
    push.w[5] = qi.block_bytes;
    push.w[6] = row_stride_bytes;
    push.w[7] = qi.block_elems;
    const Binding bindings[2] = {sub_binding(w, w_byte_off, row_stride_bytes),
                                 sub_binding_f(y, y_float_off)};
    run(rt, dequant_name(qi), 1, 1, push, bindings, 2);
}

void op_rmsnorm(Runtime& rt, const Buffer& x, std::uint32_t x_float_off, const Buffer& gain,
                std::uint32_t gain_float_off, const Buffer& y, std::uint32_t y_float_off,
                std::uint32_t tokens, std::uint32_t width, float eps) {
    if (tokens == 0) return;
    Push push{};
    push.w[0] = tokens;
    push.w[1] = width;
    push.w[8] = fbits(eps);
    const Binding bindings[3] = {sub_binding_f(x, x_float_off), sub_binding_f(gain, gain_float_off),
                                 sub_binding_f(y, y_float_off)};
    run(rt, "rmsnorm", grid_for(tokens), 1, push, bindings, 3);
}

void op_rmsnorm_heads(Runtime& rt, const Buffer& x, std::uint32_t x_float_off,
                      const Buffer& gain, std::uint32_t gain_float_off, std::uint32_t tokens,
                      std::uint32_t heads, std::uint32_t head_dim, float eps) {
    if (tokens == 0 || heads == 0) return;
    Push push{};
    push.w[0] = tokens;
    push.w[1] = heads;
    push.w[2] = head_dim;
    push.w[8] = fbits(eps);
    const Binding bindings[2] = {sub_binding_f(x, x_float_off),
                                 sub_binding_f(gain, gain_float_off)};
    run(rt, "rmsnorm_heads", grid_for(tokens * heads), 1, push, bindings, 2);
}

void op_rope(Runtime& rt, const Buffer& qk, std::uint32_t float_off, const Buffer& inv_freq,
             std::uint32_t inv_freq_float_off, std::uint32_t tokens, std::uint32_t heads,
             std::uint32_t head_dim, std::uint32_t pos0, std::uint32_t rope_dim,
             bool interleaved) {
    if (tokens == 0 || heads == 0 || rope_dim == 0) return;
    Push push{};
    push.w[0] = tokens;
    push.w[1] = heads;
    push.w[2] = head_dim;
    push.w[3] = pos0;
    push.w[4] = rope_dim;
    push.w[5] = interleaved ? 1u : 0u;
    const Binding bindings[2] = {sub_binding_f(qk, float_off),
                                 sub_binding_f(inv_freq, inv_freq_float_off)};
    const std::uint32_t total = tokens * heads * (rope_dim / 2);
    run(rt, "rope", grid_for(total), 1, push, bindings, 2);
}

void op_scatter_kv(Runtime& rt, const Buffer& src, std::uint32_t src_float_off,
                   const Buffer& cache, std::uint32_t pos0, std::uint32_t kv_width,
                   std::uint32_t tokens) {
    if (tokens == 0 || kv_width == 0) return;
    Push push{};
    push.w[0] = tokens * kv_width;
    push.w[4] = pos0;
    push.w[5] = kv_width;
    const Binding bindings[2] = {sub_binding_f(src, src_float_off), sub_binding(cache, 0)};
    run(rt, "scatter_kv", grid_for(tokens * kv_width), 1, push, bindings, 2);
}

void op_attention(Runtime& rt, const Buffer& q, std::uint32_t q_float_off, const Buffer& kc,
                  const Buffer& vc, const Buffer& out, std::uint32_t out_float_off,
                  std::uint32_t tokens, std::uint32_t heads, std::uint32_t kv_heads,
                  std::uint32_t head_dim, std::uint32_t pos0, std::uint32_t window) {
    if (tokens == 0 || heads == 0 || kv_heads == 0 || head_dim == 0 || head_dim > 128)
        throw std::runtime_error("Vulkan attention: invalid geometry");
    Push push{};
    push.w[0] = tokens;
    push.w[1] = heads;
    push.w[2] = kv_heads;
    push.w[3] = pos0;
    push.w[4] = head_dim;
    push.w[5] = window;
    push.w[6] = kv_heads * head_dim; // cache row stride (floats)
    push.w[8] = fbits(1.0f / std::sqrt(float(head_dim)));
    const Binding bindings[4] = {sub_binding_f(q, q_float_off), sub_binding(kc, 0),
                                 sub_binding(vc, 0), sub_binding_f(out, out_float_off)};
    run(rt, "attention", grid_for(tokens * heads), 1, push, bindings, 4);
}

void op_ffn_act(Runtime& rt, const Buffer& gate, std::uint32_t gate_float_off, const Buffer& up,
                std::uint32_t up_float_off, const Buffer& out, std::uint32_t out_float_off,
                std::uint32_t n, bool bitnet_relu2) {
    if (n == 0) return;
    Push push{};
    push.w[0] = n;
    push.w[1] = bitnet_relu2 ? 1u : 0u;
    const Binding bindings[3] = {sub_binding_f(gate, gate_float_off),
                                 sub_binding_f(up, up_float_off),
                                 sub_binding_f(out, out_float_off)};
    run(rt, "ffn_act", grid_for(n), 1, push, bindings, 3);
}

void op_sigmoid_mul(Runtime& rt, const Buffer& gate, std::uint32_t gate_float_off,
                    const Buffer& act, std::uint32_t act_float_off, std::uint32_t n) {
    if (n == 0) return;
    Push push{};
    push.w[0] = n;
    const Binding bindings[2] = {sub_binding_f(gate, gate_float_off),
                                 sub_binding_f(act, act_float_off)};
    run(rt, "sigmoid_mul", grid_for(n), 1, push, bindings, 2);
}

void op_add_inplace(Runtime& rt, const Buffer& x, std::uint32_t x_float_off, const Buffer& y,
                    std::uint32_t y_float_off, std::uint32_t n) {
    if (n == 0) return;
    Push push{};
    push.w[0] = n;
    const Binding bindings[2] = {sub_binding_f(x, x_float_off), sub_binding_f(y, y_float_off)};
    run(rt, "add_inplace", grid_for(n), 1, push, bindings, 2);
}

void op_axpy_inplace(Runtime& rt, const Buffer& x, std::uint32_t x_float_off, const Buffer& y,
                     std::uint32_t y_float_off, std::uint32_t n, float a) {
    if (n == 0) return;
    Push push{};
    push.w[0] = n;
    push.w[8] = fbits(a);
    const Binding bindings[2] = {sub_binding_f(x, x_float_off), sub_binding_f(y, y_float_off)};
    run(rt, "axpy_inplace", grid_for(n), 1, push, bindings, 2);
}

void op_scale_softcap(Runtime& rt, const Buffer& buf, std::uint32_t float_off, std::uint32_t n,
                      float scale, float cap) {
    if (n == 0) return;
    Push push{};
    push.w[0] = n;
    push.w[8] = fbits(scale);
    push.w[9] = fbits(cap);
    const Binding bindings[1] = {sub_binding_f(buf, float_off)};
    run(rt, "scale_softcap", grid_for(n), 1, push, bindings, 1);
}

} // namespace rocminfer::vk
