#!/usr/bin/env python3
"""Generate the Vulkan compute shader sources for the RocmInfer Vulkan backend.

Writes one .comp file per shader under src/core/vulkan/shaders/. The
type-parameterized GEMV / dequant shaders are stamped out from templates below;
their block decode loops replicate src/ops/ggml_host.h (dot_* / dequant_block_host)
exactly — byte layout, scale math and accumulation order per block.

After editing, recompile the SPIR-V blobs with scripts/build_vulkan_shaders.sh
(or .ps1) and commit both the sources and the .spv files.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SHADERS = os.path.join(HERE, "..", "src", "core", "vulkan", "shaders")

# ---------------------------------------------------------------------------
# Common prologue: bindings and push constants.
#   binding 0 = weights (raw bytes, addressed relative to pc.wbase)
#   binding 1 = secondary input (float activations / inv_freq / cache)
#   binding 2 = output (floats)
# Push constant block: 4 x uvec4 = 64 bytes, fields interpreted per shader.
# ---------------------------------------------------------------------------
PUSH = """layout(push_constant) uniform PC {
    uvec4 p0; // wbase(b0) dim(b1) rows(b2) aux(b3)
    uvec4 p1; // aux(b4) aux(b5) aux(b6) aux(b7)
    uvec4 p2; // f0(b8) f1(b9) f2(b10) f3(b11)
    uvec4 p3; // reserved
};
"""

HELPERS = """
// Byte-exact little-endian loads from the weight buffer. wbase is the tensor's
// byte offset inside the bound storage buffer (the allocator aligns it to 256).
uint loadB8(uint base, uint i) {
    uint word = wdata[(base + i) >> 2];
    return (word >> (((base + i) & 3u) * 8u)) & 0xFFu;
}
uint loadB16(uint base, uint i) {
    return loadB8(base, i) | (loadB8(base, i + 1u) << 8);
}
uint loadB32(uint base, uint i) {
    return loadB8(base, i) | (loadB8(base, i + 1u) << 8) | (loadB8(base, i + 2u) << 16) |
           (loadB8(base, i + 3u) << 24);
}
// IEEE half → float (matches host fp16_to_f32 incl. subnormals).
float half2f(uint h) { return unpackHalf2x16(h).x; }
"""

GEMV_PROLOGUE = """#version 460
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer WBuf { uint wdata[]; };
layout(std430, binding = 1) readonly buffer XBuf { float xdata[]; };
layout(std430, binding = 2) writeonly buffer YBuf { float ydata[]; };
""" + PUSH + HELPERS + """
shared float sred[64];
"""

DEQUANT_PROLOGUE = """#version 460
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer WBuf { uint wdata[]; };
layout(std430, binding = 1) writeonly buffer YBuf { float ydata[]; };
""" + PUSH + HELPERS

# ---------------------------------------------------------------------------
# Per-type block decode. `wb` = byte offset of the block inside the weight
# buffer, `xb` = float index of the block's first activation, returns the block
# dot product. Written to match src/ops/ggml_host.h line for line.
# ---------------------------------------------------------------------------
DECODE = {}

DECODE["q4_0"] = """
// Q4_0: 18 B per 32 values — binary16 scale + 16 packed nibbles.
float block_dot(uint wb, uint xb) {
    const float d = half2f(loadB16(wb, 0u));
    float acc = 0.0;
    for (uint j = 0u; j < 16u; ++j) {
        const uint b = loadB8(wb, 2u + j);
        acc += d * (float(int(b & 15u) - 8) * xdata[xb + j]);
        acc += d * (float(int(b >> 4u) - 8) * xdata[xb + j + 16u]);
    }
    return acc;
}
"""

DECODE["q5_0"] = """
// Q5_0: 22 B per 32 values — scale, 4 high-bit bytes, 16 packed nibbles.
float block_dot(uint wb, uint xb) {
    const float d = half2f(loadB16(wb, 0u));
    float acc = 0.0;
    for (uint j = 0u; j < 32u; ++j) {
        const uint nib = j < 16u ? (loadB8(wb, 6u + j) & 15u) : (loadB8(wb, 6u + j - 16u) >> 4u);
        const uint hi = (loadB8(wb, 2u + (j >> 3u)) >> (j & 7u)) & 1u;
        acc += d * (float(int((nib | (hi << 4u))) - 16) * xdata[xb + j]);
    }
    return acc;
}
"""

DECODE["q5_1"] = """
// Q5_1: 24 B per 32 values — scale + min, 4 high-bit bytes, 16 packed nibbles.
float block_dot(uint wb, uint xb) {
    const float d = half2f(loadB16(wb, 0u));
    const float m = half2f(loadB16(wb, 2u));
    float acc = 0.0;
    for (uint j = 0u; j < 32u; ++j) {
        const uint nib = j < 16u ? (loadB8(wb, 8u + j) & 15u) : (loadB8(wb, 8u + j - 16u) >> 4u);
        const uint hi = (loadB8(wb, 4u + (j >> 3u)) >> (j & 7u)) & 1u;
        acc += (d * float(nib | (hi << 4u)) + m) * xdata[xb + j];
    }
    return acc;
}
"""

DECODE["q8_0"] = """
// Q8_0: 34 B per 32 values — binary16 scale + 32 signed bytes.
float block_dot(uint wb, uint xb) {
    const float d = half2f(loadB16(wb, 0u));
    float acc = 0.0;
    for (uint j = 0u; j < 32u; ++j) {
        const uint b = loadB8(wb, 2u + j);
        const int v = int(b) - ((b >= 128u) ? 256 : 0);
        acc += d * (float(v) * xdata[xb + j]);
    }
    return acc;
}
"""

DECODE["q3_k"] = """
// Q3_K: 110 B per 256 values — 32 mask bytes, 64 packed 2-bit bytes,
// 12 six-bit scale bytes, binary16 d.
float block_dot(uint wb, uint xb) {
    const float d = half2f(loadB16(wb, 108u));
    float acc = 0.0;
    for (uint g = 0u; g < 16u; ++g) {
        const uint lo = (loadB8(wb, 96u + (g % 8u)) >> ((g < 8u) ? 0u : 4u)) & 15u;
        const uint hi = (loadB8(wb, 104u + (g % 4u)) >> (2u * (g / 4u))) & 3u;
        const float scale = d * float(int(lo | (hi << 4u)) - 32);
        const uint half_idx = g / 8u, chunk = (g % 8u) / 2u, lane = (g % 2u) * 16u;
        const uint packed = wb + 32u + half_idx * 32u + lane;
        const uint high = wb + lane;
        const uint mask = 1u << (half_idx * 4u + chunk);
        for (uint i = 0u; i < 16u; ++i) {
            const int q = int((loadB8(packed, i) >> (2u * chunk)) & 3u) -
                          (((loadB8(high, i) & mask) != 0u) ? 0 : 4);
            acc += scale * (float(q) * xdata[xb + g * 16u + i]);
        }
    }
    return acc;
}
"""

DECODE["q4_k"] = """
// Q4_K: 144 B per 256 values — d, dmin, 12 six-bit scale bytes, 128 B nibbles.
void scale_min_k4(uint base, uint j, out int sc, out int mn) {
    if (j < 4u) {
        sc = int(loadB8(base, j) & 63u);
        mn = int(loadB8(base, j + 4u) & 63u);
    } else {
        sc = int((loadB8(base, j + 4u) & 15u) | ((loadB8(base, j - 4u) >> 6u) << 4u));
        mn = int((loadB8(base, j + 4u) >> 4u) | ((loadB8(base, j) >> 6u) << 4u));
    }
}
float block_dot(uint wb, uint xb) {
    const float d = half2f(loadB16(wb, 0u));
    const float dmin = half2f(loadB16(wb, 2u));
    float acc = 0.0;
    for (uint j = 0u; j < 4u; ++j) {
        int sc0, m0, sc1, m1;
        scale_min_k4(wb + 4u, 2u * j, sc0, m0);
        scale_min_k4(wb + 4u, 2u * j + 1u, sc1, m1);
        const float d1 = d * float(sc0), mm1 = dmin * float(m0);
        const float d2 = d * float(sc1), mm2 = dmin * float(m1);
        const uint q = wb + 16u + 32u * j;
        for (uint l = 0u; l < 32u; ++l) {
            const uint b = loadB8(q, l);
            acc += (d1 * float(b & 15u) - mm1) * xdata[xb + 64u * j + l];
            acc += (d2 * float(b >> 4u) - mm2) * xdata[xb + 64u * j + l + 32u];
        }
    }
    return acc;
}
"""

DECODE["q5_k"] = """
// Q5_K: 176 B per 256 values — d, dmin, scales, 32 B high bits, 128 B nibbles.
void scale_min_k4(uint base, uint j, out int sc, out int mn) {
    if (j < 4u) {
        sc = int(loadB8(base, j) & 63u);
        mn = int(loadB8(base, j + 4u) & 63u);
    } else {
        sc = int((loadB8(base, j + 4u) & 15u) | ((loadB8(base, j - 4u) >> 6u) << 4u));
        mn = int((loadB8(base, j + 4u) >> 4u) | ((loadB8(base, j) >> 6u) << 4u));
    }
}
float block_dot(uint wb, uint xb) {
    const float d = half2f(loadB16(wb, 0u));
    const float dmin = half2f(loadB16(wb, 2u));
    float acc = 0.0;
    for (uint j = 0u; j < 4u; ++j) {
        int sc0, m0, sc1, m1;
        scale_min_k4(wb + 4u, 2u * j, sc0, m0);
        scale_min_k4(wb + 4u, 2u * j + 1u, sc1, m1);
        const float d1 = d * float(sc0), mm1 = dmin * float(m0);
        const float d2 = d * float(sc1), mm2 = dmin * float(m1);
        const uint u1 = 1u << (2u * j), u2 = 2u << (2u * j);
        for (uint l = 0u; l < 32u; ++l) {
            const uint q = loadB8(wb + 48u + 32u * j, l);
            const uint hi = loadB8(wb + 16u + l, 0u);
            acc += (d1 * float(int((q & 15u) + (((hi & u1) != 0u) ? 16u : 0u))) - mm1) *
                   xdata[xb + 64u * j + l];
            acc += (d2 * float(int((q >> 4u) + (((hi & u2) != 0u) ? 16u : 0u))) - mm2) *
                   xdata[xb + 64u * j + l + 32u];
        }
    }
    return acc;
}
"""

DECODE["q6_k"] = """
// Q6_K: 210 B per 256 values — 128 B 4-bit, 64 B 2-bit, 16 B signed scales,
// binary16 d at offset 208.
float block_dot(uint wb, uint xb) {
    const float d = half2f(loadB16(wb, 208u));
    float acc = 0.0;
    for (uint p = 0u; p < 256u; ++p) {
        const uint ip = p >> 7u;
        const uint idx = 64u * ip + (p & 63u);
        const uint b = loadB8(wb + idx, 0u);
        const uint nib = ((p & 64u) != 0u) ? (b >> 4u) : (b & 15u);
        const uint hi = (loadB8(wb + 128u + 32u * ip + (p & 31u), 0u) >>
                         (2u * ((p >> 5u) & 3u))) & 3u;
        const uint sb = loadB8(wb + 192u + (p >> 4u), 0u);
        const int scale = int(sb) - ((sb >= 128u) ? 256 : 0);
        const int code = int(nib | (hi << 4u)) - 32;
        acc += d * float(scale) * float(code) * xdata[xb + p];
    }
    return acc;
}
"""

DECODE["iq4_nl"] = """
// IQ4_NL: 18 B per 32 values — binary16 scale + 16 nibbles into the 16-entry
// non-linear codebook.
const int kvalues_iq4nl[16] = int[16](-127, -104, -83, -65, -49, -35, -22, -10,
                                      1, 13, 25, 38, 53, 69, 89, 113);
float block_dot(uint wb, uint xb) {
    const float d = half2f(loadB16(wb, 0u));
    float acc = 0.0;
    for (uint j = 0u; j < 16u; ++j) {
        const uint q = loadB8(wb, 2u + j);
        acc += d * (float(kvalues_iq4nl[q & 15u]) * xdata[xb + j]);
        acc += d * (float(kvalues_iq4nl[q >> 4u]) * xdata[xb + j + 16u]);
    }
    return acc;
}
"""

DECODE["mxfp4"] = """
// MXFP4: 17 B per 32 values — ue8m0 scale byte + 16 E2M1 nibbles.
float e2m1_value(uint n) {
    const uint e = (n >> 1u) & 3u, m = n & 1u;
    float a = (e == 0u) ? ((m != 0u) ? 0.5 : 0.0) : ldexp(1.0 + 0.5 * float(m), int(e) - 1);
    return ((n & 8u) != 0u) ? -a : a;
}
float e8m0_to_f32(uint e) {
    return (e == 0u) ? ldexp(1.0, -127) : ldexp(1.0, int(e) - 127);
}
float block_dot(uint wb, uint xb) {
    const float d = e8m0_to_f32(loadB8(wb, 0u));
    float acc = 0.0;
    for (uint j = 0u; j < 16u; ++j) {
        const uint q = loadB8(wb, 1u + j);
        acc += e2m1_value(q & 15u) * xdata[xb + j];
        acc += e2m1_value(q >> 4u) * xdata[xb + j + 16u];
    }
    return acc * d;
}
"""

DECODE["f16"] = """
// F16 rows: 2 B per element.
float block_dot(uint wb, uint xb) {
    float acc = 0.0;
    for (uint j = 0u; j < 32u; ++j)
        acc += half2f(loadB16(wb, 2u * j)) * xdata[xb + j];
    return acc;
}
"""

DECODE["bf16"] = """
// BF16 rows: 2 B per element, widened to fp32 bits.
float block_dot(uint wb, uint xb) {
    float acc = 0.0;
    for (uint j = 0u; j < 32u; ++j)
        acc += uintBitsToFloat(loadB16(wb, 2u * j) << 16u) * xdata[xb + j];
    return acc;
}
"""

DECODE["f32"] = """
// F32 rows: 4 B per element (tensor base and row strides are 4 B aligned).
float block_dot(uint wb, uint xb) {
    float acc = 0.0;
    for (uint j = 0u; j < 32u; ++j)
        acc += uintBitsToFloat(loadB32(wb, 4u * j)) * xdata[xb + j];
    return acc;
}
"""

# Q5_K note: qh[l] load uses `loadB8(wb + 16u + l, 0u)` — byte l of the qh area.

TYPES = {
    "q4_0": dict(bb=18, be=32),
    "q5_0": dict(bb=22, be=32),
    "q5_1": dict(bb=24, be=32),
    "q8_0": dict(bb=34, be=32),
    "q3_k": dict(bb=110, be=256),
    "q4_k": dict(bb=144, be=256),
    "q5_k": dict(bb=176, be=256),
    "q6_k": dict(bb=210, be=256),
    "iq4_nl": dict(bb=18, be=32),
    "mxfp4": dict(bb=17, be=32),
    "f16": dict(bb=2, be=32),   # treated as 32-element tiles, stride 64 B
    "bf16": dict(bb=2, be=32),
    "f32": dict(bb=4, be=32),
    # Bonsai / ternary family (PrismML): layouts verified against
    # gguf-py quantizers + fork ggml_vec_dot_*_generic (see BONSAI.md).
    "q1_0": dict(bb=18, be=128),
    "pq1_0": dict(bb=10, be=64),
    "q2_0": dict(bb=18, be=64),
    "pq2_0": dict(bb=34, be=128),
    "pq2_0m": dict(bb=36, be=128),
    "ptq1_0": dict(bb=28, be=128),
    "tq1_0": dict(bb=54, be=256),
    "tq2_0": dict(bb=66, be=256),
}

GEMV_MAIN = """
// GEMV v2 (decode): y[t][r] = dot(weight_row_r, x[t]), element-parallel.
//   One workgroup (64 lanes) per output row, strided over the grid. Lanes
//   stride over K elements consecutively, so a warp touches ~2 weight
//   cache lines instead of the v1 block-per-lane layout's 32 block-strided
//   lines, and never re-reads a weight byte per token row it does not own.
//   Activations are staged in shared memory once per K tile (1024 floats);
//   each lane accumulates its strided elements via dequant_elem (the same
//   per-element decode the dequant shaders use, so GEMV/GEMM/dequant agree
//   bit-for-bit per element). Per-element block scale loads are uniform
//   within a block, so they broadcast/L1-hit instead of costing a reload
//   of the whole block per lane as in v1's block_dot.
//   p0.x = weight base byte offset, p0.y = in_dim, p0.z = out rows,
//   p1.x = blocks per row, p1.y = block bytes, p1.z = row stride bytes,
//   p1.w = elements per block (32 or 256; both powers of two),
//   p3.x = log2(elements per block), p2.x = y row stride in floats
//   (0 = compact rows; nonzero writes y[t*ystride + r] for fused
//   qkvz-style multi-projection buffers).
//   grid.x = min(ceil(rows/64), 1024) workgroups striding over rows,
//   grid.y = tokens.
shared float sx[1024];

void main() {
    const uint rows = p0.z;
    const uint bb = p1.y;
    const uint stride = p1.z;
    const uint be = p1.w;
    const uint shift = p3.x;
    const uint ystride = (p2.x != 0u) ? p2.x : rows;
    const uint in_dim = p0.y;
    const uint t = gl_GlobalInvocationID.y;
    const uint lid = gl_LocalInvocationID.x;
    for (uint r = gl_WorkGroupID.x; r < rows; r += gl_NumWorkGroups.x) {
        float acc = 0.0;
        for (uint k0 = 0u; k0 < in_dim; k0 += 1024u) {
            const uint tile = min(1024u, in_dim - k0);
            for (uint i = lid; i < tile; i += 64u)
                sx[i] = xdata[t * in_dim + k0 + i];
            barrier();
            for (uint i = lid; i < tile; i += 64u) {
                const uint k = k0 + i;
                const uint wb = p0.x + r * stride + ((k >> shift) * bb);
                acc += dequant_elem(wb, k & (be - 1u)) * sx[i];
            }
            barrier(); // sx reuse on the next K tile
        }
        sred[lid] = acc;
        barrier();
        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (lid < s) sred[lid] += sred[lid + s];
            barrier();
        }
        if (lid == 0u) ydata[t * ystride + r] = sred[0];
        barrier(); // reuse sred on the next strided row
    }
}
"""

GEMM_PROLOGUE = """#version 460
layout(local_size_x = 128) in;
layout(std430, binding = 0) readonly buffer WBuf { uint wdata[]; };
layout(std430, binding = 1) readonly buffer XBuf { float xdata[]; };
layout(std430, binding = 2) writeonly buffer YBuf { float ydata[]; };
""" + PUSH + HELPERS + """
shared float sA[32 * 32];
shared float sW[32 * 33];
"""

GEMM_MAIN = """
// GEMM (prefill), the cooperative-matrix-free path: y[t][r] = dot(W[r], x[t])
// for a block of 32 tokens x 32 weight rows. Weights are dequantized into
// a shared tile ONCE per (row-block, K-block) and reused by all 32 tokens
// in the block (the v1 GEMV re-read every weight from VRAM for every
// token: prefill weight traffic = tokens * weights). Activations are
// likewise staged once per K block. Each lane owns 1 token row x 8 weight
// rows in registers (acc[8]) and FMAs over the K tile. No optional
// extension is required: this is the fallback that runs when
// VK_KHR_cooperative_matrix is absent, has no usable shape, or is
// distrusted (AMD Windows driver on the RX 9070 XT).
//   p0.x = weight base, p0.y = in_dim, p0.z = rows, p0.w = tokens,
//   p1.x = blocks per row, p1.y = block bytes, p1.z = row stride,
//   p1.w = elements per block, p3.x = log2(elements per block),
//   p2.x = y row stride in floats (0 = compact rows).
//   grid = (ceil(rows/32), ceil(tokens/32)). Edge tiles are zero-filled
//   and epilogue stores are bounds-checked, so any rows/tokens/in_dim
//   (in_dim a multiple of the block size, checked host-side) works.
void main() {
    const uint rows = p0.z;
    const uint tokens = p0.w;
    const uint in_dim = p0.y;
    const uint bb = p1.y;
    const uint stride = p1.z;
    const uint be = p1.w;
    const uint shift = p3.x;
    const uint ystride = (p2.x != 0u) ? p2.x : rows;
    const uint lane = gl_LocalInvocationID.x;
    const uint t0 = gl_WorkGroupID.y * 32u;
    const uint r0 = gl_WorkGroupID.x * 32u;
    const uint m = lane >> 2u;         // token row in tile (0..31)
    const uint nbase = (lane & 3u) * 8u; // weight rows in tile (8 per lane)
    float acc[8];
    for (uint i = 0u; i < 8u; ++i) acc[i] = 0.0;

    for (uint k0 = 0u; k0 < in_dim; k0 += 32u) {
        for (uint idx = lane; idx < 1024u; idx += 128u) {
            const uint mm = idx >> 5u;
            const uint kk = idx & 31u;
            const uint tt = t0 + mm;
            const uint kc = k0 + kk;
            sA[idx] = (tt < tokens && kc < in_dim) ? xdata[tt * in_dim + kc] : 0.0;
        }
        for (uint idx = lane; idx < 1024u; idx += 128u) {
            const uint nn = idx >> 5u;
            const uint kk = idx & 31u;
            const uint rr = r0 + nn;
            const uint kc = k0 + kk;
            float v = 0.0;
            if (rr < rows && kc < in_dim) {
                const uint wb = p0.x + rr * stride + ((kc >> shift) * bb);
                v = dequant_elem(wb, kc & (be - 1u));
            }
            sW[nn * 33u + kk] = v;
        }
        barrier();
        for (uint kk = 0u; kk < 32u; ++kk) {
            const float a = sA[m * 32u + kk];
            for (uint nn = 0u; nn < 8u; ++nn)
                acc[nn] += a * sW[(nbase + nn) * 33u + kk];
        }
        barrier(); // tile reuse on the next K block
    }

    const uint tt = t0 + m;
    if (tt < tokens) {
        for (uint nn = 0u; nn < 8u; ++nn) {
            const uint rr = r0 + nbase + nn;
            if (rr < rows) ydata[tt * ystride + rr] = acc[nn];
        }
    }
}
"""

DEQUANT_MAIN = """
// Dequantize stored rows to floats (embedding gather and gain vectors).
//   p0.x = weight base byte offset, p0.y = row elements,
//   p1.x = blocks per row, p1.y = block bytes, p1.z = row stride bytes,
//   p1.w = elements per block (32 or 256; F16/BF16/F32 use 32-elem tiles),
//   grid.x = token rows, grid.y = 1.
void main() {
    const uint elems = p0.y;
    const uint nblocks = p1.x;
    const uint bb = p1.y;
    const uint stride = p1.z;
    const uint be = p1.w;
    const uint t = gl_WorkGroupID.x;
    for (uint b = gl_LocalInvocationID.x; b < nblocks; b += 64u) {
        const uint wb = p0.x + t * stride + b * bb;
        const uint out_base = t * elems + b * be;
        for (uint j = 0u; j < be; ++j) {
            const uint i = out_base + j;
            if (i < t * elems + elems) ydata[i] = dequant_elem(wb, j);
        }
    }
}
"""

DEQUANT_PERELEM = {
    "q4_0": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 0u));
    const uint b = loadB8(wb, 2u + (j & 15u));
    const uint nib = (j < 16u) ? (b & 15u) : (b >> 4u);
    return d * float(int(nib) - 8);
}
""",
    "q5_0": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 0u));
    const uint nib = (j < 16u) ? (loadB8(wb, 6u + j) & 15u) : (loadB8(wb, 6u + j - 16u) >> 4u);
    const uint hi = (loadB8(wb, 2u + (j >> 3u)) >> (j & 7u)) & 1u;
    return d * float(int(nib | (hi << 4u)) - 16);
}
""",
    "q5_1": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 0u));
    const float m = half2f(loadB16(wb, 2u));
    const uint nib = (j < 16u) ? (loadB8(wb, 8u + j) & 15u) : (loadB8(wb, 8u + j - 16u) >> 4u);
    const uint hi = (loadB8(wb, 4u + (j >> 3u)) >> (j & 7u)) & 1u;
    return d * float(nib | (hi << 4u)) + m;
}
""",
    "q8_0": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 0u));
    const uint b = loadB8(wb, 2u + j);
    return d * float(int(b) - ((b >= 128u) ? 256 : 0));
}
""",
    "q1_0": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 0u));
    const uint bit = (loadB8(wb, 2u + (j >> 3u)) >> (j & 7u)) & 1u;
    return (bit != 0u) ? d : -d;
}
""",
    "pq1_0": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 0u));
    const uint bit = (loadB8(wb, 2u + (j >> 3u)) >> (j & 7u)) & 1u;
    return (bit != 0u) ? d : -d;
}
""",
    "q2_0": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 0u));
    const uint code = (loadB8(wb, 2u + (j >> 2u)) >> (2u * (j & 3u))) & 3u;
    return float(int(code) - 1) * d;
}
""",
    "pq2_0": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 0u));
    const uint code = (loadB8(wb, 2u + (j >> 2u)) >> (2u * (j & 3u))) & 3u;
    return float(int(code) - 1) * d;
}
""",
    "pq2_0m": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 0u));
    const float m = half2f(loadB16(wb, 2u));
    const uint code = (loadB8(wb, 4u + (j >> 2u)) >> (2u * (j & 3u))) & 3u;
    return m + float(code) * d;
}
""",
    "ptq1_0": """
uint trit_digit(uint byte_val, uint pos) {
    uint p3 = 1u;
    for (uint i = 0u; i < pos; ++i) p3 *= 3u;
    return (((byte_val * p3) & 0xFFu) * 3u) >> 8u;
}
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 26u));
    uint byte_val; uint pos;
    if (j < 80u) { pos = j / 16u; byte_val = loadB8(wb, j % 16u); }
    else if (j < 120u) { uint jj = j - 80u; pos = jj / 8u; byte_val = loadB8(wb, 16u + (jj % 8u)); }
    else { uint jj = j - 120u; pos = jj / 2u; byte_val = loadB8(wb, 24u + (jj % 2u)); }
    return float(int(trit_digit(byte_val, pos)) - 1) * d;
}
""",
    "tq1_0": """
uint trit_digit(uint byte_val, uint pos) {
    uint p3 = 1u;
    for (uint i = 0u; i < pos; ++i) p3 *= 3u;
    return (((byte_val * p3) & 0xFFu) * 3u) >> 8u;
}
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 52u));
    uint byte_val; uint pos;
    if (j < 160u) { pos = j / 32u; byte_val = loadB8(wb, j % 32u); }
    else if (j < 240u) { uint jj = j - 160u; pos = jj / 16u; byte_val = loadB8(wb, 32u + (jj % 16u)); }
    else { uint jj = j - 240u; pos = jj / 4u; byte_val = loadB8(wb, 48u + (jj % 4u)); }
    return float(int(trit_digit(byte_val, pos)) - 1) * d;
}
""",
    "tq2_0": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 64u));
    const uint chunk = j >> 7u;
    const uint rem = j & 127u;
    const uint code = (loadB8(wb, chunk * 32u + (rem & 31u)) >> (2u * (rem >> 5u))) & 3u;
    return float(int(code) - 1) * d;
}
""",
    "q3_k": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 108u));
    const uint g = j >> 4u;
    const uint lo = (loadB8(wb, 96u + (g % 8u)) >> ((g < 8u) ? 0u : 4u)) & 15u;
    const uint hi = (loadB8(wb, 104u + (g % 4u)) >> (2u * (g / 4u))) & 3u;
    const float scale = d * float(int(lo | (hi << 4u)) - 32);
    const uint half_idx = g / 8u, chunk = (g % 8u) / 2u, lane = (g % 2u) * 16u;
    const uint i = j & 15u;
    const int q = int((loadB8(wb + 32u + half_idx * 32u + lane, i) >> (2u * chunk)) & 3u) -
                  (((loadB8(wb + lane, i) & (1u << (half_idx * 4u + chunk))) != 0u) ? 0 : 4);
    return scale * float(q);
}
""",
    "q4_k": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 0u));
    const float dmin = half2f(loadB16(wb, 2u));
    const uint jj = j >> 6u;          // 0..3: 64-element group
    const uint sub = (j >> 5u) & 1u;  // 0 = low nibbles, 1 = high nibbles
    const uint l = j & 31u;
    int sc, mn;
    const uint j2 = 2u * jj + sub;    // scale pair (matches dot_q4_k)
    if (j2 < 4u) {
        sc = int(loadB8(wb + 4u, j2) & 63u);
        mn = int(loadB8(wb + 4u, j2 + 4u) & 63u);
    } else {
        sc = int((loadB8(wb + 4u, j2 + 4u) & 15u) | ((loadB8(wb + 4u, j2 - 4u) >> 6u) << 4u));
        mn = int((loadB8(wb + 4u, j2 + 4u) >> 4u) | ((loadB8(wb + 4u, j2) >> 6u) << 4u));
    }
    const uint b = loadB8(wb + 16u + 32u * jj + l, 0u);
    const uint nib = sub != 0u ? (b >> 4u) : (b & 15u);
    return d * float(sc) * float(nib) - dmin * float(mn);
}
""",
    "q5_k": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 0u));
    const float dmin = half2f(loadB16(wb, 2u));
    const uint jj = j >> 6u;          // 0..3: 64-element group
    const uint sub = (j >> 5u) & 1u;  // 0 = low nibbles, 1 = high nibbles
    const uint l = j & 31u;
    const uint j2 = 2u * jj + sub;
    int sc, mn;
    if (j2 < 4u) {
        sc = int(loadB8(wb + 4u, j2) & 63u);
        mn = int(loadB8(wb + 4u, j2 + 4u) & 63u);
    } else {
        sc = int((loadB8(wb + 4u, j2 + 4u) & 15u) | ((loadB8(wb + 4u, j2 - 4u) >> 6u) << 4u));
        mn = int((loadB8(wb + 4u, j2 + 4u) >> 4u) | ((loadB8(wb + 4u, j2) >> 6u) << 4u));
    }
    const uint q = loadB8(wb + 48u + 32u * jj + l, 0u);
    const uint hi = loadB8(wb + 16u + l, 0u);
    const uint nib = (sub != 0u ? (q >> 4u) : (q & 15u)) +
                     (((hi & (1u << (2u * jj + sub))) != 0u) ? 16u : 0u);
    return d * float(sc) * float(nib) - dmin * float(mn);
}
""",
    "q6_k": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 208u));
    const uint ip = j >> 7u;
    const uint idx = 64u * ip + (j & 63u);
    const uint b = loadB8(wb + idx, 0u);
    const uint nib = ((j & 64u) != 0u) ? (b >> 4u) : (b & 15u);
    const uint hi = (loadB8(wb + 128u + 32u * ip + (j & 31u), 0u) >> (2u * ((j >> 5u) & 3u))) & 3u;
    const uint sb = loadB8(wb + 192u + (j >> 4u), 0u);
    const int scale = int(sb) - ((sb >= 128u) ? 256 : 0);
    return d * float(scale) * float(int(nib | (hi << 4u)) - 32);
}
""",
    "iq4_nl": """
float dequant_elem(uint wb, uint j) {
    const float d = half2f(loadB16(wb, 0u));
    const uint q = loadB8(wb, 2u + (j & 15u));
    const uint nib = (j < 16u) ? (q & 15u) : (q >> 4u);
    const int kv[16] = int[16](-127, -104, -83, -65, -49, -35, -22, -10,
                               1, 13, 25, 38, 53, 69, 89, 113);
    return d * float(kv[nib]);
}
""",
    "mxfp4": """
float dequant_elem(uint wb, uint j) {
    const uint q = loadB8(wb, 1u + (j & 15u));
    const uint nib = (j < 16u) ? (q & 15u) : (q >> 4u);
    const uint e = (nib >> 1u) & 3u, m = nib & 1u;
    float a = (e == 0u) ? ((m != 0u) ? 0.5 : 0.0) : ldexp(1.0 + 0.5 * float(m), int(e) - 1);
    if ((nib & 8u) != 0u) a = -a;
    return ldexp(1.0, int(loadB8(wb, 0u)) - 127) * a;
}
""",
    "f16": """
float dequant_elem(uint wb, uint j) { return half2f(loadB16(wb, 2u * j)); }
""",
    "bf16": """
float dequant_elem(uint wb, uint j) { return uintBitsToFloat(loadB16(wb, 2u * j) << 16u); }
""",
    "f32": """
float dequant_elem(uint wb, uint j) { return uintBitsToFloat(loadB32(wb, 4u * j)); }
""",
}

# The f32 tile stride differs: bb/be per tile.
TILE_BB = {k: v["bb"] for k, v in TYPES.items()}

# ---------------------------------------------------------------------------
# Integer-dot (DP4A / sdot4) GEMV — the cooperative-matrix-free decode fast
# path. Weights expand to int8 codes in-register (decode_i8) and dot against
# int8-quantized activations (act_q8_0 blocks: one float scale per 32
# elements + packed signed codes, 5 words per block) with one sdot per
# 4 elements — the V_DOT4_I32_I8 (dp4a) instruction on RDNA4. Requires
# GL_EXT_integer_dot_product; the build script compiles these with
# --target-env vulkan1.3. The tuple is (scale byte offset, decode_i8 src).
# ---------------------------------------------------------------------------
SDOT_DECODE = {
    "q8_0": (0, """
int decode_i8(uint wb, uint j) {
    const uint b = loadB8(wb, 2u + j);
    return int(b) - ((b >= 128u) ? 256 : 0);
}
"""),
    "q4_0": (0, """
int decode_i8(uint wb, uint j) {
    const uint b = loadB8(wb, 2u + (j & 15u));
    const uint nib = (j < 16u) ? (b & 15u) : (b >> 4u);
    return int(nib) - 8;
}
"""),
    "q1_0": (0, """
int decode_i8(uint wb, uint j) {
    const uint bit = (loadB8(wb, 2u + (j >> 3u)) >> (j & 7u)) & 1u;
    return (bit != 0u) ? 1 : -1;
}
"""),
    "pq1_0": (0, """
int decode_i8(uint wb, uint j) {
    const uint bit = (loadB8(wb, 2u + (j >> 3u)) >> (j & 7u)) & 1u;
    return (bit != 0u) ? 1 : -1;
}
"""),
    "q2_0": (0, """
int decode_i8(uint wb, uint j) {
    const uint code = (loadB8(wb, 2u + (j >> 2u)) >> (2u * (j & 3u))) & 3u;
    return int(code) - 1;
}
"""),
    "pq2_0": (0, """
int decode_i8(uint wb, uint j) {
    const uint code = (loadB8(wb, 2u + (j >> 2u)) >> (2u * (j & 3u))) & 3u;
    return int(code) - 1;
}
"""),
    "tq2_0": (64, """
int decode_i8(uint wb, uint j) {
    const uint chunk = j >> 7u;
    const uint rem = j & 127u;
    const uint code = (loadB8(wb, chunk * 32u + (rem & 31u)) >> (2u * (rem >> 5u))) & 3u;
    return int(code) - 1;
}
"""),
    "ptq1_0": (26, """
int decode_i8(uint wb, uint j) {
    uint byte_val; uint pos;
    if (j < 80u) { pos = j / 16u; byte_val = loadB8(wb, j % 16u); }
    else if (j < 120u) { uint jj = j - 80u; pos = jj / 8u; byte_val = loadB8(wb, 16u + (jj % 8u)); }
    else { uint jj = j - 120u; pos = jj / 2u; byte_val = loadB8(wb, 24u + (jj % 2u)); }
    uint p3 = 1u;
    for (uint i = 0u; i < pos; ++i) p3 *= 3u;
    return int((((byte_val * p3) & 0xFFu) * 3u) >> 8u) - 1;
}
"""),
    "tq1_0": (52, """
int decode_i8(uint wb, uint j) {
    uint byte_val; uint pos;
    if (j < 160u) { pos = j / 32u; byte_val = loadB8(wb, j % 32u); }
    else if (j < 240u) { uint jj = j - 160u; pos = jj / 16u; byte_val = loadB8(wb, 32u + (jj % 16u)); }
    else { uint jj = j - 240u; pos = jj / 4u; byte_val = loadB8(wb, 48u + (jj % 4u)); }
    uint p3 = 1u;
    for (uint i = 0u; i < pos; ++i) p3 *= 3u;
    return int((((byte_val * p3) & 0xFFu) * 3u) >> 8u) - 1;
}
"""),
}

SDOT_PROLOGUE = """#version 460
#extension GL_EXT_integer_dot_product : require
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer WBuf { uint wdata[]; };
layout(std430, binding = 1) readonly buffer QBuf { uint qdata[]; };
layout(std430, binding = 2) writeonly buffer YBuf { float ydata[]; };
""" + PUSH + HELPERS + """
shared int sq[256];
shared float sa[8];
shared float sred[64];
"""

SDOT_MAIN = """
// DP4A GEMV: one workgroup (64 lanes) computes one output row for all
// tokens, looping over 256-element K chunks (grid.x strides over rows).
// Each lane owns 4 consecutive elements per chunk; the four weight codes
// and four activation codes go through ONE dotEXT (the V_DOT4_I32_I8 /
// dp4a instruction), scaled by the weight block scale and the activation
// block scale in float. No float atomics: chunk partials reduce in shared
// memory (the workgroup owns the whole row). Requires in_dim % 256 == 0
// (host-checked) and VK_KHR_integer_dot_product / shaderIntegerDotProduct.
//   p0.x = weight base, p0.y = in_dim, p0.z = rows, p0.w = tokens,
//   p1.y = block bytes, p1.z = row stride, p1.w = block elems,
//   p3.x = log2(block elems), p2.x = y row stride in floats (0 = rows).
void main() {
    const uint rows = p0.z;
    const uint tokens = p0.w;
    const uint in_dim = p0.y;
    const uint bb = p1.y;
    const uint stride = p1.z;
    const uint be = p1.w;
    const uint shift = p3.x;
    const uint ystride = (p2.x != 0u) ? p2.x : rows;
    const uint nq = in_dim / 32u;
    const uint lid = gl_LocalInvocationID.x;
    const uint e0 = 4u * lid;
    for (uint row = gl_WorkGroupID.x; row < rows; row += gl_NumWorkGroups.x) {
        const uint wb_row = p0.x + row * stride;
        for (uint t = 0u; t < tokens; ++t) {
            float acc = 0.0;
            for (uint k0 = 0u; k0 < in_dim; k0 += 256u) {
                for (uint i = lid; i < 256u; i += 64u) {
                    const uint e = k0 + i;
                    const uint word = qdata[(t * nq + (e >> 5u)) * 5u + 1u + ((e & 31u) >> 3u)];
                    const uint byte = (word >> ((e & 7u) * 8u)) & 0xFFu;
                    sq[i] = int(byte) - ((byte >= 128u) ? 256 : 0);
                }
                if (lid < 8u)
                    sa[lid] = uintBitsToFloat(qdata[(t * nq + (k0 >> 5u) + lid) * 5u]);
                barrier();
                const uint wb0 = wb_row + ((k0 >> shift) * bb);
                ivec4 wv; ivec4 av;
                for (uint s = 0u; s < 4u; ++s) {
                    const uint ej = e0 + s;
                    wv[s] = decode_i8(wb0 + ((ej >> shift) * bb), ej & (be - 1u));
                    av[s] = sq[ej];
                }
                const float ws = half2f(loadB16(wb0 + ((e0 >> shift) * bb), SCALE_OFF_PLACEHOLDER));
                acc += float(dotEXT(wv, av)) * ws * sa[e0 >> 5u];
                barrier(); // sq/sa reuse on the next chunk
            }
            sred[lid] = acc;
            barrier();
            for (uint s = 32u; s > 0u; s >>= 1u) {
                if (lid < s) sred[lid] += sred[lid + s];
                barrier();
            }
            if (lid == 0u) ydata[t * ystride + row] = sred[0];
            barrier(); // sred reuse on the next row
        }
    }
}
"""

HAND_OPS = {
    "act_q8_0": """#version 460
layout(local_size_x = 32) in;
layout(std430, binding = 0) readonly buffer XBuf { float xdata[]; };
layout(std430, binding = 1) writeonly buffer QBuf { uint qdata[]; };
""" + PUSH + """
shared float sred[32];
shared uint scode[32];

// Quantize activations to per-32-element int8 blocks (scale = max|.|/127;
// a zero block gets scale 1 and zero codes): qdata[(t*nb+b)*5] holds the
// float scale bits, +1..+4 the signed codes packed LSB-first per byte
// (codes 8k..8k+7 in word k). p0.y = in_dim, p0.z = blocks per token.
// grid.x = tokens * blocks, one 32-thread workgroup per block.
void main() {
    const uint in_dim = p0.y;
    const uint nb = p0.z;
    const uint id = gl_WorkGroupID.x;
    const uint t = id / nb;
    const uint b = id % nb;
    const uint lid = gl_LocalInvocationID.x;
    const float v = xdata[t * in_dim + b * 32u + lid];
    sred[lid] = abs(v);
    barrier();
    for (uint s = 16u; s > 0u; s >>= 1u) {
        if (lid < s) sred[lid] = max(sred[lid], sred[lid + s]);
        barrier();
    }
    const float amax = sred[0];
    const float scale = (amax > 0.0) ? amax / 127.0 : 1.0;
    int code = (amax > 0.0) ? int(round(v / scale)) : 0;
    code = clamp(code, -127, 127);
    scode[lid] = uint(code) & 0xFFu;
    barrier();
    const uint base = (t * nb + b) * 5u;
    if (lid == 0u) qdata[base] = floatBitsToUint(scale);
    if (lid < 4u) {
        uint w = 0u;
        for (uint k = 0u; k < 8u; ++k) w |= scode[lid * 8u + k] << (k * 8u);
        qdata[base + 1u + lid] = w;
    }
}
""",

    "rmsnorm": """#version 460
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer XBuf { float xdata[]; };
layout(std430, binding = 1) readonly buffer GainBuf { float gain[]; };
layout(std430, binding = 2) writeonly buffer YBuf { float ydata[]; };
""" + PUSH + """
shared float sred[64];

// RMSNorm rows: y[t][i] = x[t][i] * rsqrt(mean(x[t]^2) + eps) * gain[i].
//   p0.x = tokens, p0.y = width, p2.x = eps bits. grid = (tokens, 1, 1).
void main() {
    const uint tokens = p0.x;
    const uint width = p0.y;
    const float eps = uintBitsToFloat(p2.x);
    for (uint t = gl_WorkGroupID.x; t < tokens; t += gl_NumWorkGroups.x) {
        const uint base = t * width;
        float ss = 0.0;
        for (uint i = gl_LocalInvocationID.x; i < width; i += 64u)
            ss += xdata[base + i] * xdata[base + i];
        sred[gl_LocalInvocationID.x] = ss;
        barrier();
        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (gl_LocalInvocationID.x < s)
                sred[gl_LocalInvocationID.x] += sred[gl_LocalInvocationID.x + s];
            barrier();
        }
        const float rinv = inversesqrt(sred[0] / float(width) + eps);
        for (uint i = gl_LocalInvocationID.x; i < width; i += 64u)
            ydata[base + i] = xdata[base + i] * rinv * gain[i];
        barrier(); // reuse sred on the next strided token
    }
}
""",

    "rmsnorm_heads": """#version 460
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer HeadBuf { float xdata[]; };
layout(std430, binding = 1) readonly buffer GainBuf { float gain[]; };
""" + PUSH + """
shared float sred[64];

// Per-head RMSNorm (Muse QK norm), in place over [T][heads][head_dim].
//   p0.x = tokens, p0.y = heads, p0.z = head_dim, p2.x = eps bits.
void main() {
    const uint heads = p0.y;
    const uint head_dim = p0.z;
    const float eps = uintBitsToFloat(p2.x);
    const uint total = p0.x * heads;
    for (uint idx = gl_WorkGroupID.x; idx < total; idx += gl_NumWorkGroups.x) {
        const uint base = idx * head_dim;
        float ss = 0.0;
        for (uint i = gl_LocalInvocationID.x; i < head_dim; i += 64u)
            ss += xdata[base + i] * xdata[base + i];
        sred[gl_LocalInvocationID.x] = ss;
        barrier();
        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (gl_LocalInvocationID.x < s)
                sred[gl_LocalInvocationID.x] += sred[gl_LocalInvocationID.x + s];
            barrier();
        }
        const float rinv = inversesqrt(sred[0] / float(head_dim) + eps);
        for (uint i = gl_LocalInvocationID.x; i < head_dim; i += 64u)
            xdata[base + i] *= rinv * gain[i];
        barrier(); // reuse sred on the next strided head
    }
}
""",

    "rope": """#version 460
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer QkBuf { float qk[]; };
layout(std430, binding = 1) readonly buffer FreqBuf { float inv_freq[]; };
""" + PUSH + """
// RoPE, in place over [T][heads][head_dim], replicating the CPU backend:
// half-split pairs (i, i + head_dim/2) or interleaved pairs (2i, 2i+1), only
// the first rope_dim dimensions rotate.
//   p0.x = tokens, p0.y = heads, p0.z = head_dim, p0.w = pos0,
//   p1.x = rope_dim, p1.y = interleaved.
void main() {
    const uint heads = p0.y;
    const uint head_dim = p0.z;
    const uint pos0 = p0.w;
    const uint rope_dim = p1.x;
    const uint interleaved = p1.y;
    const uint half_dim = rope_dim / 2u;
    const uint per_tok = heads * half_dim;
    const uint total = p0.x * per_tok;
    // Stride is NumWorkGroups * local_size: v1 used NumWorkGroups alone,
    // so lanes revisited (and re-rotated) the same elements many times.
    for (uint idx = gl_GlobalInvocationID.x; idx < total;
         idx += gl_NumWorkGroups.x * 64u) {
        const uint t = idx / per_tok;
        const uint rem = idx % per_tok;
        const uint h = rem / half_dim;
        const uint i = rem % half_dim;
        const uint base = (t * heads + h) * head_dim;
        const float angle = float(pos0 + t) * inv_freq[i];
        const float ct = cos(angle);
        const float st = sin(angle);
        if (interleaved != 0u) {
            const float q0 = qk[base + 2u * i];
            const float q1 = qk[base + 2u * i + 1u];
            qk[base + 2u * i] = q0 * ct - q1 * st;
            qk[base + 2u * i + 1u] = q0 * st + q1 * ct;
        } else {
            const float q0 = qk[base + i];
            const float q1 = qk[base + i + head_dim / 2u];
            qk[base + i] = q0 * ct - q1 * st;
            qk[base + i + head_dim / 2u] = q0 * st + q1 * ct;
        }
    }
}
""",

    "attention": """#version 460
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer QBuf { float qdata[]; };
layout(std430, binding = 1) readonly buffer KBuf { float kdata[]; };
layout(std430, binding = 2) readonly buffer VBuf { float vdata[]; };
layout(std430, binding = 3) writeonly buffer OBuf { float odata[]; };
""" + PUSH + """
shared float sred[64];
shared float sq[128];
shared float sacc[128];
shared float skv[32 * 129];

// Causal GQA attention v2 (decode + prefill, 32-position tiles).
//
// Fixes vs v1 (both were correctness/throughput bugs, not tuning):
//  1. V accumulation: v1 gave each lane one position p=lane and added
//     w_p * V[p][d] into sacc[d] for its own d subset only, so sacc[d]
//     collected a single position's contribution per tile instead of
//     sum_p w_p*V[p][d]. Here the tile weights live in sred[0..31] and
//     every lane sums over all tile positions for its d subset.
//  2. Q was re-read from global memory for every key position by every
//     lane. Q now sits in shared sq[] (loaded once per head).
//  3. K/V loads were strided by cache-row per lane (64 separate lines).
//     Tiles are now staged coalesced into skv[] (padded stride 129 to
//     avoid shared bank conflicts), K first for scores, then the same
//     storage reused for V after the weights are fixed.
// Online softmax math is unchanged: running max/sum rescaling per tile.
//   p0.x = tokens, p0.y = heads, p0.z = kv_heads, p0.w = pos0,
//   p1.x = head_dim (<= 128), p1.y = sliding window (0 = none),
//   p1.z = kv cache row stride (kv_heads * head_dim),
//   p2.x = 1/sqrt(head_dim) bits.
// grid = (heads*tokens strided, 1, 1).
void main() {
    const uint heads = p0.y;
    const uint kv_heads = p0.z;
    const uint pos0 = p0.w;
    const uint head_dim = p1.x;
    const uint window = p1.y;
    const uint kv_stride = p1.z;
    const float inv_scale = uintBitsToFloat(p2.x);
    const uint kv_group = heads / kv_heads;
    const uint total = p0.x * heads;
    const uint lane = gl_LocalInvocationID.x;

    for (uint idx = gl_WorkGroupID.x; idx < total; idx += gl_NumWorkGroups.x) {
        const uint t = idx / heads;
        const uint h = idx % heads;
        const uint kv_h = h / kv_group;
        const uint max_pos = pos0 + t;
        const uint min_pos = (window > 0u && max_pos + 1u > window) ? (max_pos + 1u - window) : 0u;
        const uint q_base = idx * head_dim;

        for (uint d = lane; d < head_dim; d += 64u) {
            sq[d] = qdata[q_base + d];
            sacc[d] = 0.0;
        }
        barrier();

        float m_run = -1e30;
        float s_run = 0.0;
        for (uint tile = min_pos; tile <= max_pos; tile += 32u) {
            // Stage K tile (32 positions x head_dim), coalesced.
            for (uint i = lane; i < 32u * head_dim; i += 64u) {
                const uint pp = i / head_dim;
                const uint d = i - pp * head_dim;
                const uint pos = tile + pp;
                skv[pp * 129u + d] =
                    (pos <= max_pos) ? kdata[pos * kv_stride + kv_h * head_dim + d] : 0.0;
            }
            barrier();
            float score = -1e30;
            if (lane < 32u && tile + lane <= max_pos) {
                float s = 0.0;
                for (uint d = 0u; d < head_dim; ++d) s += sq[d] * skv[lane * 129u + d];
                score = s * inv_scale;
            }
            sred[lane] = score;
            barrier();
            for (uint s = 32u; s > 0u; s >>= 1u) {
                if (lane < s)
                    sred[lane] = max(sred[lane], sred[lane + s]);
                barrier();
            }
            const float m_new = max(m_run, sred[0]);
            const float rescale = exp(m_run - m_new);
            if (lane < 32u)
                sred[lane] = (tile + lane <= max_pos) ? exp(score - m_new) : 0.0;
            barrier(); // weights published; K reads of skv are done
            // Stage V tile into the same shared storage.
            for (uint i = lane; i < 32u * head_dim; i += 64u) {
                const uint pp = i / head_dim;
                const uint d = i - pp * head_dim;
                const uint pos = tile + pp;
                skv[pp * 129u + d] =
                    (pos <= max_pos) ? vdata[pos * kv_stride + kv_h * head_dim + d] : 0.0;
            }
            barrier();
            // sacc[d] = sacc[d]*rescale + sum_p w_p * V[p][d] (correct reduction).
            for (uint d = lane; d < head_dim; d += 64u) {
                float a = sacc[d] * rescale;
                for (uint pp = 0u; pp < 32u; ++pp) a += sred[pp] * skv[pp * 129u + d];
                sacc[d] = a;
            }
            barrier(); // sred/post reads done before reuse below
            sred[lane] = (lane < 32u) ? sred[lane] : 0.0;
            barrier();
            for (uint s = 32u; s > 0u; s >>= 1u) {
                if (lane < s) sred[lane] += sred[lane + s];
                barrier();
            }
            s_run = s_run * rescale + sred[0];
            m_run = m_new;
            barrier(); // skv reuse on the next tile
        }
        const float inv_sum = s_run > 0.0 ? 1.0 / s_run : 0.0;
        for (uint d = lane; d < head_dim; d += 64u)
            odata[q_base + d] = sacc[d] * inv_sum;
        barrier(); // sq/sacc reuse on the next strided head
    }
}
""",

    "ffn_act": """#version 460
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer GateBuf { float gate[]; };
layout(std430, binding = 1) readonly buffer UpBuf { float up[]; };
layout(std430, binding = 2) writeonly buffer OutBuf { float odata[]; };
""" + PUSH + """
// Elementwise FFN activation over n elements.
//   p0.x = n, p0.y = mode (0 = silu(g)*u, 1 = relu(g)^2 * u [BitNet]).
void main() {
    const uint n = p0.x;
    const uint mode = p0.y;
    for (uint i = gl_GlobalInvocationID.x; i < n; i += gl_NumWorkGroups.x * 64u) {
        const float g = gate[i];
        const float u = up[i];
        float v;
        if (mode == 0u) {
            v = (g / (1.0 + exp(-g))) * u;
        } else {
            const float r = max(g, 0.0);
            v = r * r * u;
        }
        odata[i] = v;
    }
}
""",

    "sigmoid_mul": """#version 460
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer GateBuf { float gate[]; };
layout(std430, binding = 1) buffer ActBuf { float act[]; };
""" + PUSH + """
// Muse attention gate: act[i] *= sigmoid(gate[i]) over n elements.
void main() {
    const uint n = p0.x;
    for (uint i = gl_GlobalInvocationID.x; i < n; i += gl_NumWorkGroups.x * 64u)
        act[i] *= 1.0 / (1.0 + exp(-gate[i]));
}
""",

    "add_inplace": """#version 460
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer XBuf { float xdata[]; };
layout(std430, binding = 1) readonly buffer YBuf { float ydata[]; };
""" + PUSH + """
// x[i] += y[i] over n elements (residual add / bias add).
void main() {
    const uint n = p0.x;
    for (uint i = gl_GlobalInvocationID.x; i < n; i += gl_NumWorkGroups.x * 64u)
        xdata[i] += ydata[i];
}
""",

    "axpy_inplace": """#version 460
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer XBuf { float xdata[]; };
layout(std430, binding = 1) readonly buffer YBuf { float ydata[]; };
""" + PUSH + """
// x[i] += a * y[i] over n elements (MoE weighted expert accumulate).
//   p2.x = a bits.
void main() {
    const uint n = p0.x;
    const float a = uintBitsToFloat(p2.x);
    for (uint i = gl_GlobalInvocationID.x; i < n; i += gl_NumWorkGroups.x * 64u)
        xdata[i] += a * ydata[i];
}
""",

    "scale_softcap": """#version 460
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer LBuf { float lg[]; };
""" + PUSH + """
// Logit post-processing over n elements: lg *= scale; lg = cap*tanh(lg/cap).
//   p0.x = n, p2.x = scale bits, p2.y = softcap bits (0 = no cap).
void main() {
    const uint n = p0.x;
    const float scale = uintBitsToFloat(p2.x);
    const float cap = uintBitsToFloat(p2.y);
    for (uint i = gl_GlobalInvocationID.x; i < n; i += gl_NumWorkGroups.x * 64u) {
        float v = lg[i] * scale;
        if (cap > 0.0) v = cap * tanh(v / cap);
        lg[i] = v;
    }
}
""",

    "scatter_kv": """#version 460
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer SrcBuf { float src[]; };
layout(std430, binding = 1) buffer CacheBuf { float cache[]; };
""" + PUSH + """
// Scatter token K/V rows into the F32 KV cache: dst[pos * kv_width + off] =
// src[t * kv_width + off], pos = pos0 + t.
//   p0.x = n (= tokens * kv_width), p1.x = pos0, p1.y = kv_width.
void main() {
    const uint n = p0.x;
    const uint pos0 = p1.x;
    const uint kv_width = p1.y;
    for (uint i = gl_GlobalInvocationID.x; i < n; i += gl_NumWorkGroups.x * 64u) {
        const uint pos = pos0 + i / kv_width;
        cache[pos * kv_width + (i % kv_width)] = src[i];
    }
}
""",
}


def _attention256(src):
    """256-wide variant of `attention` for Qwen3.5-style head_dim=256:
    sq/sacc grow to 256 and the K/V tile shrinks to 16 positions so the
    shared footprint stays ~18.7 KiB (64 + 256 + 256 + 16*257 floats),
    under the 32 KiB limit the AMD Windows driver reports on the
    RX 9070 XT. Algorithm identical to v2 (online softmax, correct
    V reduction); only tile/width constants change."""
    out = src
    out = out.replace("shared float sq[128];", "shared float sq[256];")
    out = out.replace("shared float sacc[128];", "shared float sacc[256];")
    out = out.replace("shared float skv[32 * 129];", "shared float skv[16 * 257];")
    out = out.replace("tile += 32u", "tile += 16u")
    out = out.replace("i < 32u * head_dim", "i < 16u * head_dim")
    out = out.replace("pp * 129u", "pp * 257u")
    out = out.replace("lane * 129u", "lane * 257u")
    out = out.replace("lane < 32u", "lane < 16u")
    out = out.replace("pp < 32u", "pp < 16u")
    out = out.replace("p1.x = head_dim (<= 128)", "p1.x = head_dim (<= 256)")
    out = out.replace("Causal GQA attention v2 (decode + prefill, 32-position tiles).",
                      "Causal GQA attention 256-wide variant (decode + prefill, 16-position tiles).")
    out = out.replace("32 positions x head_dim", "16 positions x head_dim")
    return out


HAND_OPS["attention256"] = _attention256(HAND_OPS["attention"])


def main():
    os.makedirs(SHADERS, exist_ok=True)
    count = 0
    for tname, meta in TYPES.items():
        # GEMV per type (v2 element-parallel; uses the per-element decode).
        src = GEMV_PROLOGUE + DEQUANT_PERELEM[tname] + GEMV_MAIN
        path = os.path.join(SHADERS, f"gemv_{tname}.comp")
        with open(path, "w") as f:
            f.write(src)
        count += 1
        # GEMM per type (prefill; cooperative-matrix-free tiled FMA).
        src = GEMM_PROLOGUE + DEQUANT_PERELEM[tname] + GEMM_MAIN
        path = os.path.join(SHADERS, f"gemm_{tname}.comp")
        with open(path, "w") as f:
            f.write(src)
        count += 1
        # Dequant per type (embedding gather).
        src = DEQUANT_PROLOGUE + DEQUANT_PERELEM[tname] + DEQUANT_MAIN
        path = os.path.join(SHADERS, f"dequant_{tname}.comp")
        with open(path, "w") as f:
            f.write(src)
        count += 1
    for tname, (scale_off, decode_src) in SDOT_DECODE.items():
        src = SDOT_PROLOGUE + decode_src + SDOT_MAIN.replace(
            "SCALE_OFF_PLACEHOLDER", f"{scale_off}u")
        path = os.path.join(SHADERS, f"gemv_sdot_{tname}.comp")
        with open(path, "w") as f:
            f.write(src)
        count += 1
    for name, src in HAND_OPS.items():
        path = os.path.join(SHADERS, f"{name}.comp")
        with open(path, "w") as f:
            f.write(src)
        count += 1
    print(f"wrote {count} shaders to {SHADERS}")


if __name__ == "__main__":
    main()
