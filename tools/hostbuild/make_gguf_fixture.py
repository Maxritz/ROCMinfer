#!/usr/bin/env python3
"""Generate a synthetic GGUF v3 fixture for host-side tests.

Produces a minimal, fully valid GGUF with:
  * a gpt2-style byte-level BPE tokenizer (all 256 byte symbols + a few merges
    + one control token) so tokenizer round-trip tests run byte-exactly, and
  * one small F32 tensor so artifact/header consistency checks have payload.

Used by test_gguf / test_tokenizer / test_tokenizer_fast_path via
ROCMINFER_TEST_GGUF or argv[1]. This is a test fixture, not a model.
"""
import array as _array
import pathlib
import struct
import sys


def build_byte_encoder():
    """Mirror src/text/tokenizer.cpp build_byte_level_encoder(): visible bytes
    map to themselves; non-visible bytes map to 256+n in byte order."""
    enc = {}
    n = 0
    for b in range(256):
        visible = (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255)
        if visible:
            enc[b] = chr(b)
        else:
            enc[b] = chr(256 + n)
            n += 1
    return enc


BYTE_ENCODER = build_byte_encoder()


def spell(bs: bytes) -> str:
    return "".join(BYTE_ENCODER[b] for b in bs)


def main():
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/fixtures/synthetic_gpt2.gguf")
    out.parent.mkdir(parents=True, exist_ok=True)

    tokens = []           # list of (str, type)
    for b in range(256):
        tokens.append((spell(bytes([b])), 1))       # NORMAL byte-level base
    merges = []
    def add_merge(a: bytes, b_: bytes):
        pa, pb = spell(a), spell(b_)
        merges.append(f"{pa} {pb}")
        tokens.append((pa + pb, 1))
    add_merge(b"t", b"h")     # th
    add_merge(b"th", b"e")    # the
    add_merge(b"h", b"e")     # he
    eos_id = len(tokens)
    tokens.append(("<|endoftext|>", 3))             # CONTROL

    T_U32, T_I32, T_BOOL, T_STR, T_ARR = 4, 5, 7, 8, 9
    A_I32, A_STR = 5, 8
    ALIGN = 32

    kv = bytearray()
    def s(x: str):
        raw = x.encode("utf-8")
        kv.extend(struct.pack("<Q", len(raw)))
        kv.extend(raw)
    def pod(fmt, v):
        kv.extend(struct.pack(fmt, v))
    kv_str = lambda key, val: (s(key), pod("<I", T_STR), s(val))
    kv_u32 = lambda key, val: (s(key), pod("<I", T_U32), pod("<I", val))
    kv_bool = lambda key, val: (s(key), pod("<I", T_BOOL), pod("<B", 1 if val else 0))
    def kv_str_array(key, vals):
        s(key); pod("<I", T_ARR); pod("<I", A_STR); pod("<Q", len(vals))
        for v in vals: s(v)
    def kv_i32_array(key, vals):
        s(key); pod("<I", T_ARR); pod("<I", A_I32); pod("<Q", len(vals))
        for v in vals: pod("<i", v)

    kv_str("general.architecture", "llama")
    kv_str("general.name", "synthetic-roundtrip-fixture")
    kv_str("tokenizer.ggml.model", "gpt2")
    kv_str("tokenizer.ggml.pre", "default")
    kv_str_array("tokenizer.ggml.tokens", [t for t, _ in tokens])
    kv_i32_array("tokenizer.ggml.token_type", [ty for _, ty in tokens])
    kv_str_array("tokenizer.ggml.merges", merges)
    kv_u32("tokenizer.ggml.eos_token_id", eos_id)
    kv_bool("tokenizer.ggml.add_bos_token", False)
    kv_bool("tokenizer.ggml.add_space_prefix", False)
    kv_count = 10

    TENSOR_DIMS = [64, 4]
    TENSOR_TYPE = 0  # F32

    header = bytearray()
    header.extend(b"GGUF")
    header.extend(struct.pack("<I", 3))       # version
    header.extend(struct.pack("<Q", 1))       # tensor count
    header.extend(struct.pack("<Q", kv_count))
    header.extend(kv)
    # tensor info: name, ndim, dims, type, offset (relative to data start)
    s = None
    def s2(x: str):
        raw = x.encode("utf-8")
        header.extend(struct.pack("<Q", len(raw)))
        header.extend(raw)
    s2("token_embd.weight")
    header.extend(struct.pack("<I", len(TENSOR_DIMS)))
    for d in TENSOR_DIMS:
        header.extend(struct.pack("<Q", d))
    header.extend(struct.pack("<I", TENSOR_TYPE))
    header.extend(struct.pack("<Q", 0))       # offset 0, aligned by construction
    while len(header) % ALIGN != 0:
        header.append(0)

    data = _array.array("f", [(i % 7) * 0.25 - 0.75 for i in range(256)])
    with open(out, "wb") as f:
        f.write(header)
        f.write(data.tobytes())
    print(f"wrote {out} ({out.stat().st_size} bytes, {kv_count} kvs, {len(tokens)} tokens)")


if __name__ == "__main__":
    main()
