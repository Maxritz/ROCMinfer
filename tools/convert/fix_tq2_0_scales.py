#!/usr/bin/env python3
"""Repair TQ2_0 tensors whose per-tensor block scale was divided by weight_scale^2.

A known BitNet b1.58 2B-4T GGUF converter bug writes every nonzero TQ2_0 block of a
tensor with

    d_written = nonzero_fraction / weight_scale

instead of the tensor's actual scale ``weight_scale`` (the HF checkpoint stores
``weight_scale`` next to each packed ternary matrix).  Because the ternary codes
themselves are exact, the original per-tensor scale can be recovered from the file:

    weight_scale = nonzero_fraction / d_written

The repair only rewrites the 2-byte fp16 ``d`` field of each TQ2_0 block; codes and all
other tensors are untouched.  It refuses to touch a file unless every TQ2_0 tensor has
at most one distinct nonzero block scale and no reserved code 3, which is the signature
of the affected conversion.  The repair is NOT idempotent: running it again on an already
repaired file applies the inversion a second time, so keep the original buggy file as
the single input and run the tool once.

Usage:
    python fix_tq2_0_scales.py SRC [DST]     # write repaired copy to DST (default: SRC.fixed.gguf)
    python fix_tq2_0_scales.py SRC --in-place
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import sys

import numpy as np


_GGUF_SCALAR = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
}
_GGUF_TYPE_TQ2_0 = 35
_QK_TQ2_0 = 256
_BLOCK_BYTES = 66


def _parse_header(f) -> tuple[int, dict[str, tuple[int, tuple[int, ...], int]]]:
    magic = f.read(4)
    if magic != b"GGUF":
        raise ValueError("not a GGUF file")
    version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
    if version != 3:
        raise ValueError(f"unsupported GGUF version {version}")

    def read_str() -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    alignment = 32
    for _ in range(n_kv):
        key = read_str()
        vtype = struct.unpack("<I", f.read(4))[0]
        if key == "general.alignment" and vtype == 4:
            alignment = struct.unpack("<I", f.read(4))[0]
            continue
        if vtype == 8:
            read_str()
        elif vtype == 9:
            etype = struct.unpack("<I", f.read(4))[0]
            count = struct.unpack("<Q", f.read(8))[0]
            if etype == 8:
                for _ in range(count):
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, os.SEEK_CUR)
            else:
                if etype not in _GGUF_SCALAR:
                    raise ValueError(f"unsupported array element type {etype}")
                f.seek(count * _GGUF_SCALAR[etype], os.SEEK_CUR)
        elif vtype in _GGUF_SCALAR:
            f.seek(_GGUF_SCALAR[vtype], os.SEEK_CUR)
        else:
            raise ValueError(f"unsupported metadata value type {vtype}")

    tensors: dict[str, tuple[int, tuple[int, ...], int]] = {}
    for _ in range(n_tensors):
        name = read_str()
        ndim = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
        ttype, offset = struct.unpack("<IQ", f.read(12))
        tensors[name] = (ttype, dims, offset)

    data_offset = (f.tell() + alignment - 1) // alignment * alignment
    return data_offset, tensors


def repair(src: str, dst: str) -> list[tuple[str, float, float]]:
    with open(src, "rb") as f:
        data_offset, tensors = _parse_header(f)

    mm = np.memmap(src, dtype=np.uint8, mode="r")
    out = np.memmap(dst, dtype=np.uint8, mode="r+")

    fixed: list[tuple[str, float, float]] = []
    for name, (ttype, dims, offset) in tensors.items():
        if ttype != _GGUF_TYPE_TQ2_0:
            continue
        elems = int(np.prod(dims))
        if elems % _QK_TQ2_0 != 0:
            raise ValueError(f"{name}: element count {elems} is not a multiple of {_QK_TQ2_0}")
        nb = elems // _QK_TQ2_0
        start = data_offset + offset
        blocks = mm[start:start + nb * _BLOCK_BYTES].reshape(nb, _BLOCK_BYTES)
        d_old = blocks[:, 64:66].copy().view("<f2").reshape(-1).astype(np.float32)
        nonzero_d = np.unique(d_old[d_old != 0.0])
        if len(nonzero_d) > 1:
            raise ValueError(f"{name}: multiple nonzero block scales {nonzero_d[:4]}; not a buggy file")
        if len(nonzero_d) == 0:
            continue
        d_val = float(nonzero_d[0])

        nonzero_codes = 0
        code3 = 0
        for lane in range(4):
            codes = (blocks[:, :64] >> (2 * lane)) & 3
            nonzero_codes += int(((codes == 0) | (codes == 2)).sum())
            code3 += int((codes == 3).sum())
        if code3:
            raise ValueError(f"{name}: contains reserved TQ2_0 code 3")
        nzfrac = nonzero_codes / (nb * _QK_TQ2_0)
        new_d = np.float16(nzfrac / d_val)
        if not np.isfinite(new_d) or new_d <= 0:
            raise ValueError(f"{name}: invalid repaired scale {new_d}")

        patch = np.full(nb, new_d, dtype=np.float16)
        patch[d_old == 0.0] = 0.0
        raw16 = patch.view(np.uint8).reshape(nb, 2)
        out_blocks = out[start:start + nb * _BLOCK_BYTES].reshape(nb, _BLOCK_BYTES)
        out_blocks[:, 64:66] = raw16
        fixed.append((name, d_val, float(new_d)))

    out.flush()
    del out
    del mm
    return fixed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="buggy GGUF file")
    ap.add_argument("dst", nargs="?", help="repaired output (default: SRC.fixed.gguf)")
    ap.add_argument("--in-place", action="store_true", help="patch SRC in place")
    args = ap.parse_args()

    if args.in_place and args.dst:
        ap.error("--in-place and DST are mutually exclusive")
    dst = args.src if args.in_place else (args.dst or args.src + ".fixed.gguf")
    if dst != args.src:
        shutil.copyfile(args.src, dst)

    fixed = repair(args.src, dst)
    for name, old, new in fixed[:5]:
        print(f"  {name}: d {old:.6g} -> {new:.6g}")
    if len(fixed) > 5:
        print(f"  ... {len(fixed) - 5} more tensors")
    print(f"repaired {len(fixed)} TQ2_0 tensors -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
