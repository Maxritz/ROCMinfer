#!/usr/bin/env python3
"""CPU simulation of the Vulkan 9070XT shader indexing logic.

No GPU is required: this mirrors, lane-for-lane / tile-for-tile, the
index arithmetic of the rewritten shaders in
scripts/gen_vk_shaders.py (gemm_*, gemv_* v2, attention v2, rope) and
compares against naive references on odd shapes.

What it validates:
  * GEMM tile staging (32x32 subtiles, lane->(m, nbase) map, K blocking)
    reproduces the naive matmul, including ragged edges.
  * GEMV v2 element-parallel partials reproduce the naive dot.
  * Attention v2 (shared Q, 32-position K/V tiles, online softmax)
    reproduces naive causal GQA attention - this is the regression test
    for the v1 V-accumulation bug (sacc[d] collected one position).
  * RoPE global-idx stride visits every element exactly once (v1 used
    stride NumWorkGroups instead of NumWorkGroups*64 and re-rotated).

Weights/activations enter already dequantized; quant block decode itself
is covered by the host ggml_host.h parity of the dequant shaders.
Exit code 0 = all checks pass.
"""
import math
import random
import sys

random.seed(9070)
FAIL = []


def check(name, got, want, tol=1e-4):
    err = max((abs(a - b) for a, b in zip(_flat(got), _flat(want))), default=0.0)
    ok = err <= tol * max(1.0, max((abs(v) for v in _flat(want)), default=1.0))
    print(f"{'ok  ' if ok else 'FAIL'} {name} (max err {err:.2e})")
    if not ok:
        FAIL.append(name)


def _flat(x):
    if isinstance(x, list):
        for v in x:
            yield from _flat(v)
    else:
        yield x


# ---------------------------------------------------------------- GEMM ---
def gemm_sim(W, X, rows, tokens, in_dim):
    """Mirror gemm_*.comp: BM=BN=BK=32, 128 lanes, lane -> m=lane>>2,
    nbase=(lane&3)*8, acc[8] over weight rows nbase..nbase+7."""
    Y = [[0.0] * rows for _ in range(tokens)]
    for gy in range((tokens + 31) // 32):
        for gx in range((rows + 31) // 32):
            t0, r0 = gy * 32, gx * 32
            acc = [[0.0] * 8 for _ in range(128)]
            for k0 in range(0, in_dim, 32):
                sA = [0.0] * 1024
                sW = [0.0] * (32 * 33)
                for lane in range(128):
                    for idx in range(lane, 1024, 128):
                        mm, kk = idx >> 5, idx & 31
                        tt, kc = t0 + mm, k0 + kk
                        sA[idx] = X[tt][kc] if (tt < tokens and kc < in_dim) else 0.0
                    for idx in range(lane, 1024, 128):
                        nn, kk = idx >> 5, idx & 31
                        rr, kc = r0 + nn, k0 + kk
                        sW[nn * 33 + kk] = W[rr][kc] if (rr < rows and kc < in_dim) else 0.0
                for lane in range(128):
                    m = lane >> 2
                    nbase = (lane & 3) * 8
                    for kk in range(32):
                        a = sA[m * 32 + kk]
                        for nn in range(8):
                            acc[lane][nn] += a * sW[(nbase + nn) * 33 + kk]
            for lane in range(128):
                m = lane >> 2
                nbase = (lane & 3) * 8
                tt = t0 + m
                if tt < tokens:
                    for nn in range(8):
                        rr = r0 + nbase + nn
                        if rr < rows:
                            Y[tt][rr] = acc[lane][nn]
    return Y


def gemv_sim(W, X, rows, tokens, in_dim):
    """Mirror gemv_* v2: 64 lanes stride elements within each K tile."""
    Y = [[0.0] * rows for _ in range(tokens)]
    for t in range(tokens):
        for r in range(rows):
            partial = [0.0] * 64
            for k0 in range(0, in_dim, 1024):
                tile = min(1024, in_dim - k0)
                sx = [X[t][k0 + i] for i in range(tile)]
                for lane in range(64):
                    for i in range(lane, tile, 64):
                        partial[lane] += W[r][k0 + i] * sx[i]
            Y[t][r] = sum(partial)
    return Y


def naive_matmul(W, X, rows, tokens, in_dim):
    return [[sum(W[r][k] * X[t][k] for k in range(in_dim)) for r in range(rows)]
            for t in range(tokens)]


# ------------------------------------------------------------ attention ---
def attention_sim(Q, K, V, tokens, heads, kv_heads, head_dim, pos0, window, tile_size=32):
    """Mirror attention.comp v2 tile-for-tile. Q:[tokens][heads][hd],
    K/V:[ctx][kv_heads][hd] but here passed already sliced per (t,h):
    we emulate with full arrays Q[t][h], Kcache[pos][kv_h], Vcache[...]."""
    ctx = len(K)
    out = [[[0.0] * head_dim for _ in range(heads)] for _ in range(tokens)]
    inv = 1.0 / math.sqrt(head_dim)
    group = heads // kv_heads
    for t in range(tokens):
        for h in range(heads):
            kv_h = h // group
            max_pos = pos0 + t
            min_pos = max(0, max_pos + 1 - window) if window > 0 else 0
            q = Q[t][h]
            sq = list(q)
            sacc = [0.0] * head_dim
            m_run, s_run = -1e30, 0.0
            tile = min_pos
            while tile <= max_pos:
                # K tile
                skv = [[0.0] * head_dim for _ in range(tile_size)]
                for pp in range(tile_size):
                    if tile + pp <= max_pos:
                        skv[pp] = list(K[tile + pp][kv_h])
                weights = []
                for pp in range(tile_size):
                    if tile + pp <= max_pos:
                        s = sum(sq[d] * skv[pp][d] for d in range(head_dim)) * inv
                    else:
                        s = -1e30
                    weights.append(s)
                m_new = max(m_run, max(weights))
                rescale = math.exp(m_run - m_new) if m_new > -1e29 else 1.0
                weights = [math.exp(s - m_new) if tile + pp <= max_pos else 0.0
                           for pp, s in enumerate(weights)]
                # V tile overwrites skv storage
                for pp in range(tile_size):
                    if tile + pp <= max_pos:
                        skv[pp] = list(V[tile + pp][kv_h])
                    else:
                        skv[pp] = [0.0] * head_dim
                for d in range(head_dim):
                    sacc[d] = sacc[d] * rescale + sum(weights[pp] * skv[pp][d]
                                                      for pp in range(tile_size))
                s_run = s_run * rescale + sum(weights)
                m_run = m_new
                tile += tile_size
            inv_sum = 1.0 / s_run if s_run > 0 else 0.0
            out[t][h] = [v * inv_sum for v in sacc]
    return out


def attention_naive(Q, K, V, tokens, heads, kv_heads, head_dim, pos0, window):
    ctx = len(K)
    out = [[[0.0] * head_dim for _ in range(heads)] for _ in range(tokens)]
    group = heads // kv_heads
    for t in range(tokens):
        for h in range(heads):
            kv_h = h // group
            max_pos = pos0 + t
            min_pos = max(0, max_pos + 1 - window) if window > 0 else 0
            scores = []
            for p in range(min_pos, max_pos + 1):
                s = sum(Q[t][h][d] * K[p][kv_h][d] for d in range(head_dim))
                scores.append(s / math.sqrt(head_dim))
            mx = max(scores)
            ws = [math.exp(s - mx) for s in scores]
            tot = sum(ws)
            for d in range(head_dim):
                out[t][h][d] = sum(ws[i] * V[min_pos + i][kv_h][d]
                                   for i in range(len(ws))) / tot
    return out


def attention_v1_buggy(Q, K, V, tokens, heads, kv_heads, head_dim, pos0, window):
    """Reproduce the v1 accumulation (per-lane d subset gets only its own
    lane's position contribution per 64-tile) to prove the sim can tell
    the difference: this must NOT match the naive reference on tile>1."""
    # Equivalent formulation: within each 64-position tile, sacc[d] only
    # receives w_{tile + (d%64)} * V[tile + (d%64)][d] per tile.
    out = [[[0.0] * head_dim for _ in range(heads)] for _ in range(tokens)]
    group = heads // kv_heads
    inv = 1.0 / math.sqrt(head_dim)
    for t in range(tokens):
        for h in range(heads):
            kv_h = h // group
            max_pos = pos0 + t
            min_pos = max(0, max_pos + 1 - window) if window > 0 else 0
            sacc = [0.0] * head_dim
            m_run, s_run = -1e30, 0.0
            scores_all = {}
            for p in range(min_pos, max_pos + 1):
                scores_all[p] = sum(Q[t][h][d] * K[p][kv_h][d]
                                    for d in range(head_dim)) * inv
            tile = min_pos
            while tile <= max_pos:
                tile_scores = [scores_all.get(tile + l, -1e30) for l in range(64)]
                m_new = max(m_run, max(tile_scores))
                rescale = math.exp(m_run - m_new)
                ws = [math.exp(s - m_new) if tile + l <= max_pos else 0.0
                      for l, s in enumerate(tile_scores)]
                for d in range(head_dim):
                    lane = d % 64
                    contrib = ws[lane] * V[tile + lane][kv_h][d] if tile + lane <= max_pos else 0.0
                    sacc[d] = sacc[d] * rescale + contrib
                s_run = s_run * rescale + sum(ws)
                m_run = m_new
                tile += 64
            inv_sum = 1.0 / s_run if s_run > 0 else 0.0
            out[t][h] = [v * inv_sum for v in sacc]
    return out


def main():
    # GEMM vs naive, odd + edge shapes
    for (rows, tokens, in_dim) in [(37, 41, 96), (32, 32, 32), (65, 3, 128), (128, 64, 256)]:
        W = [[random.uniform(-1, 1) for _ in range(in_dim)] for _ in range(rows)]
        X = [[random.uniform(-1, 1) for _ in range(in_dim)] for _ in range(tokens)]
        check(f"gemm rows={rows} tok={tokens} k={in_dim}",
              gemm_sim(W, X, rows, tokens, in_dim), naive_matmul(W, X, rows, tokens, in_dim))
        check(f"gemv rows={rows} tok={tokens} k={in_dim}",
              gemv_sim(W, X, rows, tokens, in_dim), naive_matmul(W, X, rows, tokens, in_dim))

    # Attention vs naive across geometries incl. non-power-of-two head_dim
    for (tokens, heads, kv_heads, hd, pos0, window) in [
            (1, 8, 2, 64, 0, 0), (5, 8, 2, 64, 3, 0), (4, 12, 4, 96, 0, 0),
            (3, 4, 1, 128, 40, 16), (2, 6, 6, 32, 100, 0), (7, 8, 8, 80, 5, 24)]:
        ctx = pos0 + tokens
        Q = [[[random.uniform(-1, 1) for _ in range(hd)] for _ in range(heads)]
             for _ in range(tokens)]
        K = [[[random.uniform(-1, 1) for _ in range(hd)] for _ in range(kv_heads)]
             for _ in range(ctx)]
        V = [[[random.uniform(-1, 1) for _ in range(hd)] for _ in range(kv_heads)]
             for _ in range(ctx)]
        got = attention_sim(Q, K, V, tokens, heads, kv_heads, hd, pos0, window)
        want = attention_naive(Q, K, V, tokens, heads, kv_heads, hd, pos0, window)
        check(f"attn tok={tokens} h={heads} kv={kv_heads} hd={hd} pos0={pos0} win={window}",
              got, want)
        if ctx - pos0 > 2 or pos0 > 2:
            buggy = attention_v1_buggy(Q, K, V, tokens, heads, kv_heads, hd, pos0, window)
            err = max(abs(a - b) for a, b in zip(_flat(buggy), _flat(want)))
            status = "ok  " if err > 1e-3 else "FAIL"
            print(f"{status} v1-bug would be caught (err {err:.2e} > tol)")
            if err <= 1e-3:
                FAIL.append("v1-bug-undetectable")

    # attention256 shader (head_dim 129..256, 16-position tiles)
    for (tokens, heads, kv_heads, hd, pos0, window) in [
            (1, 8, 2, 256, 0, 0), (3, 8, 2, 256, 40, 0), (2, 4, 1, 192, 17, 0)]:
        ctx = pos0 + tokens
        Q = [[[random.uniform(-1, 1) for _ in range(hd)] for _ in range(heads)]
             for _ in range(tokens)]
        K = [[[random.uniform(-1, 1) for _ in range(hd)] for _ in range(kv_heads)]
             for _ in range(ctx)]
        V = [[[random.uniform(-1, 1) for _ in range(hd)] for _ in range(kv_heads)]
             for _ in range(ctx)]
        got = attention_sim(Q, K, V, tokens, heads, kv_heads, hd, pos0, window, tile_size=16)
        want = attention_naive(Q, K, V, tokens, heads, kv_heads, hd, pos0, window)
        check(f"attn256 tok={tokens} h={heads} kv={kv_heads} hd={hd} pos0={pos0}", got, want)

    # RoPE coverage: v2 stride visits each element exactly once
    for (num_wg, total) in [(1, 1000), (16, 5000), (1024, 123457)]:
        hits = [0] * total
        for wg in range(num_wg):
            for lane in range(64):
                idx = wg * 64 + lane
                while idx < total:
                    hits[idx] += 1
                    idx += num_wg * 64
        ok = all(h == 1 for h in hits)
        print(f"{'ok  ' if ok else 'FAIL'} rope coverage wg={num_wg} total={total}")
        if not ok:
            FAIL.append("rope-coverage")

    # ---- Bonsai/ternary pack-decode round-trips: mirror of the GLSL
    # dequant_elem templates vs the gguf-py packers (rescaled base-3). ----
    POW3 = [1, 3, 9, 27, 81]

    def trit_digit(b, pos):
        return (((b * POW3[pos]) & 0xFF) * 3) >> 8

    def rescale(P):
        return (P * 256 + 242) // 243

    def trit_pack(codes, stages, bb):
        blk = bytearray(bb)
        for (estart, bstart, gsize, wdesc) in stages:
            for m in range(gsize):
                P = sum(codes[estart + pi * gsize + m] * w for pi, w in enumerate(wdesc))
                blk[bstart + m] = rescale(P)
        return bytes(blk)

    def ptq1_map(j):
        if j < 80:
            return j % 16, j // 16
        if j < 120:
            jj = j - 80
            return 16 + jj % 8, jj // 8
        jj = j - 120
        return 24 + jj % 2, jj // 2

    def tq1_map(j):
        if j < 160:
            return j % 32, j // 32
        if j < 240:
            jj = j - 160
            return 32 + jj % 16, jj // 16
        jj = j - 240
        return 48 + jj % 4, jj // 4

    for trial in range(3):
        codes = [random.randrange(3) for _ in range(128)]
        blk = trit_pack(codes, [(0, 0, 16, [81, 27, 9, 3, 1]), (80, 16, 8, [81, 27, 9, 3, 1]),
                                (120, 24, 2, [81, 27, 9, 3])], 28)
        got = [trit_digit(blk[b], p) - 1 for (b, p) in (ptq1_map(j) for j in range(128))]
        ok = got == [c - 1 for c in codes]
        print(f"{'ok  ' if ok else 'FAIL'} ptq1_0 pack/decode trial {trial}")
        if not ok:
            FAIL.append("ptq1_0")
        codes = [random.randrange(3) for _ in range(256)]
        blk = trit_pack(codes, [(0, 0, 32, [81, 27, 9, 3, 1]), (160, 32, 16, [81, 27, 9, 3, 1]),
                                (240, 48, 4, [81, 27, 9, 3])], 54)
        got = [trit_digit(blk[b], p) - 1 for (b, p) in (tq1_map(j) for j in range(256))]
        ok = got == [c - 1 for c in codes]
        print(f"{'ok  ' if ok else 'FAIL'} tq1_0 pack/decode trial {trial}")
        if not ok:
            FAIL.append("tq1_0")

    for (nm, n) in [("q1_0", 128), ("pq1_0", 64)]:
        bits = [random.randrange(2) for _ in range(n)]
        blk = bytearray(2 + n // 8)
        for e, b in enumerate(bits):
            blk[2 + e // 8] |= b << (e % 8)
        got = [1 if (blk[2 + e // 8] >> (e % 8)) & 1 else -1 for e in range(n)]
        ok = got == [1 if b else -1 for b in bits]
        print(f"{'ok  ' if ok else 'FAIL'} {nm} sign-bit mirror")
        if not ok:
            FAIL.append(nm)
    for (nm, n) in [("q2_0", 64), ("pq2_0", 128)]:
        codes = [random.randrange(4) for _ in range(n)]
        blk = bytearray(2 + n // 4)
        for e, c in enumerate(codes):
            blk[2 + e // 4] |= c << (2 * (e % 4))
        got = [((blk[2 + e // 4] >> (2 * (e % 4))) & 3) - 1 for e in range(n)]
        ok = got == [c - 1 for c in codes]
        print(f"{'ok  ' if ok else 'FAIL'} {nm} 2-bit mirror")
        if not ok:
            FAIL.append(nm)
    codes = [random.randrange(3) for _ in range(256)]
    blk = bytearray(66)
    for e, c in enumerate(codes):
        blk[(e // 128) * 32 + e % 32] |= c << (2 * ((e % 128) // 32))
    got = [((blk[(e // 128) * 32 + e % 32] >> (2 * ((e % 128) // 32))) & 3) - 1 for e in range(256)]
    ok = got == [c - 1 for c in codes]
    print(f"{'ok  ' if ok else 'FAIL'} tq2_0 interleave mirror")
    if not ok:
        FAIL.append("tq2_0")

    # ---- SDOT numeric check: act_q8 quantize + int dot vs float dot.
    # Per 32-block the activation rounding error is <= sa/2, so
    # |err| <= sum_blocks |ws| * (sa/2) * sum|w_code| must hold. ----
    for (nm, be, wfn) in [("q8_0", 32, lambda r: r.randint(-127, 127)),
                          ("pq2_0", 128, lambda r: r.randrange(4) - 1),
                          ("ptq1_0", 128, lambda r: r.randrange(3) - 1)]:
        r = random.Random(4242)
        in_dim, rows = 512, 8
        nb = in_dim // be
        wscale = [abs(r.gauss(0, 0.02)) + 0.001 for _ in range(nb)]
        x = [r.gauss(0, 1.0) for _ in range(in_dim)]
        qx, sa = [], []
        for b0 in range(0, in_dim, 32):
            seg = x[b0:b0 + 32]
            amax = max(abs(v) for v in seg)
            s = amax / 127.0 if amax > 0 else 1.0
            sa.append(s)
            qx += [max(-127, min(127, round(v / s))) for v in seg]
        worst_ratio = 0.0
        for _ in range(rows):
            w = [wfn(r) for _ in range(in_dim)]
            acc_f = sum(wscale[e // be] * w[e] * x[e] for e in range(in_dim))
            acc_i = 0.0
            bound = 0.0
            for b0 in range(0, in_dim, 32):
                ws = wscale[b0 // be]
                acc_i += ws * sa[b0 // 32] * sum(w[e] * qx[e] for e in range(b0, b0 + 32))
                bound += abs(ws) * (sa[b0 // 32] / 2.0) * sum(abs(w[e]) for e in range(b0, b0 + 32))
            err = abs(acc_f - acc_i)
            ok = err <= bound * 1.0001 and err <= 0.05 * max(1.0, abs(acc_f))
            worst_ratio = max(worst_ratio, err / bound if bound > 0 else 0.0)
            if not ok:
                FAIL.append(f"sdot-{nm}")
                break
        else:
            ok = True
        print(f"{'ok  ' if ok else 'FAIL'} sdot {nm} within act-quant bound "
              f"(worst err/bound {worst_ratio:.2f})")

    # ---- Hadamard host mirror (q35d Vulkan path) vs recursive Sylvester ----
    def fwht_recursive(seg):
        n = len(seg)
        if n == 1:
            return list(seg)
        a = fwht_recursive(seg[:n // 2])
        b = fwht_recursive(seg[n // 2:])
        return [x + y for x, y in zip(a, b)] + [x - y for x, y in zip(a, b)]

    def hadamard_host_sim(x, signs, width, block, inverse):
        x = list(x)
        inv = 1.0 / math.sqrt(block)
        for base in range(0, width, block):
            seg = x[base:base + block]
            sg = signs[base:base + block]
            if not inverse:
                seg = [seg[i] * sg[i] for i in range(block)]
            seg = fwht_recursive(seg)
            seg = [v * inv for v in seg]
            if inverse:
                seg = [seg[i] * sg[i] for i in range(block)]
            x[base:base + block] = seg
        return x

    def hadamard_iter_sim(x, signs, width, block, inverse):
        # transliteration of q35d_hadamard_host (iterative len-loop)
        x = list(x)
        inv = 1.0 / math.sqrt(block)
        for base in range(0, width, block):
            if not inverse:
                for i in range(block):
                    x[base + i] *= signs[base + i]
            length = 1
            while length < block:
                for i in range(0, block, 2 * length):
                    for j in range(length):
                        a = x[base + i + j]
                        b = x[base + i + j + length]
                        x[base + i + j] = a + b
                        x[base + i + j + length] = a - b
                length <<= 1
            for i in range(block):
                x[base + i] *= inv
            if inverse:
                for i in range(block):
                    x[base + i] *= signs[base + i]
        return x

    for block in (512, 1024):
        width = block * 2
        x = [random.gauss(0, 1) for _ in range(width)]
        sg = [random.choice([-1.0, 1.0]) for _ in range(width)]
        for inverse in (False, True):
            check(f"hadamard{block}-{'inv' if inverse else 'fwd'} iter-vs-recursive",
                  hadamard_iter_sim(x, sg, width, block, inverse),
                  hadamard_host_sim(x, sg, width, block, inverse), tol=1e-5)
        check(f"hadamard{block} roundtrip",
              hadamard_iter_sim(hadamard_iter_sim(x, sg, width, block, False), sg, width,
                                block, True), x, tol=1e-5)

    # ---- GDN host mirror: serial gated delta rule vs chunkwise WY algebra --
    def _sigmoid(v):
        return 1.0 / (1.0 + math.exp(-v))

    def _softplus(v):
        return max(v, 0.0) + math.log1p(math.exp(-abs(v)))

    def gdn_serial(qs, ks, vs_, betas, decays, S0, hd):
        S = [row[:] for row in S0]
        outs = []
        for t in range(len(qs)):
            for k in range(hd):
                for v in range(hd):
                    S[k][v] *= decays[t]
            pred = [sum(ks[t][k] * S[k][v] for k in range(hd)) for v in range(hd)]
            delta = [vs_[t][v] - pred[v] for v in range(hd)]
            for k in range(hd):
                for v in range(hd):
                    S[k][v] += betas[t] * ks[t][k] * delta[v]
            outs.append([sum(qs[t][k] * S[k][v] for k in range(hd)) for v in range(hd)])
        return outs, S

    def gdn_chunkwise(qs, ks, vs_, betas, decays, S0, hd):
        C = len(qs)
        G = []
        g = 1.0
        for t in range(C):
            g *= decays[t]
            G.append(g)

        def kk(i, j):
            return sum(ks[i][k] * ks[j][k] for k in range(hd))

        Au = [[0.0] * C for _ in range(C)]
        Aw = [[0.0] * C for _ in range(C)]
        for i in range(C):
            for j in range(i):
                Aw[i][j] = betas[i] * kk(i, j)
                Au[i][j] = betas[i] * (G[i] / G[j]) * kk(i, j)

        def solve_lower(A, B):
            n = len(A)
            m = len(B[0])
            X = [[0.0] * m for _ in range(n)]
            for i in range(n):
                for j in range(m):
                    X[i][j] = (B[i][j] - sum(A[i][k] * X[k][j] for k in range(i))) / A[i][i]
            return X

        IAu = [[(1.0 if i == j else 0.0) + Au[i][j] for j in range(C)] for i in range(C)]
        IAw = [[(1.0 if i == j else 0.0) + Aw[i][j] for j in range(C)] for i in range(C)]
        diagb = [[betas[i] if i == j else 0.0 for j in range(C)] for i in range(C)]
        Tu = solve_lower(IAu, diagb)
        Tw = solve_lower(IAw, diagb)
        U = [[sum(Tu[i][j] * vs_[j][v] for j in range(C)) for v in range(hd)] for i in range(C)]
        W = [[sum(Tw[i][j] * ks[j][k] for j in range(C)) for k in range(hd)] for i in range(C)]
        P = []
        for t in range(C):
            ws0 = [sum(W[t][k] * S0[k][v] for k in range(hd)) for v in range(hd)]
            P.append([U[t][v] / G[t] - ws0[v] for v in range(hd)])
        S1 = [[G[-1] * (S0[k][v] + sum(ks[t][k] * P[t][v] for t in range(C)))
               for v in range(hd)] for k in range(hd)]
        O = []
        for t in range(C):
            acc = [sum(qs[t][k] * S0[k][v] for k in range(hd)) for v in range(hd)]
            for j in range(t + 1):
                c = sum(qs[t][k] * ks[j][k] for k in range(hd))
                for v in range(hd):
                    acc[v] += c * P[j][v]
            O.append([G[t] * acc[v] for v in range(hd)])
        return O, S1

    # hd=128 to also exercise the kernel state-layout index map round-trip
    hd = 128
    C = 8
    qs = [[random.gauss(0, 0.3) for _ in range(hd)] for _ in range(C)]
    ks = [[random.gauss(0, 0.3) for _ in range(hd)] for _ in range(C)]
    vs_ = [[random.gauss(0, 0.5) for _ in range(hd)] for _ in range(C)]
    betas = [_sigmoid(random.gauss(0, 1)) for _ in range(C)]
    decays = [math.exp(-0.3 * _softplus(random.gauss(0, 0.4))) for _ in range(C)]
    S0 = [[random.gauss(0, 0.02) for _ in range(hd)] for _ in range(hd)]
    o1, s1 = gdn_serial(qs, ks, vs_, betas, decays, S0, hd)
    o2, s2 = gdn_chunkwise(qs, ks, vs_, betas, decays, S0, hd)
    check("gdn serial-vs-chunkwise out", o1, o2, tol=1e-9)
    check("gdn serial-vs-chunkwise state", s1, s2, tol=1e-9)
    # kernel state-layout offset (k,v) -> (k&31)*512 + 4v + (k>>5) is a bijection
    offsets = set()
    for k in range(hd):
        for v in range(hd):
            offsets.add((k & 31) * 512 + 4 * v + (k >> 5))
    ok = len(offsets) == hd * hd and max(offsets) == hd * hd - 1
    print(f"{'ok  ' if ok else 'FAIL'} gdn state-layout bijection")
    if not ok:
        FAIL.append("gdn-layout")

    print(f"\n{'ALL OK' if not FAIL else 'FAILURES: ' + ', '.join(FAIL)}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
