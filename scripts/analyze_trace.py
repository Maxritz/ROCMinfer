#!/usr/bin/env python3
"""ROCmInfer Trace Analyzer — bottleneck finder.

Parses a rocminfer trace JSONL file (produced by --trace FILE) and reports:
  1. Top ops by device time (where the GPU spends its time)
  2. Idle breakdown (GPU idle gaps between kernels)
  3. Transfer overhead (H2D/D2H bytes and time)
  4. Per-op achieved bandwidth vs. FLOPS
  5. Host synchronization stalls
  6. The single biggest bottleneck

Usage:
  python3 analyze_trace.py <trace.jsonl> [--top N] [--json]

The trace is produced by running rocminfer_run with --trace FILE. Each line is a
JSON object with a "kind" field: "op", "kernel", "transfer", "sync", "span",
"floor", "summary", "metadata", "trap".

This script has no external dependencies (stdlib only).
"""

import json
import sys
import os
from collections import defaultdict


def parse_trace(path):
    """Yield (lineno, dict) for each JSON line in the trace."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                yield lineno, json.loads(line)
            except json.JSONDecodeError:
                continue


def fmt_bytes(n):
    if n is None:
        return "n/a"
    if n >= 1 << 30:
        return f"{n / (1 << 30):.2f} GiB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f} MiB"
    if n >= 1 << 10:
        return f"{n / (1 << 10):.1f} KiB"
    return f"{n} B"


def fmt_time(ms):
    if ms is None:
        return "n/a"
    if ms >= 1000:
        return f"{ms / 1000:.2f} s"
    if ms >= 1:
        return f"{ms:.2f} ms"
    return f"{ms * 1000:.1f} us"


def main():
    args = sys.argv[1:]
    top_n = 15
    json_out = False
    path = None
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--json":
            json_out = True
        elif a == "--top" and i + 1 < len(args):
            top_n = int(args[i + 1])
            i += 1  # skip the value
        elif not a.startswith("-"):
            path = a
        i += 1

    if not path:
        print("usage: analyze_trace.py <trace.jsonl> [--top N] [--json]", file=sys.stderr)
        return 2

    if not os.path.isfile(path):
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1

    # Collect records by kind.
    ops = []
    kernels = []
    transfers = []
    syncs = []
    spans = []
    summary = {}
    floor = {}
    traps = {}

    for _, rec in parse_trace(path):
        kind = rec.get("kind", "")
        if kind == "op":
            ops.append(rec)
        elif kind == "kernel":
            kernels.append(rec)
        elif kind == "transfer":
            transfers.append(rec)
        elif kind == "sync":
            syncs.append(rec)
        elif kind == "span":
            spans.append(rec)
        elif kind == "summary":
            summary = rec
        elif kind == "floor":
            floor = rec
        elif kind == "trap":
            traps[rec.get("trap", "")] = rec

    if not ops and not summary:
        print("error: no op or summary records found in trace", file=sys.stderr)
        return 1

    # --- Aggregate ops by name ---
    # Each op record has: op, route, device_ms, span_ms, idle_ms, host_ms,
    # weight_bytes, read_bytes, write_bytes, flops, launches, tokens
    op_agg = defaultdict(lambda: {
        "count": 0, "device_ms": 0, "span_ms": 0, "idle_ms": 0, "host_ms": 0,
        "weight_bytes": 0, "read_bytes": 0, "write_bytes": 0, "flops": 0,
        "launches": 0, "tokens": 0,
    })

    total_device_ms = 0
    total_span_ms = 0
    total_idle_ms = 0
    total_host_ms = 0
    total_weight_bytes = 0
    total_read_bytes = 0
    total_write_bytes = 0
    total_flops = 0
    total_launches = 0

    for o in ops:
        name = o.get("op", "?")
        route = o.get("route", "")
        key = f"{name} [{route}]" if route else name
        a = op_agg[key]
        a["count"] += 1
        dm = o.get("device_ms", 0) or 0
        sm = o.get("span_ms", 0) or 0
        im = o.get("idle_ms", 0) or 0
        hm = o.get("host_ms", 0) or 0
        a["device_ms"] += dm
        a["span_ms"] += sm
        a["idle_ms"] += im
        a["host_ms"] += hm
        a["weight_bytes"] += o.get("weight_bytes", 0) or 0
        a["read_bytes"] += o.get("read_bytes", 0) or 0
        a["write_bytes"] += o.get("write_bytes", 0) or 0
        a["flops"] += o.get("flops", 0) or 0
        a["launches"] += o.get("launches", 0) or 0
        a["tokens"] += o.get("tokens", 0) or 0

        total_device_ms += dm
        total_span_ms += sm
        total_idle_ms += im
        total_host_ms += hm
        total_weight_bytes += o.get("weight_bytes", 0) or 0
        total_read_bytes += o.get("read_bytes", 0) or 0
        total_write_bytes += o.get("write_bytes", 0) or 0
        total_flops += o.get("flops", 0) or 0
        total_launches += o.get("launches", 0) or 0

    # Sort ops by device_ms descending.
    ranked_ops = sorted(op_agg.items(), key=lambda x: x[1]["device_ms"], reverse=True)

    # --- Device timeline (first kernel start -> last kernel end) ---
    # Summing per-op spans overcounts overlapping ops and misses host-serialized gaps
    # between ops, which is where GPU idle time actually lives.
    valid_kernels = [k for k in kernels if k.get("start_us") is not None and
                      k.get("end_us") is not None and k.get("valid", True)]
    timeline_ms = 0.0
    timeline_idle_ms = 0.0
    max_gap_ms = 0.0
    gap_by_op = defaultdict(float)
    if valid_kernels:
        ordered = sorted(valid_kernels, key=lambda k: k["start_us"])
        t0 = ordered[0]["start_us"]
        t1 = max(k["end_us"] for k in ordered)
        timeline_ms = (t1 - t0) / 1000.0
        # Idle = time inside the timeline not covered by any kernel. Attribute each gap
        # to the op of the kernel that follows it (that op waited for host work).
        covered = 0.0
        cur_s = None
        cur_e = None
        for k in ordered:
            s, e = k["start_us"], k["end_us"]
            if cur_s is None:
                cur_s, cur_e = s, e
            elif s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                covered += cur_e - cur_s
                cur_s, cur_e = s, e
        if cur_s is not None:
            covered += cur_e - cur_s
        prev_e = None
        for k in ordered:
            if prev_e is not None and k["start_us"] > prev_e:
                gap_by_op[k.get("op", "?")] += (k["start_us"] - prev_e) / 1000.0
            prev_e = k["end_us"] if prev_e is None else max(prev_e, k["end_us"])
        timeline_idle_ms = max(0.0, timeline_ms - covered / 1000.0)
        if gap_by_op:
            max_gap_ms = max(gap_by_op.values())
    if "dependency" in traps and traps["dependency"].get("timeline_us"):
        timeline_ms = float(traps["dependency"]["timeline_us"]) / 1000.0
        timeline_idle_ms = float(traps["dependency"].get("idle_gap_us", 0)) / 1000.0
        max_gap_ms = float(traps["dependency"].get("max_gap_us", 0)) / 1000.0

    # --- Aggregate transfers ---
    transfer_agg = defaultdict(lambda: {"count": 0, "bytes": 0, "us": 0})
    for t in transfers:
        kind = t.get("transfer", "?")
        a = transfer_agg[kind]
        a["count"] += 1
        a["bytes"] += t.get("bytes", 0) or 0
        dur = t.get("duration_us", -1)
        if dur and dur > 0:
            a["us"] += dur

    # --- Aggregate spans (host-side work) ---
    span_agg = defaultdict(lambda: {"count": 0, "us": 0, "bytes": 0})
    for s in spans:
        name = s.get("name", "?")
        a = span_agg[name]
        a["count"] += 1
        a["us"] += s.get("host_us", 0) or 0
        a["bytes"] += s.get("bytes", 0) or 0
    ranked_spans = sorted(span_agg.items(), key=lambda x: x[1]["us"], reverse=True)

    # --- Sync stalls ---
    sync_count = len(syncs)
    sync_wait_us = sum(s.get("wait_us", 0) or 0 for s in syncs if s.get("wait_us", 0) and s["wait_us"] > 0)

    if json_out:
        # JSON output: one object per section.
        print(json.dumps({"section": "totals",
            "ops": len(ops), "kernels": len(kernels), "launches": total_launches,
            "device_ms": round(total_device_ms, 4),
            "timeline_ms": round(timeline_ms, 4),
            "timeline_idle_ms": round(timeline_idle_ms, 4),
            "span_ms": round(total_span_ms, 4),
            "idle_ms": round(total_idle_ms, 4), "host_ms": round(total_host_ms, 4),
            "weight_bytes": total_weight_bytes, "read_bytes": total_read_bytes,
            "write_bytes": total_write_bytes, "flops": total_flops,
            "sync_count": sync_count, "sync_wait_us": round(sync_wait_us, 2)}))
        for name, a in ranked_ops[:top_n]:
            bw_gbs = (a["read_bytes"] + a["write_bytes"]) / (a["device_ms"] * 1e6) if a["device_ms"] > 0 else 0
            tflops = a["flops"] / (a["device_ms"] * 1e9) if a["device_ms"] > 0 else 0
            print(json.dumps({"section": "op", "name": name,
                "count": a["count"], "device_ms": round(a["device_ms"], 4),
                "idle_ms": round(a["idle_ms"], 4), "bw_gbs": round(bw_gbs, 1),
                "tflops": round(tflops, 3), "weight_bytes": a["weight_bytes"],
                "launches": a["launches"], "pct_device": round(a["device_ms"] / total_device_ms * 100, 1) if total_device_ms > 0 else 0}))
        for name, a in ranked_spans[:top_n]:
            print(json.dumps({"section": "span", "name": name,
                "count": a["count"], "us": round(a["us"], 2),
                "bytes": a["bytes"]}))
        if summary:
            print(json.dumps({"section": "summary", **summary}))
        return 0

    # --- Human-readable report ---
    print(f"=== Trace Analysis: {path} ===")
    print()

    # Totals
    print("--- Totals ---")
    print(f"  Ops          : {len(ops)}")
    print(f"  Kernels      : {len(kernels)}")
    print(f"  Launches     : {total_launches}")
    print(f"  Device time  : {fmt_time(total_device_ms)}")
    print(f"  Device span  : {fmt_time(timeline_ms)}  (first kernel start -> last kernel end)")
    if timeline_ms > 0:
        print(f"  Idle (GPU)   : {fmt_time(timeline_idle_ms)}  "
              f"({timeline_idle_ms / timeline_ms * 100:.1f}% of device span)")
    if max_gap_ms > 0:
        print(f"  Max GPU gap  : {fmt_time(max_gap_ms)}")
    print(f"  Host time    : {fmt_time(total_host_ms)}")
    print(f"  Weight I/O   : {fmt_bytes(total_weight_bytes)}")
    print(f"  Read I/O     : {fmt_bytes(total_read_bytes)}")
    print(f"  Write I/O    : {fmt_bytes(total_write_bytes)}")
    print(f"  Total FLOPs  : {total_flops:.3e}")
    if total_device_ms > 0 and total_flops > 0:
        print(f"  Avg TFLOPS   : {total_flops / (total_device_ms * 1e9):.2f}")
    if total_device_ms > 0 and (total_read_bytes + total_write_bytes) > 0:
        print(f"  Avg bandwidth: {(total_read_bytes + total_write_bytes) / (total_device_ms * 1e6):.1f} GB/s")
    print()

    # Top ops by device time
    print(f"--- Top {min(top_n, len(ranked_ops))} Ops by Device Time ---")
    print(f"  {'op':<40} {'count':>6} {'device':>10} {'idle':>10} {'bw GB/s':>9} {'tflops':>8} {'%dev':>6}")
    for name, a in ranked_ops[:top_n]:
        bw = (a["read_bytes"] + a["write_bytes"]) / (a["device_ms"] * 1e6) if a["device_ms"] > 0 else 0
        tf = a["flops"] / (a["device_ms"] * 1e9) if a["device_ms"] > 0 else 0
        pct = a["device_ms"] / total_device_ms * 100 if total_device_ms > 0 else 0
        print(f"  {name:<40} {a['count']:>6} {fmt_time(a['device_ms']):>10} "
              f"{fmt_time(a['idle_ms']):>10} {bw:>9.1f} {tf:>8.3f} {pct:>5.1f}%")
    print()

    # Idle breakdown
    if gap_by_op:
        print("--- Idle Breakdown (GPU gaps between kernels, attributed to next op) ---")
        idle_ops = sorted(gap_by_op.items(), key=lambda x: x[1], reverse=True)
        for name, gap_ms in idle_ops[:5]:
            if gap_ms <= 0:
                continue
            pct = gap_ms / timeline_idle_ms * 100 if timeline_idle_ms > 0 else 0
            print(f"  {name:<40} idle={fmt_time(gap_ms)}  ({pct:.1f}% of total idle)")
        print()
    elif total_idle_ms > 0:
        print("--- Idle Breakdown (GPU gaps between kernels) ---")
        idle_ops = sorted(op_agg.items(), key=lambda x: x[1]["idle_ms"], reverse=True)
        for name, a in idle_ops[:5]:
            if a["idle_ms"] > 0:
                pct = a["idle_ms"] / total_idle_ms * 100 if total_idle_ms > 0 else 0
                print(f"  {name:<40} idle={fmt_time(a['idle_ms'])}  ({pct:.1f}% of total idle)")
        print()

    # Transfer overhead
    if transfer_agg:
        print("--- Transfer Overhead ---")
        for kind, a in sorted(transfer_agg.items(), key=lambda x: x[1]["bytes"], reverse=True):
            bw = a["bytes"] / (a["us"] * 1e3) if a["us"] > 0 else 0
            dur = fmt_time(a["us"] / 1000) if a["us"] > 0 else "n/a"
            print(f"  {kind:<8} ops={a['count']:>5}  bytes={fmt_bytes(a['bytes']):>12}  "
                  f"dur={dur:>10}  bw={bw:>8.1f} GB/s")
        print()

    # Host spans (where host time goes)
    if ranked_spans:
        print(f"--- Top {min(5, len(ranked_spans))} Host Spans ---")
        for name, a in ranked_spans[:5]:
            print(f"  {name:<35} count={a['count']:>5}  time={fmt_time(a['us'] / 1000):>10}  "
                  f"bytes={fmt_bytes(a['bytes'])}")
        print()

    # Sync stalls
    if sync_count > 0:
        print("--- Synchronization ---")
        print(f"  Sync count   : {sync_count}")
        print(f"  Measured wait: {fmt_time(sync_wait_us / 1000)}")
        print()

    # Floor
    if floor:
        print("--- Instrumentation Floor ---")
        print(f"  Host launch floor    : {floor.get('host_launch_us', 0):.1f} us")
        print(f"  Device slot floor    : {floor.get('device_slot_us', 0):.1f} us")
        print(f"  Median kernel gap    : {floor.get('median_gap_us', 0):.1f} us")
        print(f"  Instrumentation cost : {floor.get('instrumentation_host_delta_us', 0):.1f} us")
        print()

    # Summary
    if summary:
        print("--- Summary ---")
        for k in ("h2d_bytes", "d2h_bytes", "d2d_bytes", "h2d_ops", "d2h_ops", "d2d_ops"):
            if k in summary:
                print(f"  {k:<20} {summary[k]}")
        if "alloc_bytes_during_trace" in summary:
            print(f"  alloc bytes         {fmt_bytes(summary['alloc_bytes_during_trace'])}")
        if "trace_overflow" in summary and summary["trace_overflow"]:
            print("  *** TRACE OVERFLOW — some kernels were not recorded! ***")
        print()

    # Bottleneck verdict
    print("=== Bottleneck Verdict ===")
    if ranked_ops:
        top_op, top_a = ranked_ops[0]
        pct = top_a["device_ms"] / total_device_ms * 100 if total_device_ms > 0 else 0
        print(f"  Biggest device-time consumer: {top_op} ({pct:.1f}% of device time)")
        if timeline_ms > 0 and timeline_idle_ms > total_device_ms * 0.3:
            print(f"  GPU is IDLE {timeline_idle_ms / timeline_ms * 100:.0f}% of the device span "
                  "— look for host bottlenecks, sync stalls, or serialization.")
        elif total_host_ms > timeline_ms * 0.5:
            print("  Host work dominates — the GPU is starved. Reduce host-side work.")
        elif top_a["weight_bytes"] > 0 and top_a["device_ms"] > 0:
            bw = (top_a["read_bytes"] + top_a["write_bytes"]) / (top_a["device_ms"] * 1e6)
            print(f"  Top op bandwidth: {bw:.1f} GB/s — compare to device peak.")
        if transfer_agg:
            total_transfer_bytes = sum(a["bytes"] for a in transfer_agg.values())
            if total_transfer_bytes > total_weight_bytes * 0.1:
                print(f"  Transfer I/O ({fmt_bytes(total_transfer_bytes)}) is significant — "
                      "consider prefetching or larger tiles.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
