import json
from collections import defaultdict

for f in ["dd-dec-12700", "dd-dec-t1fast"]:
    cnt = defaultdict(int)
    lat = defaultdict(list)
    for line in open(f"artifacts/traces/{f}.jsonl", encoding="utf-8", errors="replace"):
        try:
            j = json.loads(line)
        except Exception:
            continue
        if j.get("kind") != "op":
            continue
        n = j.get("op")
        cnt[n] += 1
        if n in ("qwen35.moe_gate_up_silu", "qwen35.moe_down_scatter", "moe.reduce_routes",
                 "moe.quantize_x", "moe.quantize_gate"):
            lat[n].append(float(j.get("device_ms") or 0))
    print("==", f)
    for n in ("qwen35.moe_gate_up_silu", "qwen35.moe_down_scatter", "moe.reduce_routes",
              "moe.quantize_x", "moe.quantize_gate"):
        v = lat[n]
        if v:
            v.sort()
            print(f"  {n:34s} n={cnt[n]:6d} med={v[len(v)//2]:7.3f}ms p90={v[int(len(v)*0.9)]:7.3f}ms")
        else:
            print(f"  {n:34s} n={cnt[n]:6d}")
