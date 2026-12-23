# compare.py: print one markdown table from the JSON files written by bench_client.py --json
# Usage: python compare.py v1.json v2.json vllm.json
import json
import statistics
import sys

rows = []
for path in sys.argv[1:]:
    data = json.load(open(path))
    by_c = {}
    for r in data["runs"]:
        by_c.setdefault(r["concurrency"], []).append(r)
    for c, runs in by_c.items():
        med = lambda key: statistics.median(r[key] for r in runs if r.get(key) is not None) if any(
            r.get(key) is not None for r in runs) else None
        rows.append((data["name"], c, runs, med))

print("| server | mode | tokens/s (median of runs) | TTFT p50 | TTFT p99 | TPOT p50 | tokens (got/asked) | peak KV (active) | preemptions | peak GPU memory |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, c, runs, med in rows:
    kv = med("kv_peak_active_fraction")
    pre = med("preemptions")
    mem = med("gpu_mem_peak_mib")
    exact = all(r["tokens_exact"] for r in runs)
    tok = f"{runs[0]['tokens']}/{runs[0]['tokens_requested']}" + ("" if exact else " approx")
    print(f"| {name} | {'C=' + str(c) if c else 'arrival'} | {med('tokens_per_s')} | {med('ttft_p50_s')} s | "
          f"{med('ttft_p99_s')} s | {med('tpot_p50_ms'):.0f} ms | {tok} | "
          f"{'' if kv is None else f'{kv:.0%}'} | {'' if pre is None else int(pre)} | "
          f"{'' if mem is None else f'{int(mem)} MiB'} |")
