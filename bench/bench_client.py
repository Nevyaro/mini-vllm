# bench_client.py: benchmark ANY OpenAI-compatible server (mini-vLLM or vLLM) in two modes.
#
#   arrival     the original test: 32 requests arriving over a 20 s window (latency under light load).
#   saturation  all requests are ready at t=0 and at most C are in flight at once. The server is never
#               waiting for a request to arrive, so tokens/sec is the real maximum under that load.
#
# Token counts are EXACT: they come from the server's `usage` field (the number of generated token ids),
# not from counting streamed pieces of text. If a server does not send usage, the run is marked "approx".
#
# Usage:
#   python bench_client.py --url http://127.0.0.1:8000 --model mini-vllm --name v2 --ignore-eos \
#       --mode saturation --concurrency 8 16 32 --json v2.json
#   python bench_client.py --url http://127.0.0.1:8001 --model Qwen/Qwen2.5-1.5B-Instruct --name vllm \
#       --ignore-eos --mode saturation --concurrency 8 16 32 --json vllm.json
#   python bench_client.py --mode arrival ...            (the old 32-requests-over-20-seconds test)
# Use --ignore-eos on BOTH servers so every answer has exactly the requested length (same token count).
import argparse
import json
import queue
import random
import re
import statistics
import subprocess
import threading
import time

import numpy as np
import requests


def make_workload(n=32, window=20.0):
    """The same users as Step 5: (prompt, tokens wanted, arrival time in seconds)."""
    rng = random.Random(0)
    topics = ["computers", "the sky", "India", "studying", "cricket", "money", "trees", "space"]
    work = []
    for _ in range(n):
        prompt = "Tell me about " + rng.choice(topics) + ". " + "Use simple words. " * rng.randint(0, 20)
        work.append((prompt, rng.randint(16, 128), rng.uniform(0, window)))
    return sorted(work, key=lambda w: w[2])


def make_prompts(kind, n):
    """short: the original prompts. long: about 1,000 tokens. shared: a long common opening."""
    work = make_workload(n, 0.0)
    if kind == "long":
        return [("Use simple words. " * 250 + p, m, a) for p, m, a in work]
    if kind == "shared":
        opening = "You are a patient teacher. " * 80
        return [(opening + p, m, a) for p, m, a in work]
    return work


def stream_one(url, model, prompt, max_tokens, ignore_eos):
    """Send one streaming request. Returns (send_time, token_times, exact_tokens or None)."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "stream": True, "temperature": 0,
            "stream_options": {"include_usage": True}}
    if ignore_eos:
        body["ignore_eos"] = True
    sent = time.perf_counter()
    times, exact = [], None
    with requests.post(url + "/v1/chat/completions", json=body, stream=True, timeout=900) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith(b"data: "):
                continue
            if line[6:] == b"[DONE]":
                break
            event = json.loads(line[6:])
            if event.get("usage"):
                exact = event["usage"]["completion_tokens"]
            choices = event.get("choices") or []
            if choices and choices[0]["delta"].get("content"):
                times.append(time.perf_counter())  # one piece of text, used only for timing
    return sent, times, exact


# ---------- memory sampling while a run is going ----------

def gpu_used_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.split()
        return int(out[0])
    except Exception:
        return None


def read_metrics(url):
    """Parse /metrics from mini-vLLM ('name value') or vLLM (Prometheus). Returns {name: value}."""
    try:
        text = requests.get(url + "/metrics", timeout=2).text
    except requests.RequestException:
        return {}
    found = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|nan|inf)$", line)
        if m:
            found[m.group(1)] = float(m.group(3))
    return found


class Sampler(threading.Thread):
    """Every 0.25 s: note GPU memory (nvidia-smi) and the server's own KV-cache numbers."""
    def __init__(self, url):
        super().__init__(daemon=True)
        self.url, self.stop_flag = url, threading.Event()
        self.base_mib = gpu_used_mib()
        self.peak_mib = self.base_mib
        self.peak_kv_fraction = None       # vLLM only (mini-vLLM reports exact peaks itself)
        self.preempt_first = self.preempt_last = None

    def run(self):
        while not self.stop_flag.is_set():
            mib = gpu_used_mib()
            if mib is not None:
                self.peak_mib = max(self.peak_mib or 0, mib)
            m = read_metrics(self.url)
            for key in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"):
                if key in m:
                    self.peak_kv_fraction = max(self.peak_kv_fraction or 0.0, m[key])
            for key in ("vllm:num_preemptions_total", "vllm:num_preemptions"):
                if key in m:
                    if self.preempt_first is None:
                        self.preempt_first = m[key]
                    self.preempt_last = m[key]
            self.stop_flag.wait(0.25)

    def finish(self):
        self.stop_flag.set()
        self.join(timeout=3)


# ---------- the two modes ----------

def run_arrival(url, model, ignore_eos, n=32, window=20.0):
    work = make_workload(n, window)
    out = [None] * len(work)
    start = time.perf_counter()

    def user(i, prompt, max_tokens, arrives):
        time.sleep(max(0.0, arrives - (time.perf_counter() - start)))
        out[i] = stream_one(url, model, prompt, max_tokens, ignore_eos) + (max_tokens,)

    threads = [threading.Thread(target=user, args=(i, *w)) for i, w in enumerate(work)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return [o for o in out if o and len(o[1]) > 1], start


def run_saturation(url, model, ignore_eos, concurrency, n=64, workload="short"):
    """n requests, all ready at t=0, at most `concurrency` in flight (closed loop)."""
    work = make_prompts(workload, n)
    todo = queue.Queue()
    for i, w in enumerate(work):
        todo.put((i, w))
    out = [None] * n
    start = time.perf_counter()

    def worker():
        while True:
            try:
                i, (prompt, max_tokens, _) = todo.get_nowait()
            except queue.Empty:
                return
            out[i] = stream_one(url, model, prompt, max_tokens, ignore_eos) + (max_tokens,)

    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return [o for o in out if o and len(o[1]) > 1], start


def summarize(results, start, sampler, url, extra):
    ttft = [times[0] - sent for sent, times, _, _ in results]
    tpot = [(times[-1] - times[0]) / (len(times) - 1) for _, times, _, _ in results]
    exact_all = all(e is not None for _, _, e, _ in results)
    tokens = sum(e if e is not None else len(t) for _, t, e, _ in results)
    requested = sum(r for _, _, _, r in results)
    wall = max(times[-1] for _, times, _, _ in results) - start
    row = {"users": len(results), "tokens": tokens, "tokens_exact": exact_all, "tokens_requested": requested,
           "wall_s": round(wall, 2), "tokens_per_s": round(tokens / wall, 1),
           "requests_per_s": round(len(results) / wall, 2),
           "ttft_p50_s": round(float(np.percentile(ttft, 50)), 3),
           "ttft_p99_s": round(float(np.percentile(ttft, 99)), 3),
           "tpot_p50_ms": round(float(np.percentile(tpot, 50)) * 1000, 1),
           "gpu_mem_before_mib": sampler.base_mib, "gpu_mem_peak_mib": sampler.peak_mib}
    row.update(extra)
    m = read_metrics(url)  # mini-vLLM keeps its own exact peaks
    if "peak_kv_blocks_active" in m:
        total = m["kv_blocks_total"]
        row.update({"kv_blocks_total": int(total),
                    "kv_blocks_peak_active": int(m["peak_kv_blocks_active"]),
                    "kv_peak_active_fraction": round(m["peak_kv_blocks_active"] / total, 3),
                    "kv_slots_filled_at_peak": int(m["kv_token_slots_filled_at_peak"]),
                    "kv_block_fill_at_peak": round(
                        m["kv_token_slots_filled_at_peak"] / max(1, m["peak_kv_blocks_active"] * m["block_tokens"]), 3),
                    "kv_pool_mib": round(m["kv_pool_bytes"] / 2 ** 20, 1),
                    "peak_running_requests": int(m["peak_running_requests"]),
                    "preemptions": int(m["preemptions_total"]),
                    "torch_peak_allocated_mib": round(m.get("gpu_peak_allocated_bytes", 0) / 2 ** 20, 1)})
    elif sampler.peak_kv_fraction is not None:
        row["kv_peak_active_fraction"] = round(sampler.peak_kv_fraction, 3)
        if sampler.preempt_first is not None:
            row["preemptions"] = int(sampler.preempt_last - sampler.preempt_first)
    return row


def one_pass(url, model, ignore_eos, mode, concurrency, n=None, workload="short"):
    try:
        requests.post(url + "/metrics/reset", timeout=2)  # mini-vLLM only; vLLM just answers 404
    except requests.RequestException:
        pass
    sampler = Sampler(url)
    sampler.start()
    if mode == "arrival":
        results, start = run_arrival(url, model, ignore_eos)
        extra = {"mode": "arrival", "concurrency": None}
    else:
        n = n or max(64, concurrency)  # at least as many requests as are in flight
        results, start = run_saturation(url, model, ignore_eos, concurrency, n, workload)
        extra = {"mode": "saturation", "concurrency": concurrency, "workload": workload}
    sampler.finish()
    return summarize(results, start, sampler, url, extra)


def show(name, row):
    label = f"C={row['concurrency']}" if row["concurrency"] else "arrival"
    kv = f"  KVpeak={row['kv_peak_active_fraction']:.0%}" if "kv_peak_active_fraction" in row else ""
    pre = f"  preempt={row['preemptions']}" if "preemptions" in row else ""
    mem = f"  GPU={row['gpu_mem_peak_mib']}MiB" if row["gpu_mem_peak_mib"] else ""
    exact = "" if row["tokens_exact"] else "  (tokens APPROX: no usage from server)"
    print(f"{name:8} {label:8} tok/s={row['tokens_per_s']:6.1f}  TTFT p50={row['ttft_p50_s']:.2f}s "
          f"p99={row['ttft_p99_s']:.2f}s  TPOT p50={row['tpot_p50_ms']:.0f}ms  "
          f"tokens={row['tokens']}/{row['tokens_requested']} req{kv}{pre}{mem}{exact}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="mini-vllm")
    ap.add_argument("--name", default="server")
    ap.add_argument("--mode", choices=["arrival", "saturation"], default="saturation")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--workload", choices=["short", "long", "shared"], default="short")
    ap.add_argument("--json", default=None, help="save every run to this file")
    args = ap.parse_args()

    settings = [None] if args.mode == "arrival" else args.concurrency
    saved = []
    one_pass(args.url, args.model, args.ignore_eos, args.mode, settings[0] or 8, n=16, workload=args.workload)  # warm-up, not reported
    for c in settings:
        rows = []
        for i in range(args.runs):
            row = one_pass(args.url, args.model, args.ignore_eos, args.mode, c, workload=args.workload)
            row["run"] = i + 1
            rows.append(row)
            show(f"{args.name}#{i + 1}", row)
        mid = statistics.median(r["tokens_per_s"] for r in rows)
        print(f"{args.name:8} {'C=' + str(c) if c else 'arrival':8} median tok/s over {args.runs} runs = {mid}\n", flush=True)
        saved += rows
    if args.json:
        json.dump({"name": args.name, "ignore_eos": args.ignore_eos, "runs": saved}, open(args.json, "w"), indent=1)
        print("saved", args.json)
