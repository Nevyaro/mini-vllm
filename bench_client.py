# bench_client.py: send the same 32 requests as Step 5 to ANY OpenAI-compatible server and measure it.
# Usage:  python bench_client.py --url http://127.0.0.1:8000 --model mini-vllm
#         python bench_client.py --url http://127.0.0.1:8001 --model Qwen/Qwen2.5-1.5B-Instruct --ignore-eos
import argparse
import json
import random
import threading
import time

import numpy as np
import requests


def make_workload(n=32, window=20.0):
    """The same users as Step 5: (prompt, words wanted, arrival time in seconds)."""
    rng = random.Random(0)
    topics = ["computers", "the sky", "India", "studying", "cricket", "money", "trees", "space"]
    work = []
    for _ in range(n):
        prompt = "Tell me about " + rng.choice(topics) + ". " + "Use simple words. " * rng.randint(0, 20)
        work.append((prompt, rng.randint(16, 128), rng.uniform(0, window)))
    return sorted(work, key=lambda w: w[2])


def one_user(url, model, prompt, max_tokens, arrives, start, ignore_eos, results, slot):
    time.sleep(max(0.0, arrives - (time.perf_counter() - start)))
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "stream": True, "temperature": 0}
    if ignore_eos:
        body["ignore_eos"] = True  # vLLM understands this; it makes every answer the full length
    times = []
    with requests.post(url + "/v1/chat/completions", json=body, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith(b"data: "):
                continue
            if line[6:] == b"[DONE]":
                break
            delta = json.loads(line[6:])["choices"][0]["delta"].get("content")
            if delta:
                times.append(time.perf_counter() - start)  # one piece of text = about one token
    results[slot] = (arrives, times)


def run(url, model, n=32, window=20.0, ignore_eos=False):
    work = make_workload(n, window)
    results = [None] * len(work)
    start = time.perf_counter()
    threads = [threading.Thread(target=one_user, args=(url, model, p, m, a, start, ignore_eos, results, i))
               for i, (p, m, a) in enumerate(work)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return [r for r in results if r and len(r[1]) > 1]


def report(name, results):
    ttft = [t[0] - arrives for arrives, t in results]
    tpot = [(t[-1] - t[0]) / (len(t) - 1) for _, t in results]
    total = sum(len(t) for _, t in results)
    seconds = max(t[-1] for _, t in results)
    print(f"{name:10} tokens/sec={total / seconds:6.1f}  TTFT p50={np.percentile(ttft, 50):.2f}s "
          f"p99={np.percentile(ttft, 99):.2f}s  TPOT p50={np.percentile(tpot, 50) * 1000:.0f}ms  "
          f"(users={len(results)}, tokens={total})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="mini-vllm")
    ap.add_argument("--name", default="server")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--ignore-eos", action="store_true")
    args = ap.parse_args()
    run(args.url, args.model, ignore_eos=args.ignore_eos)  # warm-up run, not reported
    for i in range(args.runs):
        report(f"{args.name} #{i + 1}", run(args.url, args.model, ignore_eos=args.ignore_eos))
