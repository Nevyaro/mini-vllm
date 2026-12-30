"""Force pauses with a small KV pool and compare the two ways of resuming: swap and recompute.
Usage (from the repo folder):  python bench/preempt_compare.py [--blocks 96]"""
import argparse
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_vllm import Engine, Request
from mini_vllm.model import ModelRunner

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--blocks", type=int, default=96)
ap.add_argument("--runs", type=int, default=3)
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(
    args.model, dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
runner = ModelRunner(model)
prompts = [tok("Use simple words. " * 30 + f"Tell me about topic {i}.").input_ids for i in range(16)]


def once(mode, blocks):
    engine = Engine(runner, blocks, preempt=mode, prefix_cache=False)
    reqs = [engine.submit(Request(p, 128, ignore_eos=True)) for p in prompts]
    start = time.perf_counter()
    engine.run_until_idle()
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return seconds, engine.pool.preemptions, [r.output for r in reqs]


once("swap", 512)  # warm-up
_, _, expected = once("swap", 512)
print("| pool blocks | resume by | seconds (median) | pauses | tokens/s | answers same as no-pause run |")
print("|---|---|---|---|---|---|")
for blocks, mode in [(512, "swap"), (args.blocks, "swap"), (args.blocks, "recompute")]:
    results = [once(mode, blocks) for _ in range(args.runs)]
    seconds = statistics.median(r[0] for r in results)
    same = sum(a == b for a, b in zip(results[0][2], expected))
    name = mode if blocks != 512 else "no pauses (baseline)"
    print(f"| {blocks} | {name} | {seconds:.1f} | {results[0][1]} | {16 * 128 / seconds:.1f} | {same}/16 |")
