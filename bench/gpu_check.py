"""Correctness on the real model: engine answers must equal Hugging Face generate() in float32.
Usage (from the repo folder, after `pip install -e .`):  python bench/gpu_check.py"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_vllm import Engine, Request
from mini_vllm.model import ModelRunner

NAME = "Qwen/Qwen2.5-1.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).to(device).eval()
prompts = [tok(t).input_ids for t in [
    "Explain how computers work.", "The capital of India is", "Use simple words. " * 40 + "What is a tree?",
    "Count from one to ten:"]]
expected = []
for p in prompts:
    ids = torch.tensor([p], device=device)
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=32, min_new_tokens=32,
                         do_sample=False, repetition_penalty=1.0)
    expected.append(out[0, len(p):].tolist())

runner = ModelRunner(model)  # after generate(): this re-points the weights
for label, blocks, mode in [("no pauses", 128, "swap"), ("swap", 14, "swap"), ("recompute", 14, "recompute")]:
    engine = Engine(runner, blocks, chunk=64, preempt=mode, prefix_cache=False)
    reqs = [engine.submit(Request(p, 32, ignore_eos=True)) for p in prompts]
    engine.run_until_idle()
    same = sum(r.output == e for r, e in zip(reqs, expected))
    print(f"{label:10} {same}/4 match, pauses={engine.pool.preemptions}")
