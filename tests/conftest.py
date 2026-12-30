"""A tiny random Qwen2 in float64 on CPU, so tests run in seconds and answers can be compared exactly."""
import os

os.environ.setdefault("TRITON_INTERPRET", "1")  # must be set before Triton is imported

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from mini_vllm import Engine, Request
from mini_vllm.model import ModelRunner

PROMPTS = [[5, 6, 7], list(range(2, 40)), [9] * 17, [11, 12, 13, 14]]


@pytest.fixture(scope="session")
def runner():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=8, num_key_value_heads=2)
    return ModelRunner(Qwen2ForCausalLM(cfg).eval().double(), block_size=4, attention="torch")


def reference(runner, ids, n):
    """Plain Hugging Face forward pass, one token at a time, no cache."""
    seq = list(ids)
    with torch.no_grad():
        for _ in range(n):
            seq.append(int(runner.model(torch.tensor([seq])).logits[0, -1].argmax()))
    return seq[len(ids):]


def run(engine, prompts, max_new=12, **kwargs):
    reqs = [engine.submit(Request(p, max_new, **kwargs)) for p in prompts]
    engine.run_until_idle()
    return reqs
