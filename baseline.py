# Step 1: baseline speed of plain Hugging Face generate()
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PROMPT = "Explain how a computer works in simple words."
NEW_TOKENS = 128

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16)
model = model.to("cuda").eval()


def run(batch, new_tokens):
    """Time one generate() call for `batch` identical requests."""
    inputs = tok([PROMPT] * batch, return_tensors="pt").to("cuda")
    torch.cuda.synchronize()  # wait for the GPU before starting the clock
    start = time.perf_counter()
    model.generate(**inputs, do_sample=False,
                   min_new_tokens=new_tokens, max_new_tokens=new_tokens,
                   pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()  # wait for the GPU before stopping the clock
    return time.perf_counter() - start


for batch in [1, 8]:  # 1 user, then 8 users at once
    run(batch, 16)  # warm-up: the first run is slower, so ignore it
    torch.cuda.reset_peak_memory_stats()
    first_token = run(batch, 1)  # time to produce just the first token
    total = run(batch, NEW_TOKENS)
    print(f"batch={batch}  TTFT={first_token * 1000:.0f} ms  "
          f"tokens/sec={batch * NEW_TOKENS / total:.1f}  "
          f"peak memory={torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
