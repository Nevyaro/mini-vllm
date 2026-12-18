# mini-vLLM

A small LLM inference engine I built step by step to understand how systems like vLLM serve many users on one GPU.
It runs Qwen2.5-1.5B-Instruct on a free Kaggle T4 and speaks the OpenAI chat API.

**Results (T4, 32 requests, vs plain Hugging Face static batching):** median time to first token 2.65 s -> 0.08 s,
p99 5.13 s -> 0.70 s, throughput +14%. Time per token is worse (58 ms vs 39 ms). Full tables: [RESULTS.md](RESULTS.md).

## What is in it

| Step | File | What it does |
|---|---|---|
| 1 | `baseline.py` | Speed of plain Hugging Face `generate()` (the comparison point) |
| 2 | `step2.py` | My own token-by-token generation loop with a KV cache |
| 3 | `step3.py` | My own Qwen2 forward pass (RMSNorm, RoPE, grouped-query attention, MLP) using Hugging Face weights |
| 4 | `step4.py` | Continuous batching: users join and leave the batch at every step |
| 5 | `step5.py` | Benchmark: same 32 requests through plain HF and my engine |
| 6 | `step6.py` | Paged KV cache: one shared pool of 16-token blocks, block tables, pausing when the pool is full |
| 7 | `step7.py` | Chunked prefill: long prompts are read in pieces so others are not stalled |
| 8 | `step8.py` | Prefix caching: blocks of a shared opening text are reused |
| 9 | `step9.py` | FastAPI server with `/v1/chat/completions` (streaming), `/health`, `/metrics` |
| 10 | `step10.py` | Speculative decoding with prompt lookup (single request) |
| 11 | `step11.py` | My own Triton paged-attention kernel for decoding |
| - | `bench_client.py` | Sends the same 32 requests to any OpenAI-compatible server |
| - | `experiments/step11_v2.py` | A second kernel design that was correct but not faster |

## How to run

1. Kaggle notebook, accelerator **GPU T4**, internet on. (`pip install -q fastapi uvicorn requests openai` if a library is missing.)
2. Run the step files as cells **in order**: 1 (`baseline.py`), then 2, 3, 4, 5, 6, 7, 8, 9, 10, 11.
   Each file prints its own checks (`MATCH`, `4/4 match`) and its speed lines.
3. Call the server from a cell in the same notebook:

```python
import requests
r = requests.post("http://127.0.0.1:8000/v1/chat/completions", json={
    "model": "mini-vllm",
    "messages": [{"role": "user", "content": "how to become better then yestaday's self "}],
    "max_tokens": 50})
print(r.json()["choices"][0]["message"]["content"])
```

The server listens on `127.0.0.1` only, so it works only inside the notebook.

## How it works (short)

- **Continuous batching:** at every step, finished users leave and waiting users join, so nobody waits for a whole batch.
- **Paged KV cache:** instead of one big reserved block per user, memory is cut into small blocks that users borrow when needed.
  A block table records which blocks belong to which user. When the pool is full, the newest user is paused and resumed later.
- **Chunked prefill:** a long prompt is read 256 tokens at a time between decode steps.
- **Prefix caching:** full blocks of a prompt are remembered by the exact tokens before them, so later users with the same opening reuse them.
- **Speculative decoding:** guess the next words by copying what followed the same words earlier, check all guesses in one pass,
  keep the ones the model agrees with. The output is identical to normal decoding.
- **Triton kernel:** attention for one new token reads the cache straight from the blocks, without first copying them together.

## Limitations

- Small test (32 requests, one model, one GPU). Greedy decoding only. Speculative decoding is not in the server.
- Time per token is worse than plain Hugging Face; the Triton kernel reduces the gap but does not close it.
- Not compared with vLLM yet (see below).

## Comparing with vLLM (optional)

Run this in a **separate fresh** Kaggle T4 notebook, because installing vLLM replaces PyTorch:

```
!pip install -q vllm
!vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype float16 --max-model-len 2048 --max-num-seqs 8 --port 8001 &
!python bench_client.py --url http://127.0.0.1:8001 --model Qwen/Qwen2.5-1.5B-Instruct --name vllm --ignore-eos
```

`--max-num-seqs 8` matches my engine's limit of 8 users. vLLM may need extra flags on a T4 depending on its version.
For my engine, run `bench_client.py --url http://127.0.0.1:8000 --model mini-vllm --name mine` in the notebook with the step 9 server.
Both use the same requests, but `bench_client.py` counts streamed text pieces as tokens, and my server stops at the end-of-answer marker,
so compare the two as a rough guide, not an exact result.

## Demo

Streaming API: three users join at different times, and the short request finishes first.

![Step 9 streaming server output](images/step9-streaming.png)

## Results (T4, 32 requests)

![Main benchmark: my engine vs plain Hugging Face](images/results-table.png)

![Triton kernel and other features](images/Triton_page%20.png)

![Other features](images/Other%20features.png)

Full tables and notes: [RESULTS.md](RESULTS.md). Full notebook with outputs: [mini-vllm-project-01.ipynb](mini-vllm-project-01.ipynb) · Run it on Kaggle: [mini-vllm-project-01](https://www.kaggle.com/code/nevyaro/mini-vllm-project-01)