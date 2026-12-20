# mini-vLLM

A small LLM inference engine I built step by step to understand how systems like vLLM serve many users on one GPU.
It runs Qwen2.5-1.5B-Instruct on a free Kaggle T4 and speaks the OpenAI chat API.

**Results (T4, 32 requests, vs plain Hugging Face static batching):** median time to first token 2.65 s -> 0.08 s,
p99 5.13 s -> 0.70 s, throughput +14%. Time per token is worse (58 ms vs 39 ms). Full tables: [RESULTS.md](RESULTS.md).
A second version with a leaner decode step (`v2_lean_decode.py`) cuts time per token over HTTP from 59 ms to 28 ms.
Real vLLM is still faster on every number (see [Comparison vs. real vLLM](#comparison-vs-real-vllm)).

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
| v2 | `v2_lean_decode.py` | Lean decode step: Triton attention, fused matrix multiplies, rotary values computed once per step, far fewer GPU launches |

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

## Comparison vs. real vLLM

This project is modelled on vLLM. I did not expect to match it: vLLM is a production system built by a large team,
and mine is a learning project.

| | mini-vLLM (this repo) | vLLM |
|---|---|---|
| Continuous batching, paged KV cache, prefix caching, chunked prefill | Yes (steps 4-8) | Yes |
| OpenAI-compatible streaming API | Yes (step 9, greedy only) | Yes, with full sampling options |
| Attention kernel | My Triton decode kernel | Highly tuned kernels |
| Speculative decoding | Prompt lookup, single request only | Built into the server |
| Models, quantization, multi-GPU | Qwen2 only, float16, one GPU | Many models and options |

### Measured comparison

The same 32 requests (seed 0, arriving over 20 s) were sent over HTTP with `bench_client.py` to each server.
Qwen2.5-1.5B-Instruct, float16, Kaggle T4, 8 users at most. Median of 3 runs after one warm-up run.

| | mini-vLLM v1 | mini-vLLM v2 (lean decode) | vLLM |
|---|---|---|---|
| Throughput (tokens/sec) | 82.4 | 94.2 | 109.7 |
| Time to first token, p50 | 0.10 s | 0.09 s | 0.05 s |
| Time to first token, p99 | 0.30 s | 0.19 s | 0.07 s |
| Time per token, p50 | 59 ms | 28 ms | 16 ms |

**What v2 changed.** Profiling one decode step of v1 showed about 2,100 GPU kernel launches per step, and the step was limited by
launch overhead on the CPU, not by GPU work. v2 uses my Triton attention kernel directly, does one matrix multiply for q, k and v
(and one for gate and up), computes the rotary values once per step instead of 56 times, and uses a fused RMSNorm.
Launches per step dropped from 2,093 to 434. In-process, in one session, one decode step for 8 users went from 74.8 ms to 26.4 ms.

vLLM is still faster on every number. The remaining gap in time per token (28 ms vs 16 ms) comes from overhead I have not removed yet
(many small operations and Python in the decode loop); CUDA graphs are the next thing I would try.

Caveats:

- The three servers ran in **different Kaggle sessions**, so small differences are noise.
- vLLM was run with `--ignore-eos`, so every answer was full length (2243 tokens in total). My server stops at the
  end-of-answer marker (1936 tokens for v1, 1959 for v2; float16 rounding in the new path changes a few greedy outputs),
  so tokens/sec is only roughly comparable.
- `bench_client.py` counts streamed text pieces as tokens, and requests arrive over a 20 s window, which caps throughput for every server.
- v2's answers match one-at-a-time decoding in float32 (4/4, also with a tiny KV pool that forces pauses). In float16 small differences can appear.
- Small test: 32 requests, one model, one GPU, greedy decoding.

### How to reproduce

**vLLM:** use a **separate fresh** Kaggle T4 notebook (GPU T4 x1, internet on), because installing vLLM replaces PyTorch.
Pip may print dependency warnings about other packages; they did not stop the server.

```python
# cell 1
!pip install -q vllm
```

```python
# cell 2: start the server in the background
import subprocess
log = open("vllm.log", "w")
server = subprocess.Popen(
    ["python", "-m", "vllm.entrypoints.openai.api_server",
     "--model", "Qwen/Qwen2.5-1.5B-Instruct",
     "--dtype", "half", "--max-model-len", "2048",
     "--max-num-seqs", "8", "--port", "8001"],
    stdout=log, stderr=subprocess.STDOUT)
```

```python
# cell 3: wait until it is ready
import time, urllib.request
for i in range(60):
    try:
        urllib.request.urlopen("http://127.0.0.1:8001/health"); print("READY"); break
    except Exception:
        time.sleep(10)
else:
    print(open("vllm.log").read()[-3000:])
```

```
# cell 4 (after putting bench_client.py in the notebook folder)
!python bench_client.py --url http://127.0.0.1:8001 --model Qwen/Qwen2.5-1.5B-Instruct --name vllm --ignore-eos
```

`--max-num-seqs 8` matches my engine's limit of 8 users, and `--dtype half` is needed because the T4 has no bfloat16.

**My engine (v1):** in the main notebook, run steps 1-9 so the step 9 server is running, then:

```
!python bench_client.py --url http://127.0.0.1:8000 --model mini-vllm --name mine
```

**My engine (v2):** run steps 1-8, then run the notebook's **v2 step 2: Lean decode step** cell (it starts with
`RUN_CHECKS = False`). Then run:

```python
decode_paged = decode_lean
build_fused()
```

Run the step 9 cell (it uses the lean decode step) and then `bench_client.py` as above with `--name lean`.
If a fresh session runs out of GPU memory, free the leftover variables from earlier cells first.

## Demo

Streaming API: three users join at different times, and the short request finishes first.

![Step 9 streaming server output](images/step9-streaming.png)

## Results (T4, 32 requests)

![Main benchmark: my engine vs plain Hugging Face](images/results-table.png)

![Triton kernel and other features](images/Triton_page%20.png)

![Other features](images/Other%20features.png)

Full tables and notes: [RESULTS.md](RESULTS.md). Full notebook with outputs: [mini-vllm-project-01.ipynb](mini-vllm-project-01.ipynb) · Run it on Kaggle: [mini-vllm-project-01](https://www.kaggle.com/code/nevyaro/mini-vllm-project-01)

## Limitations

- Small test (32 requests, one model, one GPU). Greedy decoding only. Speculative decoding is not in the server.
- Time per token is worse than plain Hugging Face; the Triton kernel reduces the gap but does not close it.
- vLLM is faster than my engine on the same test (time per token 28 ms for v2 vs 16 ms). v2 still has many small operations and Python in the decode loop.
