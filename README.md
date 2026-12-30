# mini-vLLM

A small LLM inference engine, built step by step, to understand how systems like [vLLM](https://github.com/vllm-project/vllm) serve many users on one GPU.
It runs **Qwen2.5-1.5B-Instruct** on a free Kaggle T4 and speaks the OpenAI chat API (with streaming).

> **How this was built.** Most of the code was written with an AI assistant (Claude). I chose the project, directed the work,
> ran it on a Kaggle T4 and measured the numbers in this repo.

## Quick start

```bash
pip install -e ".[gpu]"
export MINI_VLLM_API_KEY=choose-a-key   # optional on 127.0.0.1, required for a public address
python -m mini_vllm --model Qwen/Qwen2.5-1.5B-Instruct --port 8000
```

`mini_vllm/` is an importable package with temperature and top-p sampling, API key, request limits, timeouts,
swap or recompute preemption, and tests that run on CPU (`pip install -e ".[test]" && pytest`).
The numbers below were measured with the earlier notebook engine (`v1/`, `v2/`), **not yet with the package**.

## Headline results

Test: 32 requests with random arrival times over 20 seconds, 16 to 128 new tokens each, at most 8 users at once. Median of 3 runs.

**v1 against plain Hugging Face static batching** (in-process benchmark, same session)

| | Plain HF | mini-vLLM v1 |
|---|---|---|
| Tokens per second | 80.3 | **91.8** (+14%) |
| Time to first token, median | 2.65 s | **0.08 s** |
| Time to first token, p99 | 5.13 s | **0.70 s** |
| Time per token, median | **39 ms** | 58 ms |

Saturation test: 64 requests all ready at once, at most 8, 16 or 32 in flight, 16 to 128 new tokens each, `ignore_eos` on, exact token counts (4,501 of 4,501 in every run), 0 preemptions. Median of 3 runs after a warm-up. Both servers decode at most 8 requests together.

**v1 against v2** (same session, saturation test)

| Users in flight | 8 | 16 | 32 |
|---|---|---|---|
| v1 tokens/s | 90.2 | 95.5 | 95.7 |
| v2 tokens/s | **210.9** | **206.8** | **220.5** |
| v2 speed-up | 2.3x | 2.2x | 2.3x |
| v1 time per token, median | 80 ms | 77 ms | 76 ms |
| v2 time per token, median | 34 ms | 35 ms | 33 ms |

**v2 against vLLM** (a second session, saturation test)

| Users in flight | 8 | 16 | 32 |
|---|---|---|---|
| v2 tokens/s | 198.5 | 215.3 | 214.9 |
| vLLM tokens/s | **422.0** | **410.3** | **390.8** |
| vLLM is faster by | 2.1x | 1.9x | 1.8x |
| v2 time to first token, median | 0.11 s | 2.38 s | 6.56 s |
| vLLM time to first token, median | 0.06 s | 1.21 s | 3.50 s |
| v2 time per token, median | 37 ms | 34 ms | 34 ms |
| vLLM time per token, median | 17 ms | 17 ms | 18 ms |

v2 came from profiling the decode step and removing launch overhead (2,093 GPU launches per step down to 434). **vLLM is still about twice as fast.** Read the caveats in [docs/RESULTS.md](docs/RESULTS.md) before quoting any number.

## What is inside

| Feature | Where | Measured effect |
|---|---|---|
| Own Qwen2 forward pass (RMSNorm, rotary, grouped-query attention, MLP) | `v1/step03_forward_pass.py` | Same tokens as Hugging Face `generate()` |
| Continuous batching | `v1/step04_continuous_batching.py` | Users join and leave at every step; median first word 2.65 s to 0.10 s vs plain Hugging Face |
| Paged KV cache (16-token blocks, block tables, pause and resume) | `v1/step06_paged_kv_cache.py` | Median first word 0.10 s to 0.08 s, p99 1.22 s to 0.70 s, compared with step 5 |
| Chunked prefill (256 tokens) | `v1/step07_chunked_prefill.py` | Worst pause for others 773 ms to 125 ms |
| Prefix caching | `v1/step08_prefix_caching.py` | Last of 8 users' first word 2.50 s to 0.97 s |
| OpenAI-compatible streaming API | `v1/step09_api_server.py` | Official `openai` library works |
| Speculative decoding (prompt lookup, single request) | `v1/step10_speculative_decoding.py` | Up to 89.3 vs 21.8 tokens/s on copy-heavy text |
| Triton paged-attention decode kernel | `v1/step11_triton_kernel.py` | Time per token 58 ms to 51 ms |
| Profiling and a lean decode step | `v2/` | 2.2x to 2.3x the saturated throughput of v1 |

## Repository layout

```
mini-vllm/
├── README.md                 this file
├── docs/
│   ├── ARCHITECTURE.md       how the engine works, with diagrams
│   ├── RESULTS.md            every measured number, with where it came from
│   ├── FAILURES.md           what did not work, what broke, known weaknesses
│   └── HOW_TO_RUN.md         step-by-step guide for Kaggle
├── roadmap/                  upcoming work, one file per item
├── mini_vllm/                the engine as a package: model, cache, kernels, scheduler, server
├── tests/                    CPU tests, run by GitHub Actions
├── v1/                       steps 1 to 11: the engine
├── v2/                       profiling and the lean decode step
├── experiments/              ideas that were tried and not kept
├── bench/                    benchmark client (arrival + saturation modes, exact tokens, memory) and compare.py
├── notebooks/                the full Kaggle notebook with saved outputs
└── images/                   screenshots used in the docs
```

`mini_vllm/` is the current engine. `v1/` and `v2/` are the step-by-step history as notebook cells that share variables;
[docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md) explains how to run those, and [docs/GPU_RUN.md](docs/GPU_RUN.md) how to run the package.

## Demo

Streaming API: three users join at different times, and the short request finishes first.

![Step 9 streaming server output](images/step9-streaming.png)

## Limitations

- Qwen2 models only, one model and one GPU per server.
- Measured so far: one model, one T4, float16, short prompts (32 to 64 requests).
- Swapped cache is copied to CPU memory with no size limit.
- Rate limiting is per process and kept in memory. No TLS: put a proxy in front for public use.
- Speculative decoding exists only as a single-request notebook step.

The full list, including things that broke while building it, is in [docs/FAILURES.md](docs/FAILURES.md). Planned improvements are in [roadmap/](roadmap/README.md).

## Docs

- [Architecture](docs/ARCHITECTURE.md): request flow, scheduler loop, memory layout, v1 against v2 decode step
- [Results](docs/RESULTS.md): all numbers, with sessions, raw runs and caveats
- [Failures](docs/FAILURES.md): what did not work and what is still weak
- [Benchmarking protocol](docs/BENCHMARKING.md): saturation test, exact tokens, memory numbers, same-session vLLM comparison
- [How to run](docs/HOW_TO_RUN.md): cell order, expected output, troubleshooting
- [Roadmap](roadmap/README.md): what comes next
