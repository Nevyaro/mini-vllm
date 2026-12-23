# Results

All numbers were measured by me on a free Kaggle T4 GPU (one GPU used), December 2026.
Model: Qwen2.5-1.5B-Instruct, float16, greedy decoding. Every number is the **middle value of 3 runs** unless it says otherwise.

## 0. Where each number comes from

Kaggle sessions vary (different machines, different load), so absolute numbers change from session to session. Compare numbers **inside** a table, not across sessions.

| Section | Measured with | Session |
|---|---|---|
| 1. Main benchmark | In-process (`serve_paged`, no HTTP) | One session, all three engines |
| 2. Triton kernel | In-process | One session, both kernels |
| 3. Other features | Each feature's own test | Several sessions |
| 4. Profiling | `v2/step01_profile_decode.py` | One session |
| 5. Lean decode step, in-process | `v2/step02_lean_decode.py` checks | One session |
| 6. v1 vs v2 vs vLLM over HTTP | `bench/bench_client.py` | **Two sessions** (see section 6) |

## 1. Main benchmark: my engine against plain Hugging Face

Workload: 32 requests with random arrival times over 20 seconds, prompts of different lengths, 16 to 128 new tokens each, at most 8 users running at once.
Plain Hugging Face is `model.generate()` with static batching (a group runs until all of it has finished).

| Measure | Plain HF | Step 5 (continuous batching) | Step 6 (+ paged KV cache) |
|---|---|---|---|
| Tokens per second (higher is better) | 80.3 | 88.0 | **91.8** |
| Time to first token, median | 2.65 s | 0.10 s | **0.08 s** |
| Time to first token, p99 | 5.13 s | 1.22 s | **0.70 s** |
| Time per token, median | **39 ms** | 66 ms | 58 ms |

First words arrive about 33x sooner (median) and about 7x sooner (p99), with 14% higher throughput.
**Time per token is worse** (58 ms against 39 ms), because the paged cache copies blocks together at every step. v2 addresses this (section 5).

![Main benchmark](../images/results-table.png)

## 2. Triton paged-attention kernel (v1 step 11)

| Version | Tokens per second | Time per token, median |
|---|---|---|
| Paged cache, gather copy (step 6) | 91.5 | 58 ms |
| **Own Triton kernel (v1)** | **94.6** | **51 ms** |
| Triton kernel v2 (shared K/V reads, split work), kept in `experiments/` | 91.4 | 58 ms |

Kernel v1 matches PyTorch attention (largest difference 6e-7 in float32, 4.9e-4 in float16), and the whole engine still gives identical answers.
The T4 has compute capability 7.5, which Triton does not officially list, but both kernels ran correctly.

![Triton kernel table](../images/triton-kernel.png)

## 3. Other features (each measured on its own)

| Feature | Test | Before | After |
|---|---|---|---|
| Chunked prefill (256 tokens) | 4 users answering, one very long prompt arrives | worst pause for others 773 ms | **125 ms** (the long user waits 0.72 s to 1.24 s) |
| Prefix caching | 8 users sharing a long opening text | last user's first word 2.50 s, all done 4.08 s | **0.97 s, 2.56 s** (5,040 tokens reused) |
| Speculative decoding (prompt lookup, single user) | copy the text | 21.8 tokens/s | **89.3** (93% of guesses right) |
| | summarise using the text | 22.0 | 28.6 (17% right) |
| | free story | 21.9 | 22.1 (7% right) |
| OpenAI-compatible API | 3 users joining at 0 s, 1.0 s, 1.5 s | | all got a first word in about 0.1 s; the short request finished first |

![Other features table](../images/other-features.png)

## 4. Profiling one decode step (v2 step 1)

One decode step for 8 users in v1 (the paged, gather-based path), 5 warm-up steps, median of 40 steps:

| Measure | Value |
|---|---|
| Wall time of one decode step | **57.9 ms** |
| GPU kernel launches per step | about **2,100** (`cudaLaunchKernel` x20,930 over 10 steps) |
| Time in the matrix-multiply kernels | about 13.7 ms per step (137.4 ms over 10 steps) |
| Ideal time to read the weights once | about 11.1 ms (3.55 GB at 320 GB/s) |

**Reading:** the matrix multiplies run near the memory limit, but the step launches about 2,100 small operations, so it is limited by CPU launch overhead,
not by GPU work. That is what v2 fixes.

> **Caveat.** The script also prints "GPU busy time" (43.3 ms), "kernels launched per step" (4787) and "GPU idle share" (25%).
> Those three lines add PyTorch operations **and** the kernels under them, so they are overcounted. Do not quote them.
> Use the wall time and the `cudaLaunchKernel` count.

## 5. Lean decode step, in-process (v2 step 2)

Same session, same 32-request test, `serve_paged` with the old or the new decode step:

| | Gather path (v1) | Lean decode (v2) |
|---|---|---|
| One decode step, 8 users | 74.8 ms | **26.4 ms** |
| GPU launches per step | 2,093 | **434** |
| Time per token, median | 78 ms | **28 ms** |
| Tokens per second | 77.3 | **106.1** |

The gather path was slower in this session (74.8 ms) than in the profiling session (57.9 ms): this is session-to-session variation, which is why only
numbers inside the table are compared. Answers still match one-at-a-time decoding: **4/4 in float32**, with a big pool and with a tiny pool (2 pauses).

## 6. v1, v2 and vLLM over HTTP (saturation test)

Saturation test: 64 requests all ready at once, at most 8, 16 or 32 in flight, 16 to 128 new tokens each, `ignore_eos` on, exact token counts (4,501 of 4,501 in every run), 0 preemptions. Median of 3 runs after a warm-up. Both servers decode at most 8 requests together. Raw lines: [`bench/results/`](../bench/results). Protocol: [BENCHMARKING.md](BENCHMARKING.md). vLLM ran with `--dtype half --max-num-seqs 8 --max-model-len 2048`.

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

**Reading:** throughput stops growing at 8 users because both servers were limited to 8 at once; extra users wait, so time to first token grows. v2 gets about half of vLLM's throughput.

**Memory.** Peak KV pool use for mini-vLLM was about 14% (8 users, 512 blocks), so memory was not the limit and pausing was not exercised. vLLM's KV use rounded to 0% of its much larger pool, so the two percentages are not comparable. Peak GPU memory (`nvidia-smi`: v2 14,023 MiB, vLLM 13,439 MiB) includes notebook leftovers and vLLM's up-front reservation, so it says nothing about efficiency.

**Caveats:**

- Two sessions. v1 against v2 is from one (2026-12-21), v2 against vLLM from another (2026-12-23). v2 repeated within about 6% between them.
- v2 ran before v1 in the first session, so the order was not reversed.
- v2 varied up to about 10% between runs at 8 users.
- The same v1 code gave 118 tokens/s in an earlier session and 90 to 96 in session A, so never compare across sessions.
- One model, one T4, float16, greedy, short prompts, 64 requests.

### Earlier arrival-rate benchmark (superseded)

The first benchmark sent 32 requests over 20 s and counted streamed text pieces (v1 82.4, v2 94.2, vLLM 109.7 tokens/s). Arrivals capped throughput, the servers saw different loads and ran in different sessions, and token counts differed. It is not used for any claim.

## 7. Correctness checks

- My own generation loop and forward pass give the same tokens as Hugging Face `generate()`.
- Batched answers match one-user-at-a-time answers: 4/4 in float32. In float16, 3/4 in one test (a rounding difference when users are batched together).
- Paged cache, chunked prefill, prefix caching, the Triton kernel and the lean decode step were each checked for identical answers in float32, also with a pool so small that users had to be paused and resumed.
- Speculative decoding gives exactly the same answer as normal decoding.
- The API answer equals my step 3 answer, and the official `openai` Python library works with the server.

## 8. Limits (please read)

- Small test: 32 requests, one model, one GPU. Results will differ on other hardware and workloads.
- The prefix-caching test is a best case (a long opening shared by every user).
- Speculative decoding is single-request only (not in the server) and only helps when the answer copies the prompt.
- The engine is always greedy (no temperature).
- Section 6 uses two sessions; read ratios as approximate.
