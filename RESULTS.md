# Results

All numbers were measured by me on a free Kaggle T4 GPU (one GPU used), December 2026.
Model: Qwen2.5-1.5B-Instruct, float16, greedy decoding. Every number is the middle value of 3 runs unless it says otherwise.

## 1. Main benchmark: my engine vs plain Hugging Face

Workload: 32 requests with random arrival times over 20 seconds, prompts of different lengths,
16 to 128 new tokens each, at most 8 users running at once.
Plain Hugging Face = `model.generate()` with static batching (a group runs until all of it is finished).
Both were measured in the same session.

| Measure | Plain HF | My engine, step 5 (continuous batching) | My engine, step 6 (+ paged KV cache) |
|---|---|---|---|
| Tokens per second (higher is better) | 80.3 | 88.0 | **91.8** |
| Time to first token, median | 2.65 s | 0.10 s | **0.08 s** |
| Time to first token, p99 | 5.13 s | 1.22 s | **0.70 s** |
| Time per token, median | **39 ms** | 66 ms | 58 ms |

Summary: first words arrive about 33x sooner (median) and about 7x sooner (p99), with 14% higher throughput.
**Time per token is worse** (58 ms vs 39 ms), because my paged cache copies blocks together at every step.

## 2. Triton paged-attention kernel (step 11)

| Version | Tokens per second | Time per token, median |
|---|---|---|
| Paged cache, gather copy (step 6) | 91.5 | 58 ms |
| **Own Triton kernel (v1)** | **94.6** | **51 ms** |
| Triton kernel v2 (shared K/V reads, split work) | 91.4 | 58 ms |

Kernel v1 matches PyTorch attention (difference 6e-7 in float32, 5e-4 in float16) and the whole engine still gives
identical answers. v2 was correct but not faster, so it is kept in `experiments/` only.
The T4 has compute capability 7.5, which Triton does not officially list, but both kernels ran correctly.

## 3. Other features (each measured on its own)

| Feature | Test | Before | After |
|---|---|---|---|
| Chunked prefill | 4 users answering, one very long prompt arrives | worst pause for others 773 ms | **125 ms** (long user waits 0.72 s -> 1.24 s) |
| Prefix caching | 8 users sharing a long opening text | last user's first word 2.50 s, all done 4.08 s | **0.97 s, 2.56 s** |
| Speculative decoding (prompt lookup, single user) | copy the text | 21.8 tokens/sec | **89.3** (93% of guesses right) |
| | summarise using the text | 22.0 | 28.6 (17% right) |
| | free story | 21.9 | 22.1 (7% right) |
| OpenAI-compatible API | 3 users joining at 0 s, 1.0 s, 1.5 s | | all got a first word in about 0.1 s; the short request finished first |

## 4. Correctness checks

- My own generation loop and my own Qwen2 forward pass give the same tokens as Hugging Face `generate()`.
- Batched answers match one-user-at-a-time answers: 4/4 in float32. In float16, 3/4 in one test (a rounding difference when users are batched together).
- Paged cache, chunked prefill, prefix caching and the Triton kernel were each checked for identical answers
  (also with a pool so small that users had to be paused and resumed).
- Speculative decoding gives exactly the same answer as normal decoding.
- The API answer equals my step 3 answer, and the official `openai` Python library works with the server.

## 5. Limits (please read)

- Small test: 32 requests, one model, one GPU. Results will differ on other hardware and workloads.
- The prefix-caching test is a best case (a long opening shared by every user).
- Speculative decoding is single-request only (not in the server) and only helps when the answer copies the prompt.
- The engine is always greedy (no temperature).
- I have **not** compared against vLLM in these tables. See the README for how to add it.
- The weights and the tokenizer come from Hugging Face; the model code, scheduler, KV cache and kernel are mine.
