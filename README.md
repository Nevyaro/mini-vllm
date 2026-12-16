# Custom Qwen2.5-1.5B Paged-KV & Prefix-Cached Inference Engine

A from-scratch, systems-focused LLM inference engine built in PyTorch for **Qwen2.5-1.5B-Instruct** (`float16` on NVIDIA Tesla T4). This project implements core serving primitives found in modern inference engines (such as vLLM and SGLang)—including **Paged KV Cache**, **Continuous Batching**, **Chained-Hash Prefix Caching with Shifted RoPE**, **LRU Block Eviction**, and **Zero-Sync Scratch-Backed KV Gathering**.

---

## Table of Contents
1. [Project Overview & Architecture](#project-overview--architecture)
2. [Core Features Implemented](#core-features-implemented)
3. [Key Engineering Findings & Benchmarks](#key-engineering-findings--benchmarks)
4. [System Components Breakdown](#system-components-breakdown)
5. [How to Run](#how-to-run)
6. [Roadmap (Remaining ~20%)](#roadmap-remaining-20)

---

## Project Overview & Architecture

Rather than relying on high-level `model.generate()` wrappers, this engine implements the forward pass and KV memory management layer-by-layer to expose and measure real GPU serving bottlenecks:

```text
Incoming Prompt Tokens
        │
        ▼
┌───────────────────────────────────────────┐
│  PrefixHasher (Chained SHA-256 Block Hash)  │
└───────────────────┬───────────────────────┘
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
 [Prefix Cache Hit]      [Prefix Cache Miss]
 Reuse physical blocks   Allocate free blocks
 & increment ref_count   (or LRU-evict unreferenced)
        │                       │
        └───────────┬───────────┘
                    ▼
┌───────────────────────────────────────────┐
│  Shifted-RoPE Prefill / Decode Forward    │
│  • RMSNorm + QKV Projections + RoPE       │
│  • Grouped-Query Attention (GQA)          │
│  • SwiGLU MLP across 28 Decoder Layers    │
└───────────────────┬───────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────────┐
│  PrefixEnabledKVCache (Paged Block Pool)  │
│  • Fixed-size blocks (16 tokens/block)    │
│  • GPU-resident block-table index tensors │
│  • Pre-allocated per-layer KV scratch     │
└───────────────────────────────────────────┘
```

### Target Model & Hardware Configuration
* **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (28 decoder layers, Grouped-Query Attention with 2 KV heads, `head_dim = 128`)
* **Precision:** `torch.float16`
* **Hardware Tested:** NVIDIA Tesla T4 GPU (Kaggle Notebook environment)
* **Default KV Pool:** `256` blocks × `16` tokens/block = `4,096` total token slots

---

## Core Features Implemented

1. **Custom Transformer Execution (`MyQwenPrefixPaged`)**
   * Implemented RMSNorm, Rotary Position Embeddings (RoPE) with arbitrary start-position offsets, Grouped-Query Attention (GQA), and SwiGLU MLP blocks in PyTorch.
   * Verified numerical parity against Hugging Face `Qwen2.5-1.5B-Instruct` (`float16` initial logits max absolute difference: **`0.03711`**, identical top-1 next-token prediction).

2. **Paged KV Cache (`PagedKVCache`)**
   * Eliminated contiguous KV cache fragmentation by dividing GPU KV memory into fixed-size **16-token physical blocks** mapped per request via logical `block_tables`.
   * Verified clean memory lifecycle management with zero leaked blocks (`256/256` free blocks after request completion).

3. **Continuous Batching**
   * Implemented dynamic slot scheduling allowing mixed-length requests to enter and exit active decode batches without padding entire batches to the longest sequence.
   * Verified throughput of **640 generated tokens at 24.1 tokens/sec** during multi-request batched execution.

4. **Chained-Hash Prefix Caching & Reference Counting (`PrefixHasher` + `PrefixEnabledKVCache`)**
   * **Chained Block Hashing:** Computes deterministic hashes over `16`-token blocks chained with parent block hashes so shared system prompts and few-shot prefixes are uniquely identified across requests.
   * **Shifted RoPE Prefill Reuse:** Skips redundant prefill computation on matched prefix blocks (`reused=32/43` to `32/48` tokens) and applies exact positional RoPE offsets to only the uncached suffix tokens.
   * **Reference Counting & LRU Eviction:** Tracks active request references per block (`ref_counts`) and implements `_evict_lru_unreferenced()` to safely reclaim unreferenced cached blocks under memory pressure, returning `Active ref_counts sum: 0` upon completion.

5. **Zero-Sync Scratch-Backed KV Gather (`attach_fast_kv_buffers` & `gather_kv_for_req`)**
   * Replaced per-layer `torch.cat` tensor allocations and per-step CPU-to-GPU block-table list conversions with pre-allocated per-layer KV scratch buffers and GPU-resident block-table tensors (`gpu_bt`).

---

## Key Engineering Findings & Benchmarks

### 1. Numerical Verification vs. Hugging Face (`fp16`)
| Metric | Result | Status |
| :--- | :--- | :--- |
| Initial Logits `max_abs_diff` (`fp16`) | `0.03711` | Verified |
| Hugging Face Top-1 Token | `' How'` | Match |
| Custom Paged Engine Top-1 Token | `' How'` | Match |

### 2. Prefix Caching Prefill Speedup & Decode Latency Breakdown
Tested across 4 requests sharing a 32-token system prefix (`max_new_tokens = 20` per request):

| Request | Prefix Reused | Prefill Latency | Decode Latency (20 toks) | Per-Token Decode | Active Refs Post-Run |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Req 0 (Cold)** | `0 / 43` tokens | `109.4 ms` | `1095.8 ms` | `54.8 ms/tok` | `0` |
| **Req 1 (Warm)** | `32 / 45` tokens | `70.0 ms` (**-36.0%**) | `1078.3 ms` | `53.9 ms/tok` | `0` |
| **Req 2 (Warm)** | `32 / 48` tokens | `71.2 ms` (**-34.9%**) | `1090.3 ms` | `54.5 ms/tok` | `0` |
| **Req 3 (Warm)** | `32 / 43` tokens | `69.0 ms` (**-36.9%**) | `1099.2 ms` | `55.0 ms/tok` | `0` |

### 3. Systems Takeaways from Profiling
* **Prefix caching cuts prefill latency by ~35–37%** even on a short 32-token shared prefix (and scales linearly with longer system prompts/documents).
* **Diagnosing the Decode Bottleneck:** Eliminating `torch.cat` and per-layer CPU-to-GPU block-table transfers removed host-device sync bugs and cleanly bounded memory usage, while keeping single-request (`batch_size=1`) decode around `~54–55 ms/token`. This empirically demonstrates that `batch_size=1` autoregressive decode in eager Python is bound by **28-layer Python kernel-dispatch overhead and GPU HBM memory bandwidth** rather than KV slice concatenation alone.

---

## System Components Breakdown

| Component | Responsibility |
| :--- | :--- |
| `PrefixHasher` | Generates chained block hashes for full `16`-token blocks to enable cross-request prefix sharing. |
| `PrefixEnabledKVCache` | Manages physical GPU K/V block tensors, `block_tables`, `ref_counts`, prefix hash lookup (`match_prefix`), block commitment (`record_tokens_and_commit_blocks`), and LRU eviction. |
| `attach_fast_kv_buffers` | Pre-allocates reusable per-layer K/V scratch tensors and GPU block-table index tensors (`gpu_bt`). |
| `gather_kv_for_req` | Reconstructs contiguous K/V views for GQA attention from non-contiguous physical blocks with zero CPU-to-GPU copies during forward passes. |
| `MyQwenPrefixPaged` | Executes shifted-RoPE prefill and single-token decode steps over the paged KV cache. |
| `profile_fast_request` | Synchronizes CUDA events (`torch.cuda.synchronize()`) to isolate and measure exact prefill vs. decode latency. |

---

## How to Run

1. **Environment Setup**
   * Python 3.10+ with `torch` (CUDA enabled) and `transformers`.
   * GPU with at least 6 GB VRAM (tested on NVIDIA Tesla T4 16 GB).
2. **Load Model Weights**
   * Load `Qwen/Qwen2.5-1.5B-Instruct` in `torch.float16` and map weights into `MyQwenPrefixPaged`.
3. **Initialize Cache & Scratch Buffers**
   ```python
   pool = PrefixEnabledKVCache(
       num_layers=cfg.num_hidden_layers,
       num_blocks=256,
       block_size=16,
       device=device,
       dtype=torch.float16,
       hasher=PrefixHasher(block_size=16),
   )
   attach_fast_kv_buffers(pool)
   ```
4. **Run Prefix-Cached Profiling**
   * Execute `profile_fast_request(...)` across prompts sharing a common prefix to inspect prefix reuse ratios, prefill speedup, decode latency, and final `ref_counts` cleanup.

---

## Roadmap (Remaining ~20%)

- [ ] **Low-Memory LRU Eviction Stress Test:** Run multi-prefix generation under tight block capacity (`num_blocks=12`) to benchmark live eviction under memory pressure.
- [ ] **Decode Throughput Acceleration:** Apply `torch.compile(mode="reduce-overhead")` and batched multi-request decode to amortize Python dispatch and HBM weight-read overhead.
- [ ] **End-to-End Notebook Cleanup:** Consolidate all modules into a clean, top-to-bottom reproducible benchmark script and summary table.
