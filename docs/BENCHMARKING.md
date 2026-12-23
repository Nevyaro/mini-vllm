# Benchmarking protocol (v2 of the benchmark)

The first benchmark (`docs/RESULTS.md`, section 6) had four weaknesses. This page is the fix. The measured results are in `RESULTS.md`, section 6.

| Weakness of the first benchmark | Fix in `bench/bench_client.py` |
|---|---|
| 32 requests arrived over 20 s, so throughput was limited by arrival rate, not by the GPU | `--mode saturation`: all requests are ready at t=0, and at most C (8, 16, 32) are in flight. The server never waits for work |
| mini-vLLM stopped at the end-of-answer marker (1,936 and 1,959 tokens), vLLM ignored it (2,243) | mini-vLLM now accepts `ignore_eos` like vLLM. Use `--ignore-eos` on both. The client prints `tokens=got/asked`, which must be equal |
| Tokens were counted as streamed text pieces | Tokens come from the server's `usage.completion_tokens` (`stream_options.include_usage`, supported by both servers). If a server sends no usage, the run is marked `approx` |
| No memory numbers | Peak GPU memory (nvidia-smi), peak KV blocks in use, how full those blocks were, preemptions |
| Servers measured in different sessions | One session, back to back (see below) |

## Exact token counts

One difference to know about: with `--ignore-eos`, every answer has exactly the requested length on both servers, so the counts match. Without it, mini-vLLM does not count the end marker as a token and vLLM may, so do not compare those runs.

## Memory numbers (mini-vLLM)

The server's `/metrics` now reports, since the last `POST /metrics/reset` (the client does this before each run):

| Metric | Meaning |
|---|---|
| `peak_kv_blocks_active` / `kv_blocks_total` | The most blocks used by running requests at once. Blocks that only hold remembered prefixes are not counted |
| `peak_kv_blocks_used_incl_cached` | Same, but including those remembered blocks |
| `kv_token_slots_filled_at_peak` | Tokens really stored at that moment (a block shared by several users counts once). Divided by blocks times 16 it shows how full the blocks were |
| `preemptions_total` | How many times a request was paused to free blocks |
| `peak_running_requests` | Most requests decoding together |
| `kv_pool_bytes` | Size of the KV pool |
| `gpu_peak_allocated_bytes`, `gpu_peak_reserved_bytes` | PyTorch's peak GPU memory |

For vLLM the client reads `vllm:kv_cache_usage_perc` (or `vllm:gpu_cache_usage_perc` in older versions) and `vllm:num_preemptions_total` from its Prometheus `/metrics`. Metric names change between vLLM versions; if a value is missing, check `curl localhost:8001/metrics`.

**How to read GPU memory.** `nvidia-smi` includes the CUDA context, leftover variables from earlier notebook cells, and, for vLLM, a pool it reserves up front (90% of the GPU by default). So peak GPU memory is not a fair "who is more efficient" number. The fair memory numbers are KV use (fraction of the pool) and preemptions. Say so when you report it.

## Running it in ONE Kaggle session

vLLM replaces PyTorch, so it cannot share a Python process with mini-vLLM. Instead run them one after the other in the same notebook session, with a kernel restart in between (files in `/kaggle/working` survive a restart).

**Part 1: mini-vLLM v1, then v2**

1. Run steps 1, 3, 4, 5, 6, 7, 8, then step 9 (the server).
2. Run the `%%writefile bench_client.py` and `%%writefile compare.py` cells.
3. v1:
   ```
   !python bench_client.py --url http://127.0.0.1:8000 --model mini-vllm --name v1 --ignore-eos --mode saturation --concurrency 8 16 32 --json v1.json
   ```
4. Run the v2 step 2 cell, then the switch cell (`decode_paged = decode_lean`, `build_fused()`, `new_engine(512)`). It must print `decode_lean True`. **Do not re-run the step 9 cell:** its demo converts the model to float32 and runs out of GPU memory once the fused weights exist, and it leaves the model half-converted.
5. v2:
   ```
   !python bench_client.py --url http://127.0.0.1:8000 --model mini-vllm --name v2 --ignore-eos --mode saturation --concurrency 8 16 32 --json v2.json
   ```
6. Run v1 again with `decode_paged = original_decode; new_engine(512)` and `--name v1b --json v1b.json`. If v1b differs a lot from v1, the machine drifted during the session and the v1 to v2 comparison is not trustworthy.
7. Optional, for the old light-load numbers with exact tokens: add `--mode arrival`.

**Part 2: vLLM**

7. Restart the kernel (Run, then Restart session). Keep `v1.json`, `v2.json`.
8. Install and start vLLM:
   ```
   !pip install -q vllm
   import subprocess
   proc = subprocess.Popen("python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-1.5B-Instruct --dtype half --max-num-seqs 8 --max-model-len 2048 --port 8001 > vllm.log 2>&1", shell=True)
   ```
   Wait until `vllm.log` shows the server is running (`!tail -3 vllm.log`).
9. Run the client again (`bench_client.py` is still in `/kaggle/working`; if it is missing, run its `%%writefile` cell again):
   ```
   !python bench_client.py --url http://127.0.0.1:8001 --model Qwen/Qwen2.5-1.5B-Instruct --name vllm --ignore-eos --mode saturation --concurrency 8 16 32 --json vllm.json
   ```
10. Print the table:
    ```
    !python compare.py v1.json v2.json vllm.json
    ```

`--max-num-seqs 8` gives vLLM the same batch size limit as mini-vLLM (`MAX_BATCH=8`). That makes C=16 and C=32 test queueing for both. Two optional extra rows, **clearly labelled** if you report them:
- vLLM with the default `--max-num-seqs` (shows its headroom at C=16 and C=32).
- vLLM with `--enforce-eager` (turns off its CUDA graphs: shows how much of the remaining gap is launch overhead, which is roadmap item 01).


## Checks before you trust a run

- `tokens=got/asked` is equal for every server (both used `--ignore-eos`) and not marked `approx`.
- The three runs of one setting are close to each other (a few percent). If one is far off, re-run it.
- Everything ran in one session; do not mix JSON files from different sessions in one table.
