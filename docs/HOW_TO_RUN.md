# How to run

Everything was built and measured on a **free Kaggle notebook with one T4 GPU**. These steps reproduce it.

## Setup

1. Open Kaggle, create a notebook, set **Accelerator: GPU T4** and **Internet: On**.
2. Add each `.py` file to a notebook cell and run the cells in order. The files share variables (model, tokenizer, cache), so run them in the **same session**. The finished notebook is `notebooks/mini-vllm-project-01.ipynb`.
3. Keep tokens out of the code. If you ever need a Hugging Face token, store it in Kaggle **Secrets**, never in a file. The model used here (Qwen2.5-1.5B-Instruct) needs no token.

## Order

| Order | File | What it does |
|---|---|---|
| 1 | `v1/step01_baseline.py` | Loads the model and measures plain Hugging Face speed |
| 2 | `v1/step02_generation_loop.py` | Own generation loop with a KV cache |
| 3 | `v1/step03_forward_pass.py` | Own forward pass |
| 4 | `v1/step04_continuous_batching.py` | Continuous batching |
| 5 | `v1/step05_benchmark.py` | Benchmark against Hugging Face |
| 6 | `v1/step06_paged_kv_cache.py` | Paged KV cache |
| 7 | `v1/step07_chunked_prefill.py` | Chunked prefill |
| 8 | `v1/step08_prefix_caching.py` | Prefix caching |
| 9 | `v1/step09_api_server.py` | Streaming server on port 8000 |
| 10 | `v1/step10_speculative_decoding.py` | Prompt-lookup speculative decoding |
| 11 | `v1/step11_triton_kernel.py` | Triton paged-attention kernel |
| 12 | `v2/step01_profile_decode.py` | Profiles one decode step (read the overcount note in the file) |
| 13 | `v2/step02_lean_decode.py` | Lean decode step: fewer launches, fused weights |

`experiments/step11_kernel_v2_split_kv.py` is optional.

## Benchmark the server

The client has two modes (`arrival` and `saturation`) and counts exact tokens. The full protocol, including running vLLM in the same session, is in [BENCHMARKING.md](BENCHMARKING.md).

## Compare with vLLM

Use a **separate fresh notebook** (installing vLLM replaces PyTorch, so it breaks the first one):

```
pip install -q vllm
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-1.5B-Instruct \
  --dtype half --max-num-seqs 8 --max-model-len 2048 --port 8001
```

Then run the same client with `--ignore-eos` against port 8001.

## Common errors

| Message | Fix |
|---|---|
| `Temporary failure in name resolution` | Internet is off in the notebook settings |
| `GPU Session cap reached` | Stop your other GPU session |
| `bench_client.py: No such file` | Run the cell that writes the file first (sessions start empty) |
| `CUDA out of memory` after steps 1 to 8 | Free old variables (`gc.collect()`, `torch.cuda.empty_cache()`) or restart and run only what you need |
