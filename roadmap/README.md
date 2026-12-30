# Roadmap

| Area | State |
|---|---|
| Package, sampling, API key, limits, timeouts | Written, tested on CPU. Needs the GPU run (docs/GPU_RUN.md) |
| Tests and CI | 18 CPU tests plus a GitHub Actions workflow |
| Wider benchmarks (lengths, concurrency to 128, second model) | Scripts written, **not measured yet** |
| Preemption by swapping to CPU | Written and checked on CPU, **speed not measured on GPU** |
| [CUDA graphs](01-cuda-graphs.md) | Not started |
| [Fuse small operations](02-fused-small-operations.md) | Not started |
| [Speculative decoding in the server](06-speculative-decoding-in-server.md) | Not started |
| More model families | Not started |

Not planned here: 7B and larger models (they do not fit on a T4 with a cache), several GPUs, multi-model serving.
