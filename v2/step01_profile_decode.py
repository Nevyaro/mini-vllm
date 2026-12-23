# NOTE: the lines 'GPU busy time', 'GPU kernels launched per step' and 'GPU idle share' add up PyTorch
# operations AND the kernels under them, so they are overcounted. Trust the wall time per step and the
# cudaLaunchKernel count in the CPU table instead (about 2,100 launches per step for v1).
# run only the Step 1, 3, 4, 5 and 6 cells.
# v2 step 1: where do the 59 ms per token go?
import time

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

if globals().get("ENGINE") is not None:  # stop the Step 9 server if it is running
    ENGINE.stop()

ON_GPU = torch.cuda.is_available()


def sync():
    if ON_GPU:
        torch.cuda.synchronize()


mine.half()
saved_eos = set(EOS_IDS)
EOS_IDS.clear()
work = make_workload()
pool = Pool(512)
batch = [Request(p, 10 ** 6, 0.0) for p, _, _ in work[:MAX_BATCH]]  # 8 users, as in the benchmark
with torch.no_grad():
    for r in batch:
        r.output, r.times, r.blocks, r.n = [], [], [], 0
        prefill(pool, r)


def one_step():
    for r in batch:  # give a user a new block when the last one is full
        if r.n == len(r.blocks) * BLOCK:
            r.blocks.append(pool.free.pop())
    decode_paged(pool, batch)


# 1. wall-clock time of one decode step for 8 users
with torch.no_grad():
    for _ in range(5):
        one_step()  # warm-up
    sync()
    times = []
    for _ in range(40):
        t0 = time.perf_counter()
        one_step()
        sync()
        times.append((time.perf_counter() - t0) * 1000)
wall = float(np.median(times))

# 2. what the GPU was doing during 10 steps
STEPS = 10
activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if ON_GPU else [])
with torch.no_grad(), profile(activities=activities) as prof:
    for _ in range(STEPS):
        one_step()
    sync()
events = prof.key_averages()


def gpu_time(e):  # microseconds; the attribute name depends on the PyTorch version
    return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0) or 0


gpu_ms = sum(gpu_time(e) for e in events) / 1000 / STEPS
kernels = sum(e.count for e in events if gpu_time(e) > 0) / STEPS
weights_gb = sum(p.numel() * p.element_size() for p in mine.parameters()) / 1e9

print(f"\nwall time per decode step (8 users): {wall:.1f} ms")
print(f"GPU busy time per step:               {gpu_ms:.1f} ms")
print(f"GPU kernels launched per step:        {kernels:.0f}")
print(f"model weights: {weights_gb:.2f} GB -> reading them once at 320 GB/s takes about {weights_gb / 320 * 1000:.1f} ms")
if wall > 0:
    print(f"GPU idle share of the step:           {max(0.0, 1 - gpu_ms / wall) * 100:.0f}%")

print("\nTop 12 GPU kernels (per 10 steps):")
for e in sorted(events, key=gpu_time, reverse=True)[:12]:
    print(f"  {gpu_time(e) / 1000:8.1f} ms  x{e.count:<5} {e.key[:70]}")

print("\nTop 8 CPU operations by their own time (per 10 steps):")
for e in sorted(events, key=lambda e: e.self_cpu_time_total, reverse=True)[:8]:
    print(f"  {e.self_cpu_time_total / 1000:8.1f} ms  x{e.count:<5} {e.key[:70]}")

EOS_IDS.update(saved_eos)
