# 05: Wider benchmarks

**Status:** the saturation test is done (see [docs/RESULTS.md](../docs/RESULTS.md), section 6). Still open: longer prompts, shared-prefix traffic, a pool small enough to force pauses.

**Why.** The current numbers come from 32 requests of one shape on one GPU.

**What.** Several workloads: short prompts, long prompts, mixed lengths, different numbers of simultaneous users (1, 2, 4, 8), shared-prefix traffic.

**How.**
- Extend `bench/bench_client.py` with a workload option and a results file (CSV).
- Run v1, v2 and vLLM in the same session for each workload.
- Report time to first word, time per token, p50 and p99, and tokens per second.

**How it will be measured.** The benchmark is the measurement. Report all workloads, including those where vLLM wins by a lot.

**Risks.** Free GPU time is limited (about 30 hours a week on Kaggle), and sessions differ, so keep each comparison inside one session.

**Effort.** 1 day (estimate).
