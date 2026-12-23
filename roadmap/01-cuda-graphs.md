# 01: CUDA graphs

**Why.** After v2 the decode step takes about 26 ms in-process with 434 kernel launches. Over HTTP v2 takes about 34 ms per token and vLLM about 17 ms. A large part of what is left is launch overhead and Python work between kernels.

**What.** Record the decode step once per batch size (1 to 8) as a CUDA graph and replay it.

**How.**
- Use static input buffers (token ids, positions, block tables, lengths) that are updated in place.
- Make sure no step changes tensor shapes or allocates memory.
- Capture one graph per batch size; pad smaller batches.
- Keep the non-graph path as a fallback and for checks.

**How it will be measured.** Same HTTP benchmark and the same three-run protocol as v2, in one session. The 4/4 float32 check must still pass.

**Risks.** The block-table length varies per user, so the kernel needs a fixed upper bound. Graphs on a T4 use extra memory. The gain may be small if launch overhead is no longer the limit; check with the profiler first.

**Effort.** 1 to 2 days (estimate).
