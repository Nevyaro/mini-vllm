# 02: Fuse small operations

**Why.** The lean step already fuses the q/k/v and gate/up matrix multiplies. Many tiny operations remain (adds, rotary, activation, cache writes).

**What.** Write Triton kernels for the biggest remaining groups, for example rotary plus cache write, or activation times gate.

**How.**
- Re-run the profiler and rank operations by launch count and time.
- Fuse one group at a time; keep the old version for comparison.
- Check each fusion against the unfused output.

**How it will be measured.** Launches per step and milliseconds per step in-process, then the HTTP benchmark.

**Risks.** Each fusion may save under 1 ms. Stop when gains are below noise. Do the profiler overcount fix first (see `docs/FAILURES.md`).

**Effort.** 2 to 4 days (estimate).
