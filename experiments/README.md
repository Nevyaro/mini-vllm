# Experiments

Ideas that were built and measured but are **not** part of the main engine.

| File | Idea | Result |
|---|---|---|
| `step11_kernel_v2_split_kv.py` | A second Triton attention kernel that splits the work across more programs | Correct (4/4 answers match), but not faster: 91.4 tokens/s and 58 ms per token, against 94.6 and 51 ms for the simple kernel |

Why keep it: a measured negative result shows what was tried. See `docs/FAILURES.md`.
