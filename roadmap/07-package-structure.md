# 07: Package structure

**Why.** The step files share variables and are meant to be run as notebook cells. They cannot be imported or tested on their own.

**What.** Turn the code into a small package, for example `mini_vllm/` with `model.py`, `cache.py`, `scheduler.py`, `kernels.py`, `server.py`, plus a `pyproject.toml`.

**How.**
- Keep `v1/` and `v2/` as the history; build the package from the final v2 code.
- Move step by step, running the 4/4 float32 check after each move.
- Add a command-line entry to start the server.

**How it will be measured.** Same results as v2 in the same session; the package imports on a machine with no GPU.

**Risks.** Refactoring can silently change behaviour; keep the checks running throughout.

**Effort.** 2 to 3 days (estimate).
