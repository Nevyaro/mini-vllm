# 04: Tests and CI

**Why.** Correctness checks currently live in notebook cells and print results. Nothing runs automatically.

**What.** A `tests/` folder with pytest tests, run by GitHub Actions on every push.

**How.**
- Use a tiny random Qwen2 model on CPU (already used for development) so tests run in seconds without a GPU.
- Test: engine output equals plain model output in float32; paging with pauses; prefix cache reuse; Triton kernel under `TRITON_INTERPRET=1`.
- Needs item 07 first, or tests will have to import code from notebook-style files.

**How it will be measured.** Tests pass in CI. A deliberately broken change makes a test fail.

**Risks.** The Triton interpreter is slow; keep trial counts small.

**Effort.** 1 to 2 days (estimate).
