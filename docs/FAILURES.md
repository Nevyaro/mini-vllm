# Failures, surprises and known weaknesses

This page lists what did not work, what broke while building, and what is still weak.
It is here on purpose: a project that reports only its wins is hard to trust.

## 1. Ideas that did not pay off

| Idea | What happened | Where |
|---|---|---|
| A faster Triton kernel (shared key/value reads and split work) | Correct (4/4 answers match) but **not faster**: 91.4 tokens/s and 58 ms per token, against 94.6 and 51 ms for the simple kernel. Kept only as an experiment. | `experiments/step11_kernel_v2_split_kv.py` |
| Speculative decoding for every kind of text | Only helps when the answer copies the prompt: 93% of guesses right (21.8 to 89.3 tokens/s) when copying, 17% when summarising (22.0 to 28.6), 7% for a free story (21.9 to 22.1). | `v1/step10_speculative_decoding.py` |
| Speculative decoding in the server | Not done: the scheduler handles one new token per user per step, and the guess-and-check pass would need a different path. | Roadmap item 06 |
| Beating plain Hugging Face on time per token in v1 | The paged cache copied blocks together at every step, so v1 was slower per token (58 ms against 39 ms) even though first words arrived much sooner. The Triton kernel only moved it to 51 ms. v2 cut it further (see section 6 of the results). | `docs/RESULTS.md` sections 1, 2, 6 |

## 2. Things that broke while building, and the fix

| Problem | Cause | Fix |
|---|---|---|
| Model download failed with "Temporary failure in name resolution" on Kaggle | Internet was switched off in the notebook settings | Turn **Internet: On** before running step 1 |
| Step 4 matched 3 of 4 answers in float16 | Batching changes the order of floating-point rounding; two near-equal choices can flip. Float32 gives **4/4**. | Not a logic bug. Checks that must be exact are run in float32 (see below) |
| A stress test on a tiny random model showed rare mismatches | Near-tie rounding differences; in float64 every answer matched | Same as above: confirmed by running in float64 |
| A test pool was too small in the prefix-caching test | My test data, not the engine | Made the test pool larger |
| A segmentation fault in the first Triton kernel test | My test data: the block tables were too small for the block size used | Derived block-table sizes from the lengths |
| `v2` server crashed with `CUDA out of memory`, and the client then saw `KeyError: 'choices'` | My first lean decode step made **copies** of the glued weights (about 1.7 GB extra) on a GPU that was already nearly full after steps 7 and 8 | The glued weights now **replace** the originals (the layers point into them), so no extra memory is used. The `KeyError` was only a consequence of the crashed engine |
| `bench_client.py: No such file or directory` in a fresh session | Kaggle sessions start empty; the file is created by a notebook cell | Run the `%%writefile bench_client.py` cell first |
| `GPU Session cap reached` | Kaggle allows one GPU session at a time and the vLLM notebook was still running | Stop the other session first |
| `pip install vllm` printed many dependency errors | The Kaggle image has other packages that pin different versions | These were warnings about packages the project does not use; the server still started. Install vLLM only in a **separate fresh notebook**, because it replaces PyTorch |

## 3. Measurement problems

- **The old arrival test compared different loads.** TPOT depends on how many users decode together. In the arrival test v1 averaged about 5 users at once and v2 about 2.6, so "TPOT 59 to 28 ms" was not a like-for-like comparison. The saturation test (`docs/BENCHMARKING.md`) fixes the load.
- **Re-running the step 9 cell after switching to v2 runs out of memory** (its demo converts the model to float32). Use `new_engine(512)` instead.
- **A benchmark can silently measure the wrong code.** One v2 run was in fact the old decode path because the switch cell had not taken effect; always print `decode_paged is decode_lean` first.
- **Sessions differ.** The gather path took 57.9 ms per step in one session and 74.8 ms in another. Only numbers inside one table are compared (see `docs/RESULTS.md`, section 0).
- **The profiler script overcounts.** `v2/step01_profile_decode.py` prints "GPU busy time", "kernels launched per step" and "GPU idle share" by adding PyTorch operations and the kernels under them.
  The saved output (43.3 ms, 4,787 launches, 25% idle) is therefore too high. The correct figure is about 2,100 launches per step from the `cudaLaunchKernel` count. The script has a note, and the lean-decode check measures launches the correct way.
- **The first benchmark had different token counts** (1,936 to 2,243) because only vLLM ignored the end marker. The saturation test fixes this.
- **The old client counted text pieces, not tokens.** The new client uses exact counts from the server (see `docs/BENCHMARKING.md`).
- **vLLM was measured on a T4.** That is an older GPU limited to float16, so the gap to vLLM may look different on newer hardware.

## 4. Known weaknesses (not fixed)

- **Greedy decoding only.** No temperature, top-p or seeds. This blocks use as a rollout engine for reinforcement learning (roadmap item 03).
- **Notebook-cell code.** The files share variables with each other and cannot be imported or unit-tested directly (roadmap items 04 and 07).
- **No automated tests in the repo.** Checks print `MATCH` or `4/4 match` inside the notebook; there is no CI.
- **Still slower than vLLM.** About half its saturated throughput (roughly 34 ms against 17 ms per token). The remaining cost is probably many small operations and Python in the decode loop (roadmap items 01 and 02).
- **Float16 outputs can differ slightly** between v1 and v2 (1,936 against 1,959 tokens in the benchmark), because rounding differs.
- **One small benchmark.** 32 requests, one model, one GPU, one workload shape. The prefix-caching test is a best case.
- **Server is local only** (`127.0.0.1`), with no authentication and no request limits beyond a maximum of 1,024 new tokens.
- **Pausing re-reads text.** A paused user re-reads its prompt and the words it already wrote when it resumes.
- **Triton on a T4.** Triton does not officially list compute capability 7.5; the kernels ran correctly here, but this may not hold for every Triton version.

## 5. Process lessons

- **Measure before optimising.** v2 started from a profile, which showed that the matrix multiplies were already near the memory limit and the real problem was launch overhead.
  Guessing would have gone to the attention kernel first.
- **Check exactness in float32.** Float16 mismatches are noisy; a float32 check shows whether the logic is right.
- **Keep the repo outside synced folders.** A git rebase failed with "Deletion of directory failed" while the repo lived in a OneDrive folder, probably from file locking; working in a plain folder avoids this.
- **Rename files without spaces.** Image names with spaces and a trailing space broke Markdown links.
- **Write down the session each number came from.** Otherwise two good measurements can look contradictory.
