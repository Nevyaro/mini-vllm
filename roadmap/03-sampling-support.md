# 03: Sampling support

**Why.** The engine is greedy only. Chat use needs temperature and top-p, and reinforcement learning rollouts (project 2) need sampled answers and their log-probabilities.

**What.** Add temperature, top-p, top-k, a seed per request, and optional log-probabilities of the chosen tokens.

**How.**
- Sample on the GPU from the logits per user, with a per-request random generator.
- Keep greedy as the default so existing results do not change.
- Expose the options in the API request body.

**How it will be measured.** Greedy results must stay identical. For sampling, check that the same seed gives the same answer and that the sampled distribution matches Hugging Face on a small test.

**Risks.** Sampling inside batches makes exact reproduction harder in float16. Speculative decoding would need rejection sampling (see item 06).

**Effort.** 1 to 2 days (estimate).
