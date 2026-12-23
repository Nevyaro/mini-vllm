# 06: Speculative decoding in the server

**Why.** Prompt-lookup speculative decoding gave 21.8 to 89.3 tokens/s on copy-heavy text, but it works only for one request outside the server.

**What.** Let the scheduler verify several guessed tokens per user in one step.

**How.**
- Treat a user with K guesses as K+1 query tokens in one step (similar to chunked prefill).
- Accept the longest matching prefix and roll the cache back for rejected tokens.
- Turn it on only when a prompt-lookup match exists.

**How it will be measured.** Acceptance rate and tokens per second on copy-heavy, summary and free-story prompts, as in the original test. Output must equal the non-speculative output (greedy).

**Risks.** The Triton kernel handles one query token per user, so it needs a multi-token version or a fallback path. Rolling back paged blocks needs care.

**Effort.** 3 to 5 days (estimate).
