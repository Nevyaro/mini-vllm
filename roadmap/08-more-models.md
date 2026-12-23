# 08: More models

**Why.** The engine is written and checked for one model (Qwen2.5-1.5B-Instruct, 28 layers, 12 heads, 2 key/value heads). That is thin evidence of generality.

**What.** Read sizes from the model config instead of fixed numbers, then try a second family, for example a Llama-style model of similar size.

**How.**
- Replace any hard-coded layer, head or size values.
- Handle differences (rotary details, bias terms, tied weights).
- Check each model against Hugging Face output in float32.

**How it will be measured.** The correctness check per model; then the same benchmark.

**Risks.** Bigger models do not fit on a T4 with the cache; stay near 1 to 3 billion parameters. Some models need bfloat16, which the T4 does not support.

**Effort.** 2 to 4 days (estimate).
