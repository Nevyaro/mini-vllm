# Step 10: speculative decoding (prompt lookup). Run the Step 1 and Step 3 cells first.
import time

import torch
import torch.nn.functional as F

K = 4  # most guessed words checked in one step

_eos = model.generation_config.eos_token_id
SPEC_EOS = set(_eos if isinstance(_eos, list) else [_eos])


def forward_all(ids, caches):
    """Like your Step 3 forward pass, but returns the model's scores for EVERY new position."""
    T = ids.shape[1]
    past = 0 if caches[0] is None else caches[0][0].shape[2]
    # each new token sees all old tokens, plus the new tokens before it (not after it)
    mask = torch.ones(T, past + T, dtype=torch.bool, device=ids.device)
    mask[:, past:] = torch.ones(T, T, dtype=torch.bool, device=ids.device).tril()
    x = mine.model.embed_tokens(ids)
    new_caches = []
    for layer, cache in zip(mine.model.layers, caches):
        a = layer.self_attn
        h = layer.input_layernorm(x)
        q = a.q_proj(h).view(1, T, HEADS, HEAD_DIM).transpose(1, 2)
        k = a.k_proj(h).view(1, T, KV_HEADS, HEAD_DIM).transpose(1, 2)
        v = a.v_proj(h).view(1, T, KV_HEADS, HEAD_DIM).transpose(1, 2)
        q, k = rope(q, past), rope(k, past)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        repeat = HEADS // KV_HEADS
        out = F.scaled_dot_product_attention(
            q, k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1), attn_mask=mask)
        x = x + a.o_proj(out.transpose(1, 2).reshape(1, T, -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
        new_caches.append((k, v))
    return mine.lm_head(mine.model.norm(x)), new_caches


def propose(tokens, k):
    """Guess the next words by finding the same last few words earlier in the text."""
    for n in (3, 2, 1):  # try the longest match first
        if len(tokens) <= n:
            continue
        tail = tokens[-n:]
        for i in range(len(tokens) - n - 1, -1, -1):  # the most recent match first
            if tokens[i:i + n] == tail:
                return tokens[i + n:i + n + k]
    return []


@torch.no_grad()
def spec_generate(ids, max_new, k=K):
    """Greedy decoding that checks several guessed words in ONE model pass."""
    tokens = ids[0].tolist()
    logits, caches = forward_all(ids, [None] * cfg.num_hidden_layers)  # prefill
    out = [logits[0, -1].argmax().item()]
    tokens.append(out[0])
    steps = proposed = accepted = 0
    while len(out) < max_new and out[-1] not in SPEC_EOS:
        draft = propose(tokens, k)
        past = caches[0][0].shape[2]
        inp = torch.tensor([[out[-1]] + draft], device=ids.device)
        logits, new = forward_all(inp, caches)
        pred = logits[0].argmax(dim=-1).tolist()  # pred[j] = the model's own choice after inp[:j+1]
        a = 0
        while a < len(draft) and pred[a] == draft[a]:  # keep guesses only while the model agrees
            a += 1
        got = draft[:a] + [pred[a]]  # the agreed guesses, plus one word the model chose itself
        keep = past + a + 1  # throw away the KV notes of the wrong guesses
        caches = [(kk[:, :, :keep], vv[:, :, :keep]) for kk, vv in new]
        for t in got:
            out.append(t)
            if t in SPEC_EOS or len(out) >= max_new:
                break
        tokens += out[len(tokens) - ids.shape[1]:]
        steps += 1
        proposed += len(draft)
        accepted += a
    return out, {"steps": steps, "proposed": proposed, "accepted": accepted}


def encode(text):
    prompt = tok.apply_chat_template([{"role": "user", "content": text}],
                                     add_generation_prompt=True, tokenize=False)
    return tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)


def timed(fn, *args):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn(*args)
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


story = ("The Solar System has eight planets. Mercury is the closest planet to the Sun. Venus is the "
         "hottest planet. Earth is the only planet known to have life. Mars is called the red planet. "
         "Jupiter is the largest planet. Saturn is famous for its rings. Uranus spins on its side. "
         "Neptune is the farthest planet from the Sun.")
prompts = {
    "copy text": "Repeat the following text exactly, word for word:\n\n" + story,
    "summarise": "Here is some text:\n\n" + story + "\n\nList the planets in it, one per line, "
                 "with one fact each, using the words of the text.",
    "free story": "Write a short story about a robot who learns to paint.",
}
MAX_NEW = 100

# check (float32): guessing must never change the answer
mine.float()
for name, text in prompts.items():
    ids = encode(text)
    with torch.no_grad():
        plain = my_generate(ids, MAX_NEW)
    fast, _ = spec_generate(ids, MAX_NEW)
    print(f"{name:11} same answer as normal decoding: {plain == fast}")

# speed (float16): one user, the middle of 3 runs
mine.half()
print(f"\n{'prompt':11} {'normal tok/s':>12} {'guessing tok/s':>15} {'guesses right':>14} {'words/step':>11} {'same':>6}")
for name, text in prompts.items():
    ids = encode(text)
    with torch.no_grad():
        timed(my_generate, ids, 10)   # warm-up
        timed(spec_generate, ids, 10)
        plain_runs = [timed(my_generate, ids, MAX_NEW) for _ in range(3)]
        spec_runs = [timed(spec_generate, ids, MAX_NEW) for _ in range(3)]
    plain, plain_t = sorted(plain_runs, key=lambda r: r[1])[1]
    (fast, stats), fast_t = sorted(spec_runs, key=lambda r: r[1])[1]
    rate = stats["accepted"] / max(stats["proposed"], 1)
    per_step = (len(fast) - 1) / max(stats["steps"], 1)
    print(f"{name:11} {len(plain) / plain_t:12.1f} {len(fast) / fast_t:15.1f} {rate:13.0%} "
          f"{per_step:11.2f} {str(plain == fast):>6}")
