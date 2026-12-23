# Step 4: continuous batching. Run the Step 1 and Step 3 cells first.
from collections import deque

import torch
import torch.nn.functional as F

MAX_BATCH = 8
EOS = model.generation_config.eos_token_id
EOS_IDS = set(EOS if isinstance(EOS, list) else [EOS])


class Request:
    def __init__(self, prompt, max_new, arrives):
        self.ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
        self.max_new = max_new
        self.arrives = arrives  # the step at which this user shows up
        self.output = []
        self.caches = None      # this user's own KV cache, one (k, v) per layer

    def length(self):
        return self.caches[0][0].shape[2]  # tokens stored in the cache

    def done(self):
        return len(self.output) >= self.max_new or (
            len(self.output) > 0 and self.output[-1] in EOS_IDS)


def rope_at(x, pos):
    """Like rope() in Step 3, but every user can be at a different position."""
    freq = 1.0 / THETA ** (torch.arange(0, HEAD_DIM, 2, device=x.device).float() / HEAD_DIM)
    angle = pos[:, None].float() * freq
    angle = torch.cat([angle, angle], dim=-1)[:, None, None, :]
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    half1, half2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-half2, half1], dim=-1) * sin


def decode_batch(batch):
    """Produce one new token for every running user, all in one model pass."""
    B = len(batch)
    lengths = [r.length() for r in batch]
    longest = max(lengths)
    pos = torch.tensor(lengths, device=model.device)

    # mask: True = real token, False = padding that must be ignored
    mask = torch.zeros(B, 1, 1, longest + 1, dtype=torch.bool, device=model.device)
    for i, n in enumerate(lengths):
        mask[i, ..., longest - n:] = True

    x = mine.model.embed_tokens(torch.tensor([[r.output[-1]] for r in batch], device=model.device))

    for li, layer in enumerate(mine.model.layers):
        a = layer.self_attn
        h = layer.input_layernorm(x)
        q = a.q_proj(h).view(B, 1, HEADS, HEAD_DIM).transpose(1, 2)
        k = a.k_proj(h).view(B, 1, KV_HEADS, HEAD_DIM).transpose(1, 2)
        v = a.v_proj(h).view(B, 1, KV_HEADS, HEAD_DIM).transpose(1, 2)
        q, k = rope_at(q, pos), rope_at(k, pos)

        # caches have different lengths, so pad the short ones on the left
        old_k = torch.cat([F.pad(r.caches[li][0], (0, 0, longest - n, 0))
                           for r, n in zip(batch, lengths)])
        old_v = torch.cat([F.pad(r.caches[li][1], (0, 0, longest - n, 0))
                           for r, n in zip(batch, lengths)])
        k = torch.cat([old_k, k], dim=2)
        v = torch.cat([old_v, v], dim=2)

        # give each user back their own part of the cache
        for i, (r, n) in enumerate(zip(batch, lengths)):
            r.caches[li] = (k[i:i + 1, :, longest - n:], v[i:i + 1, :, longest - n:])

        repeat = HEADS // KV_HEADS
        out = F.scaled_dot_product_attention(
            q, k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1),
            attn_mask=mask)
        x = x + a.o_proj(out.transpose(1, 2).reshape(B, 1, -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))

    logits = mine.lm_head(mine.model.norm(x[:, -1]))
    for r, t in zip(batch, logits.argmax(dim=-1).tolist()):
        r.output.append(t)


@torch.no_grad()
def serve(requests):
    """The scheduler: let users join and leave the batch at every step."""
    waiting = deque(sorted(requests, key=lambda r: r.arrives))
    running, step = [], 0
    while waiting or running:
        # 1. admit new users if there is room
        while waiting and waiting[0].arrives <= step and len(running) < MAX_BATCH:
            r = waiting.popleft()
            logits, r.caches = mine(r.ids, [None] * cfg.num_hidden_layers)  # prefill
            r.output.append(logits.argmax(dim=-1).item())
            print(f"step {step}: user joined   ({len(running) + 1} running)")
            running.append(r)
        # 2. remove finished users, so their place is free at once
        for r in [r for r in running if r.done()]:
            running.remove(r)
            print(f"step {step}: user finished ({len(running)} running)")
        # 3. one new token for everyone still running
        if running:
            decode_batch(running)
        step += 1


requests = [
    Request("Explain how a computer works in simple words.", 60, arrives=0),
    Request("What is the capital of India?", 20, arrives=0),
    Request("Write three tips for studying well.", 40, arrives=5),
    Request("Why is the sky blue?", 30, arrives=30),
]
serve(requests)

# check: batching must not change anyone's answer
same = sum(r.output == my_generate(r.ids, r.max_new) for r in requests)
print(f"{same}/{len(requests)} answers match the one-user-at-a-time result")
