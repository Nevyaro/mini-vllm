# Step 6: paged KV cache. Run the Step 1, 3, 4 and 5 cells first.
import time
from collections import deque

import torch
import torch.nn.functional as F

BLOCK = 16  # tokens stored in one block


class Pool:
    """One big KV memory, made once and cut into blocks that users borrow."""
    def __init__(self, num_blocks):
        dtype = next(mine.parameters()).dtype
        shape = (cfg.num_hidden_layers, num_blocks, KV_HEADS, BLOCK, HEAD_DIM)
        self.k = torch.zeros(shape, dtype=dtype, device=model.device)
        self.v = torch.zeros(shape, dtype=dtype, device=model.device)
        self.total = num_blocks
        self.free = list(range(num_blocks))
        self.peak, self.preemptions = 0, 0

    def release(self, r):
        self.free += r.blocks
        r.blocks, r.n = [], 0


def prefill(pool, r):
    """Read the prompt (plus any words already written, if this user was paused)."""
    past = torch.tensor([r.output], dtype=r.ids.dtype, device=model.device)
    ids = torch.cat([r.ids, past], dim=1)
    need = ids.shape[1] // BLOCK + 1
    if need > len(pool.free):
        return False  # no room yet: stay in the queue
    logits, caches = mine(ids, [None] * cfg.num_hidden_layers)
    r.blocks = [pool.free.pop() for _ in range(need)]
    r.n = ids.shape[1]
    for li, (k, v) in enumerate(caches):
        for b, start in enumerate(range(0, r.n, BLOCK)):
            end = min(start + BLOCK, r.n)
            pool.k[li, r.blocks[b], :, :end - start] = k[0, :, start:end]
            pool.v[li, r.blocks[b], :, :end - start] = v[0, :, start:end]
    r.output.append(logits.argmax(dim=-1).item())
    return True


def decode_paged(pool, batch):
    """One new token for every running user, reading the KV cache from blocks."""
    B = len(batch)
    most = max(len(r.blocks) for r in batch)
    width = most * BLOCK
    # block table: which pool blocks belong to each user (0 is filler, hidden by the mask)
    table = torch.tensor([r.blocks + [0] * (most - len(r.blocks)) for r in batch], device=model.device)
    pos = torch.tensor([r.n for r in batch], device=model.device)
    new_block = torch.tensor([r.blocks[r.n // BLOCK] for r in batch], device=model.device)
    offset = pos % BLOCK

    mask = torch.zeros(B, 1, 1, width + 1, dtype=torch.bool, device=model.device)
    for i, r in enumerate(batch):
        mask[i, ..., :r.n] = True
    mask[..., width] = True  # the new token itself

    x = mine.model.embed_tokens(torch.tensor([[r.output[-1]] for r in batch], device=model.device))
    for li, layer in enumerate(mine.model.layers):
        a = layer.self_attn
        h = layer.input_layernorm(x)
        q = a.q_proj(h).view(B, 1, HEADS, HEAD_DIM).transpose(1, 2)
        k = a.k_proj(h).view(B, 1, KV_HEADS, HEAD_DIM).transpose(1, 2)
        v = a.v_proj(h).view(B, 1, KV_HEADS, HEAD_DIM).transpose(1, 2)
        q, k = rope_at(q, pos), rope_at(k, pos)

        # collect each user's blocks, in order, then add the new token at the end
        old_k = pool.k[li][table].permute(0, 2, 1, 3, 4).reshape(B, KV_HEADS, width, HEAD_DIM)
        old_v = pool.v[li][table].permute(0, 2, 1, 3, 4).reshape(B, KV_HEADS, width, HEAD_DIM)
        all_k = torch.cat([old_k, k], dim=2)
        all_v = torch.cat([old_v, v], dim=2)

        # store only the new token: nothing old is copied back
        pool.k[li][new_block, :, offset] = k[:, :, 0]
        pool.v[li][new_block, :, offset] = v[:, :, 0]

        repeat = HEADS // KV_HEADS
        out = F.scaled_dot_product_attention(
            q, all_k.repeat_interleave(repeat, dim=1), all_v.repeat_interleave(repeat, dim=1),
            attn_mask=mask)
        x = x + a.o_proj(out.transpose(1, 2).reshape(B, 1, -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))

    logits = mine.lm_head(mine.model.norm(x[:, -1]))
    for r, t in zip(batch, logits.argmax(dim=-1).tolist()):
        r.output.append(t)
        r.n += 1


@torch.no_grad()
def serve_paged(requests, pool):
    waiting = deque(sorted(requests, key=lambda r: r.arrives))
    for r in waiting:
        r.output, r.times, r.blocks, r.n = [], [], [], 0
    running = []
    start = time.perf_counter()

    def clock():
        return time.perf_counter() - start

    def finish():
        for r in [r for r in running if r.done()]:
            running.remove(r)
            pool.release(r)

    def pause(r):  # preemption: give back the blocks and wait in the queue again
        pool.release(r)
        pool.preemptions += 1
        waiting.appendleft(r)

    while waiting or running:
        # 1. admit users who have arrived, if there is room
        while waiting and waiting[0].arrives <= clock() and len(running) < MAX_BATCH:
            r = waiting[0]
            if not prefill(pool, r):
                if not running:
                    raise RuntimeError("pool too small for this request")
                break
            waiting.popleft()
            r.times.append(clock())
            running.append(r)
        finish()
        # 2. make sure everyone has a slot for one more token
        i = 0
        while i < len(running):
            r = running[i]
            if r.n == len(r.blocks) * BLOCK:
                while not pool.free and len(running) > i + 1:
                    pause(running.pop())  # pause the newest user first
                if not pool.free:
                    pause(running.pop(i))
                    break
                r.blocks.append(pool.free.pop())
            i += 1
        pool.peak = max(pool.peak, pool.total - len(pool.free))
        # 3. decode
        if running:
            decode_paged(pool, running)
            now = clock()
            for r in running:
                r.times.append(now)
            finish()
        elif waiting:
            time.sleep(max(0.0, waiting[0].arrives - clock()))


saved_eos = set(EOS_IDS)

# check 1: same answers as one-at-a-time, with a big pool and with a very small one
mine.float()
prompts = ["Explain how a computer works in simple words.", "What is the capital of India?",
           "Write three tips for studying well.", "Why is the sky blue?"]
for blocks in [512, 10]:
    reqs = [Request(p, 50, 0.0) for p in prompts]
    pool = Pool(blocks)
    serve_paged(reqs, pool)
    with torch.no_grad():
        same = sum(r.output == my_generate(r.ids, r.max_new) for r in reqs)
    print(f"pool={blocks} blocks: {same}/4 match, peak used={pool.peak}, pauses={pool.preemptions}, "
          f"all returned={len(pool.free) == pool.total}")

# check 2: the Step 5 benchmark again
mine.half()
EOS_IDS.clear()
work = make_workload()
serve_paged([Request(p, 8, 0.0) for p, _, _ in work[:MAX_BATCH]], Pool(512))  # warm-up
reqs = [Request(*w) for w in work]
pool = Pool(512)
serve_paged(reqs, pool)
report("paged", [(r.arrives, r.times) for r in reqs])
EOS_IDS.update(saved_eos)
