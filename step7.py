# Step 7: chunked prefill. Run the Step 1, 3, 4, 5 and 6 cells first.
import time
from collections import deque

import torch
import torch.nn.functional as F

CHUNK = 256  # most prompt tokens read in one step


def prefill_chunk(pool, r):
    """Read the next piece of r's prompt, on top of what is already in its blocks."""
    ids = r.todo[r.n:r.n + CHUNK_NOW].unsqueeze(0)
    T, n = ids.shape[1], r.n
    table = torch.tensor(r.blocks, device=model.device)
    pos = torch.arange(n, n + T, device=model.device)
    block, offset = table[pos // BLOCK], pos % BLOCK

    # a token sees everything before the chunk, plus earlier tokens inside the chunk
    mask = torch.ones(T, n + T, dtype=torch.bool, device=model.device)
    mask[:, n:] = torch.ones(T, T, dtype=torch.bool, device=model.device).tril()

    x = mine.model.embed_tokens(ids)
    for li, layer in enumerate(mine.model.layers):
        a = layer.self_attn
        h = layer.input_layernorm(x)
        q = a.q_proj(h).view(1, T, HEADS, HEAD_DIM).transpose(1, 2)
        k = a.k_proj(h).view(1, T, KV_HEADS, HEAD_DIM).transpose(1, 2)
        v = a.v_proj(h).view(1, T, KV_HEADS, HEAD_DIM).transpose(1, 2)
        q, k = rope(q, n), rope(k, n)

        old_k = pool.k[li][table].permute(1, 0, 2, 3).reshape(1, KV_HEADS, -1, HEAD_DIM)[:, :, :n]
        old_v = pool.v[li][table].permute(1, 0, 2, 3).reshape(1, KV_HEADS, -1, HEAD_DIM)[:, :, :n]
        all_k = torch.cat([old_k, k], dim=2)
        all_v = torch.cat([old_v, v], dim=2)
        pool.k[li][block, :, offset] = k[0].transpose(0, 1)
        pool.v[li][block, :, offset] = v[0].transpose(0, 1)

        repeat = HEADS // KV_HEADS
        out = F.scaled_dot_product_attention(
            q, all_k.repeat_interleave(repeat, dim=1), all_v.repeat_interleave(repeat, dim=1),
            attn_mask=mask)
        x = x + a.o_proj(out.transpose(1, 2).reshape(1, T, -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))

    r.n += T
    if r.n == len(r.todo):  # whole prompt read: produce the first word
        logits = mine.lm_head(mine.model.norm(x[:, -1]))
        r.output.append(logits.argmax(dim=-1).item())
        return True
    return False


@torch.no_grad()
def serve_chunked(requests, pool, chunk):
    global CHUNK_NOW
    CHUNK_NOW = chunk
    waiting = deque(sorted(requests, key=lambda r: r.arrives))
    for r in waiting:
        r.output, r.times, r.blocks, r.n = [], [], [], 0
    running, reading = [], None  # reading = the user whose prompt is being read
    start = time.perf_counter()

    def clock():
        return time.perf_counter() - start

    def finish():
        for r in [r for r in running if r.done()]:
            running.remove(r)
            pool.release(r)

    def pause(r):
        pool.release(r)
        pool.preemptions += 1
        waiting.appendleft(r)

    while waiting or running or reading:
        # 1. pick the next user to read, if their blocks are free
        if reading is None and waiting and waiting[0].arrives <= clock() and len(running) < MAX_BATCH:
            r = waiting[0]
            past = torch.tensor(r.output, dtype=r.ids.dtype, device=model.device)
            r.todo = torch.cat([r.ids[0], past])
            need = len(r.todo) // BLOCK + 1
            if need <= len(pool.free):
                reading = waiting.popleft()
                reading.blocks = [pool.free.pop() for _ in range(need)]
            elif not running:
                raise RuntimeError("pool too small for this request")
        # 2. read ONE chunk, so others are not held up for long
        if reading is not None and prefill_chunk(pool, reading):
            reading.times.append(clock())
            running.append(reading)
            reading = None
            finish()
        # 3. make sure every running user has a slot for one more token
        i = 0
        while i < len(running):
            r = running[i]
            if r.n == len(r.blocks) * BLOCK:
                while not pool.free and len(running) > i + 1:
                    pause(running.pop())
                if not pool.free:
                    pause(running.pop(i))
                    break
                r.blocks.append(pool.free.pop())
            i += 1
        # 4. one new token for everyone
        if running:
            decode_paged(pool, running)
            now = clock()
            for r in running:
                r.times.append(now)
            finish()
        elif reading is None and waiting:
            time.sleep(max(0.0, waiting[0].arrives - clock()))


saved_eos = set(EOS_IDS)

# check: reading in small pieces must not change the answers
mine.float()
long_text = "Use simple words. " * 30 + "What is the capital of India?"
reqs = [Request(long_text, 40, 0.0), Request("Why is the sky blue?", 40, 0.0)]
serve_chunked(reqs, Pool(512), chunk=20)
with torch.no_grad():
    same = sum(r.output == my_generate(r.ids, r.max_new) for r in reqs)
print(f"{same}/2 match with chunks of 20")

# test: 4 users are being answered, then one very long prompt arrives
mine.half()
EOS_IDS.clear()


def stall_test(chunk):
    short = [Request("Tell me about trees.", 100, 0.0) for _ in range(4)]
    long = Request("Use simple words. " * 750, 10, 1.0)
    serve_chunked(short + [long], Pool(512), chunk)
    worst = max(b - a for r in short for a, b in zip(r.times, r.times[1:]))
    return worst, long.times[0] - long.arrives


for name, chunk in [("all at once", 10**9), ("chunked", CHUNK)]:
    stall_test(chunk)  # warm-up
    results = [stall_test(chunk) for _ in range(3)]
    worst = sorted(w for w, _ in results)[1]  # middle of 3 runs
    wait = sorted(t for _, t in results)[1]
    print(f"{name:11}  worst pause for others={worst * 1000:.0f} ms  long user's TTFT={wait:.2f} s")
EOS_IDS.update(saved_eos)
