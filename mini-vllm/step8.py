# Step 8: prefix caching. Run the Step 1, 3, 4, 5, 6 and 7 cells first.
import time
from collections import deque

import torch


class PrefixPool(Pool):
    """A block pool that remembers full prompt blocks, so later users can reuse them."""
    def __init__(self, num_blocks, reuse=True):
        super().__init__(num_blocks)
        self.reuse = reuse
        self.cache = {}  # all tokens from the start up to this block -> block number
        self.refs = {}   # cached block number -> how many users are using it now
        self.reused = 0  # prompt tokens we did not have to read again

    def lookup(self, tokens):
        """Cached blocks that match the start of this prompt."""
        found = []
        # stop before the last token: it must be read to produce the first word
        for end in range(BLOCK, len(tokens), BLOCK):
            block = self.cache.get(tuple(tokens[:end]))
            if block is None:
                break
            found.append(block)
        return found

    def remember(self, tokens, blocks):
        for i, end in enumerate(range(BLOCK, len(tokens) + 1, BLOCK)):
            key = tuple(tokens[:end])
            if key not in self.cache:
                self.cache[key] = blocks[i]
                self.refs[blocks[i]] = 1

    def release(self, r):
        for block in r.blocks:
            if block in self.refs:
                self.refs[block] -= 1     # shared: keep it for later users
            else:
                self.free.append(block)   # private: give it back
        r.blocks, r.n = [], 0

    def ensure(self, count):
        """Make `count` blocks free, forgetting unused cached blocks if necessary."""
        for key in sorted(self.cache, key=len, reverse=True):  # longest first
            if len(self.free) >= count:
                break
            block = self.cache[key]
            if self.refs[block] == 0:
                del self.cache[key], self.refs[block]
                self.free.append(block)
        return len(self.free) >= count


@torch.no_grad()
def serve_prefix(requests, pool, chunk):
    global CHUNK_NOW
    CHUNK_NOW = chunk
    waiting = deque(sorted(requests, key=lambda r: r.arrives))
    for r in waiting:
        r.output, r.times, r.blocks, r.n = [], [], [], 0
    running, reading = [], None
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
        if reading is None and waiting and waiting[0].arrives <= clock() and len(running) < MAX_BATCH:
            r = waiting[0]
            past = torch.tensor(r.output, dtype=r.ids.dtype, device=model.device)
            r.todo = torch.cat([r.ids[0], past])
            tokens = r.todo.tolist()
            hit = pool.lookup(tokens) if pool.reuse else []
            for block in hit:
                pool.refs[block] += 1  # mark in use, so it cannot be thrown away
            need = len(tokens) // BLOCK + 1 - len(hit)
            if pool.ensure(need):
                reading = waiting.popleft()
                reading.blocks = hit + [pool.free.pop() for _ in range(need)]
                reading.n = len(hit) * BLOCK  # start reading AFTER the cached part
                pool.reused += reading.n
            else:
                for block in hit:
                    pool.refs[block] -= 1
                if not running:
                    raise RuntimeError("pool too small for this request")
        if reading is not None and prefill_chunk(pool, reading):
            if pool.reuse:
                pool.remember(reading.todo.tolist(), reading.blocks)
            reading.times.append(clock())
            running.append(reading)
            reading = None
            finish()
        i = 0
        while i < len(running):
            r = running[i]
            if r.n == len(r.blocks) * BLOCK:
                while not pool.ensure(1) and len(running) > i + 1:
                    pause(running.pop())
                if not pool.ensure(1):
                    pause(running.pop(i))
                    break
                r.blocks.append(pool.free.pop())
            i += 1
        if running:
            decode_paged(pool, running)
            now = clock()
            for r in running:
                r.times.append(now)
            finish()
        elif reading is None and waiting:
            time.sleep(max(0.0, waiting[0].arrives - clock()))


saved_eos = set(EOS_IDS)
system = "You are a helpful teacher. Explain things in simple words. " * 60
questions = ["What is a CPU?", "Why is the sky blue?", "What is the capital of India?",
             "What is RAM?", "How do plants grow?", "What is the internet?",
             "Why do we sleep?", "What is money?"]

# check: reusing blocks must not change any answer, even when old blocks get thrown away
mine.float()
for size in [512, 60]:
    pool = PrefixPool(size)
    same = 0
    for _ in range(2):  # the second round finds the first round in the cache
        reqs = [Request(system + q, 20, 0.0) for q in questions[:4]]
        serve_prefix(reqs, pool, CHUNK)
        with torch.no_grad():
            same += sum(r.output == my_generate(r.ids, r.max_new) for r in reqs)
    print(f"pool={size}: {same}/8 match, tokens reused={pool.reused}")

# test: 8 users with the same long opening text
mine.half()
EOS_IDS.clear()


def shared_test(reuse):
    reqs = [Request(system + q, 30, 0.0) for q in questions]
    pool = PrefixPool(512, reuse)
    serve_prefix(reqs, pool, CHUNK)
    ttft = sorted(r.times[0] for r in reqs)
    return ttft[0], ttft[-1], max(r.times[-1] for r in reqs)


for name, reuse in [("no cache", False), ("prefix cache", True)]:
    shared_test(reuse)  # warm-up
    results = [shared_test(reuse) for _ in range(3)]
    first, last, total = (sorted(column)[1] for column in zip(*results))  # middle of 3
    print(f"{name:12}  first user TTFT={first:.2f} s  last user TTFT={last:.2f} s  all done={total:.2f} s")
EOS_IDS.update(saved_eos)
