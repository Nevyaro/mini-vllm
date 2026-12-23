# Step 5: benchmark. Run the Step 1, 3 and 4 cells first.
import random
import time

import numpy as np
import torch
from transformers.generation.streamers import BaseStreamer

N_REQUESTS = 32
WINDOW = 20.0  # users arrive at random times within this many seconds


def make_workload():
    """The same list of users every time: (prompt, tokens wanted, arrival time)."""
    rng = random.Random(0)
    topics = ["computers", "the sky", "India", "studying", "cricket", "money", "trees", "space"]
    work = []
    for _ in range(N_REQUESTS):
        prompt = "Tell me about " + rng.choice(topics) + ". " + "Use simple words. " * rng.randint(0, 20)
        work.append((prompt, rng.randint(16, 128), rng.uniform(0, WINDOW)))
    return sorted(work, key=lambda w: w[2])


class Clock(BaseStreamer):
    """Notes the time at which generate() produces each token."""
    def __init__(self, start):
        self.start, self.times, self.saw_prompt = start, [], False

    def put(self, value):
        if not self.saw_prompt:  # the first call only hands over the prompt
            self.saw_prompt = True
            return
        self.times.append(time.perf_counter() - self.start)

    def end(self):
        pass


def run_hf(work):
    """Plain HF: take up to MAX_BATCH waiting users, finish them all, then take more."""
    tok.padding_side = "left"
    start, i, results = time.perf_counter(), 0, []
    while i < len(work):
        now = time.perf_counter() - start
        batch = [w for w in work[i:i + MAX_BATCH] if w[2] <= now]
        if not batch:
            time.sleep(work[i][2] - now)
            continue
        i += len(batch)
        inputs = tok([w[0] for w in batch], return_tensors="pt", padding=True).to(model.device)
        longest = max(w[1] for w in batch)
        clock = Clock(start)
        model.generate(**inputs, do_sample=False, repetition_penalty=1.0, streamer=clock,
                       min_new_tokens=longest, max_new_tokens=longest,
                       pad_token_id=tok.eos_token_id)
        results += [(arrives, clock.times[:n]) for _, n, arrives in batch]
    return results


@torch.no_grad()
def run_mine(work):
    """Your engine: users join and leave at every step."""
    waiting = deque(Request(*w) for w in work)
    for r in waiting:
        r.times = []
    everyone, running = list(waiting), []
    start = time.perf_counter()
    while waiting or running:
        now = time.perf_counter() - start
        while waiting and waiting[0].arrives <= now and len(running) < MAX_BATCH:
            r = waiting.popleft()
            logits, r.caches = mine(r.ids, [None] * cfg.num_hidden_layers)
            r.output.append(logits.argmax(dim=-1).item())
            r.times.append(time.perf_counter() - start)
            running.append(r)
        running = [r for r in running if not r.done()]
        if running:
            decode_batch(running)
            t = time.perf_counter() - start
            for r in running:
                r.times.append(t)
            running = [r for r in running if not r.done()]
        elif waiting:
            time.sleep(max(0.0, waiting[0].arrives - (time.perf_counter() - start)))
    return [(r.arrives, r.times) for r in everyone]


def report(name, results):
    ttft = [t[0] - arrives for arrives, t in results]
    tpot = [(t[-1] - t[0]) / (len(t) - 1) for _, t in results]
    total = sum(len(t) for _, t in results)
    seconds = max(t[-1] for _, t in results)
    print(f"{name:5}  tokens/sec={total / seconds:6.1f}  "
          f"TTFT p50={np.percentile(ttft, 50):.2f}s p99={np.percentile(ttft, 99):.2f}s  "
          f"TPOT p50={np.percentile(tpot, 50) * 1000:.0f}ms")


saved_eos = set(EOS_IDS)
EOS_IDS.clear()  # both sides must write exactly the requested number of tokens
work = make_workload()
warmup = [(p, 8, 0.0) for p, _, _ in work[:MAX_BATCH]]
run_hf(warmup)
run_mine(warmup)
report("HF", run_hf(work))
report("mine", run_mine(work))
EOS_IDS.update(saved_eos)
