"""Scheduler: continuous batching, chunked prefill, preemption (swap or recompute)."""
import queue
import threading
import time
import traceback
from collections import deque

import torch

from .sampling import pick


class Request:
    def __init__(self, ids, max_new, temperature=0.0, top_p=1.0, seed=None,
                 ignore_eos=False, on_event=None):
        self.ids, self.max_new = list(ids), max_new
        self.temperature, self.top_p, self.seed = temperature, top_p, seed
        self.ignore_eos = ignore_eos
        self.on_event = on_event or (lambda kind, value: None)
        self.output, self.blocks, self.todo = [], [], []
        self.n, self.sent = 0, 0
        self.swapped, self.generator = None, None
        self.cancelled = self.finished = False
        self.error = self.reason = None
        self.submitted, self.first_token_at, self.pauses = time.perf_counter(), None, 0


class Engine:
    def __init__(self, runner, num_blocks=512, max_batch=8, chunk=256, eos_ids=(),
                 preempt="swap", prefix_cache=True):
        if preempt not in ("swap", "recompute"):
            raise ValueError("preempt must be 'swap' or 'recompute'")
        self.runner, self.pool = runner, runner.new_pool(num_blocks)
        self.max_batch, self.chunk, self.eos_ids = max_batch, chunk, set(eos_ids)
        self.preempt, self.prefix_cache = preempt, prefix_cache
        self.incoming = queue.Queue()
        self.waiting, self.running, self.reading = deque(), [], None
        self.requests_done = self.tokens_out = self.failures = 0
        self.thread, self.stopping = None, False
        self.reset_peaks()

    # ----- public -----
    def fits(self, prompt_tokens, max_new):
        return (prompt_tokens + max_new) // self.runner.block_size + 1 <= self.pool.total

    def queue_depth(self):
        return len(self.waiting) + self.incoming.qsize()

    def submit(self, r):
        if not r.ids or r.max_new < 1:
            raise ValueError("need a non-empty prompt and max_new >= 1")
        if not self.fits(len(r.ids), r.max_new):
            raise ValueError("prompt + max_tokens is too long for the KV pool")
        self.incoming.put(r)
        return r

    def run_until_idle(self):
        """Run in this thread until every submitted request is done (tests and scripts)."""
        while self.step():
            pass

    def start(self):
        self.stopping = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stopping = True
        if self.thread:
            self.thread.join()

    def reset_peaks(self):
        self.peak_running = self.peak_active_blocks = self.peak_used_blocks = self.peak_slots_filled = 0
        self.pool.preemptions = 0

    # ----- one scheduling step -----
    @torch.no_grad()
    def step(self):
        """Do one round of work. Returns False when there is nothing to do."""
        while not self.incoming.empty():
            self.waiting.append(self.incoming.get_nowait())
        self._drop_cancelled()
        self._admit()
        if self.reading is not None:
            self._prefill()
        self._make_room()
        if self.running:
            self._track()
            logits = self.runner.decode(self.pool, self.running)
            greedy = logits.argmax(dim=-1).tolist()  # one GPU-to-CPU copy for all greedy users
            for i, r in enumerate(self.running):
                self._append(r, greedy[i] if r.temperature == 0 else self._sample(r, logits[i]))
            self._reap()
        return bool(self.waiting or self.running or self.reading or not self.incoming.empty())

    def _drop_cancelled(self):
        for r in [r for r in self.waiting if r.cancelled]:
            self.waiting.remove(r)
            r.swapped = None
        for r in [r for r in self.running if r.cancelled]:
            self.running.remove(r)
            self.pool.release(r)
        if self.reading is not None and self.reading.cancelled:
            self.pool.release(self.reading)
            self.reading = None

    def _admit(self):
        if self.reading is not None or not self.waiting or len(self.running) >= self.max_batch:
            return
        r, pool, size = self.waiting[0], self.pool, self.runner.block_size
        if r.swapped is not None:  # paused earlier: copy its cache back, no re-reading
            if pool.swap_in(r):
                self.running.append(self.waiting.popleft())
            return
        r.todo = r.ids + r.output
        hit = pool.lookup(r.todo) if self.prefix_cache else []
        need = len(r.todo) // size + 1 - len(hit)
        if not pool.ensure(need):
            pool.release_blocks(hit)
            return
        self.waiting.popleft()
        r.blocks = hit + pool.take(need)
        r.n = len(hit) * size
        pool.reused += r.n
        self.reading = r

    def _prefill(self):
        r = self.reading
        logits = self.runner.prefill(self.pool, r, self.chunk)
        if logits is None:
            return
        if self.prefix_cache:
            self.pool.remember(r.todo, r.blocks)
        self.reading = None
        self.running.append(r)
        self._append(r, int(logits.argmax()) if r.temperature == 0 else self._sample(r, logits))
        self._reap()

    def _make_room(self):
        """Every running user needs a slot for one more token; pause the newest if the pool is full."""
        pool, size, i = self.pool, self.runner.block_size, 0
        while i < len(self.running):
            r = self.running[i]
            if r.n == len(r.blocks) * size:
                while not pool.ensure(1) and len(self.running) > i + 1:
                    self._pause(self.running.pop())
                if not pool.ensure(1):
                    self._pause(self.running.pop(i))
                    break
                r.blocks += pool.take(1)
            i += 1

    def _pause(self, r):
        if self.preempt == "swap":
            self.pool.swap_out(r)
        else:
            self.pool.release(r)
        self.pool.preemptions += 1
        r.pauses += 1
        self.waiting.appendleft(r)

    def _sample(self, r, logits):
        if r.generator is None:
            r.generator = torch.Generator(device=logits.device)
            if r.seed is None:
                r.generator.seed()
            else:
                r.generator.manual_seed(r.seed)
        return pick(logits, r.temperature, r.top_p, r.generator)

    def _append(self, r, token):
        r.output.append(token)
        if r.first_token_at is None:
            r.first_token_at = time.perf_counter()
        is_eos = token in self.eos_ids and not r.ignore_eos
        done = is_eos or len(r.output) >= r.max_new
        new = r.output[r.sent:]
        r.sent = len(r.output)
        if is_eos:
            new = new[:-1]  # the end marker is not shown to the user
        if new:
            self.tokens_out += len(new)
            r.on_event("tokens", new)
        if done:
            r.finished, r.reason = True, "stop" if is_eos else "length"
            self.requests_done += 1
            r.on_event("done", r.reason)

    def _reap(self):
        for r in [r for r in self.running if r.finished]:
            self.running.remove(r)
            self.pool.release(r)

    def _track(self):
        pool, size = self.pool, self.runner.block_size
        idle_cached = sum(1 for c in pool.refs.values() if c == 0)
        active = pool.used() - idle_cached
        self.peak_used_blocks = max(self.peak_used_blocks, pool.used())
        self.peak_running = max(self.peak_running, len(self.running))
        if active > self.peak_active_blocks:
            self.peak_active_blocks = active
            filled = {}
            for r in self.running + ([self.reading] if self.reading else []):
                for i, b in enumerate(r.blocks):
                    filled[b] = max(filled.get(b, 0), min(size, max(0, r.n - i * size)))
            self.peak_slots_filled = sum(filled.values())

    # ----- background thread -----
    def fail_all(self, message):
        """After a crash: tell everyone, empty the cache and keep serving new requests."""
        everyone = list(self.waiting) + self.running + ([self.reading] if self.reading else [])
        self.waiting.clear()
        self.running, self.reading = [], None
        self.pool.reset()
        self.failures += 1
        for r in everyone:
            r.finished, r.error = True, message
            r.on_event("error", message)

    def _loop(self):
        while not self.stopping:
            try:
                if not self.step():
                    try:
                        self.waiting.append(self.incoming.get(timeout=0.02))
                    except queue.Empty:
                        pass
            except Exception as err:
                traceback.print_exc()
                if self.device_is_cuda():
                    torch.cuda.empty_cache()
                self.fail_all(f"engine error: {type(err).__name__}")

    def device_is_cuda(self):
        return self.runner.device.type == "cuda"
