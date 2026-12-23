# Step 9: API server. Run the Step 1, 3, 4, 5, 6, 7 and 8 cells first.
# If a library is missing, run this once in its own cell:  !pip install -q fastapi uvicorn requests
import asyncio
import json
import queue
import threading
import time
import traceback
import uuid
from collections import deque
from typing import List, Optional

import requests
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel

MODEL_NAME = "mini-vllm"
PORT = 8000
URL = f"http://127.0.0.1:{PORT}"

# if you run this cell again, stop the old server and engine first
if globals().get("SERVER") is not None:
    SERVER.should_exit = True
    SERVER_THREAD.join(timeout=5)
if globals().get("ENGINE") is not None:
    ENGINE.stop()
SERVER, SERVER_THREAD, ENGINE = None, None, None

# safety: an earlier cell that stopped halfway may have left this empty
_eos = model.generation_config.eos_token_id
EOS_IDS.update(_eos if isinstance(_eos, list) else [_eos])


def _done(self):
    """Like Step 4's done(), but a request can ask to ignore the end-of-answer marker (benchmarks)."""
    return len(self.output) >= self.max_new or (
        len(self.output) > 0 and not getattr(self, "ignore_eos", False) and self.output[-1] in EOS_IDS)


Request.done = _done


class Engine:
    """Your scheduler running forever in its own thread. The web server hands it requests."""

    def __init__(self, pool, chunk):
        self.pool, self.chunk = pool, chunk
        self.incoming = queue.Queue()  # requests from the web server wait here
        self.stopping, self.dead = False, None
        self.waiting_n = self.running_n = 0
        self.requests_done = self.tokens_out = 0
        self.reset_peaks()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def reset_peaks(self):
        """Forget the peaks, so a benchmark can measure one run at a time."""
        self.peak_running = self.peak_active_blocks = self.peak_used_blocks = self.peak_slots_filled = 0
        self.pool.preemptions = 0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def _track(self, running, reading):
        """Called once per step: remember the highest memory use so far."""
        pool = self.pool
        idle_cached = sum(1 for c in pool.refs.values() if c == 0)  # remembered, but nobody uses them now
        used = pool.total - len(pool.free)
        active = used - idle_cached
        self.peak_used_blocks = max(self.peak_used_blocks, used)
        self.peak_running = max(self.peak_running, len(running))
        if active > self.peak_active_blocks:
            self.peak_active_blocks = active
            users = running + ([reading] if reading is not None else [])
            filled = {}  # block number -> tokens in it (a block shared by several users counts once)
            for r in users:
                for i, b in enumerate(r.blocks):
                    filled[b] = max(filled.get(b, 0), min(BLOCK, max(0, r.n - i * BLOCK)))
            self.peak_slots_filled = sum(filled.values())  # tokens really stored at that moment
    def submit(self, r):
        if self.dead:
            raise RuntimeError(self.dead)
        self.incoming.put(r)

    def stop(self):
        self.stopping = True
        self.thread.join()

    def _emit(self, r):
        """Send the tokens made since last time to whoever is waiting for them."""
        new = r.output[r.sent:]
        r.sent = len(r.output)
        finished = r.done()
        if finished and new and new[-1] in EOS_IDS and not r.ignore_eos:
            new = new[:-1]  # the end-of-answer marker is not shown to the user
        if new:
            r.push(("tokens", new))
            self.tokens_out += len(new)
        if finished:
            r.push(("done", "stop" if r.output[-1] in EOS_IDS and not r.ignore_eos else "length"))
            self.requests_done += 1

    def _finish(self, running):
        keep = []
        for r in running:
            if r.done():
                self.pool.release(r)
            else:
                keep.append(r)
        return keep

    def _pause(self, r, waiting):
        self.pool.release(r)
        self.pool.preemptions += 1
        waiting.appendleft(r)

    @torch.no_grad()
    def _loop(self):
        global CHUNK_NOW
        CHUNK_NOW = self.chunk
        pool = self.pool
        waiting, running, reading = deque(), [], None
        try:
            while not self.stopping:
                # 1. take in new requests
                idle = not waiting and not running and reading is None
                try:
                    waiting.append(self.incoming.get(timeout=0.02 if idle else 0))
                except queue.Empty:
                    if idle:
                        continue
                while True:
                    try:
                        waiting.append(self.incoming.get_nowait())
                    except queue.Empty:
                        break
                # 2. drop users who disconnected
                for r in [r for r in waiting if r.cancelled]:
                    waiting.remove(r)
                for r in [r for r in running if r.cancelled]:
                    running.remove(r)
                    pool.release(r)
                if reading is not None and reading.cancelled:
                    pool.release(reading)
                    reading = None
                # 3. start reading the next prompt, reusing cached blocks
                if reading is None and waiting and len(running) < MAX_BATCH:
                    r = waiting[0]
                    past = torch.tensor(r.output, dtype=r.ids.dtype, device=model.device)
                    r.todo = torch.cat([r.ids[0], past])
                    tokens = r.todo.tolist()
                    hit = pool.lookup(tokens)
                    for b in hit:
                        pool.refs[b] += 1
                    need = len(tokens) // BLOCK + 1 - len(hit)
                    if pool.ensure(need):
                        reading = waiting.popleft()
                        reading.blocks = hit + [pool.free.pop() for _ in range(need)]
                        reading.n = len(hit) * BLOCK
                        pool.reused += reading.n
                    else:
                        for b in hit:
                            pool.refs[b] -= 1
                        if not running:
                            waiting.popleft()
                            r.push(("error", "request too large for the KV pool"))
                # 4. read ONE chunk of that prompt
                if reading is not None and prefill_chunk(pool, reading):
                    pool.remember(reading.todo.tolist(), reading.blocks)
                    running.append(reading)
                    self._emit(reading)
                    reading = None
                    running = self._finish(running)
                # 5. make sure every running user has room for one more token
                i = 0
                while i < len(running):
                    r = running[i]
                    if r.n == len(r.blocks) * BLOCK:
                        while not pool.ensure(1) and len(running) > i + 1:
                            self._pause(running.pop(), waiting)
                        if not pool.ensure(1):
                            self._pause(running.pop(i), waiting)
                            break
                        r.blocks.append(pool.free.pop())
                    i += 1
                self._track(running, reading)  # memory is at its fullest here, before users finish
                # 6. one new token for everyone, sent out at once
                if running:
                    decode_paged(pool, running)
                    for r in running:
                        self._emit(r)
                    running = self._finish(running)
                self.waiting_n = len(waiting) + self.incoming.qsize()
                self.running_n = len(running)
        except Exception:
            traceback.print_exc()
            self.dead = "engine crashed"
            everyone = list(waiting) + running + ([reading] if reading else [])
            while not self.incoming.empty():
                everyone.append(self.incoming.get_nowait())
            for r in everyone:
                r.push(("error", self.dead))


class Message(BaseModel):
    role: str
    content: str


class ChatBody(BaseModel):
    model: str = MODEL_NAME
    messages: List[Message]
    max_tokens: int = 128
    stream: bool = False
    temperature: Optional[float] = None  # accepted but ignored: your engine is always greedy
    ignore_eos: bool = False             # keep going after the end-of-answer marker (same flag as vLLM)
    stream_options: Optional[dict] = None  # {"include_usage": true} adds a final chunk with exact token counts


app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok" if ENGINE is not None and not ENGINE.dead else "down"}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    e = ENGINE
    lines = [
        f"queue_depth {e.waiting_n}",
        f"running_requests {e.running_n}",
        f"kv_blocks_used {e.pool.total - len(e.pool.free)}",
        f"kv_blocks_total {e.pool.total}",
        f"requests_finished_total {e.requests_done}",
        f"tokens_generated_total {e.tokens_out}",
        f"preemptions_total {e.pool.preemptions}",
        f"prefix_tokens_reused_total {e.pool.reused}",
        f"block_tokens {BLOCK}",
        f"kv_pool_bytes {e.pool.k.numel() * e.pool.k.element_size() * 2}",
        f"peak_running_requests {e.peak_running}",
        f"peak_kv_blocks_active {e.peak_active_blocks}",
        f"peak_kv_blocks_used_incl_cached {e.peak_used_blocks}",
        f"kv_token_slots_filled_at_peak {e.peak_slots_filled}",
    ]
    if torch.cuda.is_available():
        lines += [f"gpu_peak_allocated_bytes {torch.cuda.max_memory_allocated()}",
                  f"gpu_peak_reserved_bytes {torch.cuda.max_memory_reserved()}"]
    return "\n".join(lines) + "\n"


@app.post("/metrics/reset")
def metrics_reset():
    ENGINE.reset_peaks()
    return {"status": "peaks reset"}


def make_request(ids, max_new, push, ignore_eos=False):
    r = Request("x", max_new, 0.0)
    r.ignore_eos = ignore_eos
    r.ids = ids
    r.push, r.cancelled, r.sent = push, False, 0
    r.output, r.blocks, r.n = [], [], 0
    return r


async def events(q):
    """Turn the engine's token ids into pieces of text for the user."""
    ids, text = [], ""
    while True:
        kind, value = await q.get()
        if kind == "error":
            raise RuntimeError(value)
        if kind == "tokens":
            ids += value
            full = tok.decode(ids, skip_special_tokens=True)
            if full.endswith("\ufffd"):  # half of a character: wait for the rest
                continue
            if len(full) > len(text):
                yield "delta", full[len(text):], len(ids)
            text = full
        else:
            full = tok.decode(ids, skip_special_tokens=True)
            if len(full) > len(text):
                yield "delta", full[len(text):], len(ids)
            yield "done", value, len(ids)
            return


@app.post("/v1/chat/completions")
async def chat(body: ChatBody):
    if ENGINE is None or ENGINE.dead:
        raise HTTPException(503, "engine is not running")
    if not 1 <= body.max_tokens <= 1024:
        raise HTTPException(400, "max_tokens must be between 1 and 1024")
    prompt = tok.apply_chat_template([{"role": m.role, "content": m.content} for m in body.messages],
                                     add_generation_prompt=True, tokenize=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    if (ids.shape[1] + body.max_tokens) // BLOCK + 2 > ENGINE.pool.total:
        raise HTTPException(400, "prompt + max_tokens is too long for the KV pool")

    loop = asyncio.get_running_loop()
    q = asyncio.Queue()
    r = make_request(ids, body.max_tokens, lambda item: loop.call_soon_threadsafe(q.put_nowait, item),
                     body.ignore_eos)
    ENGINE.submit(r)
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:12], int(time.time())

    def chunk(delta, finish=None):
        return "data: " + json.dumps({
            "id": cid, "object": "chat.completion.chunk", "created": created, "model": body.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"

    if body.stream:
        async def sse():
            try:
                yield chunk({"role": "assistant"})
                async for kind, value, n in events(q):
                    yield chunk({"content": value}) if kind == "delta" else chunk({}, value)
                    if kind == "done" and (body.stream_options or {}).get("include_usage"):
                        yield "data: " + json.dumps({
                            "id": cid, "object": "chat.completion.chunk", "created": created,
                            "model": body.model, "choices": [],
                            "usage": {"prompt_tokens": ids.shape[1], "completion_tokens": n,
                                      "total_tokens": ids.shape[1] + n}}) + "\n\n"
                yield "data: [DONE]\n\n"
            except RuntimeError as err:
                yield "data: " + json.dumps({"error": str(err)}) + "\n\n"
            finally:
                r.cancelled = True  # also runs if the user disconnects: frees their KV blocks
        return StreamingResponse(sse(), media_type="text/event-stream")

    text, reason, count = "", "stop", 0
    try:
        async for kind, value, n in events(q):
            if kind == "delta":
                text += value
            else:
                reason, count = value, n
    except RuntimeError as err:
        raise HTTPException(500, str(err))
    finally:
        r.cancelled = True
    return {"id": cid, "object": "chat.completion", "created": created, "model": body.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": reason}],
            "usage": {"prompt_tokens": ids.shape[1], "completion_tokens": count,
                      "total_tokens": ids.shape[1] + count}}


def new_engine(blocks):
    global ENGINE
    if ENGINE is not None:
        ENGINE.stop()
    ENGINE = Engine(PrefixPool(blocks), CHUNK)  # the pool copies the model's current precision


def start_server():
    global SERVER, SERVER_THREAD
    SERVER = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
    SERVER_THREAD = threading.Thread(target=SERVER.run, daemon=True)
    SERVER_THREAD.start()
    for _ in range(100):
        try:
            if requests.get(URL + "/health", timeout=1).ok:
                return
        except requests.RequestException:
            time.sleep(0.1)
    raise RuntimeError("the server did not start")


def ask(messages, max_tokens, stream=False):
    body = {"model": MODEL_NAME, "messages": messages, "max_tokens": max_tokens, "stream": stream}
    return requests.post(URL + "/v1/chat/completions", json=body, stream=stream, timeout=300)


def ask_stream(messages, max_tokens):
    """Returns (text, time to first word, total time, number of pieces received)."""
    start, first, text, pieces = time.perf_counter(), None, "", 0
    with ask(messages, max_tokens, stream=True) as resp:
        for line in resp.iter_lines():
            if not line.startswith(b"data: "):
                continue
            if line[6:] == b"[DONE]":
                break
            delta = json.loads(line[6:])["choices"][0]["delta"].get("content")
            if delta:
                first = first or time.perf_counter() - start
                text, pieces = text + delta, pieces + 1
    return text, first, time.perf_counter() - start, pieces


# check 1 (float32): the answer from the API must equal your Step 3 engine's answer
mine.float()
new_engine(256)
start_server()
question = [{"role": "user", "content": "Explain how a computer works in simple words."}]
reply = ask(question, 40).json()
prompt = tok.apply_chat_template(question, add_generation_prompt=True, tokenize=False)
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
with torch.no_grad():
    expected = tok.decode(my_generate(ids, 40), skip_special_tokens=True)
print("API answer equals your Step 3 answer:", reply["choices"][0]["message"]["content"] == expected)
print("usage:", reply["usage"])

# check 2 (float16): users arriving at different times, all streamed back at once
mine.half()
new_engine(512)
jobs = [("A", "Write a short story about a robot who learns to paint.", 100, 0.0),
        ("B", "Explain what a CPU does.", 20, 1.0),
        ("C", "Give me three tips for studying well.", 40, 1.5)]
results = {}


def run(name, content, max_tokens, delay):
    time.sleep(delay)
    results[name] = ask_stream([{"role": "user", "content": content}], max_tokens)


threads = [threading.Thread(target=run, args=job) for job in jobs]
for t in threads:
    t.start()
for t in threads:
    t.join()
done_at = {}
for name, _, _, delay in jobs:
    text, ttft, total, pieces = results[name]
    done_at[name] = delay + total
    print(f"user {name}: joined at {delay:.1f} s  first word after {ttft:.2f} s  "
          f"finished at {delay + total:.1f} s  ({pieces} pieces)")
print("B joined later but finished before A:", done_at["B"] < done_at["A"])
print("--- A's streamed text ---")
print(results["A"][0][:200])
print("--- /metrics ---")
print(requests.get(URL + "/metrics").text)

# check 3 (optional): the official OpenAI Python library works with your server
try:
    from openai import OpenAI
    client = OpenAI(base_url=URL + "/v1", api_key="not-needed")
    got = client.chat.completions.create(model=MODEL_NAME, messages=question, max_tokens=20)
    print("OpenAI library works:", repr(got.choices[0].message.content[:60]))
except ImportError:
    print("(optional) run  !pip install -q openai  and this cell again to test the OpenAI library")
