"""OpenAI-compatible HTTP API with API key, limits, timeouts, sampling and metrics."""
import asyncio
import hmac
import json
import time
import uuid
from typing import List, Optional

import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from .engine import Request


class Message(BaseModel):
    role: str
    content: str


class ChatBody(BaseModel):
    model: Optional[str] = None
    messages: List[Message] = Field(min_length=1)
    max_tokens: int = Field(128, ge=1)
    stream: bool = False
    temperature: float = Field(1.0, ge=0.0, le=2.0)  # same default as the OpenAI API
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    seed: Optional[int] = None
    ignore_eos: bool = False
    stream_options: Optional[dict] = None


class RateLimiter:
    """Token bucket: `per_minute` requests per caller. 0 switches it off."""
    def __init__(self, per_minute):
        self.per_minute, self.buckets = per_minute, {}

    def allow(self, key):
        if not self.per_minute:
            return True
        now = time.monotonic()
        level, last = self.buckets.get(key, (float(self.per_minute), now))
        level = min(self.per_minute, level + (now - last) * self.per_minute / 60)
        self.buckets[key] = (level - 1 if level >= 1 else level, now)
        return level >= 1


def create_app(engine, tok, model_name="mini-vllm", api_key=None, max_tokens_limit=1024,
               max_queue=256, timeout_s=600.0, requests_per_minute=0):
    app = FastAPI(title="mini-vLLM")
    limiter = RateLimiter(requests_per_minute)

    def auth(authorization: Optional[str] = Header(None)):
        if api_key and not hmac.compare_digest((authorization or "").encode(), f"Bearer {api_key}".encode()):
            raise HTTPException(401, "missing or wrong API key")
        if not limiter.allow(authorization or "anonymous"):
            raise HTTPException(429, "rate limit reached")

    @app.get("/health")
    def health():
        alive = engine.thread is not None and engine.thread.is_alive()
        return {"status": "ok" if alive else "down", "failures": engine.failures}

    @app.get("/v1/models", dependencies=[Depends(auth)])
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        e, pool = engine, engine.pool
        lines = {
            "queue_depth": e.queue_depth(), "running_requests": len(e.running),
            "kv_blocks_used": pool.used(), "kv_blocks_total": pool.total,
            "requests_finished_total": e.requests_done, "tokens_generated_total": e.tokens_out,
            "engine_failures_total": e.failures, "preemptions_total": pool.preemptions,
            "prefix_tokens_reused_total": pool.reused, "block_tokens": e.runner.block_size,
            "kv_pool_bytes": pool.k.numel() * pool.k.element_size() * 2,
            "peak_running_requests": e.peak_running, "peak_kv_blocks_active": e.peak_active_blocks,
            "peak_kv_blocks_used_incl_cached": e.peak_used_blocks,
            "kv_token_slots_filled_at_peak": e.peak_slots_filled,
        }
        if e.device_is_cuda():
            lines["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            lines["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        return "".join(f"{k} {v}\n" for k, v in lines.items())

    @app.post("/metrics/reset", dependencies=[Depends(auth)])
    def reset():
        engine.reset_peaks()
        if engine.device_is_cuda():
            torch.cuda.reset_peak_memory_stats()
        return {"status": "peaks reset"}

    @app.post("/v1/chat/completions", dependencies=[Depends(auth)])
    async def chat(body: ChatBody):
        if body.max_tokens > max_tokens_limit:
            raise HTTPException(400, f"max_tokens must be at most {max_tokens_limit}")
        if engine.queue_depth() >= max_queue:
            raise HTTPException(429, "queue is full, try again later")
        text = tok.apply_chat_template([m.model_dump() for m in body.messages],
                                       add_generation_prompt=True, tokenize=False)
        ids = tok(text, add_special_tokens=False).input_ids
        loop, events = asyncio.get_running_loop(), asyncio.Queue()
        r = Request(ids, body.max_tokens, body.temperature, body.top_p, body.seed, body.ignore_eos,
                    lambda k, v: loop.call_soon_threadsafe(events.put_nowait, (k, v)))
        try:
            engine.submit(r)
        except ValueError as err:
            raise HTTPException(400, str(err))
        deadline = loop.time() + timeout_s
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:12], int(time.time())

        async def pieces():
            """Yield ('delta', text) and finally ('done', reason)."""
            out, shown = [], ""
            while True:
                try:
                    kind, value = await asyncio.wait_for(events.get(), max(0.001, deadline - loop.time()))
                except asyncio.TimeoutError:
                    raise RuntimeError("request timed out")
                if kind == "error":
                    raise RuntimeError(value)
                if kind == "tokens":
                    out += value
                full = tok.decode(out, skip_special_tokens=True)
                if kind == "tokens" and full.endswith("\ufffd"):  # half a character: wait
                    continue
                if len(full) > len(shown):
                    yield "delta", full[len(shown):]
                    shown = full
                if kind == "done":
                    yield "done", value
                    return

        def usage():
            n = len(r.output) - (1 if r.reason == "stop" else 0)
            return {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}

        def chunk(choices, extra=None):
            return "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created,
                                          "model": model_name, "choices": choices, **(extra or {})}) + "\n\n"

        if body.stream:
            async def sse():
                try:
                    yield chunk([{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}])
                    async for kind, value in pieces():
                        delta = {"content": value} if kind == "delta" else {}
                        yield chunk([{"index": 0, "delta": delta,
                                      "finish_reason": value if kind == "done" else None}])
                    if (body.stream_options or {}).get("include_usage"):
                        yield chunk([], {"usage": usage()})
                    yield "data: [DONE]\n\n"
                except RuntimeError as err:
                    yield "data: " + json.dumps({"error": str(err)}) + "\n\n"
                finally:
                    r.cancelled = True  # also on disconnect: frees this request's blocks
            return StreamingResponse(sse(), media_type="text/event-stream")

        answer, reason = "", "stop"
        try:
            async for kind, value in pieces():
                if kind == "delta":
                    answer += value
                else:
                    reason = value
        except RuntimeError as err:
            raise HTTPException(504 if "timed out" in str(err) else 500, str(err))
        finally:
            r.cancelled = True
        return {"id": cid, "object": "chat.completion", "created": created, "model": model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                             "finish_reason": reason}], "usage": usage()}

    return app
