"""Start the server:  python -m mini_vllm --model Qwen/Qwen2.5-1.5B-Instruct --port 8000"""
import argparse
import os

import torch
import uvicorn
from transformers import AutoModelForCausalLM, AutoTokenizer

from .engine import Engine
from .model import ModelRunner
from .server import create_app


def main():
    ap = argparse.ArgumentParser(prog="mini_vllm")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--blocks", type=int, default=512)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--preempt", choices=["swap", "recompute"], default="swap")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--attention", choices=["auto", "triton", "torch"], default="auto")
    ap.add_argument("--rate-limit", type=int, default=0, help="requests per minute per caller (0 = off)")
    args = ap.parse_args()

    key = os.environ.get("MINI_VLLM_API_KEY")  # never pass keys on the command line
    if args.host not in ("127.0.0.1", "localhost") and not key:
        ap.error("set MINI_VLLM_API_KEY before listening on a public address")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    eos = model.generation_config.eos_token_id
    engine = Engine(ModelRunner(model, attention=args.attention), args.blocks, args.max_batch, args.chunk,
                    eos if isinstance(eos, list) else [eos], args.preempt, not args.no_prefix_cache)
    engine.start()
    app = create_app(engine, tok, args.model, key, requests_per_minute=args.rate_limit)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
