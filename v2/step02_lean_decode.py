# v2 step 2: a lean decode step. Run the Step 1, 3, 4, 5 and 6 cells first (NOT 7 to 11).
# What changes compared with decode_paged (Step 6):
#   - attention uses your Triton kernel (no gather copy, no mask, no repeat_interleave)
#   - the rotary cos/sin are computed ONCE per step, not 56 times
#   - q, k, v come from ONE matrix multiply; gate and up come from ONE matrix multiply
#   - RMSNorm is one fused PyTorch call instead of about 7 small ones
#   - the small index tensors travel to the GPU in ONE copy instead of four
import time

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.profiler import ProfilerActivity, profile

if globals().get("ENGINE") is not None:  # stop the Step 9 server if it is running
    ENGINE.stop()


@triton.jit
def paged_attention_kernel(
    q_ptr, k_ptr, v_ptr, table_ptr, len_ptr, out_ptr,
    stride_qb, stride_qh, stride_kb, stride_kh, stride_kt, stride_tb, stride_ob, stride_oh,
    scale,
    GROUP: tl.constexpr, BLOCK: tl.constexpr, D: tl.constexpr,
):
    """Same kernel as Step 11: one program = one user and one query head."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    kv_head = h // GROUP
    n = tl.load(len_ptr + b)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, BLOCK)
    q = tl.load(q_ptr + b * stride_qb + h * stride_qh + offs_d).to(tl.float32)

    m = tl.max(tl.full([BLOCK], float("-inf"), tl.float32), axis=0)
    l = tl.sum(tl.zeros([BLOCK], tl.float32), axis=0)
    acc = tl.zeros([D], tl.float32)

    for j in range(0, tl.cdiv(n, BLOCK)):
        block = tl.load(table_ptr + b * stride_tb + j)
        base = block * stride_kb + kv_head * stride_kh
        rows = offs_t[:, None] * stride_kt + offs_d[None, :]
        k = tl.load(k_ptr + base + rows).to(tl.float32)
        s = tl.sum(k * q[None, :], axis=1) * scale
        s = tl.where(j * BLOCK + offs_t < n, s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, axis=0))
        p = tl.exp(s - m_new)
        alpha = tl.exp(m - m_new)
        l = l * alpha + tl.sum(p, axis=0)
        v = tl.load(v_ptr + base + rows).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m = m_new

    tl.store(out_ptr + b * stride_ob + h * stride_oh + offs_d, acc / l)


def paged_attention(q, pool_k, pool_v, table, lengths):
    """q: [B, HEADS, D] (any row strides, last dim contiguous); pool_k/v: [blocks, KV_HEADS, BLOCK, D]."""
    B = q.shape[0]
    out = torch.empty(B, HEADS, HEAD_DIM, dtype=q.dtype, device=q.device)
    paged_attention_kernel[(B, HEADS)](
        q, pool_k, pool_v, table, lengths, out,
        q.stride(0), q.stride(1), pool_k.stride(0), pool_k.stride(1), pool_k.stride(2),
        table.stride(0), out.stride(0), out.stride(1),
        HEAD_DIM ** -0.5, GROUP=HEADS // KV_HEADS, BLOCK=BLOCK, D=HEAD_DIM)
    return out


# ---- fused weights (built once, no extra memory: see build_fused) ----
QD, KD = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
INV_FREQ = 1.0 / THETA ** (torch.arange(0, HEAD_DIM, 2, device=model.device).float() / HEAD_DIM)
FUSED = None


def build_fused():
    """Glue q/k/v (and gate/up) weights into one tensor each. The original layers are then pointed
    INTO the glued tensors, so nothing is stored twice and no extra GPU memory is used."""
    global FUSED
    FUSED = []
    inter = cfg.intermediate_size
    for layer in mine.model.layers:
        a, m = layer.self_attn, layer.mlp
        qkv_w = torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]).contiguous()
        qkv_b = torch.cat([a.q_proj.bias, a.k_proj.bias, a.v_proj.bias]).contiguous()
        gate_up = torch.cat([m.gate_proj.weight, m.up_proj.weight]).contiguous()
        a.q_proj.weight.data, a.k_proj.weight.data, a.v_proj.weight.data = (
            qkv_w[:QD], qkv_w[QD:QD + KD], qkv_w[QD + KD:])
        a.q_proj.bias.data, a.k_proj.bias.data, a.v_proj.bias.data = (
            qkv_b[:QD], qkv_b[QD:QD + KD], qkv_b[QD + KD:])
        m.gate_proj.weight.data, m.up_proj.weight.data = gate_up[:inter], gate_up[inter:]
        FUSED.append((qkv_w, qkv_b, gate_up))


def rms(x, weight):
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.shape[-1],), weight, cfg.rms_norm_eps)
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
    return weight * y.to(x.dtype)


def decode_lean(pool, batch):
    """One new token for every running user. Same job as decode_paged, far fewer GPU launches."""
    if FUSED is None or FUSED[0][0].dtype != mine.lm_head.weight.dtype:
        build_fused()  # (re)build if the model was switched between float16 and float32
    B = len(batch)
    most = max(len(r.blocks) for r in batch)
    # one copy to the GPU: [block table | position | block for the new token | last token]
    packed = torch.tensor(
        [r.blocks + [0] * (most - len(r.blocks)) + [r.n, r.blocks[r.n // BLOCK], r.output[-1]] for r in batch],
        dtype=torch.int64).to(model.device)
    table = packed[:, :most].to(torch.int32).contiguous()
    pos, new_block, tok = packed[:, most], packed[:, most + 1], packed[:, most + 2]
    lengths = (pos + 1).to(torch.int32)  # the new token is written first, so it counts too
    offset = pos % BLOCK

    x = mine.model.embed_tokens(tok)  # [B, hidden]
    dtype = x.dtype
    angle = pos[:, None].float() * INV_FREQ
    angle = torch.cat([angle, angle], dim=-1)[:, None, :]  # [B, 1, HEAD_DIM]
    cos, sin = angle.cos().to(dtype), angle.sin().to(dtype)  # computed once for all layers

    for li, layer in enumerate(mine.model.layers):
        qkv_w, qkv_b, gate_up_w = FUSED[li]
        qkv = F.linear(rms(x, layer.input_layernorm.weight), qkv_w, qkv_b)  # one matmul for q, k, v
        qk = qkv[:, :QD + KD].view(B, HEADS + KV_HEADS, HEAD_DIM)
        v = qkv[:, QD + KD:].view(B, KV_HEADS, HEAD_DIM)
        half1, half2 = qk.chunk(2, dim=-1)
        qk = qk * cos + torch.cat([-half2, half1], dim=-1) * sin  # rotary for q and k together
        q, k = qk[:, :HEADS], qk[:, HEADS:]

        pool.k[li][new_block, :, offset] = k
        pool.v[li][new_block, :, offset] = v
        out = paged_attention(q, pool.k[li], pool.v[li], table, lengths)

        x = x + F.linear(out.reshape(B, -1), layer.self_attn.o_proj.weight)
        gate, up = F.linear(rms(x, layer.post_attention_layernorm.weight), gate_up_w).chunk(2, dim=-1)
        x = x + F.linear(F.silu(gate) * up, layer.mlp.down_proj.weight)

    logits = F.linear(rms(x, mine.model.norm.weight), mine.lm_head.weight)
    for r, t in zip(batch, logits.argmax(dim=-1).tolist()):
        r.output.append(t)
        r.n += 1


# ---- checks and speed (everything below only measures) ----
ON_GPU = torch.cuda.is_available()


def sync():
    if ON_GPU:
        torch.cuda.synchronize()


if __name__ == "__main__" or "RUN_CHECKS" not in globals() or RUN_CHECKS:
    original_decode = globals().get("original_decode") or decode_paged
    saved_eos = set(EOS_IDS)

    # check 1: whole-engine answers must equal one-at-a-time answers (float32), big pool and tiny pool
    mine.float()
    prompts = ["Explain how a computer works in simple words.", "What is the capital of India?",
               "Write three tips for studying well.", "Why is the sky blue?"]
    decode_paged = decode_lean
    for blocks in [512, 10]:
        reqs = [Request(p, 50, 0.0) for p in prompts]
        pool = Pool(blocks)
        serve_paged(reqs, pool)
        with torch.no_grad():
            same = sum(r.output == my_generate(r.ids, r.max_new) for r in reqs)
        print(f"lean engine, pool={blocks}: {same}/4 match, pauses={pool.preemptions}")
    decode_paged = original_decode

    # check 2: time of ONE decode step for 8 users, and GPU launches per step
    mine.half()
    EOS_IDS.clear()
    work = make_workload()

    def make_batch():
        pool = Pool(512)
        batch = [Request(p, 10 ** 6, 0.0) for p, _, _ in work[:MAX_BATCH]]
        with torch.no_grad():
            for r in batch:
                r.output, r.times, r.blocks, r.n = [], [], [], 0
                prefill(pool, r)
        return pool, batch

    def step_once(fn, pool, batch):
        for r in batch:
            if r.n == len(r.blocks) * BLOCK:
                r.blocks.append(pool.free.pop())
        fn(pool, batch)

    def measure(fn):
        pool, batch = make_batch()
        with torch.no_grad():
            for _ in range(5):
                step_once(fn, pool, batch)
            sync()
            ms = []
            for _ in range(40):
                t0 = time.perf_counter()
                step_once(fn, pool, batch)
                sync()
                ms.append((time.perf_counter() - t0) * 1000)
            acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if ON_GPU else [])
            with profile(activities=acts) as prof:
                for _ in range(10):
                    step_once(fn, pool, batch)
                sync()
        launches = sum(e.count for e in prof.key_averages() if e.key == "cudaLaunchKernel") / 10
        return float(np.median(ms)), launches

    for name, fn in [("gather (Step 6)", original_decode), ("lean (v2 step 2)", decode_lean)]:
        ms, launches = measure(fn)
        print(f"{name:18} one decode step, 8 users: {ms:5.1f} ms, GPU launches per step: {launches:.0f}")

    # check 3: the Step 6 benchmark (32 requests), middle of 3 runs, same way as Step 11
    rows = {}
    for name, fn in [("gather (Step 6)", original_decode), ("lean (v2 step 2)", decode_lean)]:
        decode_paged = fn
        serve_paged([Request(p, 8, 0.0) for p, _, _ in work[:MAX_BATCH]], Pool(512))  # warm-up
        runs = []
        for _ in range(3):
            reqs = [Request(*w) for w in work]
            serve_paged(reqs, Pool(512))
            res = [(r.arrives, r.times) for r in reqs]
            total = sum(len(t) for _, t in res)
            seconds = max(t[-1] for _, t in res)
            tpot = np.median([(t[-1] - t[0]) / (len(t) - 1) for _, t in res]) * 1000
            runs.append((total / seconds, tpot))
        rows[name] = (sorted(r[0] for r in runs)[1], sorted(r[1] for r in runs)[1])
        print(f"{name:18} tokens/sec={rows[name][0]:6.1f}  TPOT p50={rows[name][1]:.0f} ms")
    decode_paged = original_decode
    EOS_IDS.update(saved_eos)
