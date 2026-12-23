# Step 11 v2 (optional): faster Triton paged-attention kernel (shares K/V reads, splits the work).
# Run the Step 1, 3, 4, 5 and 6 cells first. If the Step 9 server is running, stop it first:
#   SERVER.should_exit = True; ENGINE.stop()
import time

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def paged_attention_kernel(
    q_ptr, k_ptr, v_ptr, table_ptr, len_ptr, m_ptr, l_ptr, acc_ptr,
    stride_qb, stride_qh, stride_kb, stride_kh, stride_kt, stride_tb,
    scale,
    GROUP: tl.constexpr, GP: tl.constexpr, BLOCK: tl.constexpr, D: tl.constexpr,
):
    """One program = one user, one KV head, and every 'nsp'-th block of that user's cache."""
    b = tl.program_id(0)
    kv_head = tl.program_id(1)
    sp = tl.program_id(2)
    nsp = tl.num_programs(2)
    n = tl.load(len_ptr + b)
    offs_g = tl.arange(0, GP)                 # the query heads that share this KV head
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, BLOCK)
    q = tl.load(q_ptr + b * stride_qb + (kv_head * GROUP + offs_g[:, None]) * stride_qh + offs_d[None, :],
                mask=(offs_g < GROUP)[:, None], other=0.0).to(tl.float32)     # [GP, D]

    m = tl.full([GP], float("-inf"), tl.float32)
    l = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)

    for j in range(sp, tl.cdiv(n, BLOCK), nsp):          # this program's share of the blocks
        block = tl.load(table_ptr + b * stride_tb + j)
        base = block * stride_kb + kv_head * stride_kh
        rows = offs_t[:, None] * stride_kt + offs_d[None, :]
        k = tl.load(k_ptr + base + rows).to(tl.float32)                       # [BLOCK, D], read ONCE
        s = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * scale             # [GP, BLOCK]
        s = tl.where((j * BLOCK + offs_t)[None, :] < n, s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m - m_new)
        l = l * alpha + tl.sum(p, axis=1)
        v = tl.load(v_ptr + base + rows).to(tl.float32)
        acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
        m = m_new

    idx = (b * tl.num_programs(1) + kv_head) * nsp + sp   # where to save this program's partial result
    tl.store(m_ptr + idx * GP + offs_g, m)
    tl.store(l_ptr + idx * GP + offs_g, l)
    tl.store(acc_ptr + (idx * GP + offs_g[:, None]) * D + offs_d[None, :], acc)


def paged_attention(q, pool_k, pool_v, table, lengths):
    """q: [B, HEADS, D]; pool_k/pool_v: [blocks, KV_HEADS, BLOCK, D] for ONE layer."""
    B = q.shape[0]
    G = HEADS // KV_HEADS
    GP = max(2, triton.next_power_of_2(G))                 # query heads per KV head, padded
    splits = max(1, min(table.shape[1], 160 // (B * KV_HEADS)))  # enough programs to keep the GPU busy
    f32 = dict(dtype=torch.float32, device=q.device)
    m = torch.empty(B, KV_HEADS, splits, GP, **f32)
    l = torch.empty(B, KV_HEADS, splits, GP, **f32)
    acc = torch.empty(B, KV_HEADS, splits, GP, HEAD_DIM, **f32)
    paged_attention_kernel[(B, KV_HEADS, splits)](
        q, pool_k, pool_v, table, lengths, m, l, acc,
        q.stride(0), q.stride(1), pool_k.stride(0), pool_k.stride(1), pool_k.stride(2), table.stride(0),
        HEAD_DIM ** -0.5, GROUP=G, GP=GP, BLOCK=BLOCK, D=HEAD_DIM, num_warps=8)
    # combine the partial results from the splits
    w = torch.exp(m - m.max(dim=2, keepdim=True).values)   # [B, KV_HEADS, splits, GP]
    out = (acc * w[..., None]).sum(2) / (l * w).sum(2)[..., None]
    return out[:, :, :G].reshape(B, HEADS, HEAD_DIM).to(q.dtype)


def decode_paged_triton(pool, batch):
    """Same as decode_paged in Step 6, but attention reads the blocks directly: no gather copy."""
    B = len(batch)
    most = max(len(r.blocks) for r in batch)
    table = torch.tensor([r.blocks + [0] * (most - len(r.blocks)) for r in batch],
                         dtype=torch.int32, device=model.device)
    pos = torch.tensor([r.n for r in batch], device=model.device)
    lengths = (pos + 1).to(torch.int32)  # the new token is written first, so it counts too
    new_block = torch.tensor([r.blocks[r.n // BLOCK] for r in batch], device=model.device)
    offset = pos % BLOCK

    x = mine.model.embed_tokens(torch.tensor([[r.output[-1]] for r in batch], device=model.device))
    for li, layer in enumerate(mine.model.layers):
        a = layer.self_attn
        h = layer.input_layernorm(x)
        q = a.q_proj(h).view(B, 1, HEADS, HEAD_DIM).transpose(1, 2)
        k = a.k_proj(h).view(B, 1, KV_HEADS, HEAD_DIM).transpose(1, 2)
        v = a.v_proj(h).view(B, 1, KV_HEADS, HEAD_DIM).transpose(1, 2)
        q, k = rope_at(q, pos), rope_at(k, pos)

        pool.k[li][new_block, :, offset] = k[:, :, 0]
        pool.v[li][new_block, :, offset] = v[:, :, 0]
        out = paged_attention(q[:, :, 0].contiguous(), pool.k[li], pool.v[li], table, lengths)

        x = x + a.o_proj(out.reshape(B, 1, -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))

    logits = mine.lm_head(mine.model.norm(x[:, -1]))
    for r, t in zip(batch, logits.argmax(dim=-1).tolist()):
        r.output.append(t)
        r.n += 1


if torch.cuda.is_available():
    print("GPU compute capability:", torch.cuda.get_device_capability(),
          "(Triton officially lists 8.0+; the T4 is 7.5, so this may or may not work)")

# check 1: your kernel against PyTorch attention, on random data
for dtype in [torch.float32, torch.float16]:
    torch.manual_seed(0)
    lengths = [5, 16, 37]
    need = [-(-n // BLOCK) for n in lengths]  # blocks each user needs
    B, nb = 3, sum(need) + 4
    pk = torch.randn(nb, KV_HEADS, BLOCK, HEAD_DIM, dtype=dtype, device=model.device)
    pv = torch.randn(nb, KV_HEADS, BLOCK, HEAD_DIM, dtype=dtype, device=model.device)
    q = torch.randn(B, HEADS, HEAD_DIM, dtype=dtype, device=model.device)
    perm = torch.randperm(nb).tolist()  # blocks scattered around the pool
    tables = [perm[sum(need[:i]):sum(need[:i + 1])] for i in range(B)]
    most = max(len(t) for t in tables)
    table = torch.tensor([t + [0] * (most - len(t)) for t in tables], dtype=torch.int32, device=model.device)
    got = paged_attention(q, pk, pv, table, torch.tensor(lengths, dtype=torch.int32, device=model.device))
    worst = 0.0
    for i, n in enumerate(lengths):
        ks = torch.cat([pk[b] for b in tables[i]], dim=1)[:, :n]  # [KV_HEADS, n, D]
        vs = torch.cat([pv[b] for b in tables[i]], dim=1)[:, :n]
        ks = ks.repeat_interleave(HEADS // KV_HEADS, dim=0)
        vs = vs.repeat_interleave(HEADS // KV_HEADS, dim=0)
        want = F.scaled_dot_product_attention(q[i][:, None, :], ks, vs)[:, 0]
        worst = max(worst, (got[i].float() - want.float()).abs().max().item())
    print(f"kernel vs PyTorch ({str(dtype)[6:]}): biggest difference = {worst:.1e}")

# check 2: whole-engine answers must still match (float32)
original_decode = decode_paged
mine.float()
prompts = ["Explain how a computer works in simple words.", "What is the capital of India?",
           "Write three tips for studying well.", "Why is the sky blue?"]
decode_paged = decode_paged_triton
for blocks in [512, 10]:
    reqs = [Request(p, 50, 0.0) for p in prompts]
    pool = Pool(blocks)
    serve_paged(reqs, pool)
    with torch.no_grad():
        same = sum(r.output == my_generate(r.ids, r.max_new) for r in reqs)
    print(f"Triton engine, pool={blocks}: {same}/4 match, pauses={pool.preemptions}")

# test: the Step 6 benchmark with the old gather and with your kernel, middle of 3 runs
mine.half()
saved_eos = set(EOS_IDS)
EOS_IDS.clear()
work = make_workload()
rows = {}
for name, fn in [("gather (Step 6)", original_decode), ("Triton kernel", decode_paged_triton)]:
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
    print(f"{name:16} tokens/sec={rows[name][0]:6.1f}  TPOT p50={rows[name][1]:.0f} ms")
decode_paged = original_decode
EOS_IDS.update(saved_eos)
