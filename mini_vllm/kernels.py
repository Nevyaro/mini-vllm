"""Paged attention: a Triton kernel for decoding, and a plain PyTorch reference."""
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs can still use the PyTorch path
    triton = None


if triton is not None:
    @triton.jit
    def paged_attention_kernel(
        q_ptr, k_ptr, v_ptr, table_ptr, len_ptr, out_ptr,
        stride_qb, stride_qh, stride_kb, stride_kh, stride_kt, stride_tb, stride_ob, stride_oh,
        scale,
        GROUP: tl.constexpr, BLOCK: tl.constexpr, D: tl.constexpr,
    ):
        """One program = one user and one query head. It walks that user's blocks one by one."""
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


def triton_attention(q, pool_k, pool_v, table, lengths):
    """q: [B, heads, D]; pool_k/v: [blocks, kv_heads, BLOCK, D]; table: [B, n] int32."""
    B, heads, D = q.shape
    out = torch.empty(B, heads, D, dtype=q.dtype, device=q.device)
    paged_attention_kernel[(B, heads)](
        q, pool_k, pool_v, table, lengths, out,
        q.stride(0), q.stride(1), pool_k.stride(0), pool_k.stride(1), pool_k.stride(2),
        table.stride(0), out.stride(0), out.stride(1),
        D ** -0.5, GROUP=heads // pool_k.shape[1], BLOCK=pool_k.shape[2], D=D)
    return out


def torch_attention(q, pool_k, pool_v, table, lengths):
    """Same result by copying each user's blocks together. Slower, used on CPU and as a check."""
    B, heads, D = q.shape
    kv_heads = pool_k.shape[1]
    table = table.long()
    k = pool_k[table].permute(0, 2, 1, 3, 4).reshape(B, kv_heads, -1, D)
    v = pool_v[table].permute(0, 2, 1, 3, 4).reshape(B, kv_heads, -1, D)
    mask = torch.arange(k.shape[2], device=q.device)[None, :] < lengths[:, None]
    repeat = heads // kv_heads
    out = F.scaled_dot_product_attention(
        q.unsqueeze(2), k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1),
        attn_mask=mask[:, None, None, :])
    return out.squeeze(2)
