"""Own forward pass for Qwen2 over the paged KV cache, using the weights of a Hugging Face model."""
import torch
import torch.nn.functional as F

from . import kernels
from .cache import BlockPool


class ModelRunner:
    def __init__(self, hf_model, block_size=16, attention="auto"):
        cfg = hf_model.config
        if cfg.model_type != "qwen2":
            raise ValueError(f"only Qwen2 models are supported, got {cfg.model_type}")
        self.cfg, self.model, self.block_size = cfg, hf_model.eval(), block_size
        self.device = hf_model.lm_head.weight.device
        self.dtype = hf_model.lm_head.weight.dtype
        self.heads, self.kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // self.heads
        theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]
        self.inv_freq = 1.0 / theta ** (
            torch.arange(0, self.head_dim, 2, device=self.device).float() / self.head_dim)
        if attention == "auto":
            attention = "triton" if self.device.type == "cuda" and kernels.triton else "torch"
        self.attention = kernels.triton_attention if attention == "triton" else kernels.torch_attention
        self._fuse()

    def _fuse(self):
        """Glue q/k/v (and gate/up) weights; point the original layers INTO them (no extra memory)."""
        qd, kd = self.heads * self.head_dim, self.kv_heads * self.head_dim
        self.fused = []
        for layer in self.model.model.layers:
            a, m = layer.self_attn, layer.mlp
            w = torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]).detach().contiguous()
            b = torch.cat([a.q_proj.bias, a.k_proj.bias, a.v_proj.bias]).detach().contiguous()
            gu = torch.cat([m.gate_proj.weight, m.up_proj.weight]).detach().contiguous()
            a.q_proj.weight.data, a.k_proj.weight.data, a.v_proj.weight.data = (
                w[:qd], w[qd:qd + kd], w[qd + kd:])
            a.q_proj.bias.data, a.k_proj.bias.data, a.v_proj.bias.data = (
                b[:qd], b[qd:qd + kd], b[qd + kd:])
            inter = self.cfg.intermediate_size
            m.gate_proj.weight.data, m.up_proj.weight.data = gu[:inter], gu[inter:]
            self.fused.append((w, b, gu))

    def new_pool(self, num_blocks):
        return BlockPool(self.cfg.num_hidden_layers, num_blocks, self.kv_heads, self.block_size,
                         self.head_dim, self.dtype, self.device)

    def _norm(self, x, weight):
        eps = self.cfg.rms_norm_eps
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), weight, eps)
        y = x.float()
        return weight * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)

    def _rotary(self, pos):
        angle = pos[:, None].float() * self.inv_freq
        angle = torch.cat([angle, angle], dim=-1)[:, None, :]  # [T, 1, head_dim]
        return angle.cos().to(self.dtype), angle.sin().to(self.dtype)

    @staticmethod
    def _rotate(x, cos, sin):
        h1, h2 = x.chunk(2, dim=-1)
        return x * cos + torch.cat([-h2, h1], dim=-1) * sin

    def _layers(self, x, pos, attend):
        """x: [tokens, hidden]. `attend(li, q, k, v)` stores k, v and returns [tokens, heads, D]."""
        cos, sin = self._rotary(pos)  # once for all layers
        qd, kd = self.heads * self.head_dim, self.kv_heads * self.head_dim
        T = x.shape[0]
        for li, layer in enumerate(self.model.model.layers):
            w, b, gu = self.fused[li]
            qkv = F.linear(self._norm(x, layer.input_layernorm.weight), w, b)
            qk = self._rotate(qkv[:, :qd + kd].view(T, self.heads + self.kv_heads, self.head_dim), cos, sin)
            v = qkv[:, qd + kd:].view(T, self.kv_heads, self.head_dim)
            out = attend(li, qk[:, :self.heads].contiguous(), qk[:, self.heads:], v)
            x = x + F.linear(out.reshape(T, -1), layer.self_attn.o_proj.weight)
            gate, up = F.linear(self._norm(x, layer.post_attention_layernorm.weight), gu).chunk(2, -1)
            x = x + F.linear(F.silu(gate) * up, layer.mlp.down_proj.weight)
        return x

    def _logits(self, x):
        return F.linear(self._norm(x, self.model.model.norm.weight), self.model.lm_head.weight)

    @torch.no_grad()
    def decode(self, pool, batch):
        """One new token per request. Stores each request's last token and returns [B, vocab] scores."""
        size = self.block_size
        most = max(len(r.blocks) for r in batch)
        packed = torch.tensor(  # one copy to the GPU for all the small index tensors
            [r.blocks + [0] * (most - len(r.blocks)) + [r.n, r.blocks[r.n // size], r.output[-1]]
             for r in batch], dtype=torch.int64).to(self.device)
        table = packed[:, :most].to(torch.int32).contiguous()
        pos, new_block, token = packed[:, most], packed[:, most + 1], packed[:, most + 2]
        lengths = (pos + 1).to(torch.int32)
        offset = pos % size

        def attend(li, q, k, v):
            pool.k[li][new_block, :, offset] = k
            pool.v[li][new_block, :, offset] = v
            return self.attention(q, pool.k[li], pool.v[li], table, lengths)

        x = self._layers(self.model.model.embed_tokens(token), pos, attend)
        logits = self._logits(x)
        for r in batch:
            r.n += 1
        return logits

    @torch.no_grad()
    def prefill(self, pool, r, chunk):
        """Read up to `chunk` more prompt tokens. Returns [vocab] scores when the prompt is done."""
        ids = torch.tensor(r.todo[r.n:r.n + chunk], device=self.device)
        T, n, size = ids.shape[0], r.n, self.block_size
        table = torch.tensor(r.blocks, device=self.device)
        pos = torch.arange(n, n + T, device=self.device)
        block, offset = table[pos // size], pos % size
        # a token sees everything before the chunk, plus earlier tokens inside it
        mask = torch.ones(T, n + T, dtype=torch.bool, device=self.device)
        mask[:, n:] = mask[:, n:].tril()
        repeat = self.heads // self.kv_heads

        def attend(li, q, k, v):
            old_k = pool.k[li][table].permute(1, 0, 2, 3).reshape(self.kv_heads, -1, self.head_dim)[:, :n]
            old_v = pool.v[li][table].permute(1, 0, 2, 3).reshape(self.kv_heads, -1, self.head_dim)[:, :n]
            all_k = torch.cat([old_k, k.transpose(0, 1)], dim=1)
            all_v = torch.cat([old_v, v.transpose(0, 1)], dim=1)
            pool.k[li][block, :, offset] = k
            pool.v[li][block, :, offset] = v
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None], all_k.repeat_interleave(repeat, 0)[None],
                all_v.repeat_interleave(repeat, 0)[None], attn_mask=mask)
            return out[0].transpose(0, 1)

        x = self._layers(self.model.model.embed_tokens(ids), pos, attend)
        r.n += T
        return self._logits(x[-1:])[0] if r.n == len(r.todo) else None
