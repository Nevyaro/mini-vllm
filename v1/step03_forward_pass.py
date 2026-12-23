# Step 3: your own Qwen2 forward pass. Run the Step 1 cell first (it creates `model` and `tok`).
import torch
import torch.nn as nn
import torch.nn.functional as F

cfg = model.config
HEADS = cfg.num_attention_heads     # heads that make queries
KV_HEADS = cfg.num_key_value_heads  # fewer heads store keys/values (saves memory)
HEAD_DIM = cfg.hidden_size // HEADS
THETA = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]


class RMSNorm(nn.Module):
    """Keeps numbers in a stable range."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(cfg.hidden_size))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
        return self.weight * y.to(x.dtype)


def rope(x, start):
    """Adds word position to queries and keys (rotary position embedding)."""
    length = x.shape[-2]
    pos = torch.arange(start, start + length, device=x.device).float()
    freq = 1.0 / THETA ** (torch.arange(0, HEAD_DIM, 2, device=x.device).float() / HEAD_DIM)
    angle = torch.outer(pos, freq)
    angle = torch.cat([angle, angle], dim=-1)
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    half1, half2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-half2, half1], dim=-1) * sin


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        h = cfg.hidden_size
        self.q_proj = nn.Linear(h, HEADS * HEAD_DIM)
        self.k_proj = nn.Linear(h, KV_HEADS * HEAD_DIM)
        self.v_proj = nn.Linear(h, KV_HEADS * HEAD_DIM)
        self.o_proj = nn.Linear(HEADS * HEAD_DIM, h, bias=False)

    def forward(self, x, cache):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, HEADS, HEAD_DIM).transpose(1, 2)
        k = self.k_proj(x).view(B, T, KV_HEADS, HEAD_DIM).transpose(1, 2)
        v = self.v_proj(x).view(B, T, KV_HEADS, HEAD_DIM).transpose(1, 2)
        past = 0 if cache is None else cache[0].shape[-2]
        q, k = rope(q, past), rope(k, past)
        if cache is not None:  # KV cache: add the new token's notes to the old ones
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        repeat = HEADS // KV_HEADS  # several query heads share one key/value head
        out = F.scaled_dot_product_attention(
            q, k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1),
            is_causal=(past == 0 and T > 1))  # prompt words cannot look ahead
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1)), (k, v)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        h, i = cfg.hidden_size, cfg.intermediate_size
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        self.mlp = MLP()
        self.input_layernorm = RMSNorm()
        self.post_attention_layernorm = RMSNorm()

    def forward(self, x, cache):
        attn, cache = self.self_attn(self.input_layernorm(x), cache)
        x = x + attn
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, cache


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Layer() for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm()


class MyQwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Body()
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, ids, caches):
        x = self.model.embed_tokens(ids)
        new_caches = []
        for layer, cache in zip(self.model.layers, caches):
            x, cache = layer(x, cache)
            new_caches.append(cache)
        return self.lm_head(self.model.norm(x[:, -1])), new_caches


mine = MyQwen().to(device=model.device, dtype=model.dtype).eval()
mine.load_state_dict(model.state_dict())  # copy the downloaded weights into your model


@torch.no_grad()
def my_generate(ids, max_new_tokens):
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    caches = [None] * cfg.num_hidden_layers
    output = []
    for _ in range(max_new_tokens):
        logits, caches = mine(ids, caches)
        ids = logits.argmax(dim=-1, keepdim=True)
        output.append(ids.item())
        if ids.item() in eos_ids:
            break
    return output


inputs = tok("Explain how a computer works in simple words.", return_tensors="pt").to(model.device)
out_mine = my_generate(inputs.input_ids, 100)
out_hf = model.generate(**inputs, do_sample=False, repetition_penalty=1.0,
                        max_new_tokens=100, pad_token_id=tok.eos_token_id)
out_hf = out_hf[0, inputs.input_ids.shape[1]:].tolist()

print(tok.decode(out_mine, skip_special_tokens=True))
print("MATCH" if out_mine == out_hf else "DIFFERENT")
