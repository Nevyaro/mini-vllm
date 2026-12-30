"""Choose the next token from the model's scores (greedy, temperature, top-p)."""
import torch


def pick(logits, temperature=0.0, top_p=1.0, generator=None):
    """logits: 1-D tensor, one score per token. Returns a token id (int)."""
    if temperature == 0:
        return int(logits.argmax())
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if top_p < 1.0:
        sorted_probs, ids = probs.sort(descending=True)
        # keep a token while the total BEFORE it is below top_p (so the first is always kept)
        keep = (sorted_probs.cumsum(-1) - sorted_probs) < top_p
        sorted_probs = sorted_probs * keep
        return int(ids[torch.multinomial(sorted_probs, 1, generator=generator)])
    return int(torch.multinomial(probs, 1, generator=generator))
