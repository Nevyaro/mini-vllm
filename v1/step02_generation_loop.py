# Step 2: your own generation loop. Run the Step 1 cell first (it creates `model` and `tok`).
import torch

PROMPT = "Explain how a computer works in simple words."
MAX_NEW = 100

eos = model.generation_config.eos_token_id  # token(s) that mean "I am finished"
eos_ids = set(eos if isinstance(eos, list) else [eos])


@torch.no_grad()  # we are not training, so do not track gradients
def my_generate(input_ids, max_new_tokens):
    output = []
    cache = None            # the KV cache starts empty
    next_input = input_ids  # first pass reads the whole prompt (prefill)
    for _ in range(max_new_tokens):
        result = model(input_ids=next_input, past_key_values=cache, use_cache=True)
        cache = result.past_key_values
        next_token = result.logits[:, -1, :].argmax(dim=-1)  # pick the most likely token
        output.append(next_token.item())
        if next_token.item() in eos_ids:
            break
        next_input = next_token[:, None]  # later passes read only the new token (decode)
    return output


inputs = tok(PROMPT, return_tensors="pt").to(model.device)

mine = my_generate(inputs.input_ids, MAX_NEW)

# repetition_penalty=1.0 turns off an extra rule that could change the chosen tokens
hf = model.generate(**inputs, do_sample=False, repetition_penalty=1.0,
                    max_new_tokens=MAX_NEW, pad_token_id=tok.eos_token_id)
hf = hf[0, inputs.input_ids.shape[1]:].tolist()  # remove the prompt tokens

print(tok.decode(mine, skip_special_tokens=True))
print("Tokens:", len(mine), "vs", len(hf))
print("MATCH" if mine == hf else "DIFFERENT")
