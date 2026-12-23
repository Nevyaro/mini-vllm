# Architecture

This page explains how mini-vLLM works, from a request arriving to a word being streamed back.
Everything here describes the code in `v1/` and `v2/`. The model weights and the tokenizer come from Hugging Face;
the forward pass, scheduler, KV cache and attention kernel are my own code.

## Request flow

```mermaid
flowchart LR
    C["Client (curl, requests, OpenAI library)"] -->|"POST /v1/chat/completions"| A["FastAPI app (uvicorn thread)"]
    A -->|"Request object"| Q[("incoming queue")]
    Q --> E["Engine thread: scheduler loop"]
    E <--> P["PrefixPool: KV blocks + prefix cache"]
    E --> M["Own Qwen2 model: prefill in chunks, decode one token for every user"]
    M <--> P
    E -->|"new token ids"| A
    A -->|"text pieces (server-sent events)"| C
```

- The web server (`v1/step09_api_server.py`) turns the chat messages into token ids with the Hugging Face chat template and puts a request in a queue.
- One **engine thread** owns the GPU. It runs the scheduler loop below forever and pushes new token ids back to each request.
- The web side decodes token ids into text and sends them as server-sent events. It waits if the last token is half of a character.
- Endpoints: `/v1/chat/completions` (streaming or not), `/health`, `/metrics` (queue depth, running requests, KV blocks used, preemptions, prefix tokens reused).

## The scheduler loop

Every pass of the loop does these things in order (`Engine._loop` in `v1/step09_api_server.py`):

1. Take in new requests from the queue.
2. Drop users who disconnected and give their KV blocks back.
3. If no prompt is being read and a slot is free (at most `MAX_BATCH = 8` running), take the next waiting request.
   Look up cached blocks for its prompt, then reserve blocks for the rest.
4. Read **one chunk** (`CHUNK = 256` tokens) of that prompt. When the prompt is finished, the user joins the running group.
5. Make sure every running user has room for one more token. If the pool is full, **pause the newest user** (give back its blocks, put it back in the queue); it restarts later by re-reading its prompt plus the words it already wrote.
6. Run **one decode step** for everyone who is running (one new token each), and send the new tokens out.

Reading one chunk per loop is what keeps a long prompt from stalling everyone else (chunked prefill).

## Memory layout: the paged KV cache

The KV cache stores the attention keys and values of every word already processed, so they are not recomputed.

- One big tensor pair `pool.k` and `pool.v`, made once, shaped `[layers, blocks, kv_heads, 16, head_dim]`.
- It is cut into **blocks of 16 tokens**. A user borrows blocks as its text grows and gives them back when it finishes.
- Each user has a **block table**: the list of pool blocks that hold its words, in order. Its length `n` says how many tokens are stored.
- For Qwen2.5-1.5B (28 layers, 2 key/value heads, head size 128) one block costs about 0.44 MB in float16, so 512 blocks take about 235 MB.
  (Derived from the model config; the number of blocks is a setting.)
- No memory is reserved for the longest possible answer, so many more users fit than with one big buffer per user.

```mermaid
flowchart TB
    subgraph POOL["KV pool: blocks of 16 tokens"]
        B0["block 0"] --- B1["block 1"] --- B2["block 2"] --- B3["block 3"] --- B4["block 4"] --- B5["block 5"]
    end
    U1["user A: block table [3, 0, 5]"] -.-> B3
    U1 -.-> B0
    U1 -.-> B5
    U2["user B: block table [1, 4]"] -.-> B1
    U2 -.-> B4
    F["free list: [2]"] -.-> B2
```

## Prefix caching

`PrefixPool` (`v1/step08_prefix_caching.py`) remembers each **full** block of a finished prompt, keyed by the exact tokens from the start of the prompt up to the end of that block.
A later user whose prompt starts with the same tokens reuses those blocks and only reads the rest. A reference count per block says how many users are using it,
and a block nobody uses can be thrown away when space is needed. Because the key includes everything before the block, two prompts only share blocks if the whole opening matches.

## One decode step: v1 and v2

| | v1 (`decode_paged`, step 6) | v2 (`decode_lean`, v2 step 2) |
|---|---|---|
| Attention | Gather each user's blocks into one tensor, repeat key/value heads, build a mask, PyTorch attention | **Own Triton kernel** reads the blocks directly through the block table (online softmax, grouped-query) |
| q, k, v | Three matrix multiplies | **One** (weights glued together) |
| MLP gate and up | Two matrix multiplies | **One** (weights glued together) |
| Rotary values | Recomputed in every layer, for q and k | Computed **once per step** |
| RMSNorm | About 7 small operations | One fused PyTorch call |
| Index tensors | Four copies to the GPU | **One** copy |
| GPU launches per step | about 2,093 | about 434 |

The glued weights replace the original ones (the layers point into the glued tensors), so no extra GPU memory is used.
The Triton kernel (`paged_attention_kernel`) runs one program per (user, query head): it walks that user's blocks, keeping a running maximum,
a running sum and a running weighted sum of values, so it never builds the full attention matrix.

## Speculative decoding (prompt lookup)

`v1/step10_speculative_decoding.py` guesses up to `K = 4` next words by finding the last 3, 2 or 1 words earlier in the text (longest match first)
and copying what followed. The model checks all guesses in **one** pass and keeps the ones it agrees with, so the output is identical to normal decoding.
It helps when the answer copies the prompt and does little otherwise. It works for one request at a time and is not part of the server.

## How correctness is checked

Every step prints a check against the previous one:

- Own generation loop and own forward pass must give the same tokens as Hugging Face `generate()`.
- Batched, paged, chunked, prefix-cached and Triton versions must give the same answers as one-user-at-a-time decoding. This is tested in float32, where it must be exact.
- The tests are also run with a **tiny pool** so that users are paused and resumed, which is where bugs hide.
- In float16 a 3/4 match can happen, because batching changes the order of rounding. That is a numerical difference, not a logic bug (see [FAILURES.md](FAILURES.md)).

## What is mine, what is not

| From libraries | Written by me |
|---|---|
| Model weights and tokenizer (Hugging Face) | Qwen2 forward pass, rotary embeddings, attention, MLP |
| PyTorch, Triton, FastAPI, uvicorn | Scheduler, continuous batching, paged KV cache, chunked prefill, prefix cache |
| Chat template | Streaming server logic, metrics, benchmark client, Triton kernel, lean decode step |

## Design choices and what they cost

| Choice | Why | Cost |
|---|---|---|
| Greedy decoding only | Outputs can be compared exactly with Hugging Face | No temperature or top-p (see roadmap) |
| Files are notebook cells sharing variables | Fast to build and explain step by step | Not importable as a package, hard to test (see roadmap) |
| Fixed block size of 16 tokens | Simple block tables | Some wasted space in each user's last block |
| One Triton program per (user, query head) | Simple and correct | Reads each key/value head several times; a second kernel design that shared reads was not faster ([experiments](../experiments/README.md)) |
| Pause the newest user when the pool is full | Keeps older users' work | A paused user re-reads its text when it returns |
