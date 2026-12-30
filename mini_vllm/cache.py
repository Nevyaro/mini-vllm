"""Paged KV cache: fixed-size blocks, block tables, shared prefixes, swap to CPU."""
import torch


class BlockPool:
    def __init__(self, num_layers, num_blocks, kv_heads, block_size, head_dim, dtype, device):
        shape = (num_layers, num_blocks, kv_heads, block_size, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.block_size, self.total = block_size, num_blocks
        self.reset()

    def reset(self):
        self.free = list(range(self.total))
        self.cache = {}  # all tokens from the start up to this block -> block number
        self.refs = {}   # cached block number -> users holding it now
        self.preemptions = self.reused = 0

    def lookup(self, tokens):
        """Cached blocks matching the start of `tokens`. The caller then holds a reference."""
        found = []
        # stop before the last token: it must be run to produce the next one
        for end in range(self.block_size, len(tokens), self.block_size):
            block = self.cache.get(tuple(tokens[:end]))
            if block is None:
                break
            found.append(block)
        for b in found:
            self.refs[b] += 1
        return found

    def remember(self, tokens, blocks):
        size = self.block_size
        for i, end in enumerate(range(size, len(tokens) + 1, size)):
            key = tuple(tokens[:end])
            if key not in self.cache:
                self.cache[key] = blocks[i]
                self.refs[blocks[i]] = 1

    def ensure(self, count):
        """Make `count` blocks free, forgetting unused cached blocks if needed."""
        if len(self.free) < count:
            for key in sorted(self.cache, key=len, reverse=True):  # longest first
                block = self.cache[key]
                if self.refs[block] == 0:
                    del self.cache[key], self.refs[block]
                    self.free.append(block)
                    if len(self.free) >= count:
                        break
        return len(self.free) >= count

    def take(self, count):
        return [self.free.pop() for _ in range(count)]

    def release_blocks(self, blocks):
        for block in blocks:
            if block in self.refs:
                self.refs[block] -= 1     # shared: keep it for later users
            else:
                self.free.append(block)   # private: give it back

    def release(self, r):
        self.release_blocks(r.blocks)
        r.blocks, r.n = [], 0

    def swap_out(self, r):
        """Copy a request's blocks to CPU memory, then free them."""
        idx = torch.tensor(r.blocks, device=self.k.device)
        r.swapped = (self.k[:, idx].cpu(), self.v[:, idx].cpu(), r.n)
        self.release(r)

    def swap_in(self, r):
        """Bring the blocks back. Returns False if there is no room yet."""
        k, v, n = r.swapped
        count = k.shape[1]
        full = n == count * self.block_size  # would need one more block at once: ask for it now
        if not self.ensure(count + full):
            return False
        r.blocks, r.n, r.swapped = self.take(count), n, None
        idx = torch.tensor(r.blocks, device=self.k.device)
        self.k[:, idx] = k.to(self.k.device)
        self.v[:, idx] = v.to(self.v.device)
        return True

    def used(self):
        return self.total - len(self.free)
