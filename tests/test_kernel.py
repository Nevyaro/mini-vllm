"""Triton kernel against the PyTorch reference, on CPU through Triton's interpreter."""
import pytest
import torch

pytest.importorskip("triton")
from mini_vllm import kernels  # noqa: E402


def test_kernel_matches_torch():
    torch.manual_seed(0)
    pool_k = torch.randn(6, 2, 4, 16)
    pool_v = torch.randn(6, 2, 4, 16)
    q = torch.randn(2, 4, 16)
    table = torch.tensor([[3, 1, 0], [5, 2, 4]], dtype=torch.int32)
    lengths = torch.tensor([6, 11], dtype=torch.int32)
    a = kernels.triton_attention(q, pool_k, pool_v, table, lengths)
    b = kernels.torch_attention(q, pool_k, pool_v, table, lengths)
    assert torch.allclose(a, b, atol=1e-5)
