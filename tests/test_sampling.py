import torch

from mini_vllm.sampling import pick

LOGITS = torch.tensor([0.5, 0.3, 0.15, 0.05]).log()


def counts(temperature, top_p, n=4000):
    g = torch.Generator().manual_seed(0)
    out = [0, 0, 0, 0]
    for _ in range(n):
        out[pick(LOGITS, temperature, top_p, g)] += 1
    return [c / n for c in out]


def test_temperature_zero_is_greedy():
    assert counts(0, 1.0, 50) == [1.0, 0, 0, 0]


def test_top_p_drops_the_tail():
    result = counts(1.0, 0.75)
    assert result[2] == result[3] == 0
    assert abs(result[0] - 0.625) < 0.03


def test_full_distribution():
    for got, want in zip(counts(1.0, 1.0), [0.5, 0.3, 0.15, 0.05]):
        assert abs(got - want) < 0.03
