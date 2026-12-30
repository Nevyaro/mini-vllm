import pytest
import torch
from conftest import PROMPTS, reference, run

from mini_vllm import Engine, Request


def all_blocks_returned(engine):
    pool = engine.pool
    assert all(count == 0 for count in pool.refs.values())
    assert len(pool.free) + len(pool.refs) == pool.total


def test_batched_output_matches_hugging_face(runner):
    engine = Engine(runner, num_blocks=64, max_batch=4, chunk=8)
    reqs = run(engine, PROMPTS)
    for r, p in zip(reqs, PROMPTS):
        assert r.output == reference(runner, p, 12)
    all_blocks_returned(engine)


@pytest.mark.parametrize("mode", ["swap", "recompute"])
def test_pause_and_resume_keeps_answers(runner, mode):
    engine = Engine(runner, num_blocks=18, max_batch=4, chunk=8, preempt=mode, prefix_cache=False)
    reqs = run(engine, PROMPTS)
    assert engine.pool.preemptions > 0  # the small pool really forced pauses
    for r, p in zip(reqs, PROMPTS):
        assert r.output == reference(runner, p, 12)
    all_blocks_returned(engine)


def test_prefix_cache_reuses_blocks_without_changing_answers(runner):
    engine = Engine(runner, num_blocks=64, max_batch=1)
    shared = list(range(2, 22))
    reqs = run(engine, [shared + [30], shared + [31]])
    assert engine.pool.reused >= 16
    assert reqs[1].output == reference(runner, shared + [31], 12)
    all_blocks_returned(engine)


def test_cancel_frees_blocks_and_leaves_others_alone(runner):
    engine = Engine(runner, num_blocks=64, max_batch=4)
    a = engine.submit(Request(PROMPTS[0], 30))
    b = engine.submit(Request(PROMPTS[3], 12))
    for _ in range(4):
        engine.step()
    a.cancelled = True
    engine.run_until_idle()
    assert len(a.output) < 30
    assert b.output == reference(runner, PROMPTS[3], 12)
    all_blocks_returned(engine)


def test_same_seed_same_answer(runner):
    def once(seed):
        engine = Engine(runner, num_blocks=64)
        return run(engine, [PROMPTS[0]], temperature=1.0, top_p=0.9, seed=seed)[0].output
    assert once(1) == once(1)
    assert once(1) != once(2)


def test_eos_stops_and_can_be_ignored(runner):
    first = reference(runner, PROMPTS[0], 1)[0]
    engine = Engine(runner, num_blocks=64, eos_ids=[first])
    stopped = run(engine, [PROMPTS[0]])[0]
    assert stopped.output == [first] and stopped.reason == "stop"
    ignored = run(engine, [PROMPTS[0]], ignore_eos=True)[0]
    assert len(ignored.output) == 12 and ignored.reason == "length"


def test_too_long_request_is_rejected(runner):
    engine = Engine(runner, num_blocks=4)
    with pytest.raises(ValueError):
        engine.submit(Request(PROMPTS[1], 12))


def test_engine_recovers_after_a_crash(runner, monkeypatch):
    engine = Engine(runner, num_blocks=64)
    r = engine.submit(Request(PROMPTS[0], 5))

    def boom(*args):
        raise RuntimeError("simulated")

    with monkeypatch.context() as m:
        m.setattr(runner, "decode", boom)
        with pytest.raises(RuntimeError):
            engine.run_until_idle()
        engine.fail_all("engine error")
    assert r.error == "engine error" and engine.pool.used() == 0
    assert run(engine, [PROMPTS[0]])[0].output == reference(runner, PROMPTS[0], 12)
