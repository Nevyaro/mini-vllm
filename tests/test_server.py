import json

import pytest
from fastapi.testclient import TestClient
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from mini_vllm import Engine
from mini_vllm.server import create_app


@pytest.fixture(scope="module")
def tok():
    vocab = {"<eos>": 0, "<unk>": 1, **{f"w{i}": i for i in range(2, 64)}}
    base = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    base.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=base, eos_token="<eos>", unk_token="<unk>")
    tok.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    return tok


@pytest.fixture
def client(runner, tok):
    engine = Engine(runner, num_blocks=64)
    engine.start()
    yield TestClient(create_app(engine, tok, api_key="secret", max_tokens_limit=50))
    engine.stop()


BODY = {"messages": [{"role": "user", "content": "w5 w6 w7"}], "max_tokens": 6,
        "temperature": 0, "ignore_eos": True}
AUTH = {"Authorization": "Bearer secret"}


def test_key_is_required(client):
    assert client.post("/v1/chat/completions", json=BODY).status_code == 401
    bad = {"Authorization": "Bearer nope"}
    assert client.post("/v1/chat/completions", json=BODY, headers=bad).status_code == 401


def test_answer_and_exact_usage(client):
    reply = client.post("/v1/chat/completions", json=BODY, headers=AUTH).json()
    assert reply["usage"] == {"prompt_tokens": 3, "completion_tokens": 6, "total_tokens": 9}


def test_streaming(client):
    body = dict(BODY, stream=True, stream_options={"include_usage": True})
    lines = client.post("/v1/chat/completions", json=body, headers=AUTH).text.split("\n\n")
    events = [json.loads(x[6:]) for x in lines if x.startswith("data: {")]
    assert events[-1]["usage"]["completion_tokens"] == 6
    assert "data: [DONE]" in lines


def test_limits(client):
    post = lambda **kw: client.post("/v1/chat/completions", json=dict(BODY, **kw), headers=AUTH)
    assert post(max_tokens=51).status_code == 400
    assert post(temperature=9).status_code == 422
    assert post(messages=[]).status_code == 422


def test_rate_limit(runner, tok):
    engine = Engine(runner, num_blocks=64)
    c = TestClient(create_app(engine, tok, requests_per_minute=2))
    codes = [c.get("/v1/models").status_code for _ in range(3)]
    assert codes == [200, 200, 429]
