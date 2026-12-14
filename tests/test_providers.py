import json

import httpx
import pytest

from steadyvec.providers import BATCH_SIZE, api_model, connect


def test_long_lists_are_split_and_order_is_kept():
    sizes = []

    def answer(request):
        texts = json.loads(request.content)["input"]
        sizes.append(len(texts))
        data = [{"index": i, "embedding": [float(text), 0.0]} for i, text in enumerate(texts)]
        return httpx.Response(200, json={"data": data[::-1]})

    embed = api_model("https://example.test/v1", "some-model", "key", httpx.MockTransport(answer))
    vectors = embed([str(n) for n in range(BATCH_SIZE + 4)])
    assert sizes == [BATCH_SIZE, 4]
    assert [vector[0] for vector in vectors] == list(range(BATCH_SIZE + 4))


@pytest.mark.parametrize("response, error", [
    (httpx.Response(503), httpx.HTTPStatusError),
    (httpx.Response(200, json={"error": {"message": "no provider available"}}), RuntimeError),
])
def test_failures_are_raised(response, error):
    embed = api_model("https://example.test/v1", "some-model", "key", httpx.MockTransport(lambda request: response))
    with pytest.raises(error):
        embed(["hello"])


def test_missing_key_and_unknown_provider(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        connect("openai/text-embedding-3-small")
    with pytest.raises(ValueError, match="Unknown provider"):
        connect("nowhere/some-model")
