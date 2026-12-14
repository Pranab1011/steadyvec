import json

import httpx
import numpy as np
import pytest

from steadyvec import find_translators, translation_model
from steadyvec.catalogue import CATALOGUE, MODELS, model_name
from steadyvec.translators import BATCH_SIZE, connect_translator, hugging_face_endpoint

ENDPOINT = "https://abc123.us-east-1.aws.endpoints.huggingface.cloud"


def test_own_translator():
    @translation_model("model-a", "model-b")
    def double(vectors):
        return (vectors * 2).tolist()

    np.testing.assert_allclose(double([[3, 4]]), [[0.6, 0.8]])


def test_translator_returning_too_few_vectors_is_refused():
    drop_one = translation_model("model-a", "model-b")(lambda vectors: vectors[1:])
    with pytest.raises(ValueError, match="should return 2 vectors"):
        drop_one([[1, 0], [0, 1]])


def test_translator_returning_the_wrong_length_is_refused():
    short = translation_model("bge-m3", "openai/text-embedding-3-small")(lambda vectors: vectors)
    with pytest.raises(ValueError, match="length 1536, but returned 1024"):
        short(np.eye(1024)[:1])


def test_hugging_face_endpoint_gets_the_key_and_small_batches():
    sizes = []

    def answer(request):
        assert request.headers["Authorization"] == "Bearer secret"
        vectors = json.loads(request.content)["inputs"]
        sizes.append(len(vectors))
        return httpx.Response(200, json=[[-n for n in vector] for vector in vectors])

    translate = hugging_face_endpoint(ENDPOINT, "secret", httpx.MockTransport(answer))
    vectors = np.arange(2 * (BATCH_SIZE + 3), dtype=np.float32).reshape(-1, 2)
    np.testing.assert_array_equal(translate(vectors), -vectors)
    assert sizes == [BATCH_SIZE, 3]


def test_hugging_face_key_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(ValueError, match="Set HF_TOKEN"):
        connect_translator(ENDPOINT, "bge-m3", "multilingual-e5-large")
    monkeypatch.setenv("HF_TOKEN", "secret")
    translator = connect_translator(ENDPOINT, "BAAI/bge-m3", "intfloat/multilingual-e5-large")
    assert (translator.source, translator.target) == ("bge-m3", "multilingual-e5-large")


@pytest.mark.parametrize("address", [
    "https://translator.example.com",
    "http://abc123.endpoints.huggingface.cloud",
    "https://endpoints.huggingface.cloud.example.com",
    "QuerynAi/queryn-adapter-bge-m3_to_te3-small",
])
def test_the_hugging_face_key_goes_nowhere_else(address, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret")
    with pytest.raises(ValueError, match="wrap a function with @translation_model"):
        connect_translator(address, "bge-m3", "multilingual-e5-large")


@pytest.mark.parametrize("written", ["bge-m3", "BAAI/bge-m3", "openrouter/baai/bge-m3"])
def test_model_names_can_be_written_several_ways(written):
    assert model_name(written) == "bge-m3"


def test_unknown_names_are_not_guessed():
    assert model_name("my-company/bge-m3") == "my-company/bge-m3"


def test_find_translators_puts_the_most_similar_first():
    found = find_translators("openrouter/openai/text-embedding-3-small")
    assert found[0]["from"] == "qwen3-embedding-8b"
    assert {t["to"] for t in found} == {"text-embedding-3-small"}
    assert found == find_translators("openai/text-embedding-3-small")
    assert find_translators("openrouter/amazon/titan-embed-text-v2") == []


def test_the_catalogue_only_names_models_it_describes():
    assert {name for t in CATALOGUE["translators"] for name in (t["from"], t["to"])} <= set(MODELS)
