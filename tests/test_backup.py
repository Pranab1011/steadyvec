import numpy as np
import pytest

from steadyvec import Backup, embedding_model, translation_model
from steadyvec.models import EmbeddingModel

MAIN = "openai/text-embedding-3-small"
ENDPOINT = "https://abc123.us-east-1.aws.endpoints.huggingface.cloud"


def model(name, length=4):
    return embedding_model(name)(lambda texts: np.eye(length)[:len(texts)])


def test_hosted_models_with_a_hugging_face_translator(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret")
    monkeypatch.setattr("steadyvec.backup.connect",
                        lambda name, api_key: EmbeddingModel(name, lambda texts: np.eye(4096)[:len(texts)]))
    monkeypatch.setattr("steadyvec.translators.hugging_face_endpoint",
                        lambda url, api_key: lambda vectors: vectors[:, :1536])
    vectors = Backup(MAIN, "openrouter/qwen/qwen3-embedding-8b", ENDPOINT)(["first", "second"])
    np.testing.assert_array_equal(vectors, np.eye(1536)[:2])


def test_everything_can_be_your_own():
    backup = embedding_model("our-small-model")(lambda texts: [[len(text), 0] for text in texts])
    translator = translation_model("our-small-model", "our-big-model")(lambda vectors: vectors[:, ::-1])
    vectors = Backup("our-big-model", backup, translator)(["hello", "hi"])
    np.testing.assert_array_equal(vectors, [[0, 1], [0, 1]])


def test_same_model_needs_no_translator():
    vectors = Backup("bge-m3", model("BAAI/bge-m3", 1024))(["hello"])
    np.testing.assert_array_equal(vectors, np.eye(1024)[:1])


def test_unwrapped_functions_are_explained():
    with pytest.raises(TypeError, match="@embedding_model"):
        Backup(MAIN, lambda texts: [])
    with pytest.raises(TypeError, match="@translation_model"):
        Backup(MAIN, model("bge-m3"), lambda vectors: vectors)


def test_own_model_returning_the_wrong_length_is_refused():
    translator = translation_model("qwen3-embedding-8b", MAIN)(lambda vectors: vectors)
    with pytest.raises(ValueError, match="length 4096, but returned 1024"):
        Backup(MAIN, model("Qwen/Qwen3-Embedding-8B", 1024), translator)(["hello"])


def test_translator_for_the_opposite_direction_is_refused():
    backwards = translation_model("bge-m3", "multilingual-e5-large")(lambda vectors: vectors)
    with pytest.raises(ValueError, match="goes from bge-m3 to multilingual-e5-large"):
        Backup("bge-m3", model("intfloat/multilingual-e5-large"), backwards)


def test_a_missing_translator_names_one_to_host():
    with pytest.raises(ValueError, match="host this one: .*/QuerynAi/queryn-adapter-bge-m3_to_te3-small"):
        Backup(MAIN, model("bge-m3"))
    with pytest.raises(ValueError, match="host from: qwen3-embedding-8b"):
        Backup(MAIN, model("our-own-model"))
