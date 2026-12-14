import numpy as np
import pytest

from steadyvec import Backup, embedding_model, translation_model
from steadyvec.backup import default_backup
from steadyvec.models import EmbeddingModel
from test_translators import save_translator

MAIN = "openai/text-embedding-3-small"


@pytest.fixture
def connected(monkeypatch):
    names = []

    def connect(name, api_key):
        names.append(name)
        return EmbeddingModel(name, lambda texts: np.eye(4096)[:len(texts)])

    monkeypatch.setattr("steadyvec.backup.connect", connect)
    return names


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    """Serve a translator of the given shape in place of every download, and note which repos were asked for."""
    repos = []

    def serve(rows, columns):
        def download(repo, *args, **kwargs):
            repos.append(repo)
            return save_translator(tmp_path / "model.onnx", np.eye(rows, columns, dtype=np.float32))

        monkeypatch.setattr("steadyvec.translators.hf_hub_download", download)
        return repos

    return serve


def test_hosted_models_with_the_default_backup(connected, downloads):
    downloads(4096, 1536)
    vectors = Backup(MAIN)(["first", "second"])
    assert connected == ["openrouter/qwen/qwen3-embedding-8b"]
    np.testing.assert_array_equal(vectors, np.eye(1536)[:2])


def test_own_models_find_a_listed_translator(connected, downloads):
    repos = downloads(1024, 1024)

    @embedding_model("intfloat/multilingual-e5-large")
    def my_main(texts):
        raise AssertionError("the main model is down")

    @embedding_model("BAAI/bge-m3")
    def my_backup(texts):
        return np.eye(1024)[:len(texts)].tolist()

    vectors = Backup(my_main, my_backup)(["hello"])
    assert repos == ["QuerynAi/queryn-adapter-bge-m3_to_me5-large"]
    assert connected == []
    np.testing.assert_array_equal(vectors, np.eye(1024)[:1])


def test_everything_can_be_your_own():
    my_backup = embedding_model("our-small-model")(lambda texts: [[len(text), 0] for text in texts])
    my_translator = translation_model("our-small-model", "our-big-model")(lambda vectors: vectors[:, ::-1])
    vectors = Backup("our-big-model", my_backup, my_translator)(["hello", "hi"])
    np.testing.assert_array_equal(vectors, [[0, 1], [0, 1]])


def test_unwrapped_functions_are_explained():
    with pytest.raises(TypeError, match="@embedding_model"):
        Backup(MAIN, lambda texts: [])
    with pytest.raises(TypeError, match="@translation_model"):
        Backup(MAIN, "bge-m3", lambda vectors: vectors)


def test_own_model_returning_the_wrong_length_is_refused(downloads):
    downloads(4096, 1536)
    shortened = embedding_model("Qwen/Qwen3-Embedding-8B")(lambda texts: np.eye(1024)[:len(texts)])
    with pytest.raises(ValueError, match="length 4096, but returned 1024"):
        Backup(MAIN, shortened)(["hello"])


def test_translator_for_the_opposite_direction_is_refused(downloads):
    downloads(1024, 1024)
    with pytest.raises(ValueError, match="goes from bge-m3 to multilingual-e5-large"):
        Backup("bge-m3", "local/intfloat/multilingual-e5-large", "QuerynAi/queryn-adapter-bge-m3_to_me5-large")


def test_unknown_pair_names_the_known_backups():
    with pytest.raises(ValueError, match="No known translator .* qwen3-embedding-8b"):
        Backup(MAIN, "openrouter/mongodb/voyage-4")


def test_no_default_for_a_model_nothing_translates_into():
    with pytest.raises(ValueError, match="No default backup"):
        default_backup("openai/text-embedding-ada-002")
