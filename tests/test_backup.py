import numpy as np
import pytest

from steadyvec import Backup
from steadyvec.backup import default_backup
from test_translators import save_translator

MAIN = "openai/text-embedding-3-small"


@pytest.fixture
def connected(monkeypatch):
    names = []

    def connect(name, api_key):
        names.append(name)
        return lambda texts: np.eye(4096, dtype=np.float32)[:len(texts)]

    monkeypatch.setattr("steadyvec.backup.connect", connect)
    return names


def test_default_backup_is_embedded_then_translated(tmp_path, monkeypatch, connected):
    path = save_translator(tmp_path / "model.onnx", np.eye(4096, 1536, dtype=np.float32))
    monkeypatch.setattr("steadyvec.translators.hf_hub_download", lambda *args, **kwargs: path)
    vectors = Backup(MAIN)(["first", "second"])
    assert connected == ["openrouter/qwen/qwen3-embedding-8b"]
    np.testing.assert_array_equal(vectors, np.eye(1536)[:2])


def test_own_translator_allows_models_we_do_not_know(tmp_path, connected):
    path = save_translator(tmp_path / "mine.onnx", np.eye(4096, 8, dtype=np.float32))
    backup = Backup("openrouter/amazon/titan-embed-text-v2", "openrouter/mongodb/voyage-4", path)
    assert backup(["hello"]).shape == (1, 8)


def test_unknown_pair_names_the_known_backups():
    with pytest.raises(ValueError, match="No known translator .* qwen3-embedding-8b"):
        Backup(MAIN, "openrouter/mongodb/voyage-4")


def test_no_default_for_a_model_nothing_translates_into():
    with pytest.raises(ValueError, match="No default backup"):
        default_backup("openai/text-embedding-ada-002")


def test_translator_for_the_opposite_direction_is_refused(tmp_path, monkeypatch, connected):
    path = save_translator(tmp_path / "model.onnx", np.eye(1024, dtype=np.float32))
    monkeypatch.setattr("steadyvec.translators.hf_hub_download", lambda *args, **kwargs: path)
    with pytest.raises(ValueError, match="goes from bge-m3 to multilingual-e5-large"):
        Backup("openrouter/baai/bge-m3", "local/intfloat/multilingual-e5-large",
               "QuerynAi/queryn-adapter-bge-m3_to_me5-large")


def test_translator_with_the_wrong_length_is_refused(tmp_path, connected):
    path = save_translator(tmp_path / "mine.onnx", np.eye(4096, 8, dtype=np.float32))
    with pytest.raises(ValueError, match="length 8, but openai/text-embedding-3-small uses 1536"):
        Backup(MAIN, "openrouter/qwen/qwen3-embedding-8b", path)
