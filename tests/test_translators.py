import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from steadyvec import find_translators, translation_model
from steadyvec.catalogue import CATALOGUE, MODELS, model_name
from steadyvec.translators import load_translator


def save_translator(path, matrix):
    rows, columns = matrix.shape
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["vectors", "matrix"], ["translated"])],
        "translator",
        [helper.make_tensor_value_info("vectors", TensorProto.FLOAT, ["batch", rows])],
        [helper.make_tensor_value_info("translated", TensorProto.FLOAT, ["batch", columns])],
        [helper.make_tensor("matrix", TensorProto.FLOAT, matrix.shape, matrix.flatten())],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), path)
    return str(path)


def test_own_translator_file(tmp_path):
    swap_axes = np.array([[0, 3], [3, 0]], dtype=np.float32)
    translate = load_translator(save_translator(tmp_path / "mine.onnx", swap_axes), "model-a", "model-b")
    np.testing.assert_allclose(translate([[1, 0], [0, 1]]), [[0, 1], [1, 0]])


def test_own_translator_function():
    @translation_model("model-a", "model-b")
    def double(vectors):
        return (vectors * 2).tolist()

    np.testing.assert_allclose(double([[3, 4]]), [[0.6, 0.8]])


def test_translator_returning_too_few_vectors_is_refused():
    drop_one = translation_model("model-a", "model-b")(lambda vectors: vectors[1:])
    with pytest.raises(ValueError, match="should return 2 vectors"):
        drop_one([[1, 0], [0, 1]])


def test_file_with_the_wrong_length_is_refused_when_loaded(tmp_path):
    path = save_translator(tmp_path / "mine.onnx", np.eye(1024, 8, dtype=np.float32))
    with pytest.raises(ValueError, match="length 8 for openai/text-embedding-3-small, which uses 1536"):
        load_translator(path, "bge-m3", "openai/text-embedding-3-small")


def test_listed_repo_is_pinned_and_others_are_not(tmp_path, monkeypatch):
    asked = {}

    def download(repo, filename, revision):
        asked[repo] = revision
        return save_translator(tmp_path / "model.onnx", np.eye(1024, dtype=np.float32))

    monkeypatch.setattr("steadyvec.translators.hf_hub_download", download)
    listed = CATALOGUE["translators"][0]
    load_translator(listed["repo"], listed["from"], listed["to"])
    load_translator("someone/else", "model-a", "model-b")
    assert asked == {listed["repo"]: listed["revision"], "someone/else": None}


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


@pytest.mark.parametrize("name", MODELS)
def test_default_backup_has_a_translator(name):
    default = MODELS[name].get("default_backup")
    pairs = {(t["from"], t["to"]) for t in CATALOGUE["translators"]}
    assert default is None or (default, name) in pairs
