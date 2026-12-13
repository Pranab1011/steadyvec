import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from steadyvec import Translator, find_translators
from steadyvec.translators import CATALOGUE, MODELS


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
    translate = Translator.load(save_translator(tmp_path / "mine.onnx", swap_axes))
    np.testing.assert_allclose(translate([[1, 0], [0, 1]]), [[0, 1], [1, 0]])


def test_listed_repo_is_pinned_and_others_are_not(tmp_path, monkeypatch):
    asked = {}

    def download(repo, filename, revision):
        asked[repo] = revision
        return save_translator(tmp_path / "model.onnx", np.eye(2, dtype=np.float32))

    monkeypatch.setattr("steadyvec.translators.hf_hub_download", download)
    listed = CATALOGUE["translators"][0]
    Translator.load(listed["repo"])
    Translator.load("someone/else")
    assert asked == {listed["repo"]: listed["revision"], "someone/else": None}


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
