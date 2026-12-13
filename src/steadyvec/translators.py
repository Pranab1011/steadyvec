import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download

CATALOGUE = json.loads(files("steadyvec").joinpath("catalogue.json").read_text())
MODELS = CATALOGUE["models"]


def model_name(host):
    """The model behind a provider's name for it, or None if the catalogue doesn't list it."""
    for name, model in MODELS.items():
        if host.lower() in (h.lower() for h in model["hosts"]):
            return name
    return None


def find_translators(main):
    """Known translators into the main model's space, most similar first."""
    target = model_name(main)
    return sorted((t for t in CATALOGUE["translators"] if t["to"] == target), key=lambda t: -t["similarity"])


class Translator:
    """Converts one model's vectors into another's. Runs on this machine, with no provider involved."""

    def __init__(self, path):
        self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.dimensions_in = self.input.shape[-1]
        self.dimensions_out = self.session.get_outputs()[0].shape[-1]

    @classmethod
    def load(cls, source):
        """Load a local .onnx file or a Hugging Face repo. Repos in the catalogue stay at the version listed there."""
        if Path(source).suffix == ".onnx":
            return cls(source)
        listed = {t["repo"]: t["revision"] for t in CATALOGUE["translators"]}
        return cls(hf_hub_download(source, "model.onnx", revision=listed.get(source)))

    def __call__(self, vectors):
        vectors = np.asarray(vectors, dtype=np.float32)
        translated = self.session.run(None, {self.input.name: vectors})[0]
        return translated / np.linalg.norm(translated, axis=1, keepdims=True)
