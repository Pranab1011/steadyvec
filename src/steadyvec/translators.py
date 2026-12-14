from pathlib import Path

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download

from steadyvec.catalogue import CATALOGUE, dimensions, model_name
from steadyvec.models import as_vectors


class Translator:
    """Converts vectors from one model into vectors that fit another model's index."""

    def __init__(self, source, target, function):
        self.source, self.target = model_name(source), model_name(target)
        self.function = function

    def __call__(self, vectors):
        vectors = np.asarray(vectors, dtype=np.float32)
        name = f"The translator from {self.source} to {self.target}"
        translated = as_vectors(self.function(vectors), len(vectors), dimensions(self.target), name)
        return translated / np.linalg.norm(translated, axis=1, keepdims=True)


def translation_model(source, target):
    """Wrap your own translation function, so it can be used wherever a ready-made translator can:

        @translation_model("BAAI/bge-m3", "openai/text-embedding-3-small")
        def my_translator(vectors):
            return call_my_server(vectors)
    """
    return lambda function: Translator(source, target, function)


def load_translator(location, source, target):
    """Load a translator from a local .onnx file or a Hugging Face repo, to run inside this process.

    Repos in the catalogue stay at the version listed there.
    """
    listed = next((t for t in CATALOGUE["translators"] if t["repo"] == location), None)
    if listed:
        source, target = listed["from"], listed["to"]
    if Path(location).suffix == ".onnx":
        path = location
    else:
        path = hf_hub_download(location, "model.onnx", revision=listed["revision"] if listed else None)

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs()[0], session.get_outputs()[0]
    for model, length in ((source, inputs.shape[-1]), (target, outputs.shape[-1])):
        if dimensions(model) not in (None, length):
            raise ValueError(f"{location} has vectors of length {length} for {model}, which uses {dimensions(model)}.")
    return Translator(source, target, lambda vectors: session.run(None, {inputs.name: vectors})[0])
