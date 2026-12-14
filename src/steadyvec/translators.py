import os

import httpx
import numpy as np

from steadyvec.catalogue import dimensions, model_name
from steadyvec.models import as_vectors
from steadyvec.providers import post

HUGGING_FACE = ".endpoints.huggingface.cloud"
BATCH_SIZE = 32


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
    """Wrap a function that calls your own translation server:

        @translation_model("BAAI/bge-m3", "openai/text-embedding-3-small")
        def my_translator(vectors):
            return call_my_server(vectors.tolist())
    """
    return lambda function: Translator(source, target, function)


def connect_translator(url, source, target, api_key=None):
    """Use a translator hosted on a Hugging Face Inference Endpoint."""
    # Only Hugging Face may receive the Hugging Face key.
    if httpx.URL(url).scheme != "https" or not httpx.URL(url).host.endswith(HUGGING_FACE):
        raise ValueError(f"{url!r} is not a Hugging Face endpoint (https://...{HUGGING_FACE}). "
                         "For a translator hosted anywhere else, wrap a function with @translation_model(from, to).")
    api_key = api_key or os.environ.get("HF_TOKEN")
    if not api_key:
        raise ValueError("The Hugging Face translator needs an API key. Set HF_TOKEN.")
    return Translator(source, target, hugging_face_endpoint(url, api_key))


def hugging_face_endpoint(url, api_key, transport=None):
    """The endpoint gets {"inputs": [vector, ...]} and should return the translated vectors in the same order."""
    client = httpx.Client(headers={"Authorization": f"Bearer {api_key}"}, timeout=30, transport=transport)

    def translate(vectors):
        translated = []
        for start in range(0, len(vectors), BATCH_SIZE):
            translated += post(client, url, {"inputs": vectors[start:start + BATCH_SIZE].tolist()})
        return translated

    return translate
