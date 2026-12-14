import numpy as np

from steadyvec.catalogue import dimensions


class EmbeddingModel:
    """A model's name and the function that calls it, from a list of texts to one vector each."""

    def __init__(self, name, function):
        self.name = name
        self.function = function
        self.dimensions = dimensions(name)

    def __call__(self, texts):
        return as_vectors(self.function(texts), len(texts), self.dimensions, self.name)


def embedding_model(name):
    """Wrap your own embedding function, so it can be used wherever a provider's model can:

        @embedding_model("BAAI/bge-m3")
        def my_backup(texts):
            return call_my_server(texts)
    """
    return lambda function: EmbeddingModel(name, function)


def as_vectors(values, count, length, source):
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != count:
        raise ValueError(f"{source} should return {count} vectors, one per input, but returned shape {vectors.shape}.")
    if length and vectors.shape[1] != length:
        raise ValueError(f"{source} should return vectors of length {length}, but returned {vectors.shape[1]}.")
    return vectors
