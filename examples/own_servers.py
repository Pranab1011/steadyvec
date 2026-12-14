"""Both embedding models and the translator run on your own servers."""

import os

import httpx

from steadyvec import Embedder, embedding_model, translation_model


def call_server(url, model, texts):
    response = httpx.post(f"{url}/v1/embeddings", json={"model": model, "input": texts}, timeout=5)
    response.raise_for_status()
    return [item["embedding"] for item in response.json()["data"]]


@embedding_model("intfloat/multilingual-e5-large")
def main_model(texts):
    return call_server(os.environ["MAIN_URL"], "intfloat/multilingual-e5-large", texts)


@embedding_model("BAAI/bge-m3")
def backup_model(texts):
    return call_server(os.environ["BACKUP_URL"], "BAAI/bge-m3", texts)


@translation_model("BAAI/bge-m3", "intfloat/multilingual-e5-large")
def translator(vectors):
    # Send and read whatever your own server uses.
    response = httpx.post(os.environ["TRANSLATOR_URL"], json={"inputs": vectors.tolist()}, timeout=5)
    response.raise_for_status()
    return response.json()


embed = Embedder(main_model, backup_model, translator)

vectors = embed(["Where is my order?"])
print(f"{len(vectors[0])} numbers from {vectors.model}, translated: {vectors.translated}")
