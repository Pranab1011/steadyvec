"""Both embedding models run on your own servers. SteadyVec switches to the backup when the main one fails."""

import os

import httpx

from steadyvec import Embedder, embedding_model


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


embed = Embedder(main_model, backup_model)

vectors = embed(["Where is my order?"])
print(f"{len(vectors[0])} numbers from {vectors.model}, translated: {vectors.translated}")

# If the translator runs on a server of yours too, wrap that call and pass it as the third argument:
#
#     @translation_model("BAAI/bge-m3", "intfloat/multilingual-e5-large")
#     def my_translator(vectors):
#         ...
#
#     embed = Embedder(main_model, backup_model, my_translator)
