"""Both embedding models run on your own servers. SteadyVec finds and runs the translator between them."""

import os

import httpx

from steadyvec import Backup, embedding_model


def call_server(url, model, texts):
    response = httpx.post(f"{url}/v1/embeddings", json={"model": model, "input": texts}, timeout=30)
    response.raise_for_status()
    return [item["embedding"] for item in response.json()["data"]]


@embedding_model("intfloat/multilingual-e5-large")
def main_model(texts):
    return call_server(os.environ["MAIN_URL"], "intfloat/multilingual-e5-large", texts)


@embedding_model("BAAI/bge-m3")
def backup_model(texts):
    return call_server(os.environ["BACKUP_URL"], "BAAI/bge-m3", texts)


backup = Backup(main_model, backup_model)

# Returns vectors that fit the main model's index. The main server is never called.
print(backup(["Where is my order?"]).shape)

# If the translator runs on a server of yours too, wrap that call and pass it as the third argument:
#
#     @translation_model("BAAI/bge-m3", "intfloat/multilingual-e5-large")
#     def my_translator(vectors):
#         ...
#
#     backup = Backup(main_model, backup_model, my_translator)
