import os

import httpx

from steadyvec.models import EmbeddingModel

# Both speak OpenAI's embeddings format.
APIS = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}
BATCH_SIZE = 96


def connect(name, api_key=None):
    """Turn a name like "openrouter/qwen/qwen3-embedding-8b" into a model you can call."""
    provider, _, model = name.partition("/")
    if provider == "local":
        return EmbeddingModel(name, local_model(model))
    if provider not in APIS:
        raise ValueError(f"Unknown provider in {name!r}. Start the name with one of: {', '.join([*APIS, 'local'])}.")
    url, key_name = APIS[provider]
    api_key = api_key or os.environ.get(key_name)
    if not api_key:
        raise ValueError(f"{name} needs an API key. Set {key_name} or pass api_key.")
    return EmbeddingModel(name, api_model(url, model, api_key))


def api_model(url, model, api_key, transport=None):
    client = httpx.Client(headers={"Authorization": f"Bearer {api_key}"}, timeout=30, transport=transport)

    def embed(texts):
        vectors = []
        for start in range(0, len(texts), BATCH_SIZE):
            request = {"model": model, "input": texts[start:start + BATCH_SIZE], "encoding_format": "float"}
            response = client.post(f"{url}/embeddings", json=request)
            response.raise_for_status()
            body = response.json()
            # OpenRouter can report a failure with a 200 status.
            if "data" not in body:
                raise RuntimeError(f"{model} returned no embeddings: {body.get('error', body)}")
            vectors += [item["embedding"] for item in sorted(body["data"], key=lambda item: item["index"])]
        return vectors

    return embed


def local_model(model):
    try:
        from fastembed import TextEmbedding
    except ImportError as error:
        raise ImportError('Local models need an extra: pip install "steadyvec[local]"') from error
    loaded = TextEmbedding(model)
    return lambda texts: list(loaded.embed(texts))
