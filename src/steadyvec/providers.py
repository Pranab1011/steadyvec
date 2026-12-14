import os
import time

import httpx

from steadyvec.models import EmbeddingModel
from steadyvec.outage import http_status

# Both speak OpenAI's embeddings format.
APIS = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}
BATCH_SIZE = 96


class ProviderError(RuntimeError):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def connect(name, api_key=None, timeout=30):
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
    return EmbeddingModel(name, api_model(url, model, api_key, timeout))


def api_model(url, model, api_key, timeout=30, transport=None):
    client = httpx.Client(headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout, transport=transport)

    def embed(texts):
        vectors = []
        for start in range(0, len(texts), BATCH_SIZE):
            body = post(client, f"{url}/embeddings",
                        {"model": model, "input": texts[start:start + BATCH_SIZE], "encoding_format": "float"})
            if "data" not in body:
                raise ProviderError(f"{model} returned no embeddings: {body}")
            vectors += [item["embedding"] for item in sorted(body["data"], key=lambda item: item["index"])]
        return vectors

    return embed


def post(client, url, body):
    try:
        return post_once(client, url, body)
    except (httpx.HTTPError, ProviderError) as error:
        if not worth_repeating(error):
            raise
    time.sleep(1)
    return post_once(client, url, body)


def post_once(client, url, body):
    response = client.post(url, json=body)
    response.raise_for_status()
    answer = response.json()
    # OpenRouter can report a failure with a 200 status.
    if isinstance(answer, dict) and answer.get("error"):
        error = answer["error"] if isinstance(answer["error"], dict) else {"message": answer["error"]}
        raise ProviderError(f"{url} returned an error: {error.get('message')}", error.get("code"))
    return answer


def worth_repeating(error):
    """Short hiccups often pass. Waiting through a second timeout would only make the caller wait longer."""
    status = http_status(error)
    if status:
        return status == 429 or status >= 500
    return not isinstance(error, httpx.TimeoutException)


def local_model(model):
    try:
        from fastembed import TextEmbedding
    except ImportError as error:
        raise ImportError('Local models need an extra: pip install "steadyvec[local]"') from error
    loaded = TextEmbedding(model)
    return lambda texts: list(loaded.embed(texts))
