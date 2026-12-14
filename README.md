<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/mark-dark.svg">
    <img src="docs/images/mark-light.svg" alt="" width="40" align="top">
  </picture>
  SteadyVec
</h1>

![Status: early version](https://img.shields.io/badge/status-early_version-b7791f)
![Python 3.11 or later](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
[![Apache 2.0](https://img.shields.io/badge/licence-Apache_2.0-4f46e5)](LICENSE)

**Keep vector search working when your embedding provider goes down.**

SteadyVec is one function that replaces the one you use to create embeddings. On a normal day it
calls your usual model. In an outage it switches to a backup and returns vectors that still fit the
index you already have.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/outage-dark.svg">
  <img src="docs/images/outage-light.svg" alt="A timeline of an outage. Today, every search by meaning fails until the provider comes back. With SteadyVec, a backup model takes over, its vectors are converted to fit the same index, and anything written during the outage is repaired afterwards.">
</picture>

> [!IMPORTANT]
> **This is an early version.** Switching and translation work, but have only been tried against test servers,
> not live providers. We haven't yet measured how good translated search is. Repairing what was
> written during an outage, shown above, isn't built yet. Neither are the parts marked *planned* below. The
> [roadmap](#roadmap) says what comes next.

[The problem](#the-problem) ·
[How to use it](#how-to-use-it) ·
[How it works](#how-it-works) ·
[Translation](#how-translation-works) ·
[When you don't need it](#when-you-dont-need-it) ·
[Roadmap](#roadmap)

## The problem

If your chat model goes down, you can send the same prompt to another one. Embeddings don't work that way.

An embedding is a list of numbers that places a text on a map of meaning, and every model draws its own
map. The same sentence lands somewhere completely different on each. Search an index built with one model
using a vector from another, and you get confident nonsense, even when both lists are the same length.

So when your embedding provider fails:

- **Search by meaning stops**, because the question can't be turned into a vector.
- **New content can't be added** to the index.
- **Switching provider means re-embedding everything.** That can take hours on a large index, in the middle of an outage.

This project started with a real one. In December 2026, a security hold on one AWS account cut off two
services from their backup language model and their only embedding model at the same moment.
[Read what happened](https://pranab.live/journal/one-account-two-failures).

## How to use it

It isn't on PyPI yet, so install it from GitHub:

```bash
pip install "git+https://github.com/Pranab1011/steadyvec"
```

### If you already have your models

Say which model each of your functions calls, join them, and use the result in place of your old function:

```python
from steadyvec import Embedder, embedding_model, translation_model

@embedding_model("intfloat/multilingual-e5-large")
def main_model(texts):
    ...  # your current code: a list of texts in, one vector each out

@embedding_model("BAAI/bge-m3")
def backup_model(texts):
    ...

@translation_model("BAAI/bge-m3", "intfloat/multilingual-e5-large")
def translator(vectors):
    ...  # call your translation server: the backup's vectors in, one translated vector each out

embed = Embedder(main_model, backup_model, translator)

vectors = embed(["Where is my order?"])
```

Your database, your index and the rest of your code stay as they are. The models and the translator can run
anywhere, because SteadyVec only calls your functions. The [example](examples/own_servers.py) shows them filled in.

### If your translator is on Hugging Face

Host it on an [Inference Endpoint](https://huggingface.co/docs/inference-endpoints), set `HF_TOKEN` to your Hugging
Face key, and pass the endpoint's address in place of the function:

```python
embed = Embedder(main_model, backup_model, "https://your-endpoint.endpoints.huggingface.cloud")
```

The endpoint gets `{"inputs": [[0.1, 0.2, ...], ...]}` and should return a list of translated vectors in the same order.

Hugging Face doesn't serve the [ready-made translators we list](src/steadyvec/catalogue.json) by itself, so a key
alone isn't enough. They also need a small [handler](https://huggingface.co/docs/inference-endpoints/engines/toolkit)
file that loads the model and answers in that format.

### If your models are on OpenAI or OpenRouter

You don't need to write their functions. Set `OPENAI_API_KEY` and `OPENROUTER_API_KEY`, then use names:

```python
embed = Embedder(
    main="openai/text-embedding-3-small",
    backup="openrouter/qwen/qwen3-embedding-8b",
    translator="https://your-endpoint.endpoints.huggingface.cloud",
)
```

If the backup is the same model from another provider, leave the translator out.

### Good to know

- **Give your main function a short timeout.** SteadyVec can only switch once your function gives up, and some
  libraries wait for minutes by default.
- **Host the translator away from your main provider.** It has to be working during the outage. If it shuts down when
  idle, the first searches of an outage may fail while it starts.
- **Try the backup regularly,** with `embed.backup(["test"])`. It also calls the translator, so you find a wrong key or
  a stopped server before an outage does.
- **Note what you save during an outage.** `vectors.translated` says whether a result was translated, and
  `vectors.model` says which model made it. Embed those items again afterwards.
- **Use plain text.** The listed translators were trained on text with nothing added. If your model is set up to
  add something like `query:` first, translation will probably be less accurate.
- **In async code,** call `await asyncio.to_thread(embed, texts)`.

### Choosing a backup

| | Same model, another provider | A different model |
|---|---|---|
| **Example** | `text-embedding-3-small` from OpenAI, backed up by the same model on Azure | `text-embedding-3-small`, backed up by Qwen3 |
| **Needs translation** | No | Yes, with a translator prepared in advance |
| **Search quality** | Should match your main provider; check it on a few texts first | Lower, and depends on the two models |
| **Choose it when** | Someone else hosts your model | Nobody else does |

**Use the same model whenever you can.** Translation is for when you can't. Either way, pick a backup that doesn't
share a provider or an account with your main model, or one problem can stop both.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/flow-dark.svg">
  <img src="docs/images/flow-light.svg" alt="Your app sends text to SteadyVec. On normal days the main provider's vector goes straight through. In an outage the backup provider's vector is translated, checked and then used. Writes made during the outage are logged, then repaired with the main model.">
</picture>

1. **Switch.** Timeouts, server errors, rate limits and account or billing blocks count as an outage. A
   mistake in your request doesn't, and is raised as usual. After a minute, SteadyVec tries the main provider
   again, and returns to it once it answers.
2. **Translate.** The backup's vector is converted to fit your index. This step is skipped when both
   providers serve the same model.
3. **Check** *(planned)*. Each translated vector is marked as trusted or not, so your app can use keyword search
   instead of showing poor results.
4. **Outage log** *(planned)*. Everything you add to the index during the outage is noted.
5. **Repair** *(planned)*. When the main provider is back, those items are embedded again with the main model, so no
   translated vectors are left behind.

The planned check and repair would look like this:

```python
question = embed(["Where is my order?"])
if question.trusted:
    results = search_by_meaning(question)
else:
    results = search_by_keyword("Where is my order?")

# Give each item an id when you add it, so it can be repaired later.
save(ids, embed(texts, ids=ids))

# After the outage: read_texts and save are your own functions.
embed.repair(read=read_texts, write=save)
```

## How translation works

Two models disagree about where each text goes, but they mostly agree about which texts belong together.
Refunds sit near refunds and deliveries near deliveries. If you know where enough of the same texts sit on
both maps, you can work out how to turn one map to match the other.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/translation-dark.svg">
  <img src="docs/images/translation-light.svg" alt="Three maps of the same texts about refunds, deliveries and logins. The backup model's map is turned compared with the main model's. After translation the points land close to where the main model put them, but not exactly.">
</picture>

<sub>An illustration in two dimensions. Real embeddings have hundreds or thousands, and the match is never exact.</sub>

**Before any outage**, the conversion is learned from texts embedded with both models. You can host a translator
others have already trained. Training one on your own texts is planned. Either way, it can't be done during the
outage, because it needs the main model to be working.

**During an outage**, SteadyVec sends the backup's vectors to your translator, and gets back vectors that fit your index.

### Does it work?

Sometimes, and the evidence is mixed:

- **Similar models:** a [2025 study](https://arxiv.org/abs/2509.23471) kept 94–99% of the search quality of a full re-embedding.
- **Very different models:** the same study kept only 59–72%.
- **Unfamiliar topics:** a [small independent test](https://github.com/makltd123/embedding-translator)
  closed only 16–18% of the gap to re-embedding. On a kind of text the translator hadn't seen, it was worse
  than no translation at all.

That is why the check in step 3 is planned, and why a benchmark comes next. **If translation doesn't clearly beat
keyword search, we won't put it in a release.** Switching between providers of the
same model is useful either way.

## When you don't need it

- **Your index is small.** Re-embed it with another provider. A few hundred items take seconds.
- **You can afford two indexes.** Keeping a second one, built with another model, gives better results than
  translation. It costs twice the embedding and storage.
- **Keyword search is good enough for a few hours.** It needs no model at all.

## Related projects

Others have worked on parts of this. SteadyVec doesn't include a translator. It calls the one you host,
and lists Queryn's as ready-made ones to choose from.

| Project | What it does |
|---|---|
| [Queryn](https://huggingface.co/QuerynAi), [UniVec](https://huggingface.co/univec) | Ready-made translators between embedding models |
| [OpenRouter](https://openrouter.ai/docs/features/embeddings), [LiteLLM](https://docs.litellm.ai/docs/routing) | Switching between providers. If yours offers the same model elsewhere, this may be all you need |
| [EmbeddingAdapters](https://github.com/PotentiallyARobot/EmbeddingAdapters) | Translators with a confidence score, mainly for replacing a paid model with a local one |
| [vec2vec](https://github.com/rjha18/vec2vec) | Research on translating without matching pairs of texts |
| [EmbedFlow](https://github.com/arnsri33/embedflow), [embshift](https://github.com/alexandrmotologa/embshift), [Drift](https://github.com/aayush4vedi/drift-spark) | Planned moves from one embedding model to another |

We haven't found one that handles a sudden outage from start to finish: switching, translating, checking,
switching back and repairing. If you know of one, please [tell us](https://github.com/Pranab1011/steadyvec/issues).

## Roadmap

- [x] **Switching and translation:** the `Embedder` function, with hosted models or your own
- [ ] **Benchmark:** translated search against keyword search and full re-embedding, on public data
- [ ] **First release** on PyPI, once it has run against live providers
- [ ] **Trust check, outage log and repair**
- [ ] **Hosting help:** ready-made files for putting a translator on Hugging Face or your own server
- [ ] **Train your own:** pick a good sample of your texts, train a small translator on it and measure the
      result, on your own machine or in your own cloud

## Get involved

The most useful thing right now is to hear about your setup. [Open an issue](https://github.com/Pranab1011/steadyvec/issues)
and say which embedding model you use, which backup you would want, and what happened in your last outage.

## Licence

[Apache 2.0](LICENSE)
