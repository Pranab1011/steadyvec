<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/mark-dark.svg">
    <img src="docs/images/mark-light.svg" alt="" width="40" align="top">
  </picture>
  SteadyVec
</h1>

![Status: in design](https://img.shields.io/badge/status-in_design-b7791f)
![Planned for Python](https://img.shields.io/badge/planned_for-Python-3776AB?logo=python&logoColor=white)
[![Apache 2.0](https://img.shields.io/badge/licence-Apache_2.0-4f46e5)](LICENSE)

**Keep vector search working when your embedding provider goes down.**

SteadyVec will be one function that replaces the one you use to create embeddings. On a normal day it
calls your usual model. In an outage it switches to a backup and returns vectors that still fit the
index you already have.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/outage-dark.svg">
  <img src="docs/images/outage-light.svg" alt="A timeline of an outage. Today, every search by meaning fails until the provider comes back. With SteadyVec, a backup model takes over, its vectors are converted to fit the same index, and anything written during the outage is repaired afterwards.">
</picture>

> [!IMPORTANT]
> **There is nothing to install yet.** This page describes the design. The code below shows how it is
> meant to work and may change. The [roadmap](#roadmap) says what comes first.

[The problem](#the-problem) ·
[How you would use it](#how-you-would-use-it) ·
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

## How you would use it

Swap your embedding function for this one:

```python
from steadyvec import Embedder

embed = Embedder(
    main="openai/text-embedding-3-small",
    backup="azure/text-embedding-3-small",
)

vectors = embed(["Where is my order?"])
```

Your database, your index and the rest of your code stay as they are.

There are two kinds of backup:

| | Same model, another provider | A different model |
|---|---|---|
| **Example** | OpenAI's model, served by Azure | Amazon Titan, backed up by Voyage AI |
| **Needs translation** | No | Yes, with a translator prepared in advance |
| **Search quality** | Should match your main provider; checked on sample texts first | Lower, and depends on the two models |
| **Choose it when** | Someone else hosts your model | Nobody else does |
| **Planned for** | First release | Second release |

**Use the same model whenever you can.** Translation is for when you can't.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/flow-dark.svg">
  <img src="docs/images/flow-light.svg" alt="Your app sends text to SteadyVec. On normal days the main provider's vector goes straight through. In an outage the backup provider's vector is translated, checked and then used. Writes made during the outage are logged, then repaired with the main model.">
</picture>

1. **Switch.** Timeouts, server errors, rate limits and account or billing blocks count as an outage. A
   mistake in your request doesn't. SteadyVec keeps testing the main provider and returns to it once it recovers.
2. **Translate.** The backup's vector is converted to fit your index. This step is skipped when both
   providers serve the same model.
3. **Check.** Each translated vector is marked as trusted or not, so your app can use keyword search
   instead of showing poor results.
4. **Outage log.** Everything you add to the index during the outage is noted.
5. **Repair.** When the main provider is back, those items are embedded again with the main model, so no
   translated vectors are left behind.

Using the check, and repairing what was written, would look like this:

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

**Before any outage**, you embed a sample of your own texts with both models and learn the conversion from
those pairs. It can't be done later, because it needs the main model to be working.

**During an outage**, converting a vector is a small calculation on your own machine.

### Does it work?

Sometimes, and the evidence is mixed:

- **Similar models:** a [2025 study](https://arxiv.org/abs/2509.23471) kept 94–99% of the search quality of a full re-embedding.
- **Very different models:** the same study kept only 59–72%.
- **Unfamiliar topics:** a [small independent test](https://github.com/makltd123/embedding-translator)
  closed only 16–18% of the gap to re-embedding. On a kind of text the translator hadn't seen, it was worse
  than no translation at all.

That is why the check in step 3 exists, and why the first thing we'll publish is a benchmark. **If
translation doesn't clearly beat keyword search, we won't ship it.** Switching between providers of the
same model is useful either way.

## When you don't need it

- **Your index is small.** Re-embed it with another provider. A few hundred items take seconds.
- **You can afford two indexes.** Keeping a second one, built with another model, gives better results than
  translation. It costs twice the embedding and storage.
- **Keyword search is good enough for a few hours.** It needs no model at all.

## Related projects

Others have worked on parts of this. SteadyVec plans to use existing translators where their licence allows it.

| Project | What it does |
|---|---|
| [Queryn](https://huggingface.co/QuerynAi), [UniVec](https://huggingface.co/univec) | Ready-made translators between embedding models |
| [EmbeddingAdapters](https://github.com/PotentiallyARobot/EmbeddingAdapters) | Translators with a confidence score, mainly for replacing a paid model with a local one |
| [vec2vec](https://github.com/rjha18/vec2vec) | Research on translating without matching pairs of texts |
| [EmbedFlow](https://github.com/arnsri33/embedflow), [embshift](https://github.com/alexandrmotologa/embshift), [Drift](https://github.com/aayush4vedi/drift-spark) | Planned moves from one embedding model to another |

We haven't found one that handles a sudden outage from start to finish: switching, checking, switching
back and repairing. If you know of one, please [tell us](https://github.com/Pranab1011/steadyvec/issues).

## Roadmap

- [ ] **Benchmark:** existing translators against keyword search and full re-embedding, on public data
- [ ] **First release:** the `Embedder` function, with automatic switching between providers of the same model
- [ ] **Second release:** different models, with translation, the trust check, the outage log and repair
- [ ] **Train your own:** pick a good sample of your texts, train a small translator on it and measure the
      result, on your own machine or in your own cloud

## Get involved

The most useful thing right now is to hear about your setup. [Open an issue](https://github.com/Pranab1011/steadyvec/issues)
and say which embedding model you use, which backup you would want, and what happened in your last outage.

## Licence

[Apache 2.0](LICENSE)
