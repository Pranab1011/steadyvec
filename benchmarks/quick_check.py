"""Searches an index while its main model is "down", three ways: main model, translated backup and keywords.

    python benchmarks/quick_check.py mteb/scifact openai/text-embedding-3-small openrouter/qwen/qwen3-embedding-8b \\
        https://your-translator.endpoints.huggingface.cloud
"""

import argparse
import csv
import json
from pathlib import Path

import bm25s
import numpy as np
import Stemmer
from huggingface_hub import hf_hub_download

from steadyvec import Backup
from steadyvec.providers import connect

CACHE = Path(__file__).parent / "cache"


def load(dataset):
    def lines(name):
        return open(hf_hub_download(dataset, name, repo_type="dataset"), encoding="utf-8")

    documents = {d["_id"]: f"{d.get('title') or ''} {d['text']}".strip() for d in map(json.loads, lines("corpus.jsonl"))}
    queries = {q["_id"]: q["text"] for q in map(json.loads, lines("queries.jsonl"))}
    relevant = {}
    for row in csv.DictReader(lines("qrels/test.tsv"), delimiter="\t"):
        if int(row["score"]) > 0:
            relevant.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    return documents, {q: queries[q] for q in relevant}, relevant


def cached(name, embed, texts):
    path = CACHE / f"{name.replace('/', '--')}.npy"
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        np.save(path, embed(texts))
    vectors = np.load(path)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def vector_search(queries, documents, ids):
    best = np.argsort(-(queries @ documents.T), axis=1)[:, :10]
    return [[ids[i] for i in row] for row in best]


def keyword_search(queries, documents, ids):
    stemmer = Stemmer.Stemmer("english")
    index = bm25s.BM25()
    index.index(bm25s.tokenize(documents, stopwords="en", stemmer=stemmer, show_progress=False), show_progress=False)
    tokens = bm25s.tokenize(queries, stopwords="en", stemmer=stemmer, show_progress=False)
    best, _ = index.retrieve(tokens, k=10, show_progress=False)
    return [[ids[i] for i in row] for row in best]


def ndcg(results, relevant):
    discounts = 1 / np.log2(np.arange(2, 12))
    scores = []
    for found, wanted in zip(results, relevant):
        ideal = sorted(wanted.values(), reverse=True)[:10]
        scores.append(sum(wanted.get(d, 0) * w for d, w in zip(found, discounts)) / (ideal @ discounts[:len(ideal)]))
    return np.array(scores)


def recall(results, relevant):
    return np.mean([len(set(found) & set(wanted)) / len(wanted) for found, wanted in zip(results, relevant)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("main")
    parser.add_argument("backup")
    parser.add_argument("translator", help="address of a Hugging Face endpoint")
    parser.add_argument("--reembed", action="store_true", help="also index every document with the backup model")
    args = parser.parse_args()

    documents, queries, relevant = load(args.dataset)
    ids, texts, questions = list(documents), list(documents.values()), list(queries.values())
    wanted = list(relevant.values())

    main_model = connect(args.main)
    backup = Backup(args.main, args.backup, args.translator)
    index = cached(f"{args.dataset}-docs-{args.main}", main_model, texts)
    main_questions = cached(f"{args.dataset}-queries-{args.main}", main_model, questions)
    backup_questions = cached(f"{args.dataset}-queries-{args.backup}", backup.embed, questions)
    translated = backup.translate(backup_questions)

    searches = {
        "Main model": vector_search(main_questions, index, ids),
        "Translated backup": vector_search(translated, index, ids),
        "Keyword search (BM25)": keyword_search(questions, texts, ids),
    }
    if args.reembed:
        new_index = cached(f"{args.dataset}-docs-{args.backup}", backup.embed, texts)
        searches["Re-embedded with backup"] = vector_search(backup_questions, new_index, ids)

    print(f"{args.dataset}: {len(texts)} documents, {len(questions)} questions, {args.backup} -> {args.main}")
    print(f"Similarity of translated questions to the real ones: {(translated * main_questions).sum(1).mean():.3f}")
    for name, results in searches.items():
        print(f"{name:25} nDCG@10 {ndcg(results, wanted).mean():.3f}   Recall@10 {recall(results, wanted):.3f}")

    gain = ndcg(searches["Translated backup"], wanted) - ndcg(searches["Keyword search (BM25)"], wanted)
    resampled = np.random.default_rng(0).choice(gain, (10_000, len(gain))).mean(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    print(f"Translated minus keyword: {gain.mean():+.3f} (95% range {low:+.3f} to {high:+.3f})")


if __name__ == "__main__":
    main()
