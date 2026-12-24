"""Freeze real search results without adding gold passages to the retrieved context."""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from app.repositories.chunks import Chunk
from app.services.prompts import CITATION, NO_EVIDENCE, build_messages
from .prepare import clean
from .retrieve import digest, read_lines

QUOTAS = dict(single=250, multi=250, negative=150, numeric=150, history=100, hard=100)
SPLITS = ("train", "validation", "test")


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold().replace("ё", "е")))


def materialize(label, hits, source, max_chars):
    ids = [i for i, _ in hits]
    if len(set(ids)) != len(ids) or hits != sorted(hits, key=lambda hit: (hit[1], hit[0])):
        raise ValueError("Invalid retrieval order")
    kind, answer = label["kind"], label["answer"]
    gold = set(map(int, CITATION.findall(answer)))
    history = label.get("history", [])
    if (kind not in QUOTAS or not label["question"].strip() or
            (kind == "history") != bool(history) or
            (kind == "negative") != (answer == NO_EVIDENCE) or
            (kind != "negative") != bool(gold) or
            (kind == "multi" and len(gold) < 2) or
            (kind in ("single", "hard") and len(gold) != 1)):
        raise ValueError("Invalid label")
    if not ids or not gold.issubset(ids):
        return None
    if kind == "hard" and label.get("distractor") not in set(ids) - gold:
        return None
    chunks = []
    for key in ids:
        article = source[str(key)]
        if article["id"] != key:
            raise ValueError("Snapshot ID mismatch")
        chunks.append(Chunk(key, article["article_id"], clean(article["title"]), "",
                            clean(article["chunk_text"][:max_chars])))
    articles = [c.article_id for c in chunks]
    if kind == "multi" and len({c.article_id for c in chunks if c.chunk_id in gold}) < 2:
        return None
    messages = build_messages(label["question"], chunks, history=history)
    row = dict(kind=kind, articles=articles, **json.loads(messages[1]["content"]), answer=answer,
               distances=[d for _, d in hits])
    for key in ("required", "bindings", "distractor"):
        if key in label:
            row[key] = label[key]
    return row


def build_split(root, split):
    folder = root / split
    source = json.loads((folder / "source.json").read_text("utf8"))
    settings = json.loads((folder / "search.json").read_text("utf8"))
    if settings["snapshot"] != digest(source):
        raise ValueError("Source changed")
    ranked = {r["key"]: r["hits"] for r in read_lines(folder / "ranked.jsonl")}
    rows = []
    for label in read_lines(folder / "labels.jsonl"):
        query = label.get("query") or label["question"]
        hits = ranked[digest(query)]
        limit = settings["max_distance"]
        if len(hits) > settings["top_k"] or any(not 0 <= d <= (2 if limit is None else limit) for _, d in hits):
            raise ValueError("Search parameters do not match")
        row = materialize(label, hits, source, settings["max_chars"])
        if row is None:
            raise ValueError(f"Missing evidence or distractor in {split}, row {len(rows)+1}")
        if split != "train" and row["kind"] != "negative" and not row.get("required"):
            raise ValueError("Missing validation criteria")
        rows.append(row)
    counts = Counter(r["kind"] for r in rows)
    if (split == "train" and counts != QUOTAS) or set(counts) != set(QUOTAS):
        raise ValueError(f"Unexpected {split} counts {counts}")
    random.Random(2507).shuffle(rows)
    for i, row in enumerate(rows, 1):
        row["id"] = f"{split}-{i:04d}"
    return rows


def check_splits(splits):
    owners, prompts = {}, set()
    for split, rows in splits.items():
        for row in rows:
            key = normalize(row["question"])
            prompt = (key, digest(row.get("history", [])))
            if prompt in prompts:
                raise ValueError("Duplicate prompt")
            prompts.add(prompt)
            keys = [("question", key)]
            keys.extend(("question", normalize(t["question"])) for t in row.get("history", []))
            keys.extend(("article", a) for a in row["articles"])
            for p in row["passages"]:
                keys.extend([("chunk", p["chunk_id"]), ("text", normalize(p["text"]))])
            if any(owners.setdefault(k, split) != split for k in keys):
                raise ValueError("Cross-split leakage")


def freeze(root):
    splits = {name: build_split(root, name) for name in SPLITS}
    check_splits(splits)
    out = root / "data"
    out.mkdir(exist_ok=True)
    for name, rows in splits.items():
        raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (out / f"{name}.jsonl").write_bytes(raw.encode())
        print(name, len(rows), Counter(r["kind"] for r in rows), Counter(len(r["passages"]) for r in rows))
    for filename, history in [("system.txt", []), ("history.txt", [{"question": "q", "answer": "a"}])]:
        (out / filename).write_bytes(build_messages("", [], history=history)[0]["content"].encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    freeze(parser.parse_args().root)
