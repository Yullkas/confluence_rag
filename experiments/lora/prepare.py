"""Build private JSONL files from a frozen, reviewed Confluence snapshot."""
import argparse
import asyncio
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from app.repositories.chunks import Chunk
from app.services.chat import build_messages, NO_EVIDENCE, CITATION

GROUPS = {
    "train": {"os": {5, 18, 23, 24, 29, 30, 31}, "identity": {3, 4, 15, 17, 20, 26, 28},
              "security": {16, 21, 27}},
    "validation": {"servers": {9, 10, 11, 19, 22}},
    "test": {"network": {2, 7, 12, 13, 25}, "backup": {8, 14}},
}


async def snapshot(path):
    import asyncpg
    from app.config import Settings

    connection = await asyncpg.connect(str(Settings().database_url), timeout=10)
    try:
        rows = await connection.fetch(
            "SELECT c.id, article_id, title, chunk_text FROM chunks c "
            "JOIN articles a ON a.id=c.article_id ORDER BY c.id", timeout=15,
        )
    finally:
        await connection.close()
    with path.open("x", encoding="utf8") as file:
        json.dump({r["id"]: dict(r) for r in rows}, file, ensure_ascii=False)


def clean(text):
    text = " ".join(text.split())
    text = re.sub(r"\b[A-Z]+-SYS-\d+|S-1-5-[0-9-]+", "[ID]", text)
    text = re.sub(r"https?://\S+|\S+@\S+|\b[\w.-]+\.(?:ru|internal)\b", "[адрес]", text)
    text = re.sub(r"Инфра Exported on [^:]+:\d\d|ПАО «Ростелеком»", "", text)
    text = re.sub(r"Иванов Иван Иванович|Петрова Мария Алексеевна", "[ФИО]", text)
    return " ".join(text.split())


def build(source, lines):
    randomizer = random.Random(2507)
    groups = {a: (split, topic) for split, topics in GROUPS.items()
              for topic, ids in topics.items() for a in ids}
    if len(groups) != 29 or len({t for _, t in groups.values()}) != 6:
        raise ValueError("Overlapping articles or topics")
    seen, passages = set(), {}
    result = {key: [] for key in GROUPS}
    for number, line in enumerate(lines, 1):
        ids, question, *target = line.split("|", 2)
        keys = ids.split()
        if len(set(keys)) != 3 or not question.strip() or question.casefold() in seen:
            raise ValueError(f"Bad question/context at line {number}")
        seen.add(question.casefold())
        randomizer.shuffle(keys)
        chunks, topics = [], []
        for key in keys:
            row = source[key]
            if str(row["id"]) != key:
                raise ValueError(f"Snapshot ID mismatch at {number}")
            article = row["article_id"]
            split, topic = groups[article]
            topics.append((split, topic))
            limit = 480 if key == "28" else 420
            text = clean(row["chunk_text"])
            if len(text) > limit:
                text = text[:limit].rsplit(" ", 1)[0]
            if not text or passages.setdefault(text.casefold(), split) != split:
                raise ValueError(f"Empty or leaked text at {number}")
            chunks.append(Chunk(int(key), article, clean(row["title"]), "", text))
        if len({s for s, _ in topics}) != 1:
            raise ValueError(f"Cross-split context at {number}")
        answer = re.sub(r"\[(\d+)\]", r"[chunk:\1]", target[0]) if target else NO_EVIDENCE
        gold = set(CITATION.findall(answer))
        if target and (not gold or not gold.issubset(keys)):
            raise ValueError(f"Bad gold evidence at {number}")
        messages = build_messages(question, chunks)
        result[split].append({
            "id": f"{split}-{len(result[split])+1:03d}",
            "articles": [c.article_id for c in chunks], "topics": [t for _, t in topics],
            **json.loads(messages[1]["content"]), "answer": answer,
        })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(".local/lora"))
    parser.add_argument("--snapshot", action="store_true")
    args = parser.parse_args()
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    source = root / "source.json"
    if args.snapshot:
        asyncio.run(snapshot(source))
        return
    cases = build(json.loads(source.read_text("utf8")), (root / "labels.txt").read_text("utf-8-sig").splitlines())
    folder = root / "data"
    folder.mkdir(exist_ok=True)
    system = build_messages("", [])[0]["content"]
    (folder / "system.txt").write_bytes(system.encode())
    for name, items in cases.items():
        counts = Counter(len(set(CITATION.findall(r["answer"]))) for r in items)
        if not counts[0] or not counts[1]:
            raise ValueError(f"Missing positive or negative cases in {name}")
        raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items).encode()
        (folder / f"{name}.jsonl").write_bytes(raw)
        print(name, len(items), dict(counts), hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
