"""Compare sequential API runs for one model, keeping raw answers private."""
import argparse
import json
from pathlib import Path

from scripts.load_test import percentile
from .api_report import passed, stream_report, timing
from .api_run import MODELS, load_questions
from .score import tokens
from .scope_probe import OUTSIDE


def load_stage(folder, data):
    cases, digests = load_questions(data)
    meta = json.loads((folder / "base4.json").read_text("utf8"))
    rows = [json.loads(line) for line in (folder / "base4.jsonl").read_text("utf8").splitlines()]
    if not meta.get("stream_generation") or meta["sha256"] != digests:
        raise ValueError(f"{folder.name}: unexpected dataset or streaming disabled")
    if [(r["id"], r["gold"]) for r in rows] != [(c["id"], c["gold"]) for c in cases]:
        raise ValueError(f"{folder.name}: incomplete or mismatched run")
    for row in rows:
        if row["model"] != MODELS["base4"][1]:
            raise ValueError("Unexpected model")
        if row["outcome"] == "answered" and not (
            0 < row.get("ttft_ms", 0) <= row.get("rag_ttft_ms", 0) <= row["http_ms"] + .01
        ):
            raise ValueError(f"Bad first token timing for {row['id']}")
    routes = json.loads((folder / "scope.json").read_text("utf8"))
    if [r["id"] for r in routes] != [f"outside-{i+1}" for i in range(len(OUTSIDE))]:
        raise ValueError("Incomplete scope checks")
    settings = meta["settings"]
    # Runs before the order option was added used the database rank order.
    if settings.setdefault("search_mode", "vector") == "hybrid":
        settings.setdefault("hybrid_context_order", "rrf")
    else:
        settings.pop("hybrid_weight", None)
        settings.pop("hybrid_context_order", None)
    rejected = sum(r["status"] == 200 and r["outcome"] == "out_of_scope" and not r["retrieved"] for r in routes)
    return rows, settings, rejected


def answer_metrics(rows, references):
    """Compare answer wording separately from ID matches. Missing answers get zero."""
    positive = [r for r in rows if r["gold"]]
    multi = [r for r in positive if len(r["gold"]) > 1]
    total = 0.0
    for row in positive:
        if row["outcome"] == "answered":
            actual = tokens(row["answer"])
            expected = references[row["id"]]
            total += 2 * (actual & expected).total() / max(1, actual.total() + expected.total())
    return {
        "positive_word_f1": round(total / len(positive), 5) if positive else None,
        "multi": len(multi), "multi_exact": sum(map(passed, multi)),
    }


def report(folders, data):
    references = {
        case["id"]: tokens(case["answer"]) for split in ("validation", "test")
        for case in map(json.loads, (data / f"{split}.jsonl").read_text("utf8").splitlines())
    }
    stages, result = {}, {}
    seen = set()
    reference = None
    for folder in folders:
        rows, settings, rejected = load_stage(folder, data)
        ids = {r["request_id"] for r in rows}
        if seen & ids or len(ids) != len(rows) or folder.name in stages:
            raise ValueError("Repeated requests or duplicate stage")
        seen.update(ids)
        fixed = {k: v for k, v in settings.items() if k not in {
            "top_k", "max_cosine_distance", "max_chunk_chars", "search_mode", "hybrid_weight", "hybrid_context_order",
        }}
        if reference is not None and fixed != reference:
            raise ValueError("Unrelated settings changed")
        reference = fixed
        stages[folder.name] = rows
        searched = [r["search_duration_ms"] for r in rows if "search_duration_ms" in r]
        answers = [r for r in rows if r["outcome"] == "answered"]
        result[folder.name] = {
            **answer_metrics(rows, references),
            "settings": settings, "outside_rejected": rejected,
            "blocked_positive": sum(bool(r["gold"]) and r["outcome"] == "out_of_scope" for r in rows),
            "passed": sum(map(passed, rows)),
            "validation": sum(passed(r) for r in rows if r["id"].startswith("validation-")),
            "test": sum(passed(r) for r in rows if r["id"].startswith("test-")),
            "search_ms": {f"p{p}": percentile(searched, p) for p in (50, 95)},
            "answer_stage_medians_ms": {
                field: percentile([r[field] for r in answers if field in r], 50)
                for field in ("scope_check_duration_ms", "embedding_duration_ms",
                              "search_duration_ms", "context_duration_ms", "ttft_ms")
            },
        }
    stats = stream_report(stages)
    common = set.intersection(*({r["id"] for r in rows if r["outcome"] == "answered"}
                                for rows in stages.values()))
    previous = None
    for name, rows in stages.items():
        result[name].update(stats[name], same_questions=timing([r for r in rows if r["id"] in common]))
        current = {r["id"] for r in rows if passed(r)}
        if previous is not None:
            result[name].update(gained=sorted(current - previous), lost=sorted(previous - current))
        previous = current
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--data", type=Path, default=Path(".local/lora/data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = report(args.folders, args.data)
    with args.output.open("x", encoding="utf8") as file:
        json.dump(summary, file, indent=2)
