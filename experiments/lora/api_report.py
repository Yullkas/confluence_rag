"""Recompute paired RAG results without publishing chat data."""
import argparse
import json
from html import escape
from pathlib import Path

from scripts.load_test import percentile

from .api_run import MODELS, load_questions, summarize


def passed(row):
    if row["status"] != 200:
        return False
    if row["gold"]:
        return row["sources"] == row["gold"] and row["outcome"] == "answered"
    return row["outcome"] in {"model_abstained", "no_relevant_chunks"}


def read_run(out, data, *, legacy=False):
    cases, digests = load_questions(data)
    expected = [(c["id"], c["gold"]) for c in cases]
    article_by_chunk = {}
    for split in digests:
        for line in (data / f"{split}.jsonl").read_text("utf8").splitlines():
            case = json.loads(line)
            for passage, article in zip(case["passages"], case["articles"], strict=True):
                if article_by_chunk.setdefault(passage["chunk_id"], article) != article:
                    raise ValueError("Inconsistent article mapping")
    reference = None
    results = {}
    seen = set()
    for variant, (_, name) in MODELS.items():
        if legacy and variant == "epoch-3":
            continue
        meta = json.loads((out / f"{variant}.json").read_text("utf8"))
        settings = meta["settings"].copy()
        if settings.pop("generation_model") != name or meta["sha256"] != digests:
            raise ValueError(f"{variant}: wrong model or dataset")
        if meta.get("stream_generation"):
            settings["stream_generation"] = True
        if reference is not None and settings != reference:
            raise ValueError("Inconsistent settings")
        reference = settings
        rows = [json.loads(line) for line in (out / f"{variant}.jsonl").read_text("utf8").splitlines()]
        if [(r["id"], r["gold"]) for r in rows] != expected:
            raise ValueError(f"{variant}: incomplete or reordered comparison")
        for r in rows:
            if r["model"] != name or r["request_id"] in seen:
                raise ValueError(f"{variant}: wrong model or reused request ID")
            if settings.get("stream_generation") and r["status"] == 200:
                if r["outcome"] in {"answered", "model_abstained"}:
                    if not (0 < r.get("ttft_ms", 0) <= r.get("rag_ttft_ms", 0) <= r["http_ms"] + 0.01):
                        raise ValueError(f"{variant}: missing or invalid TTFT for {r['id']}")
                elif "ttft_ms" in r or "rag_ttft_ms" in r:
                    raise ValueError(f"{variant}: TTFT without generation for {r['id']}")
            r["gold_articles"] = sorted({article_by_chunk[c] for c in r["gold"]})
            seen.add(r["request_id"])
        results[variant] = rows
    return results, reference


def timing(rows):
    result = {"n": len(rows)}
    for field in ("ttft_ms", "rag_ttft_ms", "http_ms", "output_tokens"):
        values = [r[field] for r in rows if r.get(field) is not None]
        result[field] = {f"p{p}": percentile(values, p) for p in (50, 95)}
    return result


def stream_report(runs):
    """Keep abstention markers and pre-generation exits out of answer TTFT."""
    answered = {
        name: [r for r in rows if r["status"] == 200 and r["outcome"] == "answered"]
        for name, rows in runs.items()
    }
    common = {
        group[0]["id"] for group in zip(*runs.values(), strict=True)
        if all(r["status"] == 200 and r["outcome"] == "answered"
               and r["context"] == group[0]["context"] for r in group)
    }
    return {
        name: {
            "answers": timing(answered[name]),
            "common_answers": timing([r for r in answered[name] if r["id"] in common]),
            "overall": summarize(rows),
        }
        for name, rows in runs.items()
    }


def compare(results):
    report = {}
    for split in ("validation", "test"):
        rows = {k: [r for r in v if r["id"].startswith(split + "-")] for k, v in results.items()}
        keys = {k: {r["id"] for r in v if passed(r)} for k, v in rows.items()}
        report[split] = {}
        for variant, group in rows.items():
            summary = summarize(group)
            summary["passed"] = sum(passed(r) for r in group)
            summary["retrieval_executed"] = sum("search_duration_ms" in r for r in group)
            summary["with_history"] = sum(bool(r.get("history")) for r in group)
            summary["scope_skipped_positive"] = sum(
                bool(r["gold"]) and r.get("outcome") == "out_of_scope" for r in group
            )
            summary["empty_search_positive"] = sum(
                bool(r["gold"]) and r.get("outcome") == "no_relevant_chunks" for r in group
            )
            summary["answered_with_other_ids"] = sum(
                bool(r["gold"]) and bool(r["sources"]) and r["sources"] != r["gold"] for r in group
            )
            summary["exact_articles"] = sum(
                bool(r["gold"]) and r.get("articles", []) == r["gold_articles"] for r in group
            )
            report[split][variant] = summary
        pairs = list(zip(*rows.values(), strict=True))
        common = [group for group in pairs if group[0]["gold"] and
                  all(r.get("context") == group[0].get("context") for r in group) and
                  set(group[0]["gold"]) <= set(group[0].get("context", []))]
        report[split]["paired"] = {
            "fixed": sorted(keys["epoch-1"] - keys["base4"]),
            "lost": sorted(keys["base4"] - keys["epoch-1"]),
            "same_context_with_all_gold": len(common),
            "exact_on_common": {k: sum(passed(group[i]) for group in common) for i, k in enumerate(rows)},
        }
        if "epoch-3" in keys:
            report[split]["paired"]["epoch3_vs"] = {
                other: {
                    "fixed": sorted(keys["epoch-3"] - keys[other]),
                    "lost": sorted(keys[other] - keys["epoch-3"]),
                }
                for other in keys if other != "epoch-3"
            }
    return report


def write_comparison(out, data, runs):
    """Write private answers only when explicitly requested."""
    def cell(value):
        return escape(str(value)).replace("|", "&#124;").replace("\n", "<br>").replace("\r", "")

    def ids(values):
        return ", ".join(map(str, values)) or "—"

    cases = {r["id"]: r for split in ("validation", "test")
             for r in map(json.loads, (data / f"{split}.jsonl").read_text("utf8").splitlines())}
    lines = ["# Ответы моделей через API", "",
             "Закрытые данные. Зачёт учитывает состав ссылок и отказы. Смысл ответа проверяется отдельно.", ""]
    for group in zip(*runs.values(), strict=True):
        case = cases[group[0]["id"]]
        lines.extend([
            f'## {case["id"]}', "", cell(case["question"]), "", "**Эталон**  " + cell(case["answer"]), "",
            "| Вариант | Зачёт | HTTP | Исход | Контекст | Ссылки | Время, мс | Ответ |",
            "|---|---|---|---|---|---|---:|---|",
        ])
        for variant, row in zip(runs, group, strict=True):
            fields = (variant, "да" if passed(row) else "нет", row["status"],
                      row.get("error", row.get("outcome")), ids(row.get("context", [])),
                      ids(row["sources"]), row["http_ms"], row.get("answer", "—"))
            lines.append("| " + " | ".join(map(cell, fields)) + " |")
        lines.append("")
    (out / "comparison.md").write_text("\n".join(lines), "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(".local/lora/data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--legacy", action="store_true", help="Recompute the original three-model run")
    parser.add_argument("--private-comparison", action="store_true", help="Include questions and answers in comparison.md")
    args = parser.parse_args()
    if args.out is None:
        args.out = Path(".local/lora/api" if args.legacy else ".local/lora/api-four")
    runs, settings = read_run(args.out, args.data, legacy=args.legacy)
    result = {"settings": settings, "results": compare(runs)}
    if settings.get("stream_generation"):
        result["timing"] = stream_report(runs)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2), "utf8")
    if args.private_comparison:
        write_comparison(args.out, args.data, runs)
