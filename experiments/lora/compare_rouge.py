"""Парное сравнение двух HTTP-прогонов на одном наборе вопросов без вызовов моделей."""

import argparse
from pathlib import Path

from scripts.evaluation_io import report_path, write_report
from scripts.rouge import macro_average
from .chat_benchmark import report


def compare(dataset: Path, baseline: Path, candidate: Path) -> dict:
    # report проверяет вопросы, эталоны, порядок и полноту каждого прогона.
    left, right = (report(dataset, path) for path in (baseline, candidate))
    settings = left["settings"].copy()
    base = settings.pop("generation_model")
    other = right["settings"].copy()
    model = other.pop("generation_model")
    if settings != other:
        raise ValueError("Различаются настройки помимо модели генерации")

    pairs = []
    changed_context = []
    excluded = []
    for a, b in zip(left["results"], right["results"], strict=True):
        if a.get("context", []) != b.get("context", []):
            changed_context.append(a["id"])
        if not a["gold"]:
            continue
        if a["rouge"] is None or b["rouge"] is None:
            excluded.append(a["id"])
            continue
        pairs.append((a["rouge"], b["rouge"]))
    if not pairs:
        raise ValueError("Нет общих вопросов с оценками ROUGE")

    first = macro_average(a for a, _ in pairs)
    second = macro_average(b for _, b in pairs)
    metrics = {}
    for name in ("rouge1", "rouge2", "rougeL"):
        differences = [b[name]["f1"] - a[name]["f1"] for a, b in pairs]
        metrics[name] = {
            "baseline": first[name], "candidate": second[name],
            "delta_pp": {key: 100 * (second[name][key] - value) for key, value in first[name].items()},
            "higher_f1": sum(d > 0 for d in differences),
            "equal_f1": differences.count(0),
            "lower_f1": sum(d < 0 for d in differences),
        }
    return {
        "settings": settings,
        "baseline": {"model": base, "summary": left["summary"]},
        "candidate": {"model": model, "summary": right["summary"]},
        "changed_context_ids": changed_context,
        "excluded_answerable_ids": excluded,
        "paired_cases": len(pairs),
        "paired_rouge": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=report_path, required=True)
    args = parser.parse_args()
    result = compare(args.dataset, args.baseline, args.candidate)
    write_report(parser, args.output, result)
    print(f"Пар для ROUGE: {result['paired_cases']}, различий в выдаче: {len(result['changed_context_ids'])}")
    for metric, scores in result["paired_rouge"].items():
        print(f"{metric} F1: {scores['baseline']['f1']:.2%} → {scores['candidate']['f1']:.2%} "
              f"({scores['delta_pp']['f1']:+.2f} п.п.)")
