"""Compare cached verdicts on the same validated generations, without changing prior reports."""
import argparse
from itertools import combinations
from pathlib import Path

from .final_judge import JUDGES, SCORES, blind, load_answer
from .final_report import report
from .final_review import quota
from .final_run import MODELS, OUT, TEST_SHA, dataset, digest, read, write


def agreement(pairs):
    """Count each unique input once, including disagreements over applicability."""
    pairs = list(pairs)
    return {
        "n": len(pairs),
        "equal": sum(a == b for a, b in pairs),
        "opposite": sum((a, b) in ((0, 2), (2, 0)) for a, b in pairs),
        "one_null": sum((a is None) != (b is None) for a, b in pairs),
        "both_null": sum(a is None and b is None for a, b in pairs),
    }


def compare(out, judges):
    rows = dataset()
    folder = out / "reports"
    records, summaries = {}, {}
    for judge in judges:
        target = folder / judge
        summary = report(out, list(MODELS), judge, destination=target)
        write(target / "summary.json", summary)
        records[judge] = read(target / "checks.json")
        summaries[judge] = summary

    unique, cases = {}, []
    for name in MODELS:
        for i, row in enumerate(rows):
            answer = load_answer(out, row, name)
            key = digest(blind(row, answer))
            ratings = {}
            for judge in judges:
                result = records[judge][name][i]
                if result["id"] != row["id"]:
                    raise ValueError("Mismatched test IDs")
                ratings[judge] = {k: result[k] for k in (*SCORES, "combined")}
            if unique.setdefault(key, ratings) != ratings:
                raise ValueError("Conflicting verdicts for identical inputs")
            cases.append(dict(generator=name, id=row["id"], kind=row["kind"], input_hash=key,
                              quota=quota(row)[1] if row["kind"] == "numeric" else None,
                              ratings=ratings))

    matches = {
        f"{a} vs {b}": {
            metric: agreement((v[a][metric], v[b][metric]) for v in unique.values())
            for metric in SCORES
        } for a, b in combinations(judges, 2)
    }
    result = dict(test_sha256=TEST_SHA, unique=len(unique), total=len(cases), agreement=matches,
                  judges={j: s["judge"] for j, s in summaries.items()})
    write(folder / "paired.json", cases)
    write(folder / "agreement.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("judges", nargs="+", choices=[*JUDGES, "gpt6"])
    args = parser.parse_args()
    if len(set(args.judges)) < 2 or len(set(args.judges)) != len(args.judges):
        parser.error("Choose at least two distinct judges")
    for pair, scores in compare(args.out, args.judges)["agreement"].items():
        print(pair, scores["correctness"])
