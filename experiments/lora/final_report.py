"""Recompute paired automatic and reference-assisted results from local responses."""
import argparse
from pathlib import Path
from statistics import mean

from scripts.load_test import percentile
from .final_run import MODELS, OUT, TEST_SHA, dataset, digest, read, write
from .final_judge import JUDGES, SCORES, blind, load_answer, request, validate
from .final_review import REVIEWER, load_review, reviewed, quota
from .quality import complete, validation_metrics
from .score import score, summarize


def describe(scores):
    valid = [s for s in scores if s is not None]
    return dict(n=len(valid), full=valid.count(2), mean=round(mean(valid), 5) if valid else None)


def paired(a, b):
    wins = [key for key in a if a[key] > b[key]]
    losses = [key for key in a if a[key] < b[key]]
    return dict(wins=wins, losses=losses, ties=len(a)-len(wins)-len(losses))


def metrics(rows, answers, verdicts):
    auto = validation_metrics(rows, answers)
    checks = [score(r, a["prediction"], a["truncated"]) for r, a in zip(rows, answers, strict=True)]
    raw = summarize(checks)
    strict, combined, correct, evidence = {}, {}, {}, {}
    for r, a, v, s in zip(rows, answers, verdicts, checks, strict=True):
        key = r["id"]
        evidence[key] = s["evidence_ok"]
        strict[key] = evidence[key] and (s["negative"] or complete(r, a["prediction"]))
        correct[key] = v["correctness"]
        combined[key] = (evidence[key] and correct[key] == 2 and v["completeness"] == 2
                         and (s["negative"] or v["groundedness"] == v["citations"] == 2))
    if sum(strict.values()) != auto["passed"]:
        raise ValueError("Inconsistent scoring")
    positive = [v for v, s in zip(verdicts, checks) if not s["negative"]]
    ratings = {"correctness_all": describe(correct.values())}
    ratings.update({k: describe([v[k] for v in positive]) for k in SCORES})
    for kind, group in auto["by_kind"].items():
        ids = [r["id"] for r in rows if r["kind"] == kind]
        group["judge_full"] = sum(correct[i] == 2 for i in ids)
        group["combined"] = sum(combined[i] for i in ids)
    timings = {k: {f"p{p}": percentile([a[k] for a in answers], p) for p in (50, 95)}
               for k in ("latency_ms", "tokens")}
    result = dict(automatic=auto, raw=raw, judge=ratings, combined=sum(combined.values()), **timings)
    return result, dict(strict=strict, combined=combined, correctness=correct, evidence=evidence)


def report(out, names, judge, *, destination=None):
    rows = dataset()
    review = load_review() if judge == "gpt6" else None
    hashes = set()
    results, details, records = {}, {}, {}
    for name in names:
        answers = [load_answer(out, r, name) for r in rows]
        if review:
            keys, verdicts = zip(*(reviewed(review, r, a) for r, a in zip(rows, answers, strict=True)))
        else:
            keys = [digest(request(judge, blind(r, a))) for r, a in zip(rows, answers)]
            verdicts = [validate(read(out / judge / f"{key}.json")) for key in keys]
        hashes.update(keys)
        summary, details[name] = metrics(rows, answers, verdicts)
        summary["quota_correctness"] = {
            sign: describe([v["correctness"] for r, v in zip(rows, verdicts)
                            if r["kind"] == "numeric" and quota(r)[1] == sign])
            for sign in ("<", "=", ">")
        }
        results[name] = dict(model=MODELS[name][1], **summary)
        records[name] = [dict(id=r["id"], kind=r["kind"], judge_key=k,
                              **{m: scores[r["id"]] for m, scores in details[name].items() if m not in SCORES},
                              **{s: v[s] for s in SCORES})
                         for r, k, v in zip(rows, keys, verdicts, strict=True)]
    comparison = {name: {metric: paired(scores, details[name][metric])
                         for metric, scores in details["v2"].items()} for name in names if name != "v2"}
    result = dict(test_sha256=TEST_SHA, judge=REVIEWER if review else JUDGES[judge][1], unique_verdicts=len(hashes),
                  models=results, v2_vs=comparison)
    target = destination if destination is not None else out
    target.mkdir(parents=True, exist_ok=True)
    write(target/"checks.json", records)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--judge", choices=[*JUDGES, "gpt6"], default="gpt6")
    parser.add_argument("--destination", type=Path, help="directory for summary.json and checks.json")
    args = parser.parse_args()
    target = args.destination or args.out
    summary = report(args.out, list(MODELS), args.judge, destination=target)
    write(target/"summary.json", summary)
    for name, result in summary["models"].items():
        print(name, result["automatic"]["passed"], result["judge"]["correctness_all"], result["combined"])
