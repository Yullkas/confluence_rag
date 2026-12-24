"""Validation checks on raw answers, including attribute-to-profile bindings."""
import re
from collections import Counter

from .score import REF, score


def words(s):
    return " ".join(re.findall(r"\w+", s.casefold().replace("ё", "е")))


def contains(text, phrase):
    return f" {words(phrase)} " in f" {words(text)} "


def complete(row, answer):
    plain = REF.sub("", answer)
    required = row.get("required", [])
    if not required or not all(contains(plain, s) for s in required):
        return False
    # Numbers from unrelated profiles are not acceptable even with the correct citations.
    if set(re.findall(r"\d+", plain)) - set(re.findall(r"\d+", REF.sub("", row["answer"]))):
        return False
    clauses = re.split(r"[\n.;]|(?:,\s+а\s+)", plain)
    return all(any(contains(c, key) and contains(c, value) and
                   not any(contains(c, other) for other, _ in row["bindings"] if other != key)
                   for c in clauses) for key, value in row.get("bindings", []))


def validation_metrics(rows, answers):
    by_id = {a["id"]: a for a in answers}
    if len(by_id) != len(answers) or set(by_id) != {row["id"] for row in rows}:
        raise ValueError("Incomplete evaluation")
    counts = Counter(n=len(rows), passed=0, details=0, supported=0, refusals=0, citations=0)
    by_kind = {}
    for row in rows:
        a = by_id[row["id"]]
        result = score(row, a["prediction"], a["truncated"])
        good = result["evidence_ok"]
        if result["negative"]:
            counts["refusals"] += good
        else:
            counts["supported"] += 1
            counts["citations"] += good
            details = complete(row, a["prediction"])
            counts["details"] += details
            good = good and details
        counts["passed"] += good
        group = by_kind.setdefault(row["kind"], {"passed": 0, "n": 0})
        group["passed"] += good
        group["n"] += 1
    return dict(counts, by_kind=by_kind)


def choose(results):
    return max(results, key=lambda name: tuple(results[name][k] for k in
                                               ("passed", "details", "refusals", "citations")))
