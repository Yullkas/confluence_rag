"""Replay the Codex review by content hash. Never infer a score for a new answer."""
import re
from pathlib import Path

from .final_judge import RUBRIC, SCORES, blind, validate
from .final_run import TEST_SHA, digest, read

REVIEW_PATH = Path(__file__).with_name("final72_gpt6.json")
REVIEWER = "GPT-6 (Codex)"


def load_review():
    review = read(REVIEW_PATH)
    if (review["judge"] != REVIEWER or review["test_sha256"] != TEST_SHA
            or review["rubric_sha256"] != digest(RUBRIC) or review["scores"] != list(SCORES)):
        raise ValueError("Different reviewer, dataset, rubric or score order")
    return review


def quota(row):
    planned = int(re.search(r"одновременно (\d+)", row["question"])[1])
    limit = int(row["required"][1])
    relation = ">" if planned > limit else "=" if planned == limit else "<"
    return planned, relation, limit


def reviewed(review, row, answer):
    key = digest(blind(row, answer))
    code = review["cases"][row["id"]].get(key)
    if code is None:
        raise ValueError(f"Unreviewed candidate for {row['id']}")
    digits, reason = review["codes"][code].split(" ", 1)
    if row["kind"] == "numeric":
        planned, relation, limit = quota(row)
        reason += f" {planned} {relation} {limit}."
    scores = [None if x == "-" else int(x) for x in digits]
    return key, validate(dict(reason=reason, **dict(zip(SCORES, scores, strict=True))))
