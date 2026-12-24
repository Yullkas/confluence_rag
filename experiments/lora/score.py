"""Score raw generations, before RAG fallbacks or correction of references."""
import re
from collections import Counter

REF = re.compile(r"\[chunk:([1-9][0-9]*)\]")


def tokens(text):
    return Counter(re.findall(r"\w+", REF.sub("", text).casefold()))


def score(row, prediction, truncated=False):
    answer = prediction.strip()
    expected = set(REF.findall(row["answer"]))
    cited = set(REF.findall(answer))
    available = {str(p["chunk_id"]) for p in row["passages"]}
    negative = row["answer"] == "NO_EVIDENCE"
    if negative == bool(expected) or not expected <= available:
        raise ValueError(f"Bad reference for {row['id']}")
    refused = answer == "NO_EVIDENCE" and not truncated
    malformed = bool(re.search(r"\bchunk\b|\[\s*\d+", REF.sub("", answer), re.I))
    error = malformed or cited != expected
    a, b = tokens(answer), tokens(row["answer"])
    f1 = 2 * (a & b).total() / max(1, a.total() + b.total())
    success = refused if negative else (
        not error and not truncated and bool(a) and "NO_EVIDENCE" not in answer
    )
    return {
        "evidence_ok": success, "citation_error": error,
        "unknown": bool(cited - available), "wrong": bool((cited & available) - expected),
        "missing": bool(expected - cited), "malformed": malformed, "truncated": truncated,
        "negative": negative, "correct_refusal": negative and refused,
        "unsupported_answer": negative and bool(answer) and not refused,
        "false_refusal": not negative and refused, "token_f1": f1,
    }


def summarize(results):
    if not results:
        raise ValueError("Empty evaluation")
    positive = [r for r in results if not r["negative"]]
    return {
        "n": len(results),
        **{key: sum(r[key] for r in results) for key in results[0] if key != "token_f1"},
        "token_f1": sum(r["token_f1"] for r in positive) / max(1, len(positive)),
    }
