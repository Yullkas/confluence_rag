"""Recompute the non-matching 29 cases from the existing hybrid API logs."""
import json
from pathlib import Path

from .api_report import passed, read_run
from .api_run import load_questions
from .final_run import DATA, MODELS, read
from .quality import words


def hybrid_subset():
    folder = Path(".local/lora/hybrid-four")
    data = Path(".local/lora/data")
    runs, settings = read_run(folder, data)
    seen = {words(json.loads(line)["question"])
            for line in (DATA/"train.jsonl").read_text("utf8").splitlines()}
    cases = [c for c in load_questions(data)[0] if words(c["question"]) not in seen]
    subset, hashes = load_questions(folder/"v2/data")
    meta = read(folder/"v2/v2.json")
    config = dict(meta["settings"], stream_generation=meta["stream_generation"])
    if (cases != subset or len(subset) != 29 or meta["sha256"] != hashes
            or config.pop("generation_model") != MODELS["v2"][1] or config != settings):
        raise ValueError("Incompatible API comparison")
    runs["v2"] = [json.loads(line) for line in (folder/"v2/v2.jsonl").read_text("utf8").splitlines()]
    selected = {c["id"] for c in cases}
    summary = {}
    for name in runs:
        rows = [r for r in runs[name] if r["id"] in selected]
        if ([(r["id"], r["gold"]) for r in rows] != [(c["id"], c["gold"]) for c in cases]
                or any(r["model"] != MODELS[name][1] for r in rows)):
            raise ValueError(name)
        summary[name] = dict(n=len(rows), passed=sum(map(passed, rows)),
                             exact=sum(passed(r) for r in rows if r["gold"]),
                             refusals=sum(passed(r) for r in rows if not r["gold"]),
                             errors=sum(r["status"] != 200 for r in rows),
                             full_context=sum(set(r["gold"]) <= set(r.get("context", []))
                                              for r in rows if r["gold"]))
    return summary


if __name__ == "__main__":
    print(json.dumps(hybrid_subset(), indent=2))
