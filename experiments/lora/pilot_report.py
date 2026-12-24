"""Audit a completed timing run against its frozen training and validation files."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from .quality import choose, validation_metrics
from .report import evaluate_file, load, paired
from .score import REF


def checksum(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read_rows(file):
    with file.open(encoding="utf8") as lines:
        return [json.loads(line) for line in lines]


def verify(data, out):
    manifest = load(out / "manifest.json")
    for filename in ("system.txt", "history.txt", "train.jsonl", "validation.jsonl"):
        if checksum(data / filename) != manifest["sha256"][filename]:
            raise ValueError(f"Dataset mismatch for {filename}")
    train = read_rows(data / "train.jsonl")
    cases = read_rows(data / "validation.jsonl")
    if len(train) != manifest["train"] or len(cases) != manifest["validation"]:
        raise ValueError("Wrong number of samples")
    training = load(out / "training.json")
    stages = ["base4", *[f"epoch-{i+1}" for i in range(manifest["epochs"])]]
    if [r["epoch"] for r in training] != list(range(1, len(stages))):
        raise ValueError("Incomplete training")
    recorded = load(out / "validation.json")
    metrics, adapters, errors, changes = {}, {}, {}, {}
    for stage in stages:
        path = out / f"{stage}-validation.json"
        if stage != "base4":
            config = load(out / stage / "adapter_config.json")
            if (config["r"] != manifest["rank"] or config["lora_alpha"] != manifest["alpha"]
                    or set(config["target_modules"]) != set(manifest["modules"])):
                raise ValueError("Adapter configuration mismatch")
            adapters[stage] = checksum(out / stage / "adapter_model.safetensors")
        raw = load(path)
        stats = evaluate_file(path, cases)
        if stats.keys() != raw["summary"].keys() or any(
            not math.isclose(value, raw["summary"][key], rel_tol=1e-12) for key, value in stats.items()
        ):
            raise ValueError("Generation score mismatch")
        metrics[stage] = validation_metrics(cases, raw["answers"])
        saved = recorded["metrics"][stage]
        if metrics[stage] != {k: v for k, v in saved.items() if k != "seconds"}:
            raise ValueError("Validation score mismatch")
        metrics[stage].update(seconds=saved["seconds"], inference_mib=stats["inference_mib"],
                              truncated=stats["truncated"], false_refusal=stats["false_refusal"])
        by_id = {a["id"]: a for a in raw["answers"]}
        errors[stage] = {}
        for case in cases:
            key = case["id"]
            errors[stage][key] = not validation_metrics([case], [by_id[key]])["passed"]
        if stage != "base4":
            fixed, introduced = paired(errors["base4"], errors[stage])
            changes[stage] = {"fixed": fixed, "introduced": introduced}
    winner = choose(metrics)
    if winner != recorded["selected"]:
        raise ValueError("Winner mismatch")
    context = Counter(len(r["passages"]) for r in train)
    with_extra = sum(any(str(p["chunk_id"]) not in REF.findall(r["answer"]) for p in r["passages"])
                     for r in train)
    return dict(manifest=manifest, training=training, validation=metrics, selected=winner,
                paired=changes, adapter_sha256=adapters, contexts=context, with_extra=with_extra,
                categories=Counter(r["kind"] for r in train),
                articles=len({i for r in train for i in r["articles"]}),
                unique_questions=len({r["question"] for r in train}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.data, args.out), ensure_ascii=False, indent=2))
