"""Build a public aggregate report without questions, model output or document text."""
import argparse
import hashlib
import json
from pathlib import Path

from .score import score, summarize

STAGES = {"base4": ("4B", "Исходная"), "epoch-1": ("4B", "LoRA, 1 эпоха"),
          "epoch-3": ("4B", "LoRA, 3 эпохи"), "base8": ("8B", "Исходная")}


def load(path):
    return json.loads(path.read_text("utf8"))


def evaluate_file(path, rows):
    run = load(path)
    answers = {r["id"]: r for r in run["answers"]}
    if len(answers) != len(run["answers"]) or answers.keys() != {r["id"] for r in rows}:
        raise ValueError(f"Incorrect evaluation IDs in {path}")
    scores = []
    for row in rows:
        record = answers[row["id"]]
        result = score(row, record["prediction"], record["truncated"])
        if record["citation_error"] != result["citation_error"]:
            raise ValueError(f"Inconsistent citation flag for {row['id']}")
        scores.append(result)
    stats = summarize(scores)
    stats["inference_mib"] = run["summary"]["inference_mib"]
    return stats


def paired(before, after):
    """Compare errors on the same IDs, ignoring the order of generation."""
    if before.keys() != after.keys():
        raise ValueError("Unpaired cases")
    fixed = sum(before[k] and not after[k] for k in before)
    introduced = sum(after[k] and not before[k] for k in before)
    return fixed, introduced


def citation_errors(path):
    return {r["id"]: r["citation_error"] for r in load(path)["answers"]}


def report(out, data):
    manifest = load(out / "manifest.json")
    for name, digest in manifest["sha256"].items():
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Dataset has changed: {name}")
    training = {f"epoch-{x['epoch']}": x for x in load(out / "training.json")} if (out / "training.json").exists() else {}
    lines = ["# Сравнение генераторов BF16", "",
             f"{manifest['gpu']}, batch {manifest['batch']}, seed {manifest['seed']}. "
             "Показан пик памяти тензоров PyTorch в МиБ.", ""]
    if manifest.get("offload8"):
        lines += ["Для 8B часть весов выгружается на CPU. Пики GPU разных размеров модели напрямую сравнивать нельзя.", ""]
    for split in ("validation", "test"):
        rows = [json.loads(line) for line in (data / f"{split}.jsonl").read_text("utf8").splitlines()]
        lines += [f"## {split}", "",
                  "| Модель | Метод | Обучение, с | Точные ссылки или верный отказ | Ошибки ссылок | F1 слов | Нарушения формата отказа | Ложный отказ | VRAM вывода | VRAM обучения |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for stage, (size, method) in STAGES.items():
            path = out / f"{stage}-{split}.json"
            timing = training.get(stage, {})
            if not path.exists():
                lines.append(f"| Qwen3-{size} | {method} | {timing.get('train_seconds', '—')} | нет замера | — | — | — | — | — | {timing.get('train_mib', '—')} |")
                continue
            s = evaluate_file(path, rows)
            n, neg = s["n"], s["negative"]
            lines.append(
                f"| Qwen3-{size} | {method} | {timing.get('train_seconds', '—')} | "
                f"{s['evidence_ok']}/{n} ({s['evidence_ok']/n:.1%}) | {s['citation_error']}/{n} | "
                f"{s['token_f1']:.1%} | {s['unsupported_answer']}/{neg} | "
                f"{s['false_refusal']}/{n-neg} | {s['inference_mib']} | {timing.get('train_mib', '—')} |"
            )
        lines.append("")
        base = out / f"base4-{split}.json"
        if base.exists():
            for stage in ("epoch-1", "epoch-3"):
                candidate = out / f"{stage}-{split}.json"
                if candidate.exists():
                    fixed, introduced = paired(citation_errors(base), citation_errors(candidate))
                    lines += [f"{STAGES[stage][1]}. Исправлено ошибок ссылок относительно исходной 4B — "
                              f"{fixed}, появилось новых — {introduced}.", ""]
        fp8 = out / f"fp8-{split}.json"
        if fp8.exists():
            s = evaluate_file(fp8, rows)
            lines += [f"Отдельный прогон 4B FP8 без адаптера. Верный набор ссылок или отказ "
                      f"{s['evidence_ok']}/{s['n']}, ошибки ссылок {s['citation_error']}/{s['n']}, "
                      f"нарушения формата отказа {s['unsupported_answer']}/{s['negative']}, "
                      f"пик {s['inference_mib']} МиБ.", ""]
    lines.append("Совпадение ID и лексическое сходство не гарантируют фактическую верность утверждений.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(".local/lora/run"))
    parser.add_argument("--data", type=Path, default=Path(".local/lora/data"))
    args = parser.parse_args()
    (args.out / "report.md").write_text(report(args.out, args.data), "utf8")
