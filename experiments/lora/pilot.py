"""Offline training and paired validation on a frozen retrieval corpus. Never reads test."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import peft
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .quality import choose, validation_metrics
from .run import ACCUM, FOUR, SEED, encode_train, evaluate, read_rows, save, train

MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
MAX_NEW = 256


def load_model(base):
    return AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", use_safetensors=True, use_kernels=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("run"))
    parser.add_argument("--rank", type=int, choices=[8, 16, 32], default=8)
    parser.add_argument("--lr", type=float, choices=[5e-5, 1e-4], default=5e-5)
    parser.add_argument("--epochs", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    base = args.models / FOUR
    if "quantization_config" in json.loads((base / "config.json").read_text("utf8")):
        raise ValueError("Expected unquantized Qwen3 4B")
    system = (args.data / "system.txt").read_text("utf8")
    history = (args.data / "history.txt").read_text("utf8")
    rows = read_rows(args.data / "train.jsonl")
    validation = read_rows(args.data / "validation.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    lengths, targets = [], []
    for row in rows + validation:
        if row.get("history"):
            row["history_system"] = history
        prefix, target = encode_train(tokenizer, system, row, MAX_NEW)
        if len(prefix) > 4096:
            raise ValueError(f"Chat prompt overflow {row['id']}")
        if row["id"].startswith("train-"):
            lengths.append(len(prefix))
            targets.append(len(target))
    info = dict(model=FOUR, seed=SEED, rank=args.rank, alpha=2*args.rank, learning_rate=args.lr,
                modules=MODULES, epochs=args.epochs, torch=torch.__version__, peft=peft.__version__,
                transformers=transformers.__version__, accumulation=ACCUM, max_new_tokens=MAX_NEW,
                train=len(rows), validation=len(validation), prompt_max=max(lengths),
                prompt_mean=sum(lengths)/len(lengths), target_max=max(targets),
                target_mean=sum(targets)/len(targets),
                sha256={f: hashlib.sha256((args.data / f).read_bytes()).hexdigest()
                        for f in ("system.txt", "history.txt", "train.jsonl", "validation.jsonl")})
    print(info, flush=True)
    if args.check:
        return
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Need BF16 CUDA")
    args.out.mkdir(exist_ok=True, parents=True)
    if any(args.out.iterdir()):
        raise ValueError("Use a fresh output directory")
    info["gpu"] = torch.cuda.get_device_name()
    save(args.out / "manifest.json", info)
    torch.manual_seed(SEED)
    checkpoints = tuple(range(1, args.epochs+1))
    model = load_model(base)
    train(model, tokenizer, system, rows, args.out, rank=args.rank, alpha=args.rank*2,
          lr=args.lr, modules=MODULES, checkpoints=checkpoints, max_new=MAX_NEW)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    metrics = {}
    for stage in ["base4", *(f"epoch-{n}" for n in checkpoints)]:
        model = load_model(base)
        if stage != "base4":
            model = peft.PeftModel.from_pretrained(model, args.out / stage, is_trainable=False)
        path = args.out / f"{stage}-validation.json"
        start = perf_counter()
        evaluate(model, tokenizer, system, validation, 4, path, max_new=MAX_NEW)
        seconds = perf_counter() - start
        result = json.loads(path.read_text("utf8"))
        metrics[stage] = dict(validation_metrics(validation, result["answers"]), seconds=round(seconds, 2))
        save(args.out / "validation.json", {"metrics": metrics, "selected": choose(metrics)})
        print(stage, metrics[stage], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
