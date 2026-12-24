"""Offline BF16 LoRA experiment. Execute from the repository root."""
import argparse
import gc
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import peft
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .score import score, summarize

SEED = 2507
FOUR = "Qwen3-4B-Instruct-2507"
EIGHT = "Qwen3-8B"
MAX_NEW = 128
ACCUM = 6


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf8")
    tmp.replace(path)


def prompt(tokenizer, system, row):
    fields = ("question", "passages", "history") if row.get("history") else ("question", "passages")
    body = json.dumps({k: row[k] for k in fields}, ensure_ascii=False)
    messages = [{"role": "system", "content": row.get("history_system", system)},
                {"role": "user", "content": body.replace("<", "\\u003c").replace(">", "\\u003e")}]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return tokenizer.encode(formatted, add_special_tokens=False)


def encode_train(tokenizer, system, row, max_new=MAX_NEW):
    prefix = prompt(tokenizer, system, row)
    target = tokenizer.encode(row["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prefix) + len(target) > 5120 or len(target) > max_new:
        raise ValueError(f"Too long: {row['id']}")
    return prefix, target


def answer_loss(model, prefix, target):
    # Only project hidden states which predict the answer, including <|im_end|>.
    ids = torch.tensor([prefix + target[:-1]], device="cuda")
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(target)).logits
    return torch.nn.functional.cross_entropy(logits[0].float(), torch.tensor(target, device="cuda"))


def peak():
    torch.cuda.synchronize()
    return round(torch.cuda.max_memory_allocated() / 2**20, 1)


def train(model, tokenizer, system, rows, out, *, rank=8, alpha=16, lr=1e-4,
          modules=("q_proj", "v_proj"), checkpoints=(1, 3), max_new=MAX_NEW):
    samples = [encode_train(tokenizer, system, row, max_new) for row in rows]
    config = peft.LoraConfig(
        task_type="CAUSAL_LM", r=rank, lora_alpha=alpha, lora_dropout=0.05,
        target_modules=list(modules), bias="none",
    )
    model = peft.get_peft_model(model, config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not params or any("lora_" not in key for key in params):
        raise RuntimeError("Unexpected trainable parameters")
    probe = next(p for name, p in params.items() if "lora_B" in name)
    initial = probe.detach().clone()
    opt = torch.optim.AdamW(params.values(), lr=lr, weight_decay=0)
    rng = random.Random(SEED)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    history, elapsed = [], 0.0
    for epoch in range(1, max(checkpoints) + 1):
        start = perf_counter()
        rng.shuffle(samples)
        losses = []
        for i in range(0, len(samples), ACCUM):
            group = samples[i:i+ACCUM]
            opt.zero_grad(set_to_none=True)
            for prefix, target in group:
                loss = answer_loss(model, prefix, target)
                (loss / len(group)).backward()
                losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
            opt.step()
            if i % 30 == 0:
                print("train", epoch, i + len(group), flush=True)
        torch.cuda.synchronize()
        elapsed += perf_counter() - start
        if torch.equal(initial, probe):
            raise RuntimeError("Adapter weights did not change")
        history.append(dict(epoch=epoch, train_seconds=round(elapsed, 2), train_mib=peak(),
                            lora_delta_l2=(probe.detach()-initial).norm().item(),
                            mean_loss=torch.stack(losses).mean().item(),
                            steps=(len(samples)+ACCUM-1)//ACCUM, parameters=sum(p.numel() for p in params.values())))
        print(history[-1], flush=True)
        if epoch in checkpoints:
            model.save_pretrained(out / f"epoch-{epoch}", safe_serialization=True)
        save(out / "training.json", history)


@torch.inference_mode()
def evaluate(model, tokenizer, system, rows, batch_size, path, max_new=MAX_NEW):
    config = GenerationConfig(
        do_sample=False, max_new_tokens=max_new, use_cache=True,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
    )
    model.eval()
    inputs = [(row, prompt(tokenizer, system, row)) for row in rows]
    inputs.sort(key=lambda pair: len(pair[1]))
    torch.cuda.reset_peak_memory_stats()
    results = []
    for i in range(0, len(inputs), batch_size):
        batch = inputs[i:i+batch_size]
        width = max(len(x) for _, x in batch)
        if width + max_new > 5120:
            raise ValueError("Prompt exceeds budget")
        ids = torch.tensor([[tokenizer.pad_token_id] * (width-len(x)) + x for _, x in batch], device="cuda")
        output = model.generate(input_ids=ids, attention_mask=ids.ne(tokenizer.pad_token_id).long(),
                                generation_config=config)
        for (row, _), tokens in zip(batch, output[:, width:].tolist(), strict=True):
            truncated = tokenizer.eos_token_id not in tokens
            prediction = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            results.append({"id": row["id"], "prediction": prediction,
                            **score(row, prediction, truncated)})
        print(path.stem, len(results), flush=True)
    stats = summarize([{k: v for k, v in r.items() if k not in ("id", "prediction")} for r in results])
    stats["inference_mib"] = peak()
    save(path, {"summary": stats, "answers": results})
    print(stats, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path(".local/models"))
    parser.add_argument("--data", type=Path, default=Path(".local/lora/data"))
    parser.add_argument("--out", type=Path, default=Path(".local/lora/run"))
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--split", choices=("validation", "test", "both"), default="both")
    parser.add_argument("--offload8", action="store_true", help="Keep 8B layers 12..35 on CPU between calls")
    parser.add_argument("stages", nargs="+", choices=["train", "base4", "epoch-1", "epoch-3", "base8", "fp8"])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if not torch.cuda.is_bf16_supported() or args.batch < 1:
        raise RuntimeError("Need BF16 CUDA and a positive batch size")
    torch.manual_seed(SEED)
    system = (args.data / "system.txt").read_text("utf8")
    files = [args.data / filename for filename in ("system.txt", "train.jsonl", "validation.jsonl", "test.jsonl")]
    info = dict(seed=SEED, torch=torch.__version__, transformers=transformers.__version__,
                offload8=args.offload8, max_new_tokens=MAX_NEW, accumulation=ACCUM,
                peft=peft.__version__, batch=args.batch, gpu=torch.cuda.get_device_name(),
                sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    manifest = args.out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text("utf8")) != info:
        raise ValueError("Incompatible run, use a fresh --out")
    save(manifest, info)
    for stage in args.stages:
        base = args.models / (EIGHT if stage == "base8" else FOUR)
        if "quantization_config" in json.loads((base / "config.json").read_text("utf8")):
            raise ValueError("Use unquantized weights")
        tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        device_map = {"": 0}
        if stage == "base8" and args.offload8:
            device_map = {"model.embed_tokens": 0, "model.norm": 0, "model.rotary_emb": 0, "lm_head": 0}
            device_map.update({f"model.layers.{i}": 0 if i < 12 else "cpu" for i in range(36)})
        options = {}
        if stage == "fp8":
            options["quantization_config"] = transformers.FineGrainedFP8Config()
        model = AutoModelForCausalLM.from_pretrained(
            base, local_files_only=True, dtype=torch.bfloat16, device_map=device_map,
            attn_implementation="sdpa", use_safetensors=True, use_kernels=False, **options,
        )
        if stage == "fp8" and not any(p.dtype == torch.float8_e4m3fn for p in model.parameters()):
            raise RuntimeError("No FP8 weights found")
        if stage == "train":
            if (args.out / "training.json").exists():
                raise ValueError("Use a fresh --out for training")
            train(model, tokenizer, system, read_rows(files[1]), args.out)
        else:
            if stage.startswith("epoch"):
                model = peft.PeftModel.from_pretrained(model, args.out / stage, is_trainable=False)
            for path in files[2:]:
                if args.split not in ("both", path.stem):
                    continue
                evaluate(model, tokenizer, system, read_rows(path), args.batch,
                         args.out / f"{stage}-{path.stem}.json")
        del model
        gc.collect()
        torch.cuda.empty_cache()


def read_rows(path):
    return [json.loads(line) for line in path.read_text("utf8").splitlines()]


if __name__ == "__main__":
    main()
