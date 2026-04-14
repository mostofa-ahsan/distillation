"""distillation_headprune.py

Base: user's distillation.py (simple KD loop)
Adds:
- Hugging Face teacher_model + student_model CLI args
- Accelerate support (single or multi-GPU)
- Attention head pruning via masking the *input to o_proj* (DDP-safe)

Notes:
- This is "soft" head pruning (masking). It does not change model shape.
- It assumes attention modules expose an output projection named one of:
  o_proj / out_proj / output_proj.

Example (use free GPUs, avoid GPU 0 & 5):
  CUDA_VISIBLE_DEVICES=1,2,3,4,6,7 \
  accelerate launch --num_processes=6 --multi_gpu distillation_headprune.py \
    --teacher_model ibm-granite/granite-4.0-h-small \
    --student_model ibm-granite/granite-4.0-h-tiny \
    --train_jsonl consolidated_data/ansible_train_80.jsonl \
    --eval_jsonl consolidated_data/ansible_test_20.jsonl \
    --head_prune_ratio 0.30 \
    --batch_size 1 --grad_accum 32 --max_length 2048 --max_steps 5000
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from datasets import Dataset
from tqdm import tqdm

from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup


# -------------------------
# Utils
# -------------------------

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log_print(accelerator: Accelerator, msg: str):
    if accelerator.is_main_process:
        print(msg, flush=True)


# -------------------------
# Data
# -------------------------

def load_jsonl(path: str) -> Dataset:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return Dataset.from_list(rows)


def build_qa_features(ex, tokenizer, max_length: int):
    """Masked prompt training: loss only on answer tokens.

    Expects keys: question, answer.
    """
    q = (ex.get("question") or "").strip()
    a = (ex.get("answer") or "").strip()

    # Simple instruction-style formatting; keep it stable across train/eval.
    prompt = f"### Question\n{q}\n\n### Answer\n"
    full = prompt + a

    tok_full = tokenizer(
        full,
        truncation=True,
        max_length=max_length,
        padding=False,
        add_special_tokens=True,
    )

    # labels: mask prompt tokens with -100
    tok_prompt = tokenizer(
        prompt,
        truncation=True,
        max_length=max_length,
        padding=False,
        add_special_tokens=True,
    )
    labels = tok_full["input_ids"].copy()
    prompt_len = min(len(tok_prompt["input_ids"]), len(labels))
    for i in range(prompt_len):
        labels[i] = -100

    return {
        "input_ids": tok_full["input_ids"],
        "attention_mask": tok_full["attention_mask"],
        "labels": labels,
    }


def make_collate(tokenizer):
    def collate(batch):
        return tokenizer.pad(batch, padding=True, return_tensors="pt")
    return collate


# -------------------------
# Attention head pruning (masking)
# -------------------------

def _find_attention_o_projs(model):
    """Yield (name, module, num_heads, head_dim) for attention output projections.

    We look for parent modules that likely represent attention blocks.
    """
    for name, mod in model.named_modules():
        # Heuristic: attention modules usually have these attrs
        num_heads = getattr(mod, "num_heads", None)
        head_dim = getattr(mod, "head_dim", None)

        if num_heads is None or head_dim is None:
            continue

        # Find output projection
        o_proj = None
        for cand in ("o_proj", "out_proj", "output_proj"):
            if hasattr(mod, cand):
                o_proj = getattr(mod, cand)
                break

        if o_proj is None:
            continue

        # Only linear projections
        if not hasattr(o_proj, "weight"):
            continue

        yield name, o_proj, int(num_heads), int(head_dim)


def _build_head_mask_from_o_proj(o_proj, num_heads: int, head_dim: int, prune_ratio: float):
    """Compute per-head L2 norm on o_proj weight columns and prune the lowest."""
    W = o_proj.weight.detach()
    # W: [out, in] where in = num_heads * head_dim
    in_dim = W.shape[1]
    expected = num_heads * head_dim
    if in_dim != expected:
        # shape mismatch => can't safely slice
        return None

    scores = []
    for h in range(num_heads):
        cols = W[:, h * head_dim : (h + 1) * head_dim]
        scores.append(cols.float().norm(p=2).item())

    k = int(round(prune_ratio * num_heads))
    k = max(0, min(num_heads - 1, k))  # keep at least 1 head

    # prune lowest scores
    idx_sorted = sorted(range(num_heads), key=lambda i: scores[i])
    prune_heads = set(idx_sorted[:k])

    mask = torch.ones(num_heads, dtype=torch.float32)
    for h in prune_heads:
        mask[h] = 0.0
    return mask, prune_heads


def apply_attention_head_pruning(student_model, prune_ratio: float, accelerator: Accelerator):
    """Register pre-hooks on o_proj to zero selected heads.

    Returns stats dict.
    """
    if prune_ratio <= 0.0:
        return {"enabled": False}

    hooked = 0
    total_heads = 0
    pruned_heads_total = 0

    for attn_name, o_proj, num_heads, head_dim in _find_attention_o_projs(student_model):
        total_heads += num_heads
        built = _build_head_mask_from_o_proj(o_proj, num_heads, head_dim, prune_ratio)
        if built is None:
            continue
        mask, pruned = built
        pruned_heads_total += len(pruned)

        # Register as a buffer on the projection module so it moves with device.
        # Store expanded mask lazily inside the hook.
        o_proj.register_buffer("_head_mask", mask, persistent=False)
        o_proj._head_dim = head_dim
        o_proj._num_heads = num_heads

        def _pre_hook(module, inputs):
            x = inputs[0]
            # x expected shape: [bs, seq, num_heads*head_dim]
            hm = module._head_mask
            # Cast + move to x's dtype/device
            hm = hm.to(device=x.device, dtype=x.dtype)
            hm = hm.repeat_interleave(module._head_dim)
            # broadcast over batch/seq
            return (x * hm.view(1, 1, -1),) + inputs[1:]

        o_proj.register_forward_pre_hook(_pre_hook)
        hooked += 1

    log_print(
        accelerator,
        f"[HEAD-PRUNE] hooked {hooked} attention o_proj modules | pruned_heads={pruned_heads_total}/{total_heads} (~{(pruned_heads_total/max(1,total_heads))*100:.2f}%)",
    )

    return {
        "enabled": True,
        "hooked_modules": hooked,
        "total_heads": total_heads,
        "pruned_heads": pruned_heads_total,
    }


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_model", type=str, required=True)
    ap.add_argument("--student_model", type=str, required=True)
    ap.add_argument("--train_jsonl", type=str, required=True)
    ap.add_argument("--eval_jsonl", type=str, required=True)

    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--max_steps", type=int, default=5000)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup_steps", type=int, default=100)

    ap.add_argument("--alpha_kd", type=float, default=0.5, help="KD mixing weight")
    ap.add_argument("--temperature", type=float, default=2.0, help="KD temperature")

    ap.add_argument("--head_prune_ratio", type=float, default=0.0, help="fraction of heads to mask per attention module")

    ap.add_argument("--output_dir", type=str, default="./outputs_headprune")
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()

    accelerator = Accelerator(gradient_accumulation_steps=args.grad_accum)
    set_seed(args.seed)

    log_print(accelerator, f"[CFG] teacher={args.teacher_model}")
    log_print(accelerator, f"[CFG] student={args.student_model}")
    log_print(accelerator, f"[CFG] head_prune_ratio={args.head_prune_ratio}")
    log_print(accelerator, f"[CFG] max_steps={args.max_steps} bs={args.batch_size} grad_accum={args.grad_accum} lr={args.lr}")

    # Tokenizer (use student tokenizer to match outputs)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load models on the correct local device early.
    # Important for any quantized/bnb loading; safe for bf16/fp16 too.
    local_cuda_idx = torch.cuda.current_device() if torch.cuda.is_available() else None
    device_map = {"": local_cuda_idx} if local_cuda_idx is not None else None

    student = AutoModelForCausalLM.from_pretrained(
        args.student_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map=device_map,
    )

    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map=device_map,
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Apply head pruning to the *student* only (masking)
    headprune_stats = apply_attention_head_pruning(student, args.head_prune_ratio, accelerator)

    # Data
    train_ds = load_jsonl(args.train_jsonl)
    eval_ds = load_jsonl(args.eval_jsonl)

    train_ds = train_ds.map(lambda ex: build_qa_features(ex, tokenizer, args.max_length), remove_columns=train_ds.column_names, num_proc=4)
    eval_ds = eval_ds.map(lambda ex: build_qa_features(ex, tokenizer, args.max_length), remove_columns=eval_ds.column_names, num_proc=2)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=make_collate(tokenizer))
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, collate_fn=make_collate(tokenizer))

    # Optim
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr)
    total_train_steps = args.max_steps
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=total_train_steps)

    student, teacher, optimizer, train_loader, eval_loader, scheduler = accelerator.prepare(
        student, teacher, optimizer, train_loader, eval_loader, scheduler
    )

    # Train
    student.train()
    running = 0.0
    for step, batch in enumerate(train_loader):
        if step >= args.max_steps:
            break

        with accelerator.accumulate(student):
            outputs = student(**batch)
            loss_ce = outputs.loss

            # KD term (token-level logits)
            with torch.no_grad():
                t_out = teacher(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                t_logits = t_out.logits

            s_logits = outputs.logits
            T = args.temperature
            kd_loss = F.kl_div(
                F.log_softmax(s_logits / T, dim=-1),
                F.softmax(t_logits / T, dim=-1),
                reduction="batchmean",
            ) * (T * T)

            loss = (1.0 - args.alpha_kd) * loss_ce + args.alpha_kd * kd_loss
            accelerator.backward(loss)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        running += loss.detach().float().item()
        if accelerator.is_main_process and step % 50 == 0:
            avg = running / max(1, (step + 1))
            print(f"step={step:05d} loss={loss.item():.4f} avg={avg:.4f}", flush=True)

    log_print(accelerator, "[DONE] Training loop finished.")

    # Save
    out_dir = Path(args.output_dir)
    if accelerator.is_main_process:
        out_dir.mkdir(parents=True, exist_ok=True)

    accelerator.wait_for_everyone()

    unwrapped = accelerator.unwrap_model(student)
    if accelerator.is_main_process:
        unwrapped.save_pretrained(out_dir, safe_serialization=True)
        tokenizer.save_pretrained(out_dir)
        with open(out_dir / "head_prune_stats.json", "w") as f:
            json.dump(headprune_stats, f, indent=2)
        print(f"[SAVE] wrote: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
