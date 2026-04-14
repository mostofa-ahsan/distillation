#!/usr/bin/env python3
"""
network_pruned_distillation_ddp_v6_teacher.py

DDP-safe Unsloth LoRA fine-tune + optional adapter pruning + optional teacher-student distillation.

Key fixes vs ddp_v5:
- Adds --teacher_model (optional). If provided, we compute a KL distillation loss on the same tokens as CE loss.
- Adds --prune_ratio (alias of --prune_target) so you can specify pruning %.
- Uses DDP-safe device_map={'': torch.cuda.current_device()} for both student and teacher to avoid 4-bit/8-bit device mismatch errors.
- Only calls accelerator.wait_for_everyone() when accelerator.num_processes > 1 to avoid "process group not initialized" on single GPU runs.
"""

import os
import json
import math
import argparse
import random
from dataclasses import dataclass
from typing import Dict, Any, List, Optional

# IMPORTANT: Unsloth must be imported before transformers
import unsloth  # noqa: F401
from unsloth import FastLanguageModel

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from accelerate import Accelerator
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from peft import PeftModel


# -------------------------
# Utils
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log0(accelerator: Accelerator, msg: str):
    if accelerator.is_main_process:
        print(msg, flush=True)


def pick_text_fields(example: Dict[str, Any]) -> str:
    """
    For your JSONL: {question, answer}. We train on "question + answer" but mask the question tokens in labels.
    """
    q = example.get("question", "")
    a = example.get("answer", "")
    if q is None: q = ""
    if a is None: a = ""
    return str(q), str(a)


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor


def build_qa_batch(tokenizer, examples: List[Dict[str, Any]], max_length: int) -> Batch:
    """
    Builds a batch where:
      - input is: <BOS> question + "\n\n" + answer
      - labels are -100 for question part, and actual token ids for answer part.
    """
    questions, answers = [], []
    for ex in examples:
        q, a = pick_text_fields(ex)
        questions.append(q)
        answers.append(a)

    # We build each sample separately to get exact boundary for masking.
    input_ids_list, attn_list, labels_list = [], [], []

    for q, a in zip(questions, answers):
        prompt = q.strip()
        completion = a.strip()
        full = prompt + "\n\n" + completion

        enc_full = tokenizer(
            full,
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        )
        # Find boundary: token count of prompt + "\n\n"
        enc_prompt = tokenizer(
            prompt + "\n\n",
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        )

        input_ids = enc_full["input_ids"]
        attn = enc_full["attention_mask"]

        labels = input_ids.copy()
        prompt_len = len(enc_prompt["input_ids"])
        # Mask prompt (including the separator) out of labels
        for i in range(min(prompt_len, len(labels))):
            labels[i] = -100

        input_ids_list.append(torch.tensor(input_ids, dtype=torch.long))
        attn_list.append(torch.tensor(attn, dtype=torch.long))
        labels_list.append(torch.tensor(labels, dtype=torch.long))

    # Pad to max in batch
    input_ids_padded = torch.nn.utils.rnn.pad_sequence(
        input_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id
    )
    attn_padded = torch.nn.utils.rnn.pad_sequence(
        attn_list, batch_first=True, padding_value=0
    )
    labels_padded = torch.nn.utils.rnn.pad_sequence(
        labels_list, batch_first=True, padding_value=-100
    )

    return Batch(input_ids=input_ids_padded, attention_mask=attn_padded, labels=labels_padded)


# -------------------------
# Pruning
# -------------------------
def prune_lora_adapters_inplace(model: torch.nn.Module, prune_ratio: float, accelerator: Accelerator) -> Dict[str, Any]:
    """
    Simple unstructured magnitude pruning on LoRA adapter weights.
    We prune only parameters that look like LoRA weights (contain 'lora_' in name).
    """
    prune_ratio = float(prune_ratio)
    prune_ratio = max(0.0, min(1.0, prune_ratio))

    # Collect absolute weights
    lora_params = []
    names = []
    for n, p in model.named_parameters():
        if ("lora_" in n) and p.requires_grad and p.data.is_floating_point():
            lora_params.append(p)
            names.append(n)

    if len(lora_params) == 0:
        log0(accelerator, "[PRUNE] No LoRA params found to prune.")
        return {"pruned": 0, "total": 0, "ratio": prune_ratio}

    with torch.no_grad():
        flat = torch.cat([p.data.abs().flatten() for p in lora_params])
        k = int(flat.numel() * prune_ratio)
        if k <= 0:
            log0(accelerator, f"[PRUNE] prune_ratio={prune_ratio:.2f} => nothing pruned.")
            return {"pruned": 0, "total": int(flat.numel()), "ratio": prune_ratio}

        # threshold = kth smallest magnitude among all lora weights
        thresh = torch.kthvalue(flat, k).values.item()

        pruned = 0
        total = 0
        for p in lora_params:
            mask = p.data.abs() <= thresh
            pruned += int(mask.sum().item())
            total += int(mask.numel())
            p.data[mask] = 0

    log0(accelerator, f"[PRUNE] zeroed {pruned}/{total} adapter weights (~{(100*pruned/total):.2f}%) using target={prune_ratio:.2f}")
    return {"pruned": pruned, "total": total, "ratio": prune_ratio, "threshold": thresh}


# -------------------------
# Distillation loss
# -------------------------
def kd_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    KL(student || teacher) on positions where labels != -100 (i.e., answer tokens only).
    Both logits: [B, T, V]
    """
    T = float(temperature)
    # Mask positions
    mask = (labels != -100)
    if mask.sum() == 0:
        # no supervised positions
        return student_logits.new_tensor(0.0)

    # select masked tokens
    s = student_logits[mask] / T
    t = teacher_logits[mask] / T

    # KLDivLoss expects log-probs for input and probs for target
    s_logp = F.log_softmax(s, dim=-1)
    t_p = F.softmax(t, dim=-1)

    kl = F.kl_div(s_logp, t_p, reduction="batchmean")
    return kl * (T * T)


# -------------------------
# Main
# -------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_model", type=str, default=None, help="Optional teacher HF model id (e.g., ibm-granite/granite-4.0-h-small)")
    ap.add_argument("--student_model", type=str, default="ibm-granite/granite-4.0-h-tiny")
    ap.add_argument("--train_jsonl", type=str, required=True)
    ap.add_argument("--eval_jsonl", type=str, required=True)

    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=32)

    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--max_steps", type=int, default=5000)

    ap.add_argument("--use_lora", action="store_true")
    ap.add_argument("--enable_pruning", action="store_true")

    # Backwards compat: ddp_v5 used --prune_target
    ap.add_argument("--prune_target", type=float, default=0.58, help="Fraction of LoRA weights to prune (0..1).")
    ap.add_argument("--prune_ratio", type=float, default=None, help="Alias for --prune_target.")

    ap.add_argument("--alpha_kd", type=float, default=0.3, help="Weight of KD loss. Total loss = (1-alpha)*CE + alpha*KD.")
    ap.add_argument("--kd_temperature", type=float, default=1.0)

    ap.add_argument("--output_dir", type=str, default="./outputs_ddp")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main():
    args = parse_args()
    if args.prune_ratio is not None:
        args.prune_target = args.prune_ratio

    accelerator = Accelerator(gradient_accumulation_steps=args.grad_accum)
    set_seed(args.seed)

    log0(accelerator, f"[ENV] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','')}")
    log0(accelerator, f"[CFG] teacher={args.teacher_model} student={args.student_model} prune_target={args.prune_target} max_length={args.max_length} bs={args.batch_size} grad_accum={args.grad_accum} steps={args.max_steps}")

    # 1) Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.student_model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2) Student model (DDP-safe)
    log0(accelerator, "[MODEL] Loading student with Unsloth (DDP-safe device_map)...")
    student, _ = FastLanguageModel.from_pretrained(
        model_name=args.student_model,
        max_seq_length=args.max_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        device_map={"": torch.cuda.current_device()},
    )

    # LoRA
    if args.use_lora:
        log0(accelerator, "[LoRA] Enabling LoRA...")
        student = FastLanguageModel.get_peft_model(
            student,
            r=16,
            target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=args.seed,
            max_seq_length=args.max_length,
        )

    student.train()

    # 3) Optional teacher model
    teacher = None
    if args.teacher_model:
        log0(accelerator, f"[MODEL] Loading teacher (frozen) {args.teacher_model} ...")
        # Important: place teacher on the same local GPU for each rank to avoid cross-device issues.
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_model,
            torch_dtype=torch.bfloat16,
            device_map={"": torch.cuda.current_device()},
        )
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    # 4) Data
    log0(accelerator, "[DATA] Loading train JSONL...")
    train_rows = load_jsonl(args.train_jsonl)

    # Simple shuffle
    random.shuffle(train_rows)

    def collate(examples):
        b = build_qa_batch(tokenizer, examples, max_length=args.max_length)
        return {
            "input_ids": b.input_ids,
            "attention_mask": b.attention_mask,
            "labels": b.labels,
        }

    train_loader = DataLoader(
        train_rows,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate,
    )

    # 5) Optim/sched
    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr)
    # steps per epoch unknown; just schedule by max_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=args.max_steps,
    )

    # 6) Prepare with accelerate
    if teacher is not None:
        student, teacher, optimizer, train_loader, scheduler = accelerator.prepare(student, teacher, optimizer, train_loader, scheduler)
    else:
        student, optimizer, train_loader, scheduler = accelerator.prepare(student, optimizer, train_loader, scheduler)

    # 7) Prune LoRA (after prepare is okay since we're pruning adapter weights; do it on each rank deterministically)
    if args.enable_pruning and args.use_lora:
        prune_lora_adapters_inplace(student, prune_ratio=args.prune_target, accelerator=accelerator)

    # 8) Train loop
    log0(accelerator, f"[RUN] Training for max_steps={args.max_steps} ...")
    student.train()

    running = 0.0
    step = 0
    train_iter = iter(train_loader)

    while step < args.max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        with accelerator.accumulate(student):
            # mixed precision handled by accelerate; ensure logits are computed in bf16 where possible
            out_s = student(**batch)
            ce_loss = out_s.loss

            if teacher is not None and args.alpha_kd > 0:
                with torch.no_grad():
                    out_t = teacher(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                    )
                kd_loss = kd_kl_loss(out_s.logits, out_t.logits, batch["labels"], temperature=args.kd_temperature)
                loss = (1.0 - args.alpha_kd) * ce_loss + args.alpha_kd * kd_loss
            else:
                loss = ce_loss

            accelerator.backward(loss)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if accelerator.is_main_process and (step % 10 == 0):
            running = 0.98 * running + 0.02 * loss.detach().float().item() if step > 0 else loss.detach().float().item()
            print(f"step={step:05d} loss={loss.detach().float().item():.4f} avg={running:.4f}", flush=True)

        step += 1

    log0(accelerator, "[DONE] Training loop finished.")

    # 9) Save adapter / tokenizer
    if accelerator.is_main_process:
        out_final = os.path.join(args.output_dir, "final")
        os.makedirs(out_final, exist_ok=True)

        # If PEFT, save adapter; else save full
        try:
            unwrapped = accelerator.unwrap_model(student)
            if hasattr(unwrapped, "save_pretrained"):
                unwrapped.save_pretrained(out_final)
            else:
                # fallback
                torch.save(unwrapped.state_dict(), os.path.join(out_final, "pytorch_model.bin"))
        except Exception as e:
            print(f"[WARN] save_pretrained failed: {e}")

        tokenizer.save_pretrained(out_final)
        print(f"[SAVE] wrote final: {out_final}", flush=True)

    # Only barrier when distributed
    if accelerator.num_processes > 1:
        accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
