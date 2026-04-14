# Network Prune Distillation

## Overview

Combines **Unsloth LoRA fine-tuning**, optional **teacher-student knowledge distillation**,
and **unstructured magnitude pruning** of LoRA adapter weights — all in a single DDP-safe
training loop using Accelerate.

The teacher is optional. Without `--teacher_model` it runs as a standard LoRA fine-tune.
With a teacher, it adds a KL divergence loss on answer-token positions, steering the student
toward the teacher's output distribution.

Pruning zeroes the lowest-magnitude LoRA adapter weights (`lora_A` / `lora_B` parameters)
after `accelerator.prepare()` — DDP-safe because pruning is deterministic and applied
identically on each rank.

---

## Script

`src/network_pruned_distillation_ddp_v6_teacher.py`

---

## Run Commands

### Multi-GPU with teacher + LoRA + pruning (recommended)
```bash
CUDA_VISIBLE_DEVICES=1,6,7 accelerate launch \
  --num_processes=3 --multi_gpu \
  src/network_pruned_distillation_ddp_v6_teacher.py \
  --teacher_model ibm-granite/granite-4.0-h-small \
  --student_model ibm-granite/granite-4.0-h-tiny \
  --train_jsonl   ../../data/input/train.jsonl \
  --eval_jsonl    ../../data/input/eval.jsonl \
  --use_lora \
  --enable_pruning \
  --prune_ratio 0.30 \
  --alpha_kd 0.3 \
  --kd_temperature 1.0 \
  --batch_size 1 \
  --grad_accum 32 \
  --max_length 2048 \
  --lr 2e-5 \
  --max_steps 5000 \
  --output_dir ../../data/output/networkprune_run01
```

### LoRA fine-tune only (no teacher, no pruning)
```bash
CUDA_VISIBLE_DEVICES=1,6,7 accelerate launch \
  --num_processes=3 --multi_gpu \
  src/network_pruned_distillation_ddp_v6_teacher.py \
  --student_model ibm-granite/granite-4.0-h-tiny \
  --train_jsonl   ../../data/input/train.jsonl \
  --eval_jsonl    ../../data/input/eval.jsonl \
  --use_lora \
  --batch_size 1 --grad_accum 32 \
  --max_steps 5000 \
  --output_dir ../../data/output/lora_only_run01
```

---

## Arguments Reference

| Argument | Default | Description |
|---|---|---|
| `--teacher_model` | `None` | Optional frozen teacher HF model id |
| `--student_model` | `ibm-granite/granite-4.0-h-tiny` | Student model to train |
| `--train_jsonl` | required | Training JSONL (question/answer) |
| `--eval_jsonl` | required | Eval JSONL |
| `--use_lora` | off | Enable LoRA adapters (r=16) |
| `--enable_pruning` | off | Enable LoRA weight magnitude pruning |
| `--prune_ratio` | `0.58` | Fraction of LoRA weights to zero |
| `--alpha_kd` | `0.3` | KD loss weight — `loss = (1-alpha)*CE + alpha*KD` |
| `--kd_temperature` | `1.0` | KD softmax temperature |
| `--lr` | `2e-5` | Learning rate |
| `--max_steps` | `5000` | Total training steps |
| `--batch_size` | `1` | Per-device batch size |
| `--grad_accum` | `32` | Gradient accumulation steps |
| `--max_length` | `2048` | Max sequence length |
| `--warmup_steps` | `100` | LR warmup steps |
| `--output_dir` | `./outputs_ddp` | Where to save the trained adapter |
| `--seed` | `42` | Random seed |

---

## How LoRA Pruning Works

After `accelerator.prepare()`, if `--enable_pruning` and `--use_lora` are both set:

1. Collect all parameters whose names contain `lora_` with `requires_grad=True`
2. Concatenate all their absolute values into a flat tensor
3. Find the threshold at the `prune_ratio × total_weights` percentile (kth smallest)
4. Zero out all weights at or below the threshold — across all LoRA modules simultaneously
5. Applied on each DDP rank identically (deterministic by seed)

This is **unstructured magnitude pruning** — individual scalar weights are zeroed,
not entire rows/columns or heads.

---

## Key DDP Fix

The original v5 used `device_map="auto"` which breaks with 4-bit quantization in DDP.
v6 fixes this by explicitly placing both student and teacher on the local rank's GPU:

```python
device_map = {"": torch.cuda.current_device()}
```

This ensures no cross-device tensor operations across ranks.

---

## Outputs

```
data/output/networkprune_run01/
└── final/
    ├── adapter_config.json       ← LoRA adapter config
    ├── adapter_model.safetensors ← pruned LoRA weights
    └── tokenizer files
```
