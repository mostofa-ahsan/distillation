# Head Prune Distillation

## Overview

Combines **knowledge distillation** (teacher → student KL loss) with **soft attention head
pruning** via forward hooks on the student's output projections (`o_proj`).

The least important heads — ranked by L2 norm of o_proj weight columns — are zeroed out
during the distillation training run. No architecture change; pruning is applied as a
forward pre-hook that broadcasts a binary head mask over the input to o_proj.

---

## Script

`src/distillation_headprune.py`

---

## Run Commands

### Multi-GPU (recommended — 6 GPUs, avoids 0 and 5)
```bash
CUDA_VISIBLE_DEVICES=1,2,3,4,6,7 accelerate launch \
  --num_processes=6 --multi_gpu \
  src/distillation_headprune.py \
  --teacher_model ibm-granite/granite-4.0-h-small \
  --student_model ibm-granite/granite-4.0-h-tiny \
  --train_jsonl   ../../data/input/train.jsonl \
  --eval_jsonl    ../../data/input/eval.jsonl \
  --head_prune_ratio 0.30 \
  --batch_size 1 \
  --grad_accum 32 \
  --max_length 2048 \
  --lr 2e-5 \
  --max_steps 5000 \
  --output_dir ../../data/output/headprune_run01
```

### Single GPU (quick test / debug)
```bash
CUDA_VISIBLE_DEVICES=1 python src/distillation_headprune.py \
  --teacher_model ibm-granite/granite-4.0-h-small \
  --student_model ibm-granite/granite-4.0-h-tiny \
  --train_jsonl   ../../data/input/train.jsonl \
  --eval_jsonl    ../../data/input/eval.jsonl \
  --head_prune_ratio 0.30 \
  --batch_size 1 \
  --grad_accum 32 \
  --max_steps 200
```

---

## Arguments Reference

| Argument | Default | Description |
|---|---|---|
| `--teacher_model` | required | HuggingFace teacher model id or path |
| `--student_model` | required | HuggingFace student model id or path |
| `--train_jsonl` | required | Training JSONL (question/answer) |
| `--eval_jsonl` | required | Eval JSONL |
| `--head_prune_ratio` | `0.0` | Fraction of attention heads to mask (0.0 = no pruning) |
| `--alpha_kd` | `0.5` | KD loss weight — `loss = (1-alpha)*CE + alpha*KD` |
| `--temperature` | `2.0` | KD softmax temperature |
| `--lr` | `2e-5` | Learning rate |
| `--max_steps` | `5000` | Training steps |
| `--batch_size` | `1` | Per-device batch size |
| `--grad_accum` | `32` | Gradient accumulation steps |
| `--max_length` | `2048` | Max sequence length |
| `--output_dir` | `./outputs_headprune` | Where to save student model |
| `--seed` | `42` | Random seed |

---

## How Pruning Works

1. For each attention module in the student, find `o_proj` (or `out_proj` / `output_proj`)
2. Compute L2 norm of each head's column slice in the weight matrix
3. Rank heads by norm — lowest norm = least important
4. Register a `forward_pre_hook` that multiplies the input tensor by a binary mask (zeroes pruned heads)
5. The mask lives as a buffer on the module — moves with device automatically

This is **soft pruning** — the head weights remain in the model but their contribution is zeroed at runtime. The model shape is unchanged.

---

## Outputs

```
data/output/headprune_run01/
├── config.json
├── model.safetensors        ← distilled + head-pruned student
├── tokenizer files
└── head_prune_stats.json    ← hooked modules, total/pruned head counts
```
