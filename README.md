# distillation

**Knowledge distillation pipeline for compressing large Ansible-specialized LLMs into smaller, faster student models — combining teacher-student KL divergence training with optional attention head pruning and LoRA adapter pruning.**

---

## Modules

| Module | Method | Description |
|---|---|---|
| `head_prune_distillation/` | KD + attention head masking | Distill teacher → student while simultaneously masking low-importance attention heads in the student via o_proj hooks |
| `network_prune_distillation/` | KD + LoRA unstructured pruning | Distill teacher → student with Unsloth LoRA fine-tuning + magnitude-based LoRA weight pruning |

---

## Shared Data

```
data/
├── input/     ← place shared JSONL files here
└── output/    ← distilled models saved here
```

Both modules read from `data/input/`. See `documentation/data_schema.md` for format.

---

## Project Structure

```
distillation/
├── README.md
├── data/
│   ├── input/                         ← JSONL training & eval files
│   └── output/                        ← auto-populated by scripts
├── documentation/
│   ├── data_schema.md                 ← input data format
│   └── pipeline_overview.md           ← how the two approaches compare
├── head_prune_distillation/
│   ├── src/
│   │   └── distillation_headprune.py  ← KD + attention head pruning
│   └── documentation/
│       └── README.md
└── network_prune_distillation/
    ├── src/
    │   └── network_pruned_distillation_ddp_v6_teacher.py  ← KD + LoRA pruning
    └── documentation/
        └── README.md
```

---

## Quick Reference

### Head Prune Distillation (multi-GPU)
```bash
CUDA_VISIBLE_DEVICES=1,2,3,4,6,7 accelerate launch --num_processes=6 --multi_gpu \
  head_prune_distillation/src/distillation_headprune.py \
  --teacher_model ibm-granite/granite-4.0-h-small \
  --student_model ibm-granite/granite-4.0-h-tiny \
  --train_jsonl   data/input/train.jsonl \
  --eval_jsonl    data/input/eval.jsonl \
  --head_prune_ratio 0.30 \
  --max_steps 5000 \
  --output_dir data/output/headprune_run01
```

### Network Prune Distillation (multi-GPU)
```bash
CUDA_VISIBLE_DEVICES=1,6,7 accelerate launch --num_processes=3 --multi_gpu \
  network_prune_distillation/src/network_pruned_distillation_ddp_v6_teacher.py \
  --teacher_model ibm-granite/granite-4.0-h-small \
  --student_model ibm-granite/granite-4.0-h-tiny \
  --train_jsonl   data/input/train.jsonl \
  --eval_jsonl    data/input/eval.jsonl \
  --use_lora --enable_pruning \
  --prune_ratio 0.30 --alpha_kd 0.3 \
  --max_steps 5000 \
  --output_dir data/output/networkprune_run01
```
