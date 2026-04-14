# Pipeline Overview — Distillation Approaches

## How Both Methods Fit in the Broader LLM Pipeline

```
Large Base Model (e.g. gpt-oss-20b or granite-small)
        │
        ▼
[DPO Fine-tuning]             ← ansible_dpo_project/
        │
        ▼
DPO-tuned adapter
        │
        ▼
[Attention Head Pruning]      ← pruning/attention_head_pruning/
        │
        ▼
Pruned model
        │
        ├──────────────────────────────────────────────────────────────┐
        ▼                                                              ▼
[Head Prune Distillation]                              [Network Prune Distillation]
 distillation_headprune.py                   network_pruned_distillation_ddp_v6_teacher.py
        │                                                              │
        ▼                                                              ▼
Small student model                                    Small LoRA-tuned student model
(attention heads masked)                               (LoRA weights magnitude-pruned)
```

---

## Side-by-Side Comparison

| Dimension | Head Prune Distillation | Network Prune Distillation |
|---|---|---|
| **Script** | `distillation_headprune.py` | `network_pruned_distillation_ddp_v6_teacher.py` |
| **Pruning type** | Structural — attention heads | Unstructured — LoRA adapter weights |
| **What gets zeroed** | Head slices in o_proj via forward hooks | LoRA `lora_A` / `lora_B` weight magnitudes |
| **Model shape changes** | No (soft masking) | No (weights zeroed, not removed) |
| **LoRA required** | No | Yes (`--use_lora`) |
| **Teacher required** | Yes (always) | Optional (`--teacher_model`) |
| **KD loss** | KL divergence on full logits | KL divergence on answer-token positions only |
| **Multi-GPU** | Accelerate multi-process | Accelerate DDP (Unsloth DDP-safe) |
| **Best for** | Compressing attention computation | Compressing fine-tuned adapter capacity |

---

## Loss Functions

### Head Prune Distillation
```
loss = (1 - alpha_kd) × CE_loss  +  alpha_kd × KL(student || teacher) × T²
```
KL computed over full sequence logits.

### Network Prune Distillation
```
loss = (1 - alpha_kd) × CE_loss  +  alpha_kd × KL(student || teacher) × T²
```
KL computed **only on answer token positions** (labels != -100) — more targeted.

---

## Choosing Between Them

Use **Head Prune Distillation** when:
- You want to reduce attention head computation
- You don't need LoRA (fine-tuning directly)
- You have a frozen large teacher and a smaller student architecture

Use **Network Prune Distillation** when:
- You are fine-tuning with LoRA adapters
- You want to prune the adapter capacity after training
- You need strict DDP compatibility (Unsloth device_map fix included)
- Teacher is optional — can run as pure LoRA fine-tune without KD
