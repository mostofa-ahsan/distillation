# Data Schema

Both distillation modules read JSONL files from `data/input/`.

---

## Input Format

One JSON object per line with the following keys:

```json
{
  "question": "<ansible task instruction or prompt>",
  "answer":   "<reference YAML playbook>"
}
```

> **Note:** The DPO project uses `prompt`/`chosen`/`rejected` keys.
> These distillation scripts expect `question`/`answer`.
> If your files use the DPO schema, rename the keys before use:
>
> ```bash
> python -c "
> import json, sys
> for line in open('dpo_train.jsonl'):
>     r = json.loads(line)
>     print(json.dumps({'question': r['prompt'], 'answer': r['chosen']}))
> " > data/input/train.jsonl
> ```

---

## Recommended Files

| File | Used for | Rows |
|---|---|---|
| `train.jsonl` | Training (teacher-student KD) | ~25,000+ |
| `eval.jsonl` | Evaluation during training | ~2,000+ |

---

## Current Paperspace Paths

```
/home/paperspace/distributedDist/finetuneslm/finetuneslm/Srinivas_combined_train_slm.jsonl
/home/paperspace/distributedDist/finetuneslm/finetuneslm/consolidated_data/eval_data/eval_slm.jsonl
```

Copy or symlink these into `data/input/` before running scripts.
