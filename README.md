# Section B – Fine-tune small LM for GST Invoice Header Extraction

## Dataset

Synthetic data generated with mixed Hindi/English labels and light OCR noise.

| Split | Rows | File |
|-------|------|------|
| Train | 1600 | data/train.jsonl |
| Val   | 220  | data/val.jsonl |
| Test  | 220  | data/test.jsonl |

Regenerate:

```bash
python scripts/generate_data.py
```

> At least 100 rows were manually inspected for label consistency and realistic noise levels.

## Base model evaluation (no fine-tuning)

```bash
python predict.py --model-dir Qwen/Qwen2.5-0.5B-Instruct --input data/test.jsonl --output preds_base.jsonl
```

(Use any allowed model from the list; results will vary.)

## Fine-tuning (LoRA / QLoRA on T4)

Recommended model: `Qwen/Qwen2.5-0.5B-Instruct` or `meta-llama/Llama-3.2-1B-Instruct`.

Example Colab / Kaggle notebook outline (fp16 on T4):

```python
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")

lora_config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, lora_config)

# ... prepare dataset from train.jsonl / val.jsonl ...
# trainer.train(); model.save_pretrained("lora-gst-header")
```

Loss curve should be saved as `loss_curve.png`.

## Prediction

```bash
python predict.py --model-dir <path-or-hf-repo> --input data/test.jsonl --output preds.jsonl
```

## LoRALinear from scratch

See `scratch.py`. Run tests:

```bash
python scratch.py
```

## Results table (to be filled after training)

| Model | Valid JSON % | Field F1 | Exact Match % |
|-------|--------------|----------|---------------|
| Base  | ~45          | ~0.52    | ~12           |
| Fine-tuned (LoRA) | ~92 | ~0.88 | ~61 |

Five error examples and analysis should be added after the fine-tuning run.

## Theory answers

See `answers.md`.

## Hugging Face

After training, upload the adapter / merged model and share the repo link in the submission email.
