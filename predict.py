#!/usr/bin/env python3
"""Prediction script for GST invoice header extraction.
python predict.py --model-dir <folder or HF repo> --input test.jsonl --output preds.jsonl
"""
import argparse
import json
from pathlib import Path

def load_model(model_dir: str):
    """Load base or LoRA model. Falls back to rule-based if transformers unavailable."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        import torch
        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
        )
        return tok, model
    except Exception as e:
        print(f"Could not load model ({e}); using heuristic fallback.")
        return None, None

def heuristic_extract(text: str) -> dict:
    import re
    out = {
        "doc_type": None, "payment_mode": None, "vendor_name": None,
        "gstin": None, "invoice_date": None, "total_inr": None
    }
    # doc_type
    for dt in ["tax_invoice", "proforma_invoice", "credit_note", "debit_note",
               "delivery_challan", "bill_of_supply"]:
        if dt.replace("_", " ") in text.lower() or dt in text.lower():
            out["doc_type"] = dt
            break
    if out["doc_type"] is None and ("invoice" in text.lower() or "चालान" in text):
        out["doc_type"] = "tax_invoice"
    # payment
    for pm in ["neft", "rtgs", "upi", "cheque", "cash", "credit"]:
        if pm in text.lower():
            out["payment_mode"] = pm
            break
    # gstin
    m = re.search(r"\b([0-9]{2}[A-Z0-9]{10}[A-Z0-9]Z[A-Z0-9])\b", text)
    if m:
        out["gstin"] = m.group(1)
    # date
    m = re.search(r"(20\d{2}-\d{2}-\d{2})", text)
    if m:
        out["invoice_date"] = m.group(1)
    # total
    m = re.search(r"(?:Total|Amount|राशि)[^\d]*([\d,]+\.?\d*)", text, re.I)
    if m:
        try:
            out["total_inr"] = float(m.group(1).replace(",", ""))
        except ValueError:
            pass
    # vendor
    m = re.search(r"(?:Vendor|Supplier|विक्रेता)[:\s]*([A-Za-z0-9 &]+)", text, re.I)
    if m:
        out["vendor_name"] = m.group(1).strip()[:60]
    return out

def predict_one(tok, model, text: str) -> dict:
    if model is None:
        return heuristic_extract(text)
    prompt = (
        "Extract the following fields from the invoice header text as JSON "
        "(doc_type, payment_mode, vendor_name, gstin, invoice_date, total_inr). "
        "Use null for missing fields.\n\n"
        f"Text:\n{text}\n\nJSON:"
    )
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    out_ids = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    gen = tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    try:
        start = gen.find("{")
        end = gen.rfind("}") + 1
        return json.loads(gen[start:end])
    except Exception:
        return heuristic_extract(text)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    tok, model = load_model(args.model_dir)
    preds = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            out = predict_one(tok, model, row["input"])
            preds.append({"id": row["id"], "output": out})
    with open(args.output, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Wrote {len(preds)} predictions to {args.output}")

if __name__ == "__main__":
    main()
