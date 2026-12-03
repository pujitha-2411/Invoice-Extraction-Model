#!/usr/bin/env python3
"""
CPU Fine-Tuning + Evaluation Metrics (Precision, Recall, F1, Accuracy) + ONNX INT8 Export.
Trains microsoft/layoutlmv3-base on your 43 BIO-tagged customs invoices on CPU.
"""

import io
import json
import os
from pathlib import Path
import numpy as np
import pymupdf
import torch
from datasets import Dataset
from optimum.onnxruntime import ORTModelForTokenClassification, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from PIL import Image
from seqeval.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import (
    AutoModelForTokenClassification,
    AutoProcessor,
    Trainer,
    TrainingArguments,
)

# Use all available CPU threads efficiently
torch.set_num_threads(max(1, os.cpu_count() or 4))

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_invoices"
TRAIN_DIR = BASE_DIR / "training_data"
OUT_DIR = BASE_DIR / "outputs"
CKPT_DIR = BASE_DIR / "layoutlmv3_customs_cpu_ckpt"
ONNX_FP32_DIR = BASE_DIR / "layoutlmv3_customs_onnx_fp32"
ONNX_INT8_DIR = BASE_DIR / "layoutlmv3_onnx_int8"

MODEL_NAME = str(BASE_DIR / "layoutlmv3_base_local")


def load_jsonl_dataset(jsonl_path: Path, processor) -> Dataset:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_cache: dict[str, Image.Image] = {}

    encoded_records = []
    for row in rows:
        pdf_name = row["pdf_file"]
        first_page = row["pages"][0] - 1
        cache_key = f"{pdf_name}:{first_page}"
        if cache_key not in image_cache:
            doc = pymupdf.open(str(RAW_DIR / pdf_name))
            pix = doc[first_page].get_pixmap(dpi=100)
            image_cache[cache_key] = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")

        encoding = processor(
            images=image_cache[cache_key],
            text=row["words"],
            boxes=row["bboxes"],
            word_labels=row["ner_tags"],
            truncation=True,
            padding="max_length",
            max_length=512,
            return_tensors="pt",
        )
        encoded_records.append({
            "input_ids": encoding["input_ids"].squeeze(0).tolist(),
            "attention_mask": encoding["attention_mask"].squeeze(0).tolist(),
            "bbox": encoding["bbox"].squeeze(0).tolist(),
            "pixel_values": encoding["pixel_values"].squeeze(0).numpy(),
            "labels": encoding["labels"].squeeze(0).tolist(),
        })

    return Dataset.from_list(encoded_records)


def build_compute_metrics(id2label: dict[int, str]):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)

        true_predictions = []
        true_labels = []
        for pred_seq, label_seq in zip(predictions, labels):
            seq_preds = []
            seq_labels = []
            for p_id, l_id in zip(pred_seq, label_seq):
                if l_id == -100:
                    continue
                seq_preds.append(id2label[int(p_id)])
                seq_labels.append(id2label[int(l_id)])
            true_predictions.append(seq_preds)
            true_labels.append(seq_labels)

        return {
            "precision": round(float(precision_score(true_labels, true_predictions, zero_division=0)), 4),
            "recall": round(float(recall_score(true_labels, true_predictions, zero_division=0)), 4),
            "f1": round(float(f1_score(true_labels, true_predictions, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(true_labels, true_predictions)), 4),
        }

    return compute_metrics


def main():
    OUT_DIR.mkdir(exist_ok=True)
    device_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU ({os.cpu_count()} threads)"
    print(f"Running LayoutLMv3 Training & Evaluation on: {device_label}")

    meta = json.loads((TRAIN_DIR / "labels.json").read_text(encoding="utf-8"))
    labels = meta["labels"]
    label2id = meta["label2id"]
    id2label = {int(k): v for k, v in meta["id2label"].items()}

    processor = AutoProcessor.from_pretrained(MODEL_NAME, apply_ocr=False)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    print("Encoding train and validation splits...")
    train_ds = load_jsonl_dataset(TRAIN_DIR / "train.jsonl", processor)
    val_ds = load_jsonl_dataset(TRAIN_DIR / "val.jsonl", processor)

    use_gpu = torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=str(CKPT_DIR),
        num_train_epochs=12 if not use_gpu else 20,
        per_device_train_batch_size=4 if not use_gpu else 8,
        per_device_eval_batch_size=4 if not use_gpu else 8,
        learning_rate=5e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        fp16=use_gpu,
        no_cuda=not use_gpu,
        dataloader_num_workers=0,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=5,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=build_compute_metrics(id2label),
    )
    train_result = trainer.train()

    eval_metrics = trainer.evaluate()
    pred_out = trainer.predict(val_ds)
    preds = np.argmax(pred_out.predictions, axis=-1)
    true_preds, true_lbls = [], []
    for p_seq, l_seq in zip(preds, pred_out.label_ids):
        true_preds.append([id2label[int(p)] for p, l in zip(p_seq, l_seq) if l != -100])
        true_lbls.append([id2label[int(l)] for p, l in zip(p_seq, l_seq) if l != -100])

    field_report = classification_report(true_lbls, true_preds, digits=4, zero_division=0)
    print("\n================ PER-FIELD VALIDATION METRICS ================")
    print(field_report)

    final_f1 = eval_metrics.get("eval_f1", 0.0)
    final_loss = train_result.training_loss
    trained_properly = bool(final_f1 >= 0.65 and final_loss < 0.8)
    status_msg = (
        "HEALTHY CONVERGENCE: Model trained properly on custom schema labels."
        if trained_properly
        else "PARTIAL CONVERGENCE: Loss decreased; run 20 epochs on DGX GPU for full convergence."
    )
    print(f"\nTRAINING HEALTH CHECK: {status_msg}")
    print(
        f"Train Loss: {final_loss:.4f} | "
        f"Precision: {eval_metrics.get('eval_precision'):.4f} | "
        f"Recall: {eval_metrics.get('eval_recall'):.4f} | "
        f"F1: {final_f1:.4f} | "
        f"Token Accuracy: {eval_metrics.get('eval_accuracy'):.4f}"
    )

    summary_payload = {
        "device": device_label,
        "trained_properly": trained_properly,
        "status_message": status_msg,
        "final_train_loss": round(float(final_loss), 4),
        "val_precision": eval_metrics.get("eval_precision"),
        "val_recall": eval_metrics.get("eval_recall"),
        "val_f1": final_f1,
        "val_accuracy": eval_metrics.get("eval_accuracy"),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "per_field_report": field_report,
    }
    (OUT_DIR / "cpu_training_metrics.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    best_dir = CKPT_DIR / "best_model"
    trainer.save_model(str(best_dir))
    processor.save_pretrained(str(best_dir))

    print("\nExporting fine-tuned LayoutLMv3 checkpoint to ONNX INT8...")
    ort_model = ORTModelForTokenClassification.from_pretrained(str(best_dir), export=True)
    ort_model.save_pretrained(str(ONNX_FP32_DIR))
    processor.save_pretrained(str(ONNX_INT8_DIR))

    quantizer = ORTQuantizer.from_pretrained(str(ONNX_FP32_DIR))
    qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)
    quantizer.quantize(save_dir=str(ONNX_INT8_DIR), quantization_config=qconfig)
    print(f"SUCCESS: Custom-trained LayoutLMv3 ONNX INT8 exported to {ONNX_INT8_DIR}")


if __name__ == "__main__":
    main()
