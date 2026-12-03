#!/usr/bin/env python3
"""
DGX GPU Fine-Tuning + ONNX Export Script for LayoutLMv3 Customs Extractor.
Run on NVIDIA DGX once access is granted:
    python train_layoutlmv3_dgx.py
"""

import io
import json
from pathlib import Path
import pymupdf
import torch
from datasets import Dataset
from optimum.onnxruntime import ORTModelForTokenClassification, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from PIL import Image
from transformers import (
    AutoModelForTokenClassification,
    AutoProcessor,
    Trainer,
    TrainingArguments,
)

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_invoices"
TRAIN_DIR = BASE_DIR / "training_data"
CKPT_DIR = BASE_DIR / "layoutlmv3_customs_dgx_ckpt"
ONNX_FP32_DIR = BASE_DIR / "layoutlmv3_customs_onnx_fp32"
ONNX_INT8_DIR = BASE_DIR / "layoutlmv3_onnx_int8"

MODEL_NAME = "microsoft/layoutlmv3-base"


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



class WeightedEntityTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        num_classes = logits.shape[-1]
        weights = torch.ones(num_classes, device=logits.device, dtype=logits.dtype)
        weights[1:] = 15.0
        loss_fct = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=-100)
        loss = loss_fct(logits.view(-1, num_classes), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def main():
    assert torch.cuda.is_available(), "CUDA GPU not detected — run this script on the NVIDIA DGX node."
    print(f"Using DGX GPU: {torch.cuda.get_device_name(0)}")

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
    )

    train_ds = load_jsonl_dataset(TRAIN_DIR / "train.jsonl", processor)
    val_ds = load_jsonl_dataset(TRAIN_DIR / "val.jsonl", processor)

    args = TrainingArguments(
        output_dir=str(CKPT_DIR),
        num_train_epochs=15,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=1e-4,
        weight_decay=0.01,
        warmup_ratio=0.1,
        fp16=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=10,
        report_to="none",
    )

    trainer = WeightedEntityTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )
    trainer.train()

    best_dir = CKPT_DIR / "best_model"
    trainer.save_model(str(best_dir))
    processor.save_pretrained(str(best_dir))

    print("Exporting fine-tuned DGX LayoutLMv3 checkpoint to ONNX INT8...")
    ort_model = ORTModelForTokenClassification.from_pretrained(str(best_dir), export=True)
    ort_model.save_pretrained(str(ONNX_FP32_DIR))
    processor.save_pretrained(str(ONNX_INT8_DIR))

    quantizer = ORTQuantizer.from_pretrained(str(ONNX_FP32_DIR))
    qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)
    quantizer.quantize(save_dir=str(ONNX_INT8_DIR), quantization_config=qconfig)
    print(f"SUCCESS: Custom-trained LayoutLMv3 ONNX INT8 ready at {ONNX_INT8_DIR}")


if __name__ == "__main__":
    main()
