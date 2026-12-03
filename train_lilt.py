import json
import random
import copy
import numpy as np
import torch
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    PrinterCallback,
    DataCollatorForTokenClassification,
)

LABELED_FOLDER = Path(r"C:\Users\Administrator\Desktop\invoice_ml\labeled_data")
MODEL_OUT_DIR = Path(r"C:\Users\Administrator\Desktop\invoice_ml\models\lilt_invoice_finetuned")
MODEL_ID = "nielsr/lilt-xlm-roberta-base"

ENTITY_TYPES = [
    "INVOICE_NUMBER", "INVOICE_DATE", "INVOICE_VALUE", "CURRENCY",
    "CONSIGNOR_NAME", "CONSIGNEE_NAME", "PO_NUMBER", "HS_CODE",
    "CONTAINER_NUMBER", "GROSS_WEIGHT", "NET_WEIGHT", "PACKAGES_COUNT",
    "COUNTRY_OF_ORIGIN"
]
LABEL_LIST = ["O"] + [f"{prefix}-{ent}" for ent in ENTITY_TYPES for prefix in ("B", "I")]
LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL = {idx: label for idx, label in enumerate(LABEL_LIST)}


class CleanEpochLogger(TrainerCallback):
    """Prints clean, whole-number Epoch headers and vertical summaries without raw dicts."""
    def __init__(self, total_epochs: int):
        self.total_epochs = total_epochs
        self.current_epoch = 0

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.current_epoch += 1
        print(f"\n{'=' * 55}")
        print(f"  EPOCH {self.current_epoch} / {self.total_epochs}")
        print(f"{'=' * 55}")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        step = state.global_step
        total_steps = state.max_steps
        if "loss" in logs:
            print(f"  Step {step:>4d}/{total_steps:<4d} | Train Loss: {logs['loss']:.4f}")
        elif "eval_loss" in logs:
            print(f"{'-' * 55}")
            print(f"  Epoch {self.current_epoch} Result:")
            print(f"    Validation Loss : {logs['eval_loss']:.4f}")
            print(f"    Token Accuracy  : {logs.get('eval_accuracy', 0) * 100:.2f}%")
            print(f"{'-' * 55}")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    mask = labels != -100
    correct = (predictions[mask] == labels[mask]).sum()
    total = mask.sum()
    return {"accuracy": float(correct / total) if total > 0 else 0.0}


def augment_page(tokens: list, num_augments: int = 2) -> list:
    augmented_samples = [tokens]
    for _ in range(num_augments):
        new_tokens = copy.deepcopy(tokens)
        dx = random.randint(-8, 8)
        dy = random.randint(-8, 8)
        for tok in new_tokens:
            x0, y0, x1, y1 = tok["box"]
            tok["box"] = [
                max(0, min(1000, x0 + dx)),
                max(0, min(1000, y0 + dy)),
                max(0, min(1000, x1 + dx)),
                max(0, min(1000, y1 + dy)),
            ]
            if tok["label"] == "B-CONTAINER_NUMBER":
                letters = "".join(random.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=4))
                digits = "".join(random.choices("0123456789", k=7))
                tok["text"] = f"{letters}{digits}"
            elif tok["label"] == "B-HS_CODE":
                tok["text"] = f"{random.randint(1000, 9999)}.{random.randint(10, 99)}.{random.randint(10, 99)}"
            elif tok["label"] == "B-INVOICE_NUMBER":
                tok["text"] = f"INV-{random.randint(2025, 2027)}-{random.randint(1000, 9999)}"
        augmented_samples.append(new_tokens)
    return augmented_samples


def load_and_prepare_dataset(num_augments: int):
    records = []
    for json_file in LABELED_FOLDER.glob("*_labeled.json"):
        pages = json.loads(json_file.read_text(encoding="utf-8"))
        for page in pages:
            tokens = page["tokens"]
            if any(t["label"] != "O" for t in tokens):
                for aug_tokens in augment_page(tokens, num_augments=num_augments):
                    records.append({
                        "words": [t["text"] for t in aug_tokens],
                        "boxes": [t["box"] for t in aug_tokens],
                        "ner_tags": [LABEL2ID.get(t["label"], 0) for t in aug_tokens],
                    })
    print(f"Prepared {len(records)} training pages from {LABELED_FOLDER}")
    return Dataset.from_list(records)


def train():
    use_gpu = torch.cuda.is_available()
    epochs = 12 if use_gpu else 5
    num_augments = 6 if use_gpu else 2
    seq_len = 512 if use_gpu else 256

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    raw_dataset = load_and_prepare_dataset(num_augments=num_augments)
    split_ds = raw_dataset.train_test_split(test_size=0.15, seed=42)

    def tokenize_and_align(examples):
        tokenized = tokenizer(
            examples["words"],
            is_split_into_words=True,
            truncation=True,
            max_length=seq_len,
            padding="max_length",
        )
        aligned_labels = []
        aligned_boxes = []

        for batch_idx, (label_ids, boxes) in enumerate(zip(examples["ner_tags"], examples["boxes"])):
            word_ids = tokenized.word_ids(batch_index=batch_idx)
            prev_word_id = None
            label_row = []
            box_row = []

            for word_id in word_ids:
                if word_id is None:
                    label_row.append(-100)
                    box_row.append([0] * 4)
                elif word_id != prev_word_id:
                    label_row.append(label_ids[word_id])
                    box_row.append(boxes[word_id])
                else:
                    orig_label = ID2LABEL[label_ids[word_id]]
                    if orig_label.startswith("B-"):
                        label_row.append(LABEL2ID["I-" + orig_label[2:]])
                    else:
                        label_row.append(label_ids[word_id])
                    box_row.append(boxes[word_id])
                prev_word_id = word_id

            aligned_labels.append(label_row)
            aligned_boxes.append(box_row)

        tokenized["labels"] = aligned_labels
        tokenized["bbox"] = aligned_boxes
        return tokenized

    encoded_ds = split_ds.map(tokenize_and_align, batched=True, remove_columns=["words", "boxes", "ner_tags"])

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_ID,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    print(f"Device: {'CUDA GPU (DGX)' if use_gpu else 'CPU'} | Epochs: {epochs} | Seq Len: {seq_len}")

    args = TrainingArguments(
        output_dir=str(MODEL_OUT_DIR),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=epochs,
        weight_decay=0.01,
        fp16=use_gpu,
        logging_strategy="steps",
        logging_steps=20,
        disable_tqdm=True,
        report_to="none",
        save_total_limit=1,
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=encoded_ds["train"],
        eval_dataset=encoded_ds["test"],
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[CleanEpochLogger(total_epochs=epochs)],
    )
    trainer.remove_callback(PrinterCallback)

    trainer.train()
    trainer.save_model(str(MODEL_OUT_DIR))
    tokenizer.save_pretrained(str(MODEL_OUT_DIR))
    print(f"\nModel saved cleanly to: {MODEL_OUT_DIR}")


if __name__ == "__main__":
    train()
