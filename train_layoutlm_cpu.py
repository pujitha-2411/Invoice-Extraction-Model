import json
import os
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification, get_linear_schedule_with_warmup

torch.set_num_threads(os.cpu_count() or 4)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "microsoft/layoutlm-base-uncased"
SAVE_DIR = Path("trained_layoutlm_checkpoint")


def find_dataset() -> Path:
    for candidate in ["layoutlmv3_train.jsonl", "train.jsonl", "dataset.jsonl", "annotated_invoices.jsonl"]:
        p = Path(candidate)
        if p.exists():
            return p
    matches = list(Path(".").rglob("*train*.json*"))
    if matches:
        return next(iter(matches))
    raise FileNotFoundError("No BIO training .jsonl/.json file found in project directory.")


def load_samples(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, list) else (obj.get("samples") or obj.get("data") or [obj])
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


class InvoiceBIODataset(Dataset):
    def __init__(self, samples: list[dict], tokenizer, label2id: dict, max_len: int = 512):
        self.encodings = []
        for s in samples:
            words = s.get("tokens") or s.get("words") or []
            boxes = s.get("bboxes") or s.get("boxes") or []
            tags = s.get("ner_tags") or s.get("labels") or []
            if not words or len(words) != len(boxes) or len(words) != len(tags):
                continue
            enc = tokenizer(
                words,
                is_split_into_words=True,
                truncation=True,
                max_length=max_len,
                padding="max_length",
                return_tensors="pt",
            )
            word_ids = enc.word_ids(batch_index=0)
            aligned_boxes, aligned_labels = [], []
            prev_wid = None
            for wid in word_ids:
                if wid is None:
                    aligned_boxes.append([0, 0, 0, 0])
                    aligned_labels.append(-100)
                else:
                    b = [max(0, min(1000, int(v))) for v in boxes[wid]]
                    aligned_boxes.append(b)
                    raw_tag = tags[wid]
                    tag_id = raw_tag if isinstance(raw_tag, int) else label2id.get(raw_tag, 0)
                    aligned_labels.append(tag_id if wid != prev_wid else -100)
                prev_wid = wid
            self.encodings.append({
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "bbox": torch.tensor(aligned_boxes, dtype=torch.long),
                "labels": torch.tensor(aligned_labels, dtype=torch.long),
            })

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return self.encodings[idx]


def main():
    data_path = Path(r"layoutlmv3_base_local\vocab.json")
    samples = load_samples(data_path)
    print(f"Loaded {len(samples)} annotated samples from {data_path} | Device: {DEVICE}")

    unique_tags = sorted({
        t for s in samples
        for t in (s.get("ner_tags") or s.get("labels") or [])
        if isinstance(t, str)
    })
    if not unique_tags:
        unique_tags = ["O", "B-INVOICE_NUMBER", "I-INVOICE_NUMBER", "B-INVOICE_DATE", "I-INVOICE_DATE",
                       "B-INVOICE_VALUE", "I-INVOICE_VALUE", "B-CURRENCY", "B-CONSIGNOR_NAME", "I-CONSIGNOR_NAME",
                       "B-CONSIGNEE_NAME", "I-CONSIGNEE_NAME", "B-PO_NUMBER", "B-HS_CODE", "B-INCOTERMS", "B-COUNTRY_OF_ORIGIN"]
    if "O" in unique_tags:
        unique_tags.remove("O")
        unique_tags = ["O"] + unique_tags

    label2id = {lbl: i for i, lbl in enumerate(unique_tags)}
    id2label = {i: lbl for lbl, i in label2id.items()}

    source_model = str(SAVE_DIR) if SAVE_DIR.exists() else MODEL_NAME
    print(f"Loading model from: {source_model}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForTokenClassification.from_pretrained(
        source_model, num_labels=len(unique_tags), id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True
    ).to(DEVICE)

    dataset = InvoiceBIODataset(samples, tokenizer, label2id)
    batch_size = 8 if DEVICE.type == "cuda" else 4
    epochs = 15 if DEVICE.type == "cuda" else 5
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=10, num_training_steps=len(loader) * epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for step, batch in enumerate(loader, 1):
            optimizer.zero_grad()
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                out = model(**batch)
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()
            if step % 5 == 0 or step == len(loader):
                print(f"Epoch {epoch}/{epochs} | Step {step}/{len(loader)} | Loss: {loss.item():.4f}")

        SAVE_DIR.mkdir(exist_ok=True)
        model.save_pretrained(SAVE_DIR)
        tokenizer.save_pretrained(SAVE_DIR)
        print(f"--> Checkpoint saved to {SAVE_DIR} (Avg Loss: {total_loss / len(loader):.4f})")


if __name__ == "__main__":
    main()
