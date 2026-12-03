import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from step1_ocr_reader import extract_document_tokens

MODEL_DIR = Path("models/invoice_ner_portable")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pick_file() -> Path | None:
    if len(sys.argv) > 1:
        return Path(sys.argv)
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    f = filedialog.askopenfilename(title="Select Unseen Invoice to Benchmark Pure Neural Model", filetypes=[("Invoice Files", "*.pdf;*.png;*.jpg;*.jpeg;*.tif;*.tiff")])
    root.destroy()
    return Path(f) if f else None


@torch.no_grad()
def main():
    target = pick_file()
    if not target or not target.exists():
        print("No file selected.")
        return

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, fix_mistral_regex=True)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR).to(DEVICE)
    model.eval()
    id2label = model.config.id2label

    pages = extract_document_tokens(str(target))
    print(f"\n================ PURE NEURAL MODEL REPORT: {target.name} ================")
    print(f"Checkpoint: {MODEL_DIR} | Device: {DEVICE} | Pages: {len(pages)}\n")

    all_predictions = {}
    for p in pages:
        words = [t["text"] for t in p["tokens"] if t.get("text")]
        boxes = [t.get("bbox") or t.get("box") or list((0, 0, 0, 0)) for t in p["tokens"] if t.get("text")]
        if not words:
            continue

        enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        word_ids = enc.word_ids(batch_index=0)
        aligned_boxes = [list((0, 0, 0, 0)) if wid is None else [max(0, min(1000, int(v))) for v in boxes[wid]] for wid in word_ids]

        out = model(
            input_ids=enc["input_ids"].to(DEVICE),
            attention_mask=enc["attention_mask"].to(DEVICE),
            bbox=torch.tensor([aligned_boxes], dtype=torch.long, device=DEVICE),
        )
        probs = torch.softmax(out.logits, dim=-1).squeeze(0).cpu()
        preds = probs.argmax(dim=-1).tolist()

        spans, cur_ent, cur_toks, cur_confs, seen = [], None, [], [], set()
        for idx, wid in enumerate(word_ids):
            if wid is None or wid in seen:
                continue
            seen.add(wid)
            tag = id2label.get(preds[idx], "O")
            conf = float(probs[idx, preds[idx]])
            if tag != "O" and "-" in tag:
                prefix, ent = tag.split("-", 1)
                if prefix == "B" or ent != cur_ent:
                    if cur_ent:
                        spans.append((cur_ent, " ".join(cur_toks), sum(cur_confs) / len(cur_confs)))
                    cur_ent, cur_toks, cur_confs = ent, [words[wid]], [conf]
                else:
                    cur_toks.append(words[wid])
                    cur_confs.append(conf)
            else:
                if cur_ent:
                    spans.append((cur_ent, " ".join(cur_toks), sum(cur_confs) / len(cur_confs)))
                cur_ent, cur_toks, cur_confs = None, [], []
        if cur_ent:
            spans.append((cur_ent, " ".join(cur_toks), sum(cur_confs) / len(cur_confs)))

        print(f"--- Page {p['page']} (Pure Neural NER Output) ---")
        if not spans:
            print("  [No entities predicted by model on this page]")
        for ent, text, conf in spans:
            print(f"  {ent:<20} | conf={conf:>5.1%} | value={text}")
            all_predictions.setdefault(ent, []).append((text, conf))

    core_fields = ["INVOICE_NUMBER", "INVOICE_DATE", "INVOICE_VALUE", "CURRENCY", "CONSIGNOR_NAME", "CONSIGNEE_NAME"]
    found_core = sum(1 for f in core_fields if f in all_predictions)
    print(f"\n=== MODEL GENERALIZATION SCORE: {found_core}/{len(core_fields)} core fields detected without any regex rules ===")


if __name__ == "__main__":
    main()
