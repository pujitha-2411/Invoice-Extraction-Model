import json
from collections import defaultdict
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

MODEL_DIR = Path("models/invoice_ner_portable")
VAL_PATH = Path("training_data/val.jsonl")
LABELS_PATH = Path("training_data/labels.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    labels_list = json.loads(LABELS_PATH.read_text(encoding="utf-8"))["labels"]
    label2id = {lbl: i for i, lbl in enumerate(labels_list)}
    id2label = {i: lbl for i, lbl in enumerate(labels_list)}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, fix_mistral_regex=True)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR).to(DEVICE)
    model.eval()

    rows = [json.loads(l) for l in VAL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)

    with torch.no_grad():
        for row in rows:
            words, boxes, tags = row["words"], row["bboxes"], row["ner_tags"]
            enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=512, padding="max_length", return_tensors="pt")
            word_ids = enc.word_ids(batch_index=0)
            aligned_boxes = [[0, 0, 0, 0] if wid is None else [max(0, min(1000, int(v))) for v in boxes[wid]] for wid in word_ids]
            out = model(
                input_ids=enc["input_ids"].to(DEVICE),
                attention_mask=enc["attention_mask"].to(DEVICE),
                bbox=torch.tensor([aligned_boxes], dtype=torch.long, device=DEVICE),
            )
            preds = out.logits.argmax(dim=-1).squeeze(0).cpu().tolist()
            seen = set()
            for idx, wid in enumerate(word_ids):
                if wid is None or wid in seen:
                    continue
                seen.add(wid)
                true_tag = tags[wid] if isinstance(tags[wid], str) else id2label[tags[wid]]
                pred_tag = id2label[preds[idx]]
                true_ent = true_tag.split("-", 1)[-1] if "-" in true_tag else "O"
                pred_ent = pred_tag.split("-", 1)[-1] if "-" in pred_tag else "O"
                if true_ent == pred_ent and true_ent != "O":
                    tp[true_ent] += 1
                else:
                    if pred_ent != "O":
                        fp[pred_ent] += 1
                    if true_ent != "O":
                        fn[true_ent] += 1

    fields = sorted(set(tp) | set(fp) | set(fn))
    print(f"\n{'FIELD':<22} | {'PREC':>7} | {'REC':>7} | {'F1':>7} | {'SUPPORT':>7}")
    print("-" * 62)
    tot_tp = tot_fp = tot_fn = 0
    for f in fields:
        p = tp[f] / (tp[f] + fp[f]) if (tp[f] + fp[f]) else 0.0
        r = tp[f] / (tp[f] + fn[f]) if (tp[f] + fn[f]) else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        supp = tp[f] + fn[f]
        tot_tp += tp[f]; tot_fp += fp[f]; tot_fn += fn[f]
        print(f"{f:<22} | {p:>6.1%} | {r:>6.1%} | {f1:>6.1%} | {supp:>7}")
    mp = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
    mr = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
    mf1 = (2 * mp * mr / (mp + mr)) if (mp + mr) else 0.0
    print("-" * 62)
    print(f"{'MICRO AVERAGE':<22} | {mp:>6.1%} | {mr:>6.1%} | {mf1:>6.1%} | {tot_tp + tot_fn:>7}\n")


if __name__ == "__main__":
    main()
