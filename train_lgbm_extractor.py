import json, re
from pathlib import Path
import joblib, lightgbm as lgb, numpy as np
from sklearn.metrics import classification_report, f1_score

TRAIN_DIR = Path("training_data")
MODELS_DIR = Path("models")

RE_HS = re.compile(r"^\d{4}(?:\.\d{2}){1,2}$|^\d{6,10}$")
RE_CONTAINER = re.compile(r"^[A-Z]{4}\d{7}$", re.I)
RE_ECCN = re.compile(r"^[0-9][A-E][0-9]{3}$|^EAR99$", re.I)
RE_INCOTERM = re.compile(r"^(EXW|FCA|FAS|FOB|CFR|CIF|CPT|CIP|DAP|DPU|DDP)$", re.I)
RE_UOM = re.compile(r"^(PCS|NOS|KGS|KG|MTS|MT|BOX|CTN|CTNS|PLT|SET|SETS|LTR|MTR|EA|UNIT|UNITS)$", re.I)
RE_CURRENCY = re.compile(r"^(USD|EUR|CNY|RMB|INR|GBP|JPY|SGD|AED|\$|€|₹|¥)$", re.I)
RE_DATE = re.compile(r"^(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{1,2}[-/][A-Za-z]{3}[-/]\d{2,4})$")
RE_NUMERIC = re.compile(r"^[$€₹¥]?[\d.,]+$")
RE_DECIMAL = re.compile(r"^[$€₹¥]?\d[\d.,]*[.,]\d{2}$")

ANCHOR_KEYWORDS = [
    "invoice", "inv", "commercial", "date", "total", "amount", "value", "po", "order",
    "currency", "consignor", "shipper", "exporter", "from", "consignee", "buyer",
    "bill", "sold", "ship", "importer", "address", "packages", "pack", "pkgs", "cartons",
    "gross", "net", "weight", "incoterms", "origin", "country", "eccn", "container",
    "hs", "hsn", "tariff", "cbm", "volume", "freight", "tracking", "awb", "bl",
    "item", "code", "part", "material", "description", "qty", "quantity",
    "uom", "unit", "price", "disc", "discount"
]

def _kw_flags(text: str) -> list[float]:
    low = re.sub(r"[^a-z0-9]", "", text.lower())
    return [1.0 if kw in low else 0.0 for kw in ANCHOR_KEYWORDS]

def extract_token_features(words: list[str], bboxes: list[list[int]]) -> np.ndarray:
    n = len(words)
    # Precompute row-level decimal counts & ranks so ML distinguishes Qty vs Unit Price vs Item Value
    dec_flags = [bool(RE_DECIMAL.match(w)) for w in words]
    num_flags = [bool(RE_NUMERIC.match(w)) for w in words]

    rows = []
    for i in range(n):
        w = words[i]
        x0, y0, x1, y1 = bboxes[i]
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        xc, yc = (x0 + x1) / 2.0, (y0 + y1) / 2.0

        prev_w = words[i - 1] if i > 0 else ""
        prev2_w = words[i - 2] if i > 1 else ""
        next_w = words[i + 1] if i + 1 < n else ""

        if i > 0:
            px0, py0, px1, py1 = bboxes[i - 1]
            prev_dx, prev_dy = float(x0 - px1), abs(yc - ((py0 + py1) / 2.0))
        else:
            prev_dx, prev_dy = 999.0, 999.0

        # Same-row numeric rank & column header alignment
        same_row_nums = [j for j in range(max(0, i - 15), min(n, i + 15)) if abs(((bboxes[j][1] + bboxes[j][3]) / 2.0) - yc) <= 14 and num_flags[j]]
        num_rank = float(same_row_nums.index(i)) if i in same_row_nums else -1.0
        row_num_count = float(len(same_row_nums))

        above_w, col_header_w, best_dy = "", "", 999.0
        for j in range(max(0, i - 80), i):
            bx0, by0, bx1, by1 = bboxes[j]
            dy = float(y0 - by1)
            if 0 <= dy < best_dy and abs(((bx0 + bx1) / 2.0) - xc) < 75:
                best_dy = dy
                above_w = words[j]
            if 10 <= dy <= 350 and abs(((bx0 + bx1) / 2.0) - xc) < 65:
                if any(k in words[j].lower() for k in ("qty", "price", "amount", "total", "hs", "desc", "item", "unit", "gross", "net", "pack")):
                    col_header_w = words[j]

        digits = sum(c.isdigit() for c in w)
        alphas = sum(c.isalpha() for c in w)
        length = max(1, len(w))

        base_feats = [
            x0 / 1000.0, y0 / 1000.0, x1 / 1000.0, y1 / 1000.0,
            xc / 1000.0, yc / 1000.0, bw / 1000.0, bh / 1000.0,
            i / max(1.0, float(n)), float(len(w)),
            digits / length, alphas / length,
            1.0 if w.isupper() else 0.0,
            1.0 if "." in w else 0.0,
            1.0 if "," in w else 0.0,
            1.0 if "-" in w or "/" in w else 0.0,
            1.0 if RE_HS.match(w) else 0.0,
            1.0 if RE_CONTAINER.match(w) else 0.0,
            1.0 if RE_ECCN.match(w) else 0.0,
            1.0 if RE_INCOTERM.match(w) else 0.0,
            1.0 if RE_UOM.match(w) else 0.0,
            1.0 if RE_CURRENCY.match(w) else 0.0,
            1.0 if RE_DATE.match(w) else 0.0,
            1.0 if num_flags[i] else 0.0,
            1.0 if dec_flags[i] else 0.0,
            num_rank, row_num_count,
            prev_dx / 1000.0, prev_dy / 1000.0, best_dy / 1000.0,
        ]
        rows.append(base_feats + _kw_flags(w) + _kw_flags(prev_w) + _kw_flags(prev2_w) + _kw_flags(next_w) + _kw_flags(above_w) + _kw_flags(col_header_w))
    return np.array(rows, dtype=np.float32)

def load_jsonl(path: Path):
    X_list, y_list = [], []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["words"]:
                X_list.append(extract_token_features(rec["words"], rec["bboxes"]))
                y_list.extend(rec["ner_tags"])
    return np.vstack(X_list), np.array(y_list, dtype=np.int32)

def main():
    meta = json.loads((TRAIN_DIR / "labels.json").read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in meta["id2label"].items()}
    X_train, y_train = load_jsonl(TRAIN_DIR / "train.jsonl")
    X_val, y_val = load_jsonl(TRAIN_DIR / "val.jsonl")

    present_classes = sorted(np.unique(np.concatenate([y_train, y_val])).tolist())
    orig_to_compact = {orig: idx for idx, orig in enumerate(present_classes)}
    compact_to_orig = {idx: orig for idx, orig in enumerate(present_classes)}
    y_train_c = np.array([orig_to_compact[y] for y in y_train], dtype=np.int32)
    y_val_c = np.array([orig_to_compact[y] for y in y_val], dtype=np.int32)

    counts = np.bincount(y_train_c, minlength=len(present_classes))
    class_weights = {c: (len(y_train_c) / max(1, counts[c])) ** 0.35 for c in range(len(present_classes))}
    sample_weights = np.array([class_weights[y] for y in y_train_c], dtype=np.float32)

    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=len(present_classes),
        n_estimators=500, learning_rate=0.05, num_leaves=31,
        colsample_bytree=0.8, subsample=0.8, random_state=42, n_jobs=-1, verbose=-1
    )
    model.fit(X_train, y_train_c, sample_weight=sample_weights, eval_set=[(X_val, y_val_c)], callbacks=[lgb.early_stopping(35, verbose=False)])

    val_preds = np.array([compact_to_orig[p] for p in model.predict(X_val)])
    non_o = (y_val != 0) | (val_preds != 0)
    print(f"\nRetrained LightGBM Entity Micro-F1: {f1_score(y_val[non_o], val_preds[non_o], average='micro', zero_division=0):.4f}")
    target_ids = sorted(set(y_val[non_o].tolist()))
    print(classification_report(y_val, val_preds, labels=target_ids, target_names=[id2label[i] for i in target_ids], zero_division=0))

    joblib.dump({"model": model, "compact_to_orig": compact_to_orig, "id2label": id2label}, MODELS_DIR / "lgbm_token_extractor.pkl")
    print("Saved upgraded model to models\\lgbm_token_extractor.pkl")

if __name__ == "__main__":
    main()
