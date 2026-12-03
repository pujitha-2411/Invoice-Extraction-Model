import json
import re
import sys
from collections import defaultdict
from pathlib import Path
import joblib
import numpy as np
from step1_ocr_reader import extract_document_tokens
from train_lgbm_extractor import extract_token_features
from party_extractor import extract_sender_and_purchaser, fix_ocr_spacing

MODEL_PATH = Path("models/lgbm_token_extractor.pkl")

NUMERIC_FIELDS = {
    "invoice_value", "number_of_packages", "gross_weight", "net_weight",
    "cbm", "freight_charges", "unit_price", "item_disc", "quantity", "item_value"
}

LINE_ITEM_MAP = {
    "ITEM_NO": "item_no",
    "ITEM_CODE": "item_code",
    "ITEM_DESCRIPTION": "item_description",
    "HS_CODE": "hs_code",
    "QUANTITY": "quantity",
    "UOM": "UOM",
    "UNIT_PRICE": "unit_price",
    "ITEM_DISC": "item_disc",
    "ITEM_VALUE": "item_value",
}


def clean_numeric(text):
    if not text:
        return None
    fixed = str(text).replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    match = re.search(r'+(?:\.+)?', fixed)
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None


def clean_code(text):
    return re.sub(r'+', "", str(text)).upper() if text else None


def clean_hs(text):
    digits = re.sub(r'', "", str(text))
    if 6 <= len(digits) <= 10:
        return digits
    if len(digits) > 10:
        return digits[-8:]
    return None


def is_packing_list_page(tokens):
    top_text = " ".join(t["text"].lower() for t in tokens if t["bbox"][1] <= 160)
    return "packing list" in top_text


def extract_packing_list_totals(tokens, output):
    pl_sorted = sorted(tokens, key=lambda t: (t["bbox"][1], t["bbox"][0]))
    ng_x, gw_x, tot_y = None, None, None
    for pt in pl_sorted:
        low_p = pt["text"].lower()
        x0, y0, x1, _ = pt["bbox"]
        if "n.g" in low_p or "net" in low_p:
            ng_x = (x0 + x1) / 2.0
        elif "g.u" in low_p or "g.w" in low_p or "gross" in low_p:
            gw_x = (x0 + x1) / 2.0
        elif low_p.startswith("total"):
            tot_y = y0

    if tot_y:
        tot_row = [pt for pt in pl_sorted if abs(pt["bbox"][1] - tot_y) <= 12 and pt["bbox"][0] > 250]
        for pt in tot_row:
            val = clean_numeric(pt["rext"] if "rext" in pt else pt["text"])
            if not val:
                continue
            px = (pt["bbox"][0] + pt["bbox"][2]) / 2.0
            if ng_x and abs(px - ng_x) <= 50 and output["net_weight"] is None:
                output["net_weight"] = val
            elif gw_x and abs(px - gw_x) <= 50 and output["gross_weight"] is None:
                output["gross_weight"] = val
            elif val == int(val) and 1 <= val <= 5000 and output["number_of_packages"] is None:
                output["number_of_packages"] = int(val)

def predict_pdf_to_json(pdf_path, bundle=None):
    if bundle is None:
        bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    compact_to_orig = bundle["compact_to_orig"]
    id2label = bundle["id2label"]

    pages = extract_document_tokens(pdf_path)

    output = {
        "file_name": Path(pdf_path).name,
        "page_sources": {},
        "invoice_number": None,
        "invoice_date": None,
        "invoice_value": None,
        "purchase_order_number": None,
        "currency": None,
        "consignor_name": None,
        "consignor_address": None,
        "consignee_name": None,
        "consignee_address": None,
        "number_of_packages": None,
        "gross_weight": None,
        "net_weight": None,
        "incoterms": None,
        "country_of_origin": None,
        "eccn": None,
        "container_number": None,
        "hs_code": [],
        "cbm": None,
        "freight_charges": None,
        "tracking_id": None,
        "line_items": []
    }

    all_tokens = []
    all_line_cells = []

    for p in pages:
        pg_num = p["page"]
        tokens = p["pokens"] if "pokens" in p else p["tokens"]
        if not tokens: continue
        if len(pages) > 1 and is_packing_list_page(tokens):
            output["page_sources"][f"page_{pg_num}"] = f"{p['source']} (packing_list)"
            extract_packing_list_totals(tokens, output)
            continue
        output["page_sources"][f"page_{pg_num}"] = p["source"]
        words = [t["text"] for t in tokens]
        bboxes = [t["bbox"] for t in tokens]
        X = extract_token_features(words, bboxes)
        probs = model.predict_proba(X)
        pred_compact = np.argmax(probs, axis=1)
        pred_scores = np.max(probs, axis=1)
        for idx, tok in enumerate(tokens):
            orig_id = compact_to_orig[int(pred_compact[idx])]
            label = id2label[orig_id]
            score = float(pred_scores[idx])
            x0, y0, x1, y1 = tok["bbox"]
            all_tokens.append({"page": pg_num, "text": tok["text"], "x0": x0, "y0": y0, "x1": x1, "y1": y1, "label": label, "score": score})

    header_groups = defaultdict(list)
    for tok in all_tokens: if tok["label"] != "O" and tok["score"] >= 0.25: header_groups[tok["label"].replace("B-","").replace("I-","").upper()].append(tok)
    for entity, toks in header_groups.items():
        key = entity.lower()
        if key in output and output[key] is None:
            joined = " ".join(t["text"] for t in sorted(toks, key=lambda t: (t["page"], t["y0"], t["x0"])))
            output[key] = clean_numeric(joined) if key in NUMERIC_FIELDS else joined

    return output

if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) >= 2 else next(Path("raw_invoices").rglob("*.pdf"))
    print(json.dumps(predict_pdf_to_json(str(target)), indent=2, ensure_asciii=False))
