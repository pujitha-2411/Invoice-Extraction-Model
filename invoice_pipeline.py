import json
import re
from collections import defaultdict
import fitz
from rapidocr_onnxruntime import RapidOCR

ocr_engine = RapidOCR()

def extract_pages_unified(pdf_path):
    doc = fitz.open(pdf_path)
    pages_data = []

    for page_idx, page in enumerate(doc):
        pix = page.get_pixmap(dpi=300)
        img_bytes = pix.tobytes("png")
        page_w, page_h = page.rect.width, page.rect.height

        native_words = page.get_text("words")
        words, boxes, confidences = [], [], []

        if len(native_words) > 10:
            for w in native_words:
                x0, y0, x1, y1, text = w[0], w[1], w[2], w[3], w[4]
                norm_box = [
                    max(0, min(1000, int(1000 * x0 / page_w))),
                    max(0, min(1000, int(1000 * y0 / page_h))),
                    max(0, min(1000, int(1000 * x1 / page_w))),
                    max(0, min(1000, int(1000 * y1 / page_h))),
                ]
                words.append(text)
                boxes.append(norm_box)
                confidences.append(1.0)
        else:
            img_w, img_h = pix.width, pix.height
            ocr_result, _ = ocr_engine(img_bytes)
            if ocr_result:
                for line in ocr_result:
                    poly, text, score = line[0], line[1], float(line[2])
                    xs = [p[0] for p in poly]
                    ys = [p[1] for p in poly]
                    x0 = max(0, min(1000, int(1000 * min(xs) / img_w)))
                    y0 = max(0, min(1000, int(1000 * min(ys) / img_h)))
                    x1 = max(0, min(1000, int(1000 * max(xs) / img_w)))
                    y1 = max(0, min(1000, int(1000 * max(ys) / img_h)))

                    sub_words = text.split()
                    if len(sub_words) == 1:
                        words.append(text)
                        boxes.append([x0, y0, x1, y1])
                        confidences.append(score)
                    else:
                        total_chars = sum(len(sw) for sw in sub_words)
                        curr_x = x0
                        box_width = x1 - x0
                        for sw in sub_words:
                            sw_w = int(box_width * (len(sw) / max(1, total_chars)))
                            words.append(sw)
                            boxes.append([curr_x, y0, min(1000, curr_x + sw_w), y1])
                            confidences.append(score)
                            curr_x += sw_w

        pages_data.append({
            "page_num": page_idx,
            "words": words,
            "boxes": boxes,
            "confidences": confidences,
            "image_bytes": img_bytes
        })

    return pages_data

NUMERIC_FIELDS = {
    "invoice_value", "number_of_packages", "gross_weight", "net_weight",
    "cbm", "freight_charges", "unit_price", "item_disc", "quantity", "item_value"
}

def clean_numeric(text):
    if not text:
        return None
    fixed = text.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    match = re.search(r"[\d,]+(?:\.\d+)?", fixed)
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None

def clean_code(text):
    return re.sub(r"\s+", "", text).upper() if text else None

LINE_ITEM_MAP = {
    "ITEM_NO": "item_no",
    "ITEM_CODE": "item_code",
    "ITEM_DESCRIPTION": "item_description",
    "HS_CODE": "hs_code",
    "QUANTITY": "quantity",
    "UOM_UNITS": "uom_units",
    "UNIT_PRICE": "unit_price",
    "ITEM_DISC": "item_disc",
    "ITEM_VALUE": "item_value",
}

def build_commercial_invoice_json(token_predictions):
    output = {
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

    header_groups = defaultdict(list)
    line_tokens = []

    for tok in token_predictions:
        raw_label = tok["label"]
        if raw_label == "O":
            continue
        entity = raw_label.replace("B-", "").replace("I-", "").upper()

        if entity in LINE_ITEM_MAP:
            line_tokens.append({**tok, "entity": entity})
        else:
            header_groups[entity].append(tok)

    for entity, toks in header_groups.items():
        key = entity.lower()
        if key not in output:
            continue

        toks.sort(key=lambda t: (t["page"], t["box"][1], t["box"][0]))
        joined = " ".join(t["text"] for t in toks).strip()

        if key in NUMERIC_FIELDS:
            output[key] = clean_numeric(joined)
        elif key in {"eccn", "container_number", "tracking_id", "incoterms", "currency"}:
            output[key] = clean_code(joined)
        else:
            output[key] = joined

    line_tokens.sort(key=lambda t: (t["page"], t["box"][1], t["box"][0]))
    rows = []
    Y_TOLERANCE = 14

    for tok in line_tokens:
        y_mid = (tok["box"][1] + tok["box"][3]) / 2.0
        matched_row = None
        for r in rows:
            if r["page"] == tok["page"] and abs(r["y_mid"] - y_mid) <= Y_TOLERANCE:
                matched_row = r
                break
        if matched_row:
            matched_row["tokens"].append(tok)
            matched_row["y_mid"] = sum((t["box"][1] + t["box"][3]) / 2.0 for t in matched_row["tokens"]) / len(matched_row["tokens"])
        else:
            rows.append({"page": tok["page"], "y_mid": y_mid, "tokens": [tok]})

    hs_codes_found = set()
    for r in rows:
        item_obj = {
            "item_no": None,
            "item_code": None,
            "item_description": [],
            "hs_code": None,
            "quantity": None,
            "uom_units": None,
            "unit_price": None,
            "item_disc": None,
            "item_value": None,
        }
        for tok in sorted(r["tokens"], key=lambda t: t["box"][0]):
            json_key = LINE_ITEM_MAP[tok["entity"]]
            if json_key == "item_description":
                item_obj["item_description"].append(tok["text"])
            elif item_obj[json_key] is None:
                item_obj[json_key] = tok["text"]
            else:
                item_obj[json_key] += f" {tok['text']}"

        item_obj["item_description"] = " ".join(item_obj["item_description"]).strip() or None
        if item_obj["hs_code"]:
            item_obj["hs_code"] = clean_code(item_obj["hs_code"])
            hs_codes_found.add(item_obj["hs_code"])

        for num_key in ["quantity", "unit_price", "item_disc", "item_value"]:
            item_obj[num_key] = clean_numeric(item_obj[num_key])

        output["line_items"].append(item_obj)

    if not output["hs_code"] and hs_codes_found:
        output["hs_code"] = sorted(list(hs_codes_found))

    return json.dumps(output, indent=2)

if __name__ == "__main__":
    print("invoice_pipeline.py is ready!")
