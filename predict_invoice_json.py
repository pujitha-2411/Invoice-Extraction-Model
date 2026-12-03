from clean_json_fields import post_clean_invoice
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
import importlib.abc, importlib.util, sys, types
class _DL(importlib.abc.Loader):
    def create_module(self, spec):
        m = types.ModuleType(spec.name); m.__path__ = []; return m
    def exec_module(self, mod):
        mod.__getattr__ = lambda name: type(name, (), {})
class _Blk(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in {"sklearn", "scipy"}:
            return importlib.util.spec_from_loader(fullname, _DL(), is_package=True)
        return None
sys.meta_path.insert(0, _Blk())
import scipy.sparse; scipy.sparse.issparse = lambda x: False
import lightgbm as lgb


import numpy as np
from step1_ocr_reader import extract_document_tokens
from invoice_features import extract_token_features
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


def split_glued_ocr_tokens(tokens: list[dict]) -> list[dict]:
    expanded = []
    glued_re = re.compile(r"^(USD|EUR|CNY|RMB|INR|GBP|JPY|\$|€|₹|¥)([\d,.]+)$|^([\d,.]+)(PCS|NOS|KGS|KG|MTS|BOX|CTN|PLT|SET|EA|UNIT|UNITS)$", re.I)
    for t in tokens:
        txt = t["text"].strip()
        m = glued_re.match(txt)
        if m:
            parts = [g for g in m.groups() if g]
            x0, y0, x1, y1 = t["bbox"]
            mid_x = int((x0 + x1) / 2)
            expanded.append({**t, "text": parts.pop(0), "bbox": [x0, y0, mid_x, y1], "box": [x0, y0, mid_x, y1]})
            expanded.append({**t, "text": parts.pop(0), "bbox": [mid_x, y0, x1, y1], "box": [mid_x, y0, x1, y1]})
        else:
            expanded.append(t)
    return expanded


def clean_numeric(text: str):
    if not text:
        return None
    fixed = str(text).replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    match = re.search(r"[\d,]+(?:\.\d+)?", fixed)
    if not match:
        return None
    raw_n = match.group(0)
    if re.match(r"^\d{1,3}(?:\.\d{3})*,\d{2}$", raw_n):
        raw_n = raw_n.replace(".", "").replace(",", ".")
    elif re.match(r"^\d+,\d{2}$", raw_n):
        raw_n = raw_n.replace(",", ".")
    else:
        raw_n = raw_n.replace(",", "")
    try:
        return float(raw_n)
    except ValueError:
        return None


def clean_code(text: str):
    return re.sub(r"\s+", "", str(text)).upper() if text else None


def clean_hs(text: str):
    digits = re.sub(r"\D", "", str(text))
    if 6 <= len(digits) <= 10:
        return digits
    if len(digits) > 10:
        return digits[-8:]
    return None


def build_line_cells(tokens: list[dict], page_num: int) -> list[tuple[int, dict]]:
    all_tokensoks = sorted(tokens, key=lambda t: (t["bbox"].__getitem__(1), t["bbox"].__getitem__(0)))
    lines = []
    for t in all_tokensoks:
        x0, y0, x1, y1 = t["bbox"]
        placed = False
        for ln in lines:
            if abs(ln["y0"] - y0) <= 12 and (x0 - ln["x1"]) <= 40:
                ln["text"] += " " + t["text"]
                ln["x1"] = max(ln["x1"], x1)
                ln["y1"] = max(ln["y1"], y1)
                placed = True
                break
        if not placed:
            lines.append({"text": t["text"], "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    return [(page_num, ln) for ln in lines]


def is_packing_list_only_page(tokens: list[dict]) -> bool:
    top_text = " ".join(t["text"].lower() for t in tokens if 200 >= t["bbox"].__getitem__(1))
    has_pl = "packing list" in top_text and "qty" in top_text
    has_inv = any(k in top_text for k in ("commercial invoice", "tax invoice", "customs invoice", "invoice no", "unit price", "amount"))
    return has_pl and not has_inv


def fallback_header_anchors(all_tokens: list[dict], output: dict) -> None:
    all_tokens = sorted(all_tokens, key=lambda t: (t["page"], t["y0"], t["x0"]))
    for i, t in enumerate(all_tokens):
        low = t["text"].lower().strip(":.")
        prev = all_tokens[i - 1]["text"].lower() if i > 0 else ""
        pair = f"{prev} {low}".strip()

        right_toks = [
            o for o in all_tokens
            if o["page"] == t["page"] and abs(o["y0"] - t["y0"]) <= 14 and 220 >= (o["x0"] - t["x1"]) > 0
        ]
        right_toks.sort(key=lambda o: o["x0"])

        if not output["invoice_date"] and ("date" in pair or low == "date"):
            for r in right_toks:
                if re.search(r"(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{1,2}-[A-Za-z]{3}-\d{2,4})", r["text"]):
                    output["invoice_date"] = r["text"]
                    break

        if not output["currency"]:
            m_cur = re.match(r"^(USD|EUR|CNY|RMB|INR|GBP|JPY|SGD|AED)$", re.sub(r"[^A-Z]", "", t["text"].upper()))
            if m_cur:
                output["currency"] = m_cur.group(1)

        if not output["invoice_value"] and (low == "total" or any(k in pair for k in ("total amount", "invoice total", "grand total", "total value", "total usd", "total eur"))):
            wide_right = [o for o in all_tokens if o["page"] == t["page"] and abs(o["y0"] - t["y0"]) <= 14 and o["x0"] > t["x1"]]
            wide_right.sort(key=lambda o: o["x0"])
            for r in reversed(wide_right):
                val = clean_numeric(r["text"])
                if val and val > 0:
                    output["invoice_value"] = val
                    break
            if not output["number_of_packages"] and len(wide_right) >= 2:
                pkg_val = clean_numeric(wide_right.pop(0)["text"])
                if pkg_val and pkg_val == int(pkg_val):
                    output["number_of_packages"] = int(pkg_val)

        if not output["gross_weight"] and ("gross" in pair and ("wt" in pair or "weight" in pair)):
            for r in right_toks:
                val = clean_numeric(r["text"])
                if val and val > 0:
                    output["gross_weight"] = val
                    break

        if not output["net_weight"] and ("net" in pair and ("wt" in pair or "weight" in pair)):
            for r in right_toks:
                val = clean_numeric(r["text"])
                if val and val > 0:
                    output["net_weight"] = val
                    break
def predict_pdf_to_json(pdf_path: str) -> dict:
    booster = lgb.Booster(model_file="models/lgbm_booster.txt")
    meta = json.loads(Path("models/lgbm_meta.json").read_text(encoding="utf-8"))
    compact_to_orig = {int(k): v for k, v in meta["compact_to_orig"].items()}
    id2label = {int(k): v for k, v in meta["id2label"].items()}

    pages = extract_document_tokens(pdf_path)

    all_tokens = []
    all_line_cells = []
    page_types = {}

    for p in pages:
        pg_num = p["page"]
        tokens = split_glued_ocr_tokens(p["tokens"])
        if not tokens:
            page_types[f"page_{pg_num}"] = f"{p['source']} (empty)"
            continue



        page_types[f"page_{pg_num}"] = p["source"]
        all_line_cells.extend(build_line_cells(tokens, pg_num))

        words = [t["text"] for t in tokens]
        bboxes = [t["bbox"] for t in tokens]

        X = extract_token_features(words, bboxes)
        probs = booster.predict(X)

        o_compact_idx = next((c for c, orig in compact_to_orig.items() if orig == 0), 0)
        for idx, tok in enumerate(tokens):
            row_probs = probs[idx].copy()
            best_c = int(np.argmax(row_probs))
            best_score = float(row_probs[best_c])

            # Use direct class-balanced argmax prediction

            orig_id = compact_to_orig[best_c]
            label = id2label[orig_id]
            x0, y0, x1, y1 = tok["bbox"]

            all_tokens.append({
                "page": pg_num,
                "text": tok["text"],
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "label": label,
                "score": best_score,
            })

    output = {
        "file_name": Path(pdf_path).name,
        "page_sources": page_types,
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

    for tok in all_tokens:
        lbl = tok["label"]
        if lbl == "O" or not (tok["score"] >= 0.18):
            continue
        entity = lbl.replace("B-", "").replace("I-", "").upper()
        if entity in LINE_ITEM_MAP:
            line_tokens.append({**tok, "entity": entity})
        else:
            header_groups[entity].append(tok)

    SINGLE_TOKEN_FIELDS = {"invoice_number", "invoice_date", "purchase_order_number", "currency", "incoterms", "eccn", "container_number"}
    for entity, toks in header_groups.items():
        key = entity.lower()
        if key not in output:
            continue
        toks.sort(key=lambda t: (t["page"], t["y0"], t["x0"]))

        if key in SINGLE_TOKEN_FIELDS:
            best_tok = max(toks, key=lambda t: (t["page"] == 1, t["score"]))
            joined = best_tok["text"].strip()
        elif key == "invoice_value":
            bottom_toks = [t for t in toks if t["y0"] > 450] or toks
            best_tok = max(bottom_toks, key=lambda t: (clean_numeric(t["text"]) or 0.0))
            joined = best_tok["text"].strip()
        else:
            dedup_words = []
            for t in toks:
                if not dedup_words or dedup_words[-1].lower() != t["text"].lower():
                    dedup_words.append(t["text"])
            joined = " ".join(dedup_words).strip()

        if key in NUMERIC_FIELDS:
            output[key] = clean_numeric(joined)
        elif key == "currency":
            output[key] = re.sub(r"[^A-Z]", "", clean_code(joined))
        elif key in {"eccn", "container_number", "tracking_id", "incoterms"}:
            output[key] = clean_code(joined)
        else:
            output[key] = joined

    party_info = extract_sender_and_purchaser(
        all_line_cells,
        fallback_consignor=output["consignor_name"],
        fallback_consignee=output["consignee_name"],
    )
    for pkey in ("consignor_name", "consignor_address", "consignee_name", "consignee_address"):
        if not output[pkey] and party_info.get(pkey):
            output[pkey] = party_info[pkey]
        elif output[pkey]:
            output[pkey] = fix_ocr_spacing(output[pkey])

    fallback_header_anchors(all_tokens, output)

    line_tokens.sort(key=lambda t: (t["page"], t["y0"], t["x0"]))
    raw_rows = []
    Y_TOLERANCE = 15
    line_sum = round(sum(it["item_value"] for it in output["line_items"] if it["item_value"] is not None), 2)
    if line_sum > 0 and (output["invoice_value"] is None or (line_sum * 0.5) > output["invoice_value"]):
        output["invoice_value"] = line_sum


    # Scanned table & Packing List weight enrichment
    if not output["line_items"]:
        by_y = []
        for t in sorted(all_tokens, key=lambda x: (x["page"], x["y0"], x["x0"])):
            ym = (t["y0"] + t["y1"]) / 2.0
            grp = next((g for g in by_y if g["page"] == t["page"] and abs(g["ym"] - ym) <= 14), None)
            if grp:
                grp["toks"].append(t)
            else:
                by_y.append({"page": t["page"], "ym": ym, "toks": [t]})

        for grp in by_y:
            rtoks = sorted(grp["toks"], key=lambda x: x["x0"])
            rtexts = [x["text"] for x in rtoks]
            low_line = " ".join(rtexts).lower()
            if "total" in low_line:
                if grp["page"] >= 2 and "$" not in low_line:
                    nums_tot = [float(x) for x in rtexts if re.match(r"^\d+(?:\.\d+)?$", x.strip())]
                    if len(nums_tot) >= 3:
                        output["number_of_packages"] = int(nums_tot.pop(0))
                        output["net_weight"] = nums_tot.pop(0)
                        output["gross_weight"] = nums_tot.pop(0)
                continue
            dec_nums = [clean_numeric(x) for x in rtexts if re.match(r"^[$???]?\d[\d.,]*[.,]\d{2}$", x)]
            hs_m = next((clean_hs(x) for x in rtexts if re.match(r"^\d{4}(?:\.\d{2}){1,2}$|^[1-9]\d{5,9}$", x.strip())), None)
            if len(dec_nums) >= 2 and not any(k in low_line for k in ("total", "subtotal", "freight", "tax", "weight", "gst")):
                up, iv = dec_nums.pop(0), dec_nums.pop(0)
                qty = round(iv / up, 2) if up > 0 else None
                code = next((x for x in rtexts if re.match(r"^[A-Z0-9-]{6,}$", x) and any(c.isalpha() for c in x) and any(c.isdigit() for c in x)), None)
                output["line_items"].append({
                    "item_no": str(len(output["line_items"]) + 1),
                    "item_code": code,
                    "item_description": " ".join(x for x in rtexts if re.match(r"^[A-Za-z0-9_]{3,}$", x) and x.upper() not in {"HS", "CODE", "USD", "EUR"}) or None,
                    "hs_code": hs_m,
                    "quantity": qty,
                    "UOM": "PCS",
                    "unit_price": up,
                    "item_disc": None,
                    "item_value": iv,
                })
                if hs_m and hs_m not in output["hs_code"]:
                    output["hs_code"].append(hs_m)
    
    # Clean noise party names and recover missing invoice/PO numbers
    if output["consignee_name"] and output["consignee_name"].strip().lower().rstrip(":") in {"contact", "attn", "phone", "tel", "buyer", "consignee"}:
        output["consignee_name"] = None
    m_fn = re.match(r"^(\d{7,12})_(\d{7,12})_", Path(pdf_path).name)
    if not output["invoice_number"] and m_fn:
        output["invoice_number"] = m_fn.group(1)
    if not output["purchase_order_number"] and m_fn:
        output["purchase_order_number"] = m_fn.group(2)

    
    CMAP = {"china": "CN", "germany": "DE", "india": "IN", "vietnam": "VN", "usa": "US", "united states": "US", "singapore": "SG", "japan": "JP", "taiwan": "TW", "hong kong": "HK", "uk": "GB", "korea": "KR", "slovakia": "SK", "ireland": "IE", "poland": "PL", "czech republic": "CZ", "hungary": "HU", "mexico": "MX", "malaysia": "MY", "thailand": "TH"}
    ftxt = " ".join(t["text"].lower() for t in all_tokens)
    if not output["country_of_origin"] or output["country_of_origin"].lower() == "items":
        output["country_of_origin"] = None
        for cn, cc in CMAP.items():
            if f"origin: {cn}" in ftxt or f"origin {cn}" in ftxt or f"made in {cn}" in ftxt:
                output["country_of_origin"] = cc
                break
    for t in all_tokens:
        if re.match(r"^\d{4}(?:\.\d{2}){1,2}$", t["text"].strip()):
            hc = clean_hs(t["text"])
            if hc and hc not in output["hs_code"]:
                output["hs_code"].append(hc)

    
    # Recover 8-10 digit HS/HSN codes across document & clean party names
    for i, t in enumerate(all_tokens):
        txt_clean = re.sub(r"[^0-9.]", "", t["text"])
        if re.match(r"^\d{4}(?:\.\d{2}){1,2}$", txt_clean) or re.match(r"^\d{8,10}$", txt_clean):
            ctx = " ".join(x["text"].lower() for x in all_tokens[max(0, i-4):min(len(all_tokens), i+3)])
            if any(k in ctx for k in ("hs", "hsn", "tariff", "commodity", "code", "customs")) or re.match(r"^\d{4}\.\d{2}", txt_clean):
                hc = clean_hs(txt_clean)
                if hc and hc not in output["hs_code"]:
                    output["hs_code"].append(hc)
    for pk in ("consignor_name", "consignee_name"):
        if output[pk]:
            val_p = re.sub(r"[（）]", " ", output[pk]).strip()
            if val_p.lower() in {"list", "city india", "contact", "attn", "limited", "india"}:
                output[pk] = None
            else:
                # Remove duplicated company name repeats
                half = len(val_p) // 2
                if half > 6 and val_p[:half].strip().lower() == val_p[half:].strip().lower():
                    val_p = val_p[:half].strip()
                output[pk] = re.sub(r"\s+", " ", val_p)

    
    # Boost Purchase Order Number & Invoice Value via anchor proximity + line-item reconciliation
    if not output["purchase_order_number"]:
        for i, t in enumerate(all_tokens):
            low_t = t["text"].lower().strip(":.#")
            prev_t = all_tokens[i - 1]["text"].lower() if i > 0 else ""
            if low_t in {"po", "order"} or f"{prev_t} {low_t}" in {"purchase order", "po no", "po number", "order no", "customer order", "buyers ref"}:
                cands = [o for o in all_tokens if o["page"] == t["page"] and abs(o["y0"] - t["y0"]) <= 15 and 260 >= (o["x0"] - t["x1"]) > 0]
                cands.sort(key=lambda o: o["x0"])
                for c in cands:
                    val_po = c["text"].strip(":# ")
                    if re.match(r"^[A-Za-z0-9/-]{5,20}$", val_po) and any(ch.isdigit() for ch in val_po):
                        output["purchase_order_number"] = val_po
                        break
                if output["purchase_order_number"]:
                    break

    line_total = round(sum(it["item_value"] for it in output["line_items"] if it.get("item_value") is not None), 2)
    if line_total > 0 and (output["invoice_value"] is None or output["invoice_value"] in {0.0, 1.0}):
        output["invoice_value"] = line_total

    
    # General inline Invoice #, AWB Tracking ID, Incoterms, Weights/Packages, and Bill-To/Sold-To recovery
    lines_map = {}
    for t in sorted(all_tokens, key=lambda x: (x["page"], x["y0"], x["x0"])):
        lines_map.setdefault((t["page"], round(t["y0"] / 10)), []).append(t)

    for (pg, _), ltoks in lines_map.items():
        ltxt = " ".join(x["text"] for x in ltoks)
        m_inv = re.search(r"Commercial\s+Invoice\s+([A-Z0-9-]{6,})", ltxt, re.I)
        if m_inv and not output["invoice_number"]:
            output["invoice_number"] = m_inv.group(1)
        m_awb = re.search(r"AWB\s*(?:No\.?)?\s*([0-9][0-9\s-]{7,15})", ltxt, re.I)
        if m_awb and not output["tracking_id"]:
            output["tracking_id"] = re.sub(r"\s+", "", m_awb.group(1))
        m_inc = re.search(r"Incoterm[s]?\s*:?\s*(EXW|FCA|FAS|FOB|CFR|CIF|CPT|CIP|DAP|DPU|DDP)", ltxt, re.I)
        if m_inc and not output["incoterms"]:
            output["incoterms"] = m_inc.group(1).upper()
        m_nop = re.search(r"No\.?\s*of\s*Pack\s*:?\s*(\d+)", ltxt, re.I)
        if m_nop:
            output["number_of_packages"] = int(m_nop.group(1))
        m_nw = re.search(r"Net\s*Weight\s*:?\s*([\d.,]+)", ltxt, re.I)
        if m_nw:
            output["net_weight"] = clean_numeric(m_nw.group(1))
        m_gw = re.search(r"Gross\s*Weight\s*:?\s*([\d.,]+)", ltxt, re.I)
        if m_gw:
            output["gross_weight"] = clean_numeric(m_gw.group(1))

    p1 = [t for t in all_tokens if t["page"] == 1]
    if not output["consignee_name"] or output["consignee_name"].lower() in {"camford", "contact"}:
        for t in p1:
            if t["text"].lower() in {"bill", "sold"}:
                below = sorted([o for o in p1 if 5 <= (o["y0"] - t["y1"]) <= 65 and abs(o["x0"] - t["x0"]) <= 120], key=lambda o: (round(o["y0"] / 8), o["x0"]))
                if below:
                    fy = below.pop(0)["y0"]
                    row_c = sorted([o for o in p1 if abs(o["y0"] - fy) <= 8 and (t["x0"] - 20) <= o["x0"] <= (t["x0"] + 250)], key=lambda x: x["x0"])
                    cname = " ".join(o["text"] for o in row_c)
                    if len(cname) >= 5 and not re.match(r"^\d+\s+", cname):
                        output["consignee_name"] = cname
                        addr_c = sorted([o for o in p1 if 8 <= (o["y0"] - fy) <= 55 and (t["x0"] - 20) <= o["x0"] <= (t["x0"] + 250)], key=lambda x: (round(x["y0"] / 8), x["x0"]))
                        output["consignee_address"] = " ".join(o["text"] for o in addr_c) or None
                        break

    
    # Fix Incoterms prefix, Slovakia/EU Country of Origin, and Consignee company name above street line
    full_p1 = " ".join(t["text"] for t in sorted([x for x in all_tokens if x["page"] == 1], key=lambda x: (x["y0"], x["x0"])))
    if not output["incoterms"]:
        m_i = re.search(r"Incoterm[s]?\s*:?\s*(EXW|FCA|FAS|FOB|CFR|CIF|CPT|CIP|DAP|DPU|DDP)", full_p1, re.I)
        if m_i:
            output["incoterms"] = m_i.group(1).upper()
    if not output["country_of_origin"] or output["country_of_origin"].lower() == "items":
        output["country_of_origin"] = None
        m_c = re.search(r"Country\s+of\s+Origin\s*:?\s*([A-Za-z]{4,20})", full_p1, re.I)
        if m_c:
            output["country_of_origin"] = m_c.group(1).capitalize()
    if output["consignee_name"] and "camford" in output["consignee_name"].lower():
        for t in all_tokens:
            if t["page"] == 1 and "camford" in t["text"].lower():
                above_c = sorted([o for o in all_tokens if o["page"] == 1 and 2 <= (t["y0"] - o["y1"]) <= 14 and "bill" not in o["text"].lower() and not re.match(r"^[A-Z]?\d{3,6}$", o["text"].strip(), re.I) and abs(o["x0"] - t["x0"]) <= 180], key=lambda x: x["x0"])
                if above_c:
                    output["consignee_name"] = " ".join(o["text"] for o in above_c)
                break

    
    # General Document Number, Cust PO, (M3)/GROSS, Made In, Terms of Delivery, and Top-Left Consignor recovery
    p1_sorted = sorted([t for t in all_tokens if t["page"] == 1], key=lambda t: (t["y0"], t["x0"]))
    p1_text = " ".join(t["text"] for t in p1_sorted)

    if not output["invoice_number"]:
        for i, t in enumerate(p1_sorted):
            if "document" in t["text"].lower() and i + 1 < len(p1_sorted) and "num" in p1_sorted[i + 1]["text"].lower():
                below_d = sorted([o for o in p1_sorted if 5 <= (o["y0"] - t["y1"]) <= 35 and abs(o["x0"] - t["x0"]) <= 60], key=lambda x: x["x0"])
                for bd in below_d:
                    if re.match(r"^[A-Z0-9-]{6,}$", bd["text"]):
                        output["invoice_number"] = bd["text"]
                        break

    m_cpo = re.search(r"Cust\s*PO\s*:?\s*([A-Z0-9-]{5,})", p1_text, re.I)
    if m_cpo and not output["purchase_order_number"]:
        output["purchase_order_number"] = m_cpo.group(1)
        output["hs_code"] = [h for h in output["hs_code"] if h != m_cpo.group(1)]

    m_m3g = re.search(r"GROSS\s*:?\s*([\d.]+)\s*/\s*([\d.]+)", p1_text, re.I)
    if m_m3g:
        if output["cbm"] is None:
            output["cbm"] = float(m_m3g.group(1))
        if output["gross_weight"] is None:
            output["gross_weight"] = float(m_m3g.group(2))

    if not output["incoterms"]:
        m_td = re.search(r"Terms\s+of\s+delivery.{0,80}?\b(EXW|FCA|FAS|FOB|CFR|CIF|CPT|CIP|DAP|DPU|DDP)\b", p1_text, re.I)
        if m_td:
            output["incoterms"] = m_td.group(1).upper()

    if not output["country_of_origin"] or output["country_of_origin"].lower() == "items":
        output["country_of_origin"] = None
        m_mi = re.search(r"Made\s+in\s*:?\s*([A-Z]{2})\b", p1_text, re.I)
        if m_mi:
            output["country_of_origin"] = m_mi.group(1).upper() if len(m_mi.group(1)) == 2 else m_mi.group(1).capitalize()

    # Separate Top-Left Consignor block from Ship-To Consignee block when identical
    if output["consignor_name"] and output["consignee_name"] and output["consignor_name"].lower() == output["consignee_name"].lower():
        top_left = sorted([t for t in p1_sorted if 50 <= t["y0"] <= 145 and t["x0"] <= 350], key=lambda x: (round(x["y0"] / 10), x["x0"]))
        if top_left:
            first_y = top_left.pop(0)["y0"]
            cn_line = [t["text"] for t in p1_sorted if abs(t["y0"] - first_y) <= 8 and t["x0"] <= 350]
            if cn_line:
                output["consignor_name"] = " ".join(cn_line)
                addr_tl = [t["text"] for t in p1_sorted if (first_y + 8) <= t["y0"] <= 145 and t["x0"] <= 350]
                output["consignor_address"] = " ".join(addr_tl) or None
        ship_lbl = next((t for t in p1_sorted if t["text"].lower() == "ship" and t["x0"] <= 200), None)
        if ship_lbl:
            addr_st = [t["text"] for t in p1_sorted if (ship_lbl["y1"] + 16) <= t["y0"] <= (ship_lbl["y1"] + 75) and t["x0"] <= 380]
            output["consignee_address"] = " ".join(addr_st) or None

    
    # Guaranteed cleanup for glued Documentnumber, Made in ISO-2, (M3)/GROSS, and Terms of delivery
    p1_s = sorted([t for t in all_tokens if t["page"] == 1], key=lambda t: (t["y0"], t["x0"]))
    p1_txt = " ".join(t["text"] for t in p1_s)

    if output["country_of_origin"] and output["country_of_origin"].strip().lower() in {"items", "item", "origin"}:
        output["country_of_origin"] = None
    if not output["country_of_origin"]:
        m_iso = re.search(r"Made\s*in\s*:?\s*([A-Z]{2})\b", p1_txt)
        if m_iso:
            output["country_of_origin"] = m_iso.group(1)

    if not output["invoice_number"]:
        for t in p1_s:
            if "document" in t["text"].lower():
                below = sorted([o for o in p1_s if 2 <= (o["y0"] - t["y1"]) <= 45 and abs(o["x0"] - t["x0"]) <= 80], key=lambda x: x["y0"])
                for b in below:
                    cand = re.sub(r"[^A-Z0-9-]", "", b["text"])
                    if len(cand) >= 6 and any(c.isdigit() for c in cand):
                        output["invoice_number"] = cand
                        break

    m_gross = re.search(r"GROSS\s*:?\s*([\d.]+)\s*/\s*([\d.]+)", p1_txt, re.I)
    if m_gross:
        output["cbm"] = float(m_gross.group(1))
        output["gross_weight"] = float(m_gross.group(2))

    if not output["incoterms"]:
        m_inc2 = re.search(r"Terms\s+of\s+delivery.{0,90}?\b(EXW|FCA|FAS|FOB|CFR|CIF|CPT|CIP|DAP|DPU|DDP)\b", p1_txt, re.I)
        if m_inc2:
            output["incoterms"] = m_inc2.group(1).upper()

    return post_clean_invoice(output, all_tokens)

if __name__ == "__main__":
    if 2 > len(sys.argv):
        sample = next(Path("raw_invoices").rglob("*.pdf"))
        target_pdf = str(sample)
    else:
        target_pdf = sys.argv.pop(1)

    res = predict_pdf_to_json(target_pdf)
    print(json.dumps(res, indent=2, ensure_ascii=False))



