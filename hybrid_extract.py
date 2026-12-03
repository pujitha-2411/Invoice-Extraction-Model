import json
import re
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from step1_ocr_reader import extract_document_tokens
from main_pipeline import HeadlessInvoicePipeline, OUTPUT_FOLDER, _group_cells, _extract_line_items, _valid_for_field
from custom_extract import extract_party_block

MODEL_DIR = Path("models/invoice_ner_portable")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
UOM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(EA|PCS|PC|SET|SETS|NOS|UNIT|UNITS|KG|KGS|BOX|BOXES|PALLET|PALLETS|MTR|ROLL)\b", re.I)

NER_TO_SCHEMA = {
    "INVOICE_NUMBER": "invoice_number",
    "INVOICE_DATE": "invoice_date",
    "INVOICE_VALUE": "invoice_value",
    "CURRENCY": "currency",
    "CONSIGNOR_NAME": "consignor_name",
    "CONSIGNEE_NAME": "consignee_name",
    "PO_NUMBER": "po_number",
    "HS_CODE": "hs_code",
    "COUNTRY_OF_ORIGIN": "country_of_origin",
    "INCOTERMS": "incoterms",
}


class HybridNERPredictor:
    def __init__(self):
        self.enabled = MODEL_DIR.exists()
        if self.enabled:
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, fix_mistral_regex=True)
            self.model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR).to(DEVICE)
            self.model.eval()
            self.id2label = self.model.config.id2label

    @torch.no_grad()
    def predict_page(self, page_dict: dict) -> dict[str, str]:
        if not self.enabled:
            return {}
        words = [t["text"] for t in page_dict["tokens"] if t.get("text")]
        boxes = [t.get("bbox") or t.get("box") or [0, 0, 0, 0] for t in page_dict["tokens"] if t.get("text")]
        if not words:
            return {}
        enc = self.tokenizer(words, is_split_into_words=True, truncation=True, max_length=512, padding="max_length", return_tensors="pt")
        word_ids = enc.word_ids(batch_index=0)
        aligned_boxes = [[0, 0, 0, 0] if wid is None else [max(0, min(1000, int(v))) for v in boxes[wid]] for wid in word_ids]
        out = self.model(
            input_ids=enc["input_ids"].to(DEVICE),
            attention_mask=enc["attention_mask"].to(DEVICE),
            bbox=torch.tensor([aligned_boxes], dtype=torch.long, device=DEVICE),
        )
        preds = out.logits.argmax(dim=-1).squeeze(0).cpu().tolist()
        spans: list[tuple[str, list[str]]] = []
        cur_ent, cur_toks, seen = None, [], set()
        for idx, wid in enumerate(word_ids):
            if wid is None or wid in seen:
                continue
            seen.add(wid)
            tag = self.id2label.get(preds[idx], "O")
            if tag != "O" and "-" in tag:
                prefix, ent = tag.split("-", 1)
                if prefix == "B" or ent != cur_ent:
                    if cur_ent and cur_toks:
                        spans.append((cur_ent, cur_toks))
                    cur_ent, cur_toks = ent, [words[wid]]
                else:
                    cur_toks.append(words[wid])
            else:
                if cur_ent and cur_toks:
                    spans.append((cur_ent, cur_toks))
                cur_ent, cur_toks = None, []
        if cur_ent and cur_toks:
            spans.append((cur_ent, cur_toks))

        merged: dict[str, str] = {}
        for ent, toks in spans:
            field = NER_TO_SCHEMA.get(ent)
            if not field or field in merged:
                continue
            cand = " ".join(toks).strip(" :#-")
            if field == "hs_code" and not re.match(r"^\d{6,10}$", cand):
                continue
            if field == "currency" and not re.match(r"^[A-Z]{3}$", cand):
                continue
            if field == "invoice_number" and cand.startswith("852-"):
                continue
            if _valid_for_field(field, cand):
                merged[field] = cand
        return merged


def parse_num(val: str | None) -> float | None:
    if not val:
        return None
    s = re.sub(r"[^0-9.,']", "", str(val)).replace("'", "")
    if re.match(r"^\d{1,3}(?:\.\d{3})+,\d{2}$", s) or re.match(r"^\d+,\d{2}$", s):
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        return float(s) if s else None
    except ValueError:
        return None
def extract_sub_invoices(pdf_path: Path, pipeline: HeadlessInvoicePipeline, ner: HybridNERPredictor) -> list[dict]:
    pages = extract_document_tokens(str(pdf_path))
    full_text = "\n".join(t["text"] for p in pages for t in p["tokens"])
    base_res = pipeline.process_file(str(pdf_path))
    base_hdr = base_res["invoices"][0]["data"] if base_res["invoices"] else {}

    consignor_name = re.sub(r"^(?:Commercial|Customs|Tax)\s+Invoice\s+", "", str(base_hdr.get("consignor_name") or ""), flags=re.I).strip() or None
    consignee_name = str(base_hdr.get("consignee_name") or "").strip() or None

    all_cells = [(p["page"], c) for p in pages for c in _group_cells(p["tokens"]) if c["text"].strip()]

    def _get_addr_2d(party: str | None, is_consignee: bool = False) -> str | None:
        if not party:
            return None
        key = re.sub(r"[^a-z0-9]+", " ", party.lower()).strip()
        if not key:
            return None
        matches = []
        for pg, anchor in all_cells:
            anc_norm = re.sub(r"[^a-z0-9]+", " ", anchor["text"].lower()).strip()
            pos = anc_norm.find(key[:18])
            if anchor["y0"] <= 480 and pos != -1:
                ax0 = ((anchor["x0"] + anchor["x1"]) / 2) if pos > max(4, len(anc_norm) // 3) else anchor["x0"]
                matches.append((pg, ax0, anchor["y0"]))
        if is_consignee and len(matches) > 1:
            matches.sort(key=lambda item: (-item[1], item[0], item[2]))
        for pg, ax0, ay0 in matches:
            col_cells = [
                c for pg2, c in all_cells
                if pg2 == pg and ay0 < c["y0"] <= (ay0 + 150) and (ax0 - 15) <= c["x0"] <= (ax0 + 95)
            ]
            col_cells.sort(key=lambda c: c["y0"])
            kept = []
            for c in col_cells[:8]:
                txt = c["text"].strip(" ,")
                anc_norm2 = re.sub(r"[^a-z0-9]+", " ", txt.lower()).strip()
                if re.search(r"^(?:Contact|Phone|Fax|Email|For\s+inquir|Sold\s+To|Ship\s+To|Bill\s+To|Consignee|Shipper|Seller|Buyer|Item\b|Invoice\s*No|Reference)", txt, re.I):
                    break
                if re.search(r"\b(?:Limited|Ltd\.?|Pvt\.?|Private|Inc\.?)\b", txt, re.I) and "logistics" not in txt.lower() and "properties" not in txt.lower() and key[:10] not in anc_norm2:
                    break
                txt = re.sub(r"\bLETTER\s+OF\s+CREDIT\s+NO\.?\s*,?\s*", "", txt, flags=re.I).strip(" ,")
                if txt:
                    kept.append(txt)
                if re.search(r"\b(?:INDIA|HONG\s*KONG|CHINA|GERMANY|USA|U\.S\.A\.?|SINGAPORE|JAPAN|TAIWAN|\d{5,6})\b", txt, re.I) and len(kept) >= 2:
                    break
            if kept:
                return ", ".join(kept)
        return None
        clean_party = re.sub(r"\b(?:Ind|India|Pvt|Ltd|Limited|Inc)\b", "", party, flags=re.I)
        key = re.sub(r"[^a-z0-9]+", " ", clean_party.lower()).strip()
        if not key:
            return None
        for pg, anchor in all_cells:
            anc_norm = re.sub(r"[^a-z0-9]+", " ", anchor["text"].lower()).strip()
            pos = anc_norm.find(key[:18])
            if anchor["y0"] <= 450 and pos != -1:
                ax0 = ((anchor["x0"] + anchor["x1"]) / 2) if pos > max(4, len(anc_norm) // 3) else anchor["x0"]
                ay0 = anchor["y0"]
                col_cells = [
                    c for pg2, c in all_cells
                    if pg2 == pg and ay0 < c["y0"] <= (ay0 + 140) and abs(c["x0"] - ax0) <= 50
                ]
                col_cells.sort(key=lambda c: c["y0"])
                kept = []
                for c in col_cells[:8]:
                    txt = c["text"].strip(" ,")
                    anc_norm2 = re.sub(r"[^a-z0-9]+", " ", txt.lower()).strip()
                    if re.search(r"^(?:Contact|Phone|Fax|Email|For\s+inquir|Sold\s+To|Ship\s+To|Bill\s+To|Consignee|Shipper|Seller|Buyer|Item\b|Invoice\s*No|Reference)", txt, re.I):
                        break
                    if re.search(r"\b(?:Limited|Ltd\.?|Pvt\.?|Private|Inc\.?)\b", txt, re.I) and "logistics" not in txt.lower() and "properties" not in txt.lower() and key[:10] not in anc_norm2:
                        break
                    txt = re.sub(r"\bLETTER\s+OF\s+CREDIT\s+NO\.?\s*,?\s*", "", txt, flags=re.I).strip(" ,")
                if txt:
                    kept.append(txt)
                    if re.search(r"\b(?:INDIA|HONG\s*KONG|CHINA|GERMANY|USA|U\.S\.A\.?|SINGAPORE|JAPAN|TAIWAN|\d{5,6})\b", txt, re.I) and len(kept) >= 2:
                        break
                if kept:
                    return ", ".join(kept)
        return None
        key = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", re.sub(r"\b(?:Ind|India|Pvt|Ltd|Limited|Inc)\b", "", party, flags=re.I))).strip().lower()
        for pg, anchor in all_cells:
            if anchor["y0"] <= 450 and key and key[:15] in anchor["text"].lower():
                ax0, ay0 = anchor["x0"], anchor["y0"]
                col_cells = [
                    c for pg2, c in all_cells
                    if pg2 == pg and ay0 < c["y0"] <= (ay0 + 135) and abs(c["x0"] - ax0) <= 45
                ]
                col_cells.sort(key=lambda c: c["y0"])
                kept = []
                for c in col_cells[:8]:
                    txt = c["text"].strip(" ,")
                    anc_norm2 = re.sub(r"[^a-z0-9]+", " ", txt.lower()).strip()
                    if re.search(r"^(?:Contact|Phone|Fax|Email|For\s+inquir|Sold\s+To|Ship\s+To|Bill\s+To|Consignee|Shipper|Seller|Buyer|Item\b|Invoice\s*No|Reference)", txt, re.I):
                        break
                    if re.search(r"\b(?:Limited|Ltd\.?|Pvt\.?|Private|Inc\.?)\b", txt, re.I) and "logistics" not in txt.lower():
                        break
                    txt = re.sub(r"\bLETTER\s+OF\s+CREDIT\s+NO\.?\s*,?\s*", "", txt, flags=re.I).strip(" ,")
                if txt:
                    kept.append(txt)
                    if re.search(r"\b(?:INDIA|HONG\s*KONG|CHINA|GERMANY|USA|U\.S\.A\.?|SINGAPORE|JAPAN|TAIWAN|\d{5,6})\b", txt, re.I) and len(kept) >= 2:
                        break
                if kept:
                    return ", ".join(kept)
        return None

    consignor_addr = _get_addr_2d(consignor_name)
    consignee_addr = _get_addr_2d(consignee_name, is_consignee=True)
    po_no = str(base_hdr.get("po_number") or "")

    groups: list[dict] = []
    for p in pages:
        cells = _group_cells(p["tokens"])
        p_text = " ".join(c["text"] for c in cells)
        ner_p = ner.predict_page(p)

        inv_candidates = re.findall(r"\bInvoice\s*(?:No\.?|Number|Num|#)\s*[:#]?[\s\S]{0,45}?\b([A-Z0-9][A-Z0-9/-]{5,20})\b", p_text, re.I)
        inv_no = next((c for c in inv_candidates if c != po_no and any(ch.isdigit() for ch in c)), None)
        if not inv_no and ner_p.get("invoice_number") and ner_p["invoice_number"] != po_no:
            inv_no = ner_p["invoice_number"]

        items = _extract_line_items(cells)
        if not inv_no and re.search(r"\bPacking\s+List\b", p_text, re.I) and len(pages) > 3:
            continue

        if not groups or (inv_no and groups[-1]["inv_no"] and inv_no != groups[-1]["inv_no"]):
            groups.append({"inv_no": inv_no or base_hdr.get("invoice_number"), "pages": [p["page"]], "text": p_text, "ner": ner_p, "items": items})
        else:
            if inv_no and not groups[-1]["inv_no"]:
                groups[-1]["inv_no"] = inv_no
            groups[-1]["pages"].append(p["page"])
            groups[-1]["text"] += "\n" + p_text
            groups[-1]["items"].extend(items)
            for k, v in ner_p.items():
                groups[-1]["ner"].setdefault(k, v)

    if len(groups) > 2 and next(iter(groups))["pages"] == list((1,)) and not re.search(r"\bInvoice\s*(?:No\.?|Number|#)", next(iter(groups))["text"], re.I):
        groups = groups[1:]

    output_invoices: list[dict] = []
    for grp in groups:
        g_txt = grp["text"]
        g_ner = grp["ner"]
        m_dt = re.search(r"\b(\d{1,2}[-/.](?:[A-Za-z]{3,9}|\d{1,2})[-/.]\d{2,4})\b", g_txt)
        inv_date = g_ner.get("invoice_date") or (m_dt.group(1) if m_dt else base_hdr.get("invoice_date"))

        m_tot = re.search(r"(?:Total\s*(?:Amount|Value|Price)?|Grand\s*Total)\s*[:#]?\s*(?:USD|EUR|GBP|INR|CNY)?\s*[\$\u20ac\u00a3\u20b9]?\s*(\d[\d.,']*[.,]\d{2})\b", g_txt, re.I)
        if m_tot:
            inv_val = parse_num(m_tot.group(1))
        elif grp["items"]:
            inv_val = round(sum((it.get("amount") or 0.0) for it in grp["items"]), 2)
        else:
            inv_val = parse_num(g_ner.get("invoice_value")) or base_hdr.get("invoice_value")

        m_hs8 = re.search(r"(?<![.\d])(84\d{6}|85\d{6}|90\d{6}|38\d{6}|39\d{6}|81\d{6})(?![.\d])", g_txt)
        cand_hs = g_ner.get("hs_code") or base_hdr.get("hs_code")
        if cand_hs and (str(cand_hs) in {grp["inv_no"], po_no} or len(str(cand_hs)) != 8):
            cand_hs = None
        hdr_hs = cand_hs or (m_hs8.group(1) if m_hs8 else None)
        m_coo = re.search(r"\b(?:Origin|CoO)\s*[:#-]?\s*([A-Z]{2}|[A-Za-z]{4,20})\b", g_txt, re.I)
        hdr_coo = g_ner.get("country_of_origin") or (m_coo.group(1).upper() if m_coo and m_coo.group(1).lower() not in {"of", "goods", "destination"} else base_hdr.get("country_of_origin"))

        custom_items = []
        qc_matches = list(re.finditer(
            r"(?:^|\s)(\d+\.\d+)\s+(\d{8,10})\s+(\d{8,13})\s+\d+(?:\.\d+)?\s+\d+(?:\.\d+)?\s+(\d+)\s+(\d+\.\d{2,6})\s+(\d[\d.,]*\.\d{2})\b",
            g_txt,
        ))
        if qc_matches:
            for m_i, m_qc in enumerate(qc_matches):
                blk_start = max(0, m_qc.start() - 220)
                blk_end = qc_matches[m_i + 1].start() if (m_i + 1) < len(qc_matches) else min(len(g_txt), m_qc.end() + 450)
                blk = g_txt[blk_start:blk_end]
                fwd = g_txt[m_qc.end():blk_end]
                m_det = re.search(r"ITEM\s*DETAIL\s*:?\s*([\s\S]{8,240}?)(?=\b(?:CoO|COW|Coo|QUANTITY|CUSTOMER\s*PART|LICENSE|EXPORT\s*HS)\b|\d+\.\d+\s+\d{8}|$)", fwd, re.I)
                m_part = re.search(r"CUSTOMER\s*PART\s*NO\.?\s*:?[ \t]+([A-Z0-9-]{5,20})\b", fwd, re.I)
                m_coo_i = re.search(r"\b(?:CoO|COW|Coo)\b[\s\S]{0,65}?\b(TW|US|CN|DE|JP|GB|IN|SG|KR|CH|ES|BG)\b", fwd)
                m_hs_i = re.search(r"EXPORT\s*HS\s*:?\s*(\d{8,10})\b", blk, re.I)
                det_raw = re.sub(r"\s+", " ", m_det.group(1)).strip() if m_det else ""
                part_no = (m_part.group(1) if (m_part and m_part.group(1).upper() != "LICENSE") else None) or (next(iter(det_raw.split("/"))).strip() if "/" in det_raw else m_qc.group(3))
                desc_txt = (det_raw.split("/", 1)[-1].strip() if "/" in det_raw else det_raw) or f"Part {part_no} (PO {m_qc.group(2)})"
                custom_items.append({
                    "invoice no": grp["inv_no"],
                    "invoice date": inv_date,
                    "invoice value": inv_val,
                    "consignee": consignee_name,
                    "consignee address": consignee_addr,
                    "consignor": consignor_name,
                    "consignor address": consignor_addr,
                    "country of origin": m_coo_i.group(1) if m_coo_i else hdr_coo,
                    "unit price": round(float(m_qc.group(5)), 4),
                    "item description": desc_txt,
                    "quantity": float(m_qc.group(4)),
                    "item value": parse_num(m_qc.group(6)),
                    "item code": part_no,
                    "UOM": "EA",
                    "hs/tariff no": m_hs_i.group(1) if m_hs_i else hdr_hs,
                    "currency": g_ner.get("currency") or base_hdr.get("currency"),
                    "incoterms": g_ner.get("incoterms") or base_hdr.get("incoterms"),
                })
        for idx_li, li in enumerate([] if qc_matches else (grp["items"] or [{}])):
            raw_desc = li.get("description") or ""
            uom_hits = UOM_RE.findall(raw_desc)
            qty_str, uom_str = uom_hits[-1] if uom_hits else (None, None)
            mat_code = li.get("material_no")
            item_hs, item_coo = li.get("hs_code"), li.get("country_of_origin")
            if mat_code:
                m_blk = re.search(re.escape(mat_code) + r"[\s\S]{0,260}?(?=\b\d{1,3}\s+[A-Z0-9][A-Z0-9.-]{4,18}\b|Total\s+Value|$)", g_txt)
                if m_blk:
                    blk = m_blk.group(0)
                    m_sub_coo = re.search(r"Country\s+Of\s+Origin\s*:?\s*([A-Z]{2})\b", blk, re.I)
                    m_sub_hs = re.search(r"Commodity\s+Code\s*:?\s*(\d{6,10})\b", blk, re.I)
                    if m_sub_coo:
                        item_coo = m_sub_coo.group(1).upper()
                    if m_sub_hs:
                        item_hs = m_sub_hs.group(1)
            clean_desc = re.sub(r"^\d{1,4}\s+(?:" + re.escape(mat_code) + r"\s+)?" if mat_code else r"^\d{1,4}\s+", "", raw_desc).strip()
            clean_desc = re.sub(r"\s+\d+(?:\.\d+)?\s+(?:EA|PCS|PC|SET|SETS|NOS|UNIT|UNITS|KG|KGS)\s+[\d.,]+\s+[A-Z]{3}\s+[\d.,]+\s+[A-Z]{3}$", "", clean_desc, flags=re.I).strip()
            custom_items.append({
                "invoice no": grp["inv_no"],
                "invoice date": inv_date,
                "invoice value": inv_val,
                "consignee": consignee_name,
                "consignee address": consignee_addr,
                "consignor": consignor_name,
                "consignor address": consignor_addr,
                "country of origin": item_coo or hdr_coo,
                "unit price": li.get("unit_price"),
                "item description": clean_desc or raw_desc or None,
                "quantity": float(qty_str) if qty_str else li.get("quantity"),
                "item value": li.get("amount"),
                "item code": mat_code,
                "UOM": uom_str.upper() if uom_str else None,
                "hs/tariff no": item_hs or hdr_hs,
                "currency": g_ner.get("currency") or base_hdr.get("currency"),
                "incoterms": g_ner.get("incoterms") or base_hdr.get("incoterms"),
            })
        deduped = []
        seen_keys = set()
        for idx_sig, ci in enumerate(custom_items):
            sig = (idx_sig, ci.get("item code"), ci.get("quantity"), ci.get("item value"))
            if sig not in seen_keys:
                seen_keys.add(sig)
                deduped.append(ci)
        custom_items = deduped
        output_invoices.append({
            "invoice_no": grp["inv_no"],
            "pages": grp["pages"],
            "invoice_value": inv_val,
            "line_items_count": len(grp["items"]),
            "records": custom_items,
        })
    return output_invoices


def get_targets() -> list[Path]:
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        return sorted(p.glob("*.pdf")) if p.is_dir() else [p]
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    files = filedialog.askopenfilenames(title="Select Commercial Invoice PDF(s)", filetypes=[("PDF files", "*.pdf")])
    root.destroy()
    return [Path(f) for f in files]


def main():
    pdfs = get_targets()
    if not pdfs:
        print("No files selected.")
        return
    pipeline = HeadlessInvoicePipeline()
    ner = HybridNERPredictor()
    all_batch_nested = []
    for pdf_path in pdfs:
        inv_groups = extract_sub_invoices(pdf_path, pipeline, ner)
        flat_records = [r for g in inv_groups for r in g["records"]]
        flat_keys = (
            "invoice no", "invoice date", "invoice value",
            "consignee", "consignee address", "consignor", "consignor address",
            "country of origin", "unit price", "item description",
            "quantity", "item value", "item code", "UOM",
            "hs/tariff no", "currency", "incoterms",
        )
        hdr_keys = (
            "invoice no", "invoice date", "invoice value",
            "consignee", "consignee address", "consignor", "consignor address",
            "country of origin", "hs/tariff no", "currency", "incoterms",
        )
        item_keys = ("item code", "item description", "quantity", "UOM", "unit price", "item value", "hs/tariff no", "country of origin")

        clean_flat = [{k: r.get(k) for k in flat_keys} for r in flat_records]
        out_file = OUTPUT_FOLDER / f"{pdf_path.stem}_hybrid.json"
        out_file.write_text(json.dumps(clean_flat, indent=2, ensure_ascii=False), encoding="utf-8")

        nested = [
            {
                **{k: next(iter(g["records"])).get(k) for k in hdr_keys},
                "line items": [{k: r.get(k) for k in item_keys} for r in g["records"]],
            }
            for g in inv_groups if g["records"]
        ]
        nested_file = OUTPUT_FOLDER / f"{pdf_path.stem}_nested.json"
        nested_file.write_text(json.dumps(nested, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== {pdf_path.name} -> Found {len(inv_groups)} individual invoices ({len(flat_records)} total line items) ===")
        all_batch_nested.extend(nested)
        for idx, g in enumerate(inv_groups, 1):
            print(f"  Invoice #{idx:02d}: inv_no={g['invoice_no']} | pages={g['pages']} | value={g['invoice_value']} | items={g['line_items_count']}")
    (OUTPUT_FOLDER / "all_invoices_combined.json").write_text(json.dumps(all_batch_nested, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved combined batch JSON to {OUTPUT_FOLDER / 'all_invoices_combined.json'}")


if __name__ == "__main__":
    main()
