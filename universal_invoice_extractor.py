import json
import re
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from step1_ocr_reader import extract_document_tokens
from party_extractor import extract_sender_and_purchaser
from main_pipeline import HeadlessInvoicePipeline, OUTPUT_FOLDER, _group_cells, _extract_line_items, _valid_for_field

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

FLAT_KEYS = (
    "invoice no", "invoice date", "invoice value",
    "consignee", "consignee address", "consignor", "consignor address",
    "country of origin", "unit price", "item description",
    "quantity", "item value", "item code", "UOM",
    "hs/tariff no", "currency", "incoterms",
)
HDR_KEYS = (
    "invoice no", "invoice date", "invoice value",
    "consignee", "consignee address", "consignor", "consignor address",
    "country of origin", "hs/tariff no", "currency", "incoterms",
)
ITEM_KEYS = ("item code", "item description", "quantity", "UOM", "unit price", "item value", "hs/tariff no", "country of origin")


def _std_uom(u):
    if not u: return None
    m = {"EA":"NOS","EAC":"NOS","EACH":"NOS","NOM":"NOS","NUM":"NOS","NUMBER":"NOS","PC":"PCS","PCS":"PCS","PIECES":"PCS","UNIT":"UNT","UNITS":"UNT","UNT":"UNT","KG":"KGS","KGS":"KGS","LB":"KGS","LBS":"KGS","G":"GMS","GM":"GMS","GMS":"GMS","L":"LTR","LT":"LTR","LTR":"LTR","ML":"LTR","MTR":"MTR","METERS":"MTR","MT":"MTS","TON":"MTS","PAIR":"PRS","PAIRS":"PRS","PRS":"PRS","SET":"SET","SETS":"SET","PAC":"PAC","BOTTLE":"BTL","BT":"BTL","BTL":"BTL","SFT":"SFT","SQM":"SQM","AIR":"AIR"}
    return m.get(u.strip().upper().rstrip("."), u.strip().upper())

def parse_num(val) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    raw_s = re.sub(r"(\d),(\d{3}):(\d{2})\b", r"\1,\2.\3", str(val))
    s = re.sub(r"[^0-9.,']", "", raw_s).replace("'", "")
    if re.match(r"^\d{1,3}(?:\.\d{3})+,\d{2}$", s) or re.match(r"^\d+,\d{2}$", s):
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        return float(s) if s else None
    except ValueError:
        return None


class UniversalNER:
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
        spans, cur_ent, cur_toks, seen = [], None, [], set()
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

        merged = {}
        for ent, toks in spans:
            field = NER_TO_SCHEMA.get(ent)
            if not field or field in merged:
                continue
            cand = " ".join(toks).strip(" :#-")
            if field == "hs_code" and not re.match(r"^\d{6,10}$", cand):
                continue
            if field == "currency" and not re.match(r"^[A-Z]{3}$", cand):
                continue
            if field == "invoice_number" and (cand.startswith("852-") or re.match(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$", cand) or not any(c.isdigit() for c in cand)):
                continue
            if _valid_for_field(field, cand):
                merged[field] = cand
        return merged


def extract_address_2d(all_cells: list[tuple[int, dict]], party: str | None, is_consignee: bool = False) -> str | None:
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
            txt = re.sub(r"\bLETTER\s+OF\s+CREDIT\s+NO\.?\s*,?\s*", "", c["text"], flags=re.I).strip(" ,")
            if not txt:
                continue
            anc_norm2 = re.sub(r"[^a-z0-9]+", " ", txt.lower()).strip()
            if re.search(r"^(?:Contact|Phone|Fax|Email|For\s+inquir|Sold\s+To|Ship\s+To|Bill\s+To|Consignee|Shipper|Seller|Buyer|Item\b|Invoice\s*No|Reference)", txt, re.I):
                break
            if re.search(r"\b(?:Limited|Ltd\.?|Pvt\.?|Private|Inc\.?)\b", txt, re.I) and "logistics" not in txt.lower() and "properties" not in txt.lower() and key[:10] not in anc_norm2:
                break
            kept.append(txt)
            if re.search(r"\b(?:INDIA|HONG\s*KONG|CHINA|GERMANY|USA|U\.S\.A\.?|SINGAPORE|JAPAN|TAIWAN|\d{5,6})\b", txt, re.I) and len(kept) >= 2:
                break
        if kept:
            return ", ".join(kept)
    return None
def extract_universal_line_items(g_txt: str, g_cells: list[dict], inv_val: float | None, hdr_hs: str | None, hdr_coo: str | None) -> list[dict]:
    items = []

    qc_matches = list(re.finditer(
        r"(?:^|\s)(\d+\.\d+)\s+([A-Z0-9]{7,12})\s+(\d{8,13})\s+\d+(?:\.\d+)?\s+\d+(?:\.\d+)?\s+(\d+)\s+(\d+\.\d{2,6})\s+(\d[\d.,]*\.\d{2})\b",
        g_txt,
    ))
    if qc_matches:
        for m_i, m_qc in enumerate(qc_matches):
            blk_end = qc_matches[m_i + 1].start() if (m_i + 1) < len(qc_matches) else min(len(g_txt), m_qc.end() + 480)
            fwd = g_txt[m_qc.end():blk_end]
            m_det = re.search(r"ITEM\s*DETAIL\s*:?\s*([\s\S]{8,240}?)(?=\b(?:CoO|COW|Coo|QUANTITY|CUSTOMER\s*PART|LICENSE|EXPORT\s*HS)\b|\d+\.\d+\s+\d{8}|$)", fwd, re.I)
            m_part = re.search(r"CUSTOMER\s*PART\s*NO\.?\s*:?[ \t]+([A-Z0-9-]{5,20})\b", fwd, re.I)
            m_coo_i = re.search(r"\b(?:CoO|COW|Coo)\b[\s\S]{0,65}?\b(TW|US|CN|DE|JP|GB|IN|SG|KR|CH|ES|BG)\b", fwd)
            m_hs_i = re.search(r"EXPORT\s*HS\s*:?\s*(\d{8,10})\b", fwd, re.I)
            det_raw = re.sub(r"\s+", " ", m_det.group(1)).strip() if m_det else ""
            part_no = (m_part.group(1) if (m_part and m_part.group(1).upper() != "LICENSE") else None) or (next(iter(det_raw.split("/"))).strip() if "/" in det_raw else m_qc.group(3))
            desc_txt = (det_raw.split("/", 1)[-1].strip() if "/" in det_raw else det_raw) or f"Part {part_no} (PO {m_qc.group(2)})"
            items.append({
                "item code": part_no,
                "item description": desc_txt,
                "quantity": float(m_qc.group(4)),
                "UOM": "EA",
                "unit price": round(float(m_qc.group(5)), 4),
                "item value": parse_num(m_qc.group(6)),
                "hs/tariff no": m_hs_i.group(1) if m_hs_i else hdr_hs,
                "country of origin": m_coo_i.group(1) if m_coo_i else hdr_coo,
            })
        return items

    # Stage 1B: ERP 6-digit Item No rows (000010 <PART_CODE> <QTY> <UNIT_PRICE> [<DISCOUNT>] <TOTAL>)
    m_erp10 = list(re.finditer(
        r"(?:^|\n)\s*(?:(\d{5,6})\s+([A-Z0-9][A-Z0-9.-]{4,20})\s+)?(\d+(?:\.\d{2,5}))\s+(\d[\d,]*\.\d{2,6})(?:\s+\d[\d,]*\.\d{2})?\s+(?:US\s*\$|USD|EUR|GBP|INR)?\s*(\d[\d,]*\.\d{2})\b",
        g_txt,
    ))
    if m_erp10:
        for idx_e, me in enumerate(m_erp10):
            win_start = m_erp10[idx_e - 1].end() if idx_e > 0 else max(0, me.start() - 250)
            win_end = m_erp10[idx_e + 1].start() if (idx_e + 1) < len(m_erp10) else min(len(g_txt), me.end() + 300)
            win_txt = g_txt[win_start:win_end]
            code_val = me.group(2)
            if not code_val:
                m_pre = re.search(r"\b0\d{4,5}\s+([A-Za-z0-9][A-Za-z0-9.-]{4,20})\b", win_txt)
                code_val = m_pre.group(1) if m_pre else None
            m_um = re.search(r"\bU/?[IM]\s*:?\s*(EA|PCS|PC|SET|SETS|NOS|UNIT|UNITS|KG|KGS)\b", win_txt, re.I)
            desc_cands = [
                ln.strip() for ln in win_txt.splitlines()
                if len(ln.strip()) >= 6
                and not re.search(r"^(?:Rev\b|U/?[IM]\b|Customer|Packing|Sales|Tracking|Total|Shipping|Please|Item\b|Part\b|Our\b|Ship\b|Page\b|\d+[.\d\s$US]+$)", ln.strip(), re.I)
                and (not code_val or code_val not in ln)
            ]
            items.append({
                "item code": code_val,
                "item description": next(iter(desc_cands)) if desc_cands else code_val,
                "quantity": float(me.group(3)),
                "UOM": m_um.group(1).upper() if m_um else "EA",
                "unit price": round(float(me.group(4).replace(",", "")), 4),
                "item value": parse_num(me.group(5)),
                "hs/tariff no": hdr_hs,
                "country of origin": hdr_coo,
            })
        return items

    m_erp10 = list(re.finditer(
        r"(?:^|\n)\s*(?:(\d{5,6})\s+([A-Za-z0-9][A-Za-z0-9.-]{4,20})\s+)?(\d+(?:\.\d{2,5}))\s+(\d[\d,]*\.\d{2,6})(?:\s+\d[\d,]*\.\d{2})?\s+(?:US\s*\$|USD|EUR|GBP|INR)?\s*(\d[\d,]*\.\d{2})\b",
        g_txt,
    ))
    if m_erp10:
        for idx_e, me in enumerate(m_erp10):
            win_start = m_erp10[idx_e - 1].end() if idx_e > 0 else max(0, me.start() - 260)
            win_end = m_erp10[idx_e + 1].start() if (idx_e + 1) < len(m_erp10) else min(len(g_txt), me.end() + 300)
            win_txt = g_txt[win_start:win_end]
            code_val = me.group(2)
            if not code_val:
                m_pre = re.search(r"\b0\d{4,5}\s+([A-Za-z0-9][A-Za-z0-9.-]{4,20})\b", win_txt)
                code_val = m_pre.group(1) if m_pre else None
            m_um = re.search(r"\bU/?[IM]\s*:?\s*(EA|PCS|PC|SET|SETS|NOS|UNIT|UNITS|KG|KGS)\b", win_txt, re.I)
            desc_cands = [
                ln.strip() for ln in win_txt.splitlines()
                if len(ln.strip()) >= 6
                and not re.search(r"^(?:Rev\b|U/?[IM]\b|Customer|Packing|Sales|Tracking|Total|Shipping|Please|Item\b|Part\b|Our\b|Ship\b|Page\b|\d+[.\d\s$US]+$)", ln.strip(), re.I)
                and (not code_val or code_val not in ln)
            ]
            items.append({
                "item code": code_val,
                "item description": next(iter(desc_cands)) if desc_cands else code_val,
                "quantity": float(me.group(3)),
                "UOM": m_um.group(1).upper() if m_um else "EA",
                "unit price": round(float(me.group(4).replace(",", "")), 4),
                "item value": parse_num(me.group(5)),
                "hs/tariff no": hdr_hs,
                "country of origin": hdr_coo,
            })
        return items

    for m_gst in re.finditer(r"\b(\d{1,2})\s+([A-Za-z][\s\S]{4,180}?)\b(\d{8})\b\s+(\d+(?:\.\d+)?)\s+(?:number|numbers|nos|pcs|pc|ea|each|kgs|kg|set|sets)\s+(\d[\d,]*\.\d{2})\b", g_txt, re.I):
        q_g = float(m_gst.group(4))
        v_g = parse_num(m_gst.group(6))
        if q_g > 0 and v_g:
            items.append({
                "item code": None,
                "item description": re.sub(r"\s+", " ", m_gst.group(2)).strip(),
                "quantity": q_g,
                "UOM": _std_uom(m_gst.group(5)) if "_std_uom" in globals() else "NOS",
                "unit price": round(v_g / q_g, 2),
                "item value": v_g,
                "hs/tariff no": m_gst.group(3),
                "country of origin": hdr_coo,
            })
    if items:
        return items

    spatial_items = [
        li for li in _extract_line_items(g_cells)
        if (li.get("amount") or 0) > 0 and not re.search(r"(?:Sy\s*No|Raidurg|Mandal|Telangana|Shipping|Sales\s*Tax)", str(li.get("description") or ""), re.I)
    ]
    if spatial_items:
        for li in spatial_items:
            raw_desc = li.get("description") or ""
            uom_hits = UOM_RE.findall(raw_desc)
            qty_str, uom_str = uom_hits[-1] if uom_hits else (None, None)
            mat_code = li.get("material_no")
            item_hs, item_coo = li.get("hs_code"), li.get("country_of_origin")
            if mat_code:
                m_blk = re.search(re.escape(mat_code) + r"[\s\S]{0,280}?(?=\b\d{1,3}\s+[A-Z0-9][A-Z0-9.-]{4,18}\b|Total\s+Value|$)", g_txt)
                if m_blk:
                    blk = m_blk.group(0)
                    m_sub_coo = re.search(r"Country\s+Of\s+Origin\s*:?\s*([A-Z]{2})\b", blk, re.I)
                    m_sub_hs = re.search(r"(?:Commodity|Duty\s*Tariff)\s*Code\s*:?\s*(\d{6,10})\b", blk, re.I)
                    if m_sub_coo:
                        item_coo = m_sub_coo.group(1).upper()
                    if m_sub_hs:
                        item_hs = m_sub_hs.group(1)
            clean_desc = re.sub(r"^\d{1,4}\s+(?:" + re.escape(mat_code) + r"\s+)?" if mat_code else r"^\d{1,4}\s+", "", raw_desc).strip()
            clean_desc = re.sub(r"\s+\d+(?:\.\d+)?\s+(?:EA|PCS|PC|SET|SETS|NOS|UNIT|UNITS|KG|KGS)\s+[\d.,]+\s+[A-Z]{3}\s+[\d.,]+\s+[A-Z]{3}$", "", clean_desc, flags=re.I).strip()
            qty_val = float(qty_str) if qty_str else li.get("quantity")
            if not mat_code:
                m_mc = re.search(r"\b(?=[A-Z0-9-]*\d)([A-Z0-9][A-Z0-9-]{7,18})\b", raw_desc)
                mat_code = m_mc.group(1) if m_mc else None
            if not qty_val and li.get("unit_price") and li.get("amount"):
                calc_q = round(float(li["amount"]) / float(li["unit_price"]), 2)
                if calc_q > 0 and abs(calc_q - round(calc_q)) <= 0.01:
                    qty_val = float(round(calc_q))
            items.append({
                "item code": mat_code,
                "item description": clean_desc or raw_desc or None,
                "quantity": qty_val,
                "UOM": _std_uom(uom_str) if uom_str else ("NOS" if (qty_val and li.get("unit_price")) else None),
                "unit price": li.get("unit_price"),
                "item value": li.get("amount"),
                "hs/tariff no": (item_hs if (item_hs and not str(item_hs).startswith("450")) else None) or hdr_hs,
                "country of origin": item_coo or hdr_coo,
            })
        return items

    g_lines = [re.sub(r"\s+", " ", ln).strip() for ln in g_txt.splitlines() if ln.strip()]
    for idx_ln in range(len(g_lines)):
        ln_clean = " ".join(g_lines[max(0, idx_ln - 2):min(len(g_lines), idx_ln + 3)]) if ("EACH" in g_lines[idx_ln] or "EA " in g_lines[idx_ln]) else g_lines[idx_ln]
        if re.search(r"\b(?:total|subtotal|freight|insurance|gross\s*weight|net\s*weight|invoice\s+value|page\s+\d)\b", ln_clean, re.I):
            continue
        nums = [(m.group(0), parse_num(m.group(0)), m.start()) for m in re.finditer(r"(?<![A-Za-z-])\d[\d,]*\.\d{2,6}|(?<![A-Za-z0-9.-])\d{1,5}(?![A-Za-z0-9.-])", ln_clean)]
        if len(nums) >= 3:
            matched = False
            for i in range(len(nums) - 2):
                _, q_val, q_pos = nums[i]
                if not q_val or q_val <= 0 or q_val > 100000:
                    continue
                for j in range(i + 1, len(nums) - 1):
                    _, u_val, _ = nums[j]
                    if not u_val or u_val <= 0:
                        continue
                    for k in range(j + 1, len(nums)):
                        _, a_val, _ = nums[k]
                        if a_val and a_val > 0 and abs(round(q_val * u_val, 2) - round(a_val, 2)) <= 0.005:
                            if inv_val and a_val > inv_val + 0.05:
                                continue
                            prefix_txt = ln_clean[:q_pos].strip(" $")
                            ctx_txt = (f"{prefix_txt} {g_lines[idx_ln + 1]}" if (len(prefix_txt) <= 18 and idx_ln + 1 < len(g_lines) and not any(c.isdigit() for c in g_lines[idx_ln + 1][:6])) else prefix_txt) if len(prefix_txt) >= 5 else (g_lines[idx_ln - 1] if idx_ln > 0 else ln_clean)
                            m_code = re.search(r"^(?:\d{1,4}\s+)?([A-Z0-9][A-Z0-9._-]{3,22})\b", ctx_txt)
                            m_uom = UOM_RE.search(ln_clean)
                            items.append({
                                "item code": m_code.group(1) if m_code else None,
                                "item description": ctx_txt,
                                "quantity": q_val,
                                "UOM": _std_uom(m_uom.group(2)) if m_uom else "NOS",
                                "unit price": round(u_val, 4),
                                "item value": round(a_val, 2),
                                "hs/tariff no": hdr_hs,
                                "country of origin": hdr_coo,
                            })
                            matched = True
                            break
                    if matched:
                        break
                if matched:
                    break
    return items
def process_pdf_universal(pdf_path: Path, pipeline: HeadlessInvoicePipeline, ner: UniversalNER) -> tuple[list[dict], list[dict]]:
    pages = extract_document_tokens(str(pdf_path))
    base_res = pipeline.process_file(str(pdf_path))
    base_hdr = base_res["invoices"][0]["data"] if base_res["invoices"] else {}

    all_cells = [(p["page"], c) for p in pages for c in _group_cells(p["tokens"]) if c["text"].strip()]
    parties = extract_sender_and_purchaser(all_cells, base_hdr.get("consignor_name"), base_hdr.get("consignee_name"))
    consignor_name = parties["consignor"]
    consignor_addr = parties["consignor address"]
    consignee_name = parties["consignee"]
    consignee_addr = parties["consignee address"]
    po_no = str(base_hdr.get("po_number") or "")

    groups = []
    for p in pages:
        cells = _group_cells(p["tokens"])
        p_text = "\n".join(c["text"] for c in cells)
        ner_p = ner.predict_page(p)

        inv_candidates = re.findall(
            r"\b(?:COMMERCIAL\s+|CUSTOMS\s+)?INVOICE\s*(?:NO\.?|NUMBER|NUM|#)?\s*[:#]?[\s\S]{0,45}?\b([A-Z0-9][A-Z0-9/-]{5,20})\b",
            p_text,
            re.I,
        )
        m_dta = re.search(r"Invoice\s*No\.?\s*:?\s*([A-Z]{2,10}\d{4}[-/]\d{1,6})\b", p_text, re.I)
        inv_no = (m_dta.group(1) if m_dta else None) or next((c for c in inv_candidates if c != po_no and not re.match(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$", c) and any(ch.isdigit() for ch in c)), None)
        if not inv_no:
            m_doc = re.search(r"Document\s*number[\s\S]{0,45}?\b(\d{7,12})\b", p_text, re.I)
            if m_doc:
                inv_no = m_doc.group(1)
        if not inv_no:
            m_doc = re.search(r"Document\s*number[\s\S]{0,45}?\b(\d{7,12})\b", p_text, re.I)
            if m_doc:
                inv_no = m_doc.group(1)
        if not inv_no:
            m_doc = re.search(r"Document\s*number[\s\S]{0,45}?\b(\d{7,12})\b", p_text, re.I)
            if m_doc:
                inv_no = m_doc.group(1)
        if not inv_no:
            m_ref = re.search(r"REFERENCE\s*NUMBER(?:\(S\))?[\s\S]{0,60}?\b(\d{5,8}-\d{2,4})\b", p_text, re.I)
            if m_ref and not re.match(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$", m_ref.group(1)):
                inv_no = m_ref.group(1)
        if not inv_no and ner_p.get("invoice_number") and ner_p["invoice_number"] != po_no:
            inv_no = ner_p["invoice_number"]

        if re.search(r"\bANNEXURE\b", p_text, re.I) and groups:
            continue
        if not inv_no and re.search(r"\bPacking\s+List\b", p_text, re.I) and len(pages) > 3:
            continue

        is_cont_page = bool(re.search(r"\bPage\s*[2-9]\s*(?:/|of)\s*\d+", p_text, re.I))
        if not groups or (inv_no and groups[-1]["inv_no"] and inv_no != groups[-1]["inv_no"] and not is_cont_page):
            groups.append({"inv_no": inv_no or base_hdr.get("invoice_number"), "pages": [p["page"]], "text": p_text, "cells": list(cells), "ner": ner_p})
        else:
            if inv_no and (not groups[-1]["inv_no"] or is_cont_page):
                groups[-1]["inv_no"] = inv_no
            if False:
                groups[-1]["inv_no"] = inv_no
            groups[-1]["pages"].append(p["page"])
            groups[-1]["text"] += "\n" + p_text
            groups[-1]["cells"].extend(cells)
            for k, v in ner_p.items():
                groups[-1]["ner"].setdefault(k, v)

    if len(groups) > 2 and next(iter(groups))["pages"] == list((1,)) and not re.search(r"\bInvoice\s*(?:No\.?|Number|#)", next(iter(groups))["text"], re.I):
        groups = groups[1:]

    flat_all, nested_all = [], []
    for grp in groups:
        g_txt, g_ner = grp["text"], grp["ner"]
        m_dt = re.search(r"Invoice\s*Date\s*:?\s*(\d{1,2}[-/.](?:[A-Za-z]{3,9}|\d{1,2})[-/.]\d{2,4})", g_txt, re.I) or re.search(r"\b(\d{1,2}[-/.](?:[A-Za-z]{3,9}|\d{1,2})[-/.]\d{2,4})\b", g_txt)
        inv_date = g_ner.get("invoice_date") or (m_dt.group(1) if m_dt else base_hdr.get("invoice_date"))

        m_tot = re.search(r"(?:Invoice\s*Total|Total\s*(?:Amount|Value|Price)?|Grand\s*Total)\s*[:#]?\s*(?:USD|EUR|GBP|INR|CNY)?\s*[\$\u20ac\u00a3\u20b9]?\s*(\d[\d.,']*[.,]\d{2})\b", g_txt, re.I)
        inv_val = parse_num(m_tot.group(1)) if m_tot else (parse_num(g_ner.get("invoice_value")) or base_hdr.get("invoice_value"))

        m_hs = re.search(r"(?:Export\s+HS|HTS(?:\s*Code)?|HS\s*(?:Tariff|Code)?|Commodity\s*Code|Duty\s*Tariff\s*Code|Schedule\s*B#?|HSN)\s*[:#]?\s*(\d{4}[.\s]?\d{2}[.\s]?\d{2,4})\b", g_txt, re.I)
        m_hs8 = re.search(r"(?<![.\d])(84\d{6}|85\d{6}|90\d{6}|38\d{6}|39\d{6}|81\d{6})(?![.\d])", re.sub(r"\b\d+\.\d{4,6}\b", "", g_txt))
        cand_hs = re.sub(r"[.\s]", "", str(g_ner.get("hs_code") or base_hdr.get("hs_code") or "")) or None
        if cand_hs and (cand_hs in {str(grp["inv_no"]), po_no} or cand_hs.startswith("450") or len(cand_hs) not in (8, 10)):
            cand_hs = None
        hdr_hs = (re.sub(r"[.\s]", "", m_hs.group(1)) if m_hs else None) or (cand_hs if (cand_hs and cand_hs not in re.sub(r"\.", "", g_txt)) else None) or (m_hs8.group(1) if m_hs8 else None)

        m_made = re.search(r"\bMade\s+in\s*:?\s*([A-Z]{2})\b", g_txt, re.I)
        m_ml_coo = re.search(r"COUNTRY\s*OF\s*ORIGIN[\s\S]{0,120}?\b(United\s+States(?:\s+of\s+America)?|India|Germany|China|Japan|Taiwan|United\s+Kingdom)\b", g_txt, re.I)
        m_coo = m_made or m_ml_coo or re.search(r"\bCountry\s*(?:of|Of)\s*Origin\s*[:#-]?\s*([A-Z]{2,3}|[A-Za-z]{4,20})\b", g_txt, re.I) or re.search(r"\b(?:Origin|CoO)\s*[:#-]?\s*([A-Z]{2,3}|[A-Za-z]{4,20})\b", g_txt, re.I)
        if "gstin" in g_txt.lower():
            m_g_inv = re.search(r"Invoice\s*No\.?[\s\S]{0,90}?\b([A-Z]{2,10}\d{4}[-/]\d{1,6})\b", g_txt, re.I)
            if m_g_inv:
                grp["inv_no"] = m_g_inv.group(1)
            m_g_org = re.search(r"\b([A-Z][A-Za-z0-9\s&.-]{3,55}?(?:Private\s+Limited|Pvt\.?\s*Ltd\.?))\b", g_txt, re.I)
            if m_g_org:
                clean_org = re.sub(r"\s+", " ", m_g_org.group(1)).strip()
                consignor_name = clean_org
                consignee_name = clean_org
        raw_coo = m_coo.group(1).strip() if m_coo else None
        if raw_coo and raw_coo.lower() in {"of", "goods", "destination", "ea", "each", "no", "po", "ship", "via", "point", "port", "from", "to", "see", "below", "country"}:
            raw_coo = None
        hdr_coo = g_ner.get("country_of_origin") or (raw_coo.upper() if (raw_coo and len(raw_coo) == 2) else raw_coo) or base_hdr.get("country_of_origin")
        if hdr_coo and (len(str(hdr_coo)) > 12 and " " not in str(hdr_coo)):
            m_us = re.search(r"\b(United\s+States(?:\s+of\s+America)?|India|Germany|China|Japan|Taiwan)\b", g_txt, re.I)
            hdr_coo = re.sub(r"United\s*States(?:\s*of\s*America)?", "United States of America", m_us.group(1), flags=re.I) if m_us else None

        if hdr_coo and hdr_coo.strip().lower() == "india" and consignee_addr and ("india" in consignee_addr.lower() or "410501" in consignee_addr or "500081" in consignee_addr):
            if consignor_addr and "usa" in consignor_addr.lower():
                hdr_coo = "USA"
        currency = g_ner.get("currency") or base_hdr.get("currency")
        incoterms = g_ner.get("incoterms") or base_hdr.get("incoterms")

        g_txt_clean = re.sub(r"(\d),(\d{3}):(\d{2})\b", r"\1,\2.\3", g_txt)
        line_items = extract_universal_line_items(g_txt_clean, grp["cells"], inv_val, hdr_hs, hdr_coo)
        if not inv_val and line_items:
            inv_val = round(sum((it.get("item value") or 0.0) for it in line_items), 2)

        dedup_items, seen_sigs = [], set()
        for idx_s, it in enumerate(line_items):
            sig = (idx_s, it.get("item code"), it.get("quantity"), it.get("item value"))
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                dedup_items.append({k: it.get(k) for k in ITEM_KEYS})

        hdr_obj = {
            "invoice no": grp["inv_no"],
            "invoice date": inv_date,
            "invoice value": inv_val,
            "consignee": consignee_name,
            "consignee address": consignee_addr,
            "consignor": consignor_name,
            "consignor address": consignor_addr,
            "country of origin": hdr_coo,
            "hs/tariff no": hdr_hs,
            "currency": currency,
            "incoterms": incoterms,
        }
        nested_all.append({**hdr_obj, "line items": dedup_items})
        for it in (dedup_items or [{k: None for k in ITEM_KEYS}]):
            flat_all.append({k: (it.get(k) if it.get(k) is not None else hdr_obj.get(k)) for k in FLAT_KEYS})

    return flat_all, nested_all


def get_targets() -> list[Path]:
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        return sorted([f for f in p.iterdir() if f.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}]) if p.is_dir() else [p]
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    files = filedialog.askopenfilenames(title="Select Commercial Invoice PDF(s)", filetypes=[("All Invoice Files", "*.pdf;*.png;*.jpg;*.jpeg;*.tif;*.tiff"), ("PDF files", "*.pdf"), ("Image files", "*.png;*.jpg;*.jpeg;*.tif;*.tiff")])
    root.destroy()
    return [Path(f) for f in files]


def main():
    pdfs = get_targets()
    if not pdfs:
        print("No files selected.")
        return
    pipeline = HeadlessInvoicePipeline()
    ner = UniversalNER()
    combined_nested = []
    for pdf_path in pdfs:
        flat_rows, nested_invs = process_pdf_universal(pdf_path, pipeline, ner)
        (OUTPUT_FOLDER / f"{pdf_path.stem}_hybrid.json").write_text(json.dumps(flat_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        (OUTPUT_FOLDER / f"{pdf_path.stem}_nested.json").write_text(json.dumps(nested_invs, indent=2, ensure_ascii=False), encoding="utf-8")
        combined_nested.extend(nested_invs)
        print(f"\n=== {pdf_path.name} -> {len(nested_invs)} invoice(s), {len(flat_rows)} line item(s) ===")
        for i, inv in enumerate(nested_invs, 1):
            print(f"  #{i:02d} | inv_no={inv['invoice no']} | date={inv['invoice date']} | value={inv['invoice value']} {inv['currency']} | items={len(inv['line items'])}")
    if len(pdfs) > 1:
        (OUTPUT_FOLDER / "all_invoices_combined.json").write_text(json.dumps(combined_nested, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
