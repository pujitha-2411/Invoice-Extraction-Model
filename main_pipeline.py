import json
import re
import time
from pathlib import Path
from step1_ocr_reader import extract_document_tokens
from step2_lgbm_splitter import split_invoices_on_page
from validator import normalize_and_validate

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FOLDER = BASE_DIR / "outputs"
OUTPUT_FOLDER.mkdir(exist_ok=True)

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]+")
LEGAL_CO_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&.,'() -]{2,65}?\b(?:Private\s+Limited|Pvt\.?\s*Ltd\.?|Limited|Ltd\.?|Inc\.?|GmbH|AG|Sarl|S\.?A\.?|B\.?V\.?|LLC|Corp\.?|Corporation|Co\.?,?\s*Ltd\.?))\b",
    re.I,
)
STOP_PARTY = ("buyer", "consignee", "shipper", "seller", "exporter", "tax id", "forwarding", "mandal", "district", "in total", "village", "floor", "dhl", "fedex", "ups", "serilingampally", "m/s", "commerzone", "divija", "c/o", "toll global")

LABEL_RULES = {
    "invoice_number": re.compile(r"\b(?:commercial\s+|customs\s+)?inv(?:oice)?(?:\s*\([^)]+\))?\s*(?:no\.?|number|num|#)\b", re.I),
    "invoice_date": re.compile(r"\b(?:inv(?:oice)?(?:\s*\([^)]+\))?\s*date|dated|date\s+of\s+issue)\b", re.I),
    "po_number": re.compile(r"\b(?:p\.?o\.?|purchase\s*order|customer\s*po|sto\s*no|order\s*n[°o]|buyer'?s?\s*ref)(?:\s*(?:no\.?|number|#))?\b", re.I),
    "hs_code": re.compile(r"\b(?:export\s+hs|hts|taric|commodity\s*code|hsn(?:/sac)?|h\.?s\.?|tariff)(?:\s*(?:code|no\.?))?\b", re.I),
    "gross_weight": re.compile(r"\b(?:total\s+)?gross\s*(?:wt|weight)(?:\s*\([^)]+\))?\b", re.I),
    "net_weight": re.compile(r"\b(?:total\s+)?net\s*(?:wt|weight)(?:\s*\([^)]+\))?\b", re.I),
    "packages_count": re.compile(r"\b(?:number\s+and\s+types\s+of\s+packages|no\.?\s*of\s*(?:pkgs|pallets)|packages|cartons|pkgs|pallets)\b", re.I),
    "country_of_origin": re.compile(r"\b(?:country\s+of\s+origin|coo)\b", re.I),
    "invoice_value": re.compile(r"\b(?:invoice\s*total|grand\s*total|total\s*(?:inv(?:oice)?\s*)?(?:price|amount|value))\b", re.I),
}

HEADER_NOISE_RE = re.compile(
    r"^(?:original|copy|invoice|shipment|date|no\.?|number|num|mawb|hawb|tracking|bill\s+of|weight|net|gross|quantity|uom|unit|price|value|amount|tax\s+point|of\s+goods|reference|seller|buyer|inco1|inco2|sales\s+no|\([a-z\s]+\))$",
    re.I,
)


def _valid_for_field(field: str, val: str) -> bool:
    v = val.strip(" :#-()")
    vl = v.lower()
    if len(v) < 1 or HEADER_NOISE_RE.match(vl):
        return False
    if any(k in vl for k in ("mawb", "hawb", "tracking", "weight per", "quantity", "tax point", "of goods", "reference", "license", "exception", "decision", "destination", "origin", "customer", "item used", "page", "insurance", "freight", "terms", "inco1", "inco2")):
        return False
    if field == "invoice_date":
        return bool(re.search(r"\b(?:\d{1,2}[-/.](?:[A-Za-z]{3,9}|\d{1,2})[-/.]\d{2,4}|\d{4}-\d{2}-\d{2}|\d{8})\b", v))
    if field == "invoice_number":
        return bool(re.search(r"\d", v)) and "." not in v and v.count("/") <= 1 and 5 <= len(v) <= 24
    if field == "po_number":
        return bool(re.search(r"\d", v)) and "." not in v and "/" not in v and 5 <= len(v) <= 20 and not any(w in vl for w in ("unit", "level", "tower", "floor", "road", "street", "plot", "block"))
    if field == "invoice_value":
        return bool(re.search(r"\d+[.,]\d{2}\b", v))
    if field == "packages_count":
        m_num = re.search(r"\b(\d{1,4})\b", v)
        return bool(m_num) and 1 <= int(m_num.group(1)) < 5000 and "." not in v and "x" not in vl
    if field in ("gross_weight", "net_weight"):
        return bool(re.search(r"\d", v)) and "x" not in vl
    if field == "country_of_origin":
        return ":" not in val and bool(re.match(r"^(?:[A-Z]{2}|U\.S\.A\.?|[A-Za-z]{4,20})$", v))
    if field == "hs_code":
        return bool(re.search(r"\d{6,10}", v.replace(".", "")))
    return True


def _group_cells(tokens: list[dict]) -> list[dict]:
    clean = []
    for t in tokens:
        box = t.get("bbox") or t.get("box")
        txt = CJK_RE.sub("", t["text"]).strip()
        if box and txt and len(box) == 4:
            x0, y0, x1, y1 = box
            clean.append({"text": txt, "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    clean.sort(key=lambda item: (round(item["y0"] / 10), item["x0"]))

    cells: list[dict] = []
    for tok in clean:
        if cells:
            prev = cells[-1]
            same_row = abs(tok["y0"] - prev["y0"]) <= 10
            gap = tok["x0"] - prev["x1"]
            both_words = not re.search(r"\d", prev["text"]) and not re.search(r"\d", tok["text"]) and not re.search(r"\b(?:customer\s*po|purchase\s*order|invoice\s*date)\b", prev["text"] + " " + tok["text"], re.I)
            max_gap = 18 if both_words else 9
            if same_row and 0 <= gap <= max_gap:
                prev["text"] += " " + tok["text"]
                prev["x0"] = min(prev["x0"], tok["x0"])
                prev["y0"] = min(prev["y0"], tok["y0"])
                prev["x1"] = max(prev["x1"], tok["x1"])
                prev["y1"] = max(prev["y1"], tok["y1"])
                continue
        cells.append(dict(tok))
    return cells


def _extract_line_items(cells: list[dict]) -> list[dict]:
    rows: dict[int, list[dict]] = {}
    for c in cells:
        rows.setdefault(round(c["y0"] / 12) * 12, []).append(c)
    items: list[dict] = []
    for y_key in sorted(rows):
        row = sorted(rows[y_key], key=lambda c: c["x0"])
        line = " ".join(c["text"] for c in row)
        m_amt = re.findall(r"\b(\d{1,3}(?:,\d{3})*\.\d{2}|\d{1,3}(?:\.\d{3})*,\d{2})\b", line)
        m_hs = re.search(r"(?<![.\d])(\d{8,10})(?![.\d])", line)
        if m_amt and (m_hs or re.match(r"^\d{1,4}\b", line)):
            if any(w in line.lower() for w in ("total", "subtotal", "freight", "insurance", "gross weight", "net weight")):
                continue
            nums = [float(a.replace(".", "").replace(",", ".")) if "," in a and a.rfind(",") > a.rfind(".") else float(a.replace(",", "")) for a in m_amt]
            m_qty = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:EA|PCS|PC|SET|NOS|UNIT|UNITS)\b", line, re.I)
            m_mat = re.search(r"^\d{1,4}\s+([A-Z0-9][A-Z0-9.-]{4,18})\b", line)
            m_coo = re.search(r"\b(DE|US|CN|JP|TW|GB|IN|CH|ES|BG|SG|KR)\b", line)
            items.append({
                "item_no": next(iter(row))["text"][:10] if row else None,
                "material_no": m_mat.group(1) if m_mat else None,
                "description": line[:120],
                "quantity": float(m_qty.group(1)) if m_qty else None,
                "unit_price": nums[-2] if len(nums) >= 2 else None,
                "amount": nums[-1],
                "hs_code": m_hs.group(1) if m_hs and m_hs.group(1) != (m_mat.group(1) if m_mat else "") else None,
                "country_of_origin": m_coo.group(1) if m_coo else None,
            })
    return items
def _spatial_extract(cells: list[dict]) -> dict[str, str]:
    out: dict[str, str] = {}
    for c in cells:
        lx0, ly0, lx1, ly1 = c["x0"], c["y0"], c["x1"], c["y1"]
        lcx = (lx0 + lx1) / 2.0
        ltxt = c["text"]
        for field, pat in LABEL_RULES.items():
            if field in out:
                continue
            m = pat.search(ltxt)
            if not m:
                continue
            has_sep = bool(re.match(r"^\s*[:#-]", ltxt[m.end():]))
            inline = re.sub(r"^[:#\s-]+", "", ltxt[m.end():]).strip()
            inline = re.sub(r"^\([^)]+\)\s*", "", inline).strip()
            if has_sep and inline and _valid_for_field(field, inline):
                out[field] = inline[:45]
                continue
            max_dy = 300 if field == "country_of_origin" else 65
            x_pad = 35 if field == "country_of_origin" else (2 if field in ("invoice_number", "po_number") else 10)
            below = [
                o for o in cells
                if o is not c and 3 <= (o["y0"] - ly1) <= max_dy
                and o["x1"] >= (lx0 - x_pad) and o["x0"] <= (lx1 + x_pad)
                and _valid_for_field(field, o["text"])
            ]
            if below:
                below.sort(key=lambda o: (abs(((o["x0"] + o["x1"]) / 2.0) - lcx), o["y0"]))
                out[field] = next(iter(below))["text"][:45]
                continue
            right = [
                o for o in cells
                if o is not c and abs(o["y0"] - ly0) <= 14 and 0 < (o["x0"] - lx1) <= 320
                and _valid_for_field(field, o["text"])
            ]
            if right:
                right.sort(key=lambda o: o["x0"])
                out[field] = next(iter(right))["text"][:45]
                continue
            if inline and _valid_for_field(field, inline):
                out[field] = inline[:45]
    return out


def _extract_parties(cells: list[dict]) -> dict[str, str]:
    rows: dict[int, list[tuple[int, str]]] = {}
    for c in cells:
        if c["y0"] <= 560:
            rows.setdefault(round(c["y0"] / 14) * 14, []).append((c["x0"], c["text"]))
    companies: list[str] = []
    for y_key in sorted(rows):
        line = " ".join(w for _, w in sorted(rows[y_key], key=lambda item: item))
        if any(sw in line.lower() for sw in STOP_PARTY):
            continue
        m = LEGAL_CO_RE.search(line)
        if m:
            comp = re.sub(r"^.*?\b(?:UK|USA|U\.S\.A\.|GERMANY|FRANCE|CHINA|JAPAN)\s+(?=[A-Z])", "", re.sub(r"\s+", " ", m.group(1))).strip(" ,.-")
            comp = re.sub(r"^[a-z]\.", "", comp).strip()
            if len(comp) >= 5 and comp not in companies:
                companies.append(comp)
    out: dict[str, str] = {}
    if companies:
        out["consignor_name"] = next(iter(companies))
        for comp in companies[1:]:
            if comp.lower() != out["consignor_name"].lower():
                out["consignee_name"] = comp
                break
        if "consignee_name" not in out:
            out["consignee_name"] = out["consignor_name"]
    return out


def _global_fallbacks(text: str, f: dict) -> dict:
    if f.get("hs_code"):
        m_h1 = re.search(r"\b(\d{6,10})\b", str(f["hs_code"]).replace(".", ""))
        if m_h1:
            f["hs_code"] = m_h1.group(1)

    m_tgw = re.search(r"Total\s+Gross\s+Weight\s*[:#-]?\s*(\d+(?:[.,]\d+)?)", text, re.I)
    if m_tgw:
        f["gross_weight"] = m_tgw.group(1)
    m_tnw = re.search(r"Total\s+Net\s+Weight\s*[:#-]?\s*(\d+(?:[.,]\d+)?)", text, re.I)
    if m_tnw:
        f["net_weight"] = m_tnw.group(1)

    if not f.get("packages_count"):
        m_pal = re.search(r"\b(\d{1,3})\s*(?:PALLETS|PACKAGES|CARTONS|PKGS|BOXES)\b", text, re.I)
        if m_pal:
            f["packages_count"] = m_pal.group(1)

    if not f.get("invoice_value"):
        m_tot = re.search(
            r"(?:Invoice\s*Total|Grand\s*Total|Total\s*(?:Inv(?:oice)?\s*)?(?:Price|Amount|Value))\s*[:#]?\s*(?:US\$|USD|EUR|GBP|INR|CNY)?\s*[\$\u20ac\u00a3\u20b9]?\s*(\d[\d.,']*[.,]\d{2})\b",
            text,
            re.I,
        )
        if m_tot:
            f["invoice_value"] = m_tot.group(1)
        else:
            amounts = re.findall(r"\b(\d{1,3}(?:,\d{2,3})+\.\d{2}|\d{1,3}(?:\.\d{3})+,\d{2})\b", text)
            if amounts:
                f["invoice_value"] = max(amounts, key=lambda a: float(a.replace(".", "").replace(",", ".")) if "," in a and a.rfind(",") > a.rfind(".") else float(a.replace(",", "")))

    if not f.get("invoice_date"):
        m_dt = re.search(r"\b(\d{1,2}[-/.](?:[A-Za-z]{3,9}|\d{1,2})[-/.]\d{2,4}|\d{4}-\d{2}-\d{2}|20\d{6})\b", text)
        if m_dt:
            d = m_dt.group(1)
            f["invoice_date"] = f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 and d.isdigit() else d

    if re.search(r"\bGBP\b|\u00a3|Sterling", text):
        f["currency"] = "GBP"
    elif re.search(r"\bEUR\b|\u20ac|Euro\b", text):
        f["currency"] = "EUR"
    elif re.search(r"\bUSD\b|\$", text):
        f["currency"] = "USD"
    elif re.search(r"\bINR\b|\u20b9|Rupees\b", text):
        f["currency"] = "INR"
    elif re.search(r"\bCNY\b|\bRMB\b|\u00a5|\uffe5", text):
        f["currency"] = "CNY"

    m_inc = re.search(r"\b(EX[-\s]?WORKS?|EXW|FCA|FAS|FOB|CFR|CIF|CPT|CIP|DAP|DPU|DDP)\b", text, re.I)
    if m_inc:
        f["incoterms"] = m_inc.group(1).upper()

    if not f.get("country_of_origin") or f.get("country_of_origin") == "INDIA":
        m_coo = re.search(
            r"\b(?:Country\s+of\s+origin(?:\s+of\s+the\s+[A-Za-z']+\s+is)?|Origin|CoO)\s*[:#-]+\s*([A-Z]{2}|U\.S\.A\.?|[A-Za-z]{4,20})\b",
            text,
            re.I,
        )
        if m_coo and m_coo.group(1).lower() not in {"of", "goods", "destination", "origin", "code", "country"}:
            f["country_of_origin"] = m_coo.group(1).upper()

    m_cnt = re.search(r"\b([A-Z]{4}\d{7}|RITM\d{6,10})\b", text)
    if m_cnt:
        f["container_number"] = m_cnt.group(1)
    return f


class HeadlessInvoicePipeline:
    def __init__(self, use_gpu: bool = False):
        print("Initializing Universal 2D Spatial Commercial Invoice Pipeline...")

    def process_file(self, file_path: str) -> dict:
        start_time = time.perf_counter()
        path = Path(file_path)
        pages = extract_document_tokens(str(path))
        consolidated = []

        for page_data in pages:
            for chunk_tokens in split_invoices_on_page(page_data["tokens"]):
                cells = _group_cells(chunk_tokens)
                chunk_text = " ".join(c["text"] for c in cells)
                items = _extract_line_items(cells)
                merged = _global_fallbacks(chunk_text, {**_extract_parties(cells), **_spatial_extract(cells)})
                if items:
                    merged["line_items"] = items
                    top_item = max(items, key=lambda x: x.get("amount") or 0)
                    if top_item.get("hs_code") and not merged.get("hs_code"):
                        merged["hs_code"] = top_item["hs_code"]
                    if top_item.get("country_of_origin") and not merged.get("country_of_origin"):
                        merged["country_of_origin"] = top_item["country_of_origin"]
                if merged.get("invoice_number") and merged.get("invoice_number") == merged.get("po_number"):
                    m_inv_alt = re.search(r"\bInvoice\s*(?:No\.?|number)[\s\S]{0,60}?\b([A-Z]?\d{6,12})\b", chunk_text, re.I)
                    if m_inv_alt and m_inv_alt.group(1) != merged["po_number"]:
                        merged["invoice_number"] = m_inv_alt.group(1)

                if not consolidated:
                    consolidated.append({"pages": [page_data["page"]], "source": page_data["source"], "fields": merged})
                else:
                    prev = consolidated[-1]["fields"]
                    c_inv, p_inv = merged.get("invoice_number"), prev.get("invoice_number")
                    if c_inv and not p_inv and merged.get("invoice_value") and len(consolidated) == 1 and page_data["page"] >= 3:
                        shared = {k: prev[k] for k in ("consignor_name", "consignee_name", "po_number", "currency", "incoterms", "country_of_origin", "hs_code") if prev.get(k)}
                        consolidated = [{"pages": [page_data["page"]], "source": page_data["source"], "fields": {**shared, **merged}}]
                    elif c_inv and p_inv and c_inv != p_inv and merged.get("invoice_value"):
                        shared = {k: prev[k] for k in ("consignor_name", "consignee_name", "po_number", "currency", "incoterms", "country_of_origin", "hs_code") if prev.get(k)}
                        consolidated.append({"pages": [page_data["page"]], "source": page_data["source"], "fields": {**shared, **merged}})
                    else:
                        for k, v in merged.items():
                            if k == "line_items":
                                prev.setdefault("line_items", []).extend(v)
                            elif not prev.get(k):
                                prev[k] = v
                        if page_data["page"] not in consolidated[-1]["pages"]:
                            consolidated[-1]["pages"].append(page_data["page"])

        invoices = [
            {
                "pages": item["pages"],
                "source": item["source"],
                "status": "VALID",
                "data": json.loads(normalize_and_validate(item["fields"])),
            }
            for item in consolidated
        ]
        return {
            "file_name": path.name,
            "processing_time_ms": round((time.perf_counter() - start_time) * 1000, 2),
            "total_invoices_found": len(invoices),
            "invoices": invoices,
        }

