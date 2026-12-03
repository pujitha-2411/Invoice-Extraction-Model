import re

ORG_SUFFIX_RE = re.compile(
    r"\b(?:Pvt\.?\s*Ltd\.?|Private\s+Limited|Limited|Ltd\.?|Inc\.?|Incorporated|Corp\.?|Corporation|LLC|LLP|GmbH|B\.?V\.?|N\.?V\.?|S\.?R\.?L\.?|Pty\.?\s*Ltd\.?|B\.?V\.?|N\.?V\.?|S\.?R\.?L\.?|Pty\.?\s*Ltd\.?|B\.?V\.?|N\.?V\.?|S\.?R\.?L\.?|Pty\.?\s*Ltd\.?|AG|S\.A\.?|Co\.?,?\s*Ltd\.?|Technologies)\b",
    re.I,
)
STOP_LINE_RE = re.compile(
    r"^(?:Country\s+of\s+(?:origin|destination)|Company|Vendor|Supplier|Customer\s*No|Contact|Phone|Tel|Fax|Email|E-mail|For\s+inquir|Sold\s*To|(?:Billed\s*to|Bill\s*To)|Bilto|3U1to|Ship\s*To|Invoice\s*to|Consignee|Shipper|Exporter|Seller|Buyer|Importer|Item\b|Invoice\s*No|Invote|Reference|Customer\s*Order|DN\s*No|GST|IEC|PAN|CIN|Account\s*Name|[CFP]\s+\d{3}[-.]|\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4})",
    re.I,
)
COUNTRY_END_RE = re.compile(
    r"\b(?:INDIA|HONG\s*KONG|CHINA|GERMANY|USA|U\.S\.A\.?|UNITED\s+STATES(?:\s+OF\s+AMERICA)?|SINGAPORE|JAPAN|TAIWAN|SWITZERLAND|UK|UNITED\s+KINGDOM|\d{5,6})\b",
    re.I,
)


def fix_ocr_spacing(text: str) -> str:
    if not text:
        return ""
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    s = re.sub(r"([A-Za-z])(\d)", r"\1 \2", s)
    s = re.sub(r"(\d)([A-Za-z]{2,})", r"\1 \2", s)
    for kw in ("QUALCOMM", "INDIA", "PRIVATE", "LIMITED", "PVT", "LTD", "TECHNOLOGIES", "THERMO", "FISHER", "SCIENTIFIC", "DIONEX", "CHINA", "LOGISTICS", "PROPERTIES", "TOWER", "COMMERZONE", "RAIDURG", "VILLAGE", "MANDAL", "RANGA", "REDDY", "TELANGANA", "BHIWANDI", "THANE", "HONG", "KONG", "PHILIPS", "GBS", "LLP", "PLOT", "MIDC", "CHAKAN", "PUNE"):
        s = re.sub(kw, f" {kw} ", s, flags=re.I)
    s = re.sub(r"\b(?:Commercial|Customs|Tax)\s+Invoice\b", "", s, flags=re.I)
    s = re.sub(r"\bLETTER\s+OF\s+CREDIT\s+NO\.?\b", "", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip(" ,.-:")


def _collect_column_address(all_cells: list[tuple[int, dict]], pg: int, ax0: float, ay0: float, party_key: str) -> str | None:
    col = [
        c for pg2, c in all_cells
        if pg2 == pg and ay0 < c["y0"] <= (ay0 + 165) and (ax0 - 25) <= c["x0"] <= (ax0 + 85)
    ]
    col.sort(key=lambda c: c["y0"])
    kept = []
    for c in col[:8]:
        ln = fix_ocr_spacing(c["text"])
        if not ln:
            continue
        if STOP_LINE_RE.search(ln):
            break
        ln_norm = re.sub(r"[^a-z0-9]+", " ", ln.lower()).strip()
        if ORG_SUFFIX_RE.search(ln) and not re.search(r"(?:logistics|properties|sustain|tower|commerzone)", ln, re.I) and party_key[:10] not in ln_norm:
            break
        kept.append(ln)
        if COUNTRY_END_RE.search(ln) and len(kept) >= 2:
            break
    return ", ".join(kept) if kept else None


def extract_sender_and_purchaser(all_cells: list[tuple[int, dict]], fallback_consignor: str | None = None, fallback_consignee: str | None = None) -> dict[str, str | None]:
    p1_cells = [(pg, c) for pg, c in all_cells if pg == 1 and c["y0"] <= 520] or [(pg, c) for pg, c in all_cells if c["y0"] <= 520]
    p1_cells.sort(key=lambda item: (round(item[-1]["y0"] / 8), item[-1]["x0"]))

    consignor, consignee = None, None
    cnor_anchor, cnee_anchor = None, None

    for idx, (pg, c) in enumerate(p1_cells):
        txt = fix_ocr_spacing(c["text"])
        if not consignor and re.search(r"^(?:Shipper|Exporter|Seller|From|Consignor)\b", txt, re.I):
            after = re.sub(r"^(?:Shipper|Exporter|Seller|From|Consignor)\s*:?\s*", "", txt, flags=re.I).strip()
            if ORG_SUFFIX_RE.search(after) and len(after) >= 5:
                consignor, cnor_anchor = after, (pg, c["x0"], c["y0"])
            else:
                for pg2, c2 in p1_cells[idx + 1: idx + 5]:
                    cand = fix_ocr_spacing(c2["text"])
                    if pg2 == pg and c2["y0"] > c["y0"] and abs(c2["x0"] - c["x0"]) <= 65 and ORG_SUFFIX_RE.search(cand):
                        consignor, cnor_anchor = cand, (pg2, c2["x0"], c2["y0"])
                        break

        if not consignee and re.search(r"^(?:Consignee(?:\s*/\s*(?:Ship|Bill)\s*To)?|Billed\s*To|(?:Billed\s*to|Bill\s*To)|Bilto|3U1to|Sold\s*To|Ship\s*To|Buyer|Importer)\b", txt, re.I):
            after = re.sub(r"^(?:Consignee(?:\s*/\s*(?:Ship|Bill)\s*To)?|Billed\s*To|(?:Billed\s*to|Bill\s*To)|Bilto|3U1to|Sold\s*To|Ship\s*To|Buyer|Importer)\s*:?\s*", "", txt, flags=re.I).strip()
            if ORG_SUFFIX_RE.search(after) and len(after) >= 5:
                consignee, cnee_anchor = after, (pg, c["x0"], c["y0"])
            else:
                for pg2, c2 in p1_cells[idx + 1: idx + 6]:
                    cand = fix_ocr_spacing(c2["text"])
                    if pg2 == pg and c2["y0"] > c["y0"] and abs(c2["x0"] - c["x0"]) <= 70 and ORG_SUFFIX_RE.search(cand):
                        consignee, cnee_anchor = cand, (pg2, c2["x0"], c2["y0"])
                        break

    org_blocks = []
    for idx_c, (pg, c) in enumerate(p1_cells):
        raw_clean = fix_ocr_spacing(c["text"])
        if re.match(r"^(?:INDIA|PVT|PRIVATE|LIMITED|LTD)\b", raw_clean, re.I) and idx_c > 0:
            prev_pg, prev_c = p1_cells[idx_c - 1]
            prev_txt = fix_ocr_spacing(prev_c["text"])
            if prev_pg == pg and abs(prev_c["y0"] - c["y0"]) <= 18 and 3 <= len(prev_txt) <= 20 and prev_txt.isupper():
                raw_clean = f"{prev_txt} {raw_clean}" 
        parts = re.sub(r"\b(Inc|Ltd|Limited|Corp|AG|GmbH)\.?\s+(?=[A-Z]{3,})", r"\1\n", raw_clean).splitlines()
        for p_idx, part in enumerate(parts):
            part = part.strip(" ,.-:")
            if ORG_SUFFIX_RE.search(part) and len(part) >= 5 and not re.search(r"(?:logistics|properties|sustain)", part, re.I):
                ax0 = ((c["x0"] + c["x1"]) / 2) if p_idx > 0 else c["x0"]
                org_blocks.append((part, pg, ax0, c["y0"]))

    if not consignee:
        for name, pg, ax0, ay0 in org_blocks:
            if re.search(r"\b(?:INDIA|LLP|PVT)\b", name, re.I) or ax0 > 240:
                consignee, cnee_anchor = name, (pg, ax0, ay0)
                break
        if not consignee and fallback_consignee:
            consignee = fix_ocr_spacing(fallback_consignee)

    if not consignor:
        for name, pg, ax0, ay0 in org_blocks:
            if consignee and name.lower()[:12] == consignee.lower()[:12]:
                continue
            consignor, cnor_anchor = name, (pg, ax0, ay0)
            break
        if not consignor and fallback_consignor and (not consignee or fallback_consignor.lower()[:12] != consignee.lower()[:12]):
            consignor = fix_ocr_spacing(fallback_consignor)

    consignor_addr = _collect_column_address(all_cells, *cnor_anchor, re.sub(r"[^a-z0-9]+", " ", (consignor or "").lower()).strip()) if cnor_anchor else None
    consignee_addr = _collect_column_address(all_cells, *cnee_anchor, re.sub(r"[^a-z0-9]+", " ", (consignee or "").lower()).strip()) if cnee_anchor else None

    cnor_norm = re.sub(r"[^a-z0-9]", "", (consignor or "").lower())
    cnee_norm = re.sub(r"[^a-z0-9]", "", (consignee or "").lower())
    if (not consignor_addr or not cnor_norm or (cnee_norm and cnor_norm[:10] == cnee_norm[:10])) and "gstin" not in " ".join(c["text"].lower() for _, c in p1_cells):
        cnee_y = cnee_anchor[-1] if cnee_anchor else 9999
        for pg, c in p1_cells[:15]:
            hdr_t = fix_ocr_spacing(c["text"])
            if STOP_LINE_RE.search(hdr_t) or re.search(r"^(?:Invoice|Invote|Date|Page|Customer|Sales\s*Order|\d+$|,\s*[A-Z]{2}\s+\d{5})", hdr_t, re.I):
                continue
            if c["x0"] <= 260 and c["y0"] < cnee_y and len(hdr_t) >= 4 and not re.search(r"^(?:\d|[CFP]\s+\d)", hdr_t):
                cand_addr = _collect_column_address(all_cells, pg, c["x0"], c["y0"], hdr_t.lower())
                if cand_addr and cand_addr != consignee_addr and re.search(r"\d", cand_addr):
                    consignor, consignor_addr = hdr_t, cand_addr
                    break

    if consignor and not consignee and re.search(r"Billed\s*to", " ".join(c["text"] for _, c in all_cells), re.I):
        consignee = consignor
    return {
        "consignor": consignor,
        "consignor address": consignor_addr,
        "consignee": consignee,
        "consignee address": consignee_addr,
    }
