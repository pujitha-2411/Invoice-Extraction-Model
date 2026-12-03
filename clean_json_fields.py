import re

def post_clean_invoice(output: dict, all_tokens: list[dict]) -> dict:
    p1_s = sorted([t for t in all_tokens if t["page"] == 1], key=lambda t: (t["y0"], t["x0"]))
    p1_txt = " ".join(t["text"] for t in p1_s)

    if output.get("country_of_origin") and output["country_of_origin"].strip().lower() in {"items", "item", "origin"}:
        output["country_of_origin"] = None
    if not output.get("country_of_origin"):
        m_iso = re.search(r"Made\s*in\s*:?\s*([A-Z]{2})\b", p1_txt)
        if m_iso:
            output["country_of_origin"] = m_iso.group(1)

    if not output.get("invoice_number"):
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

    if not output.get("incoterms"):
        m_inc = re.search(r"Terms\s+of\s+delivery.{0,90}?\b(EXW|FCA|FAS|FOB|CFR|CIF|CPT|CIP|DAP|DPU|DDP)\b", p1_txt, re.I)
        if m_inc:
            output["incoterms"] = m_inc.group(1).upper()
    return output
