from pathlib import Path

p = Path("predict_invoice_json.py")
s = p.read_text(encoding="utf-8")
s = s.replace('re.match(r"^[$€₹¥]?\\d[\\d,]*\\.\\d{2}$", x)', 're.match(r"^[$€₹¥]?\\d[\\d.,]*[.,]\\d{2}$", x)')

rules = '''
    # General inline Invoice #, AWB Tracking ID, Incoterms, Weights/Packages, and Bill-To/Sold-To recovery
    lines_map = {}
    for t in sorted(all_tokens, key=lambda x: (x["page"], x["y0"], x["x0"])):
        lines_map.setdefault((t["page"], round(t["y0"] / 10)), []).append(t)

    for (pg, _), ltoks in lines_map.items():
        ltxt = " ".join(x["text"] for x in ltoks)
        m_inv = re.search(r"Commercial\\s+Invoice\\s+([A-Z0-9-]{6,})", ltxt, re.I)
        if m_inv and not output["invoice_number"]:
            output["invoice_number"] = m_inv.group(1)
        m_awb = re.search(r"AWB\\s*(?:No\\.?)?\\s*([0-9][0-9\\s-]{7,15})", ltxt, re.I)
        if m_awb and not output["tracking_id"]:
            output["tracking_id"] = re.sub(r"\\s+", "", m_awb.group(1))
        m_inc = re.search(r"Incoterms\\s*:?\\s*(EXW|FCA|FAS|FOB|CFR|CIF|CPT|CIP|DAP|DPU|DDP)\\b", ltxt, re.I)
        if m_inc and not output["incoterms"]:
            output["incoterms"] = m_inc.group(1).upper()
        m_nop = re.search(r"No\\.?\\s*of\\s*Pack\\s*:?\\s*(\\d+)", ltxt, re.I)
        if m_nop:
            output["number_of_packages"] = int(m_nop.group(1))
        m_nw = re.search(r"Net\\s*Weight\\s*:?\\s*([\\d.,]+)", ltxt, re.I)
        if m_nw:
            output["net_weight"] = clean_numeric(m_nw.group(1))
        m_gw = re.search(r"Gross\\s*Weight\\s*:?\\s*([\\d.,]+)", ltxt, re.I)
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
                    if len(cname) >= 5:
                        output["consignee_name"] = cname
                        addr_c = sorted([o for o in p1 if 8 <= (o["y0"] - fy) <= 55 and (t["x0"] - 20) <= o["x0"] <= (t["x0"] + 250)], key=lambda x: (round(x["y0"] / 8), x["x0"]))
                        output["consignee_address"] = " ".join(o["text"] for o in addr_c) or None
                        break
'''
if "General inline Invoice #" not in s:
    h, t = s.rsplit("return output", 1)
    s = h + rules + "\n    return output" + t
p.write_text(s, encoding="utf-8")
print("Saved general rules to predict_invoice_json.py!")
