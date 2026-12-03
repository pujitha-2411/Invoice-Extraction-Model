from pathlib import Path

p = Path("predict_invoice_json.py")
s = p.read_text(encoding="utf-8")

# 1. Fix European decimal commas (e.g., "601,79" -> 601.79, "1.250,50" -> 1250.50)
old_num = '''    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None'''

new_num = '''    raw_n = match.group(0)
    if re.match(r"^\\d{1,3}(?:\\.\\d{3})*,\\d{2}$", raw_n):
        raw_n = raw_n.replace(".", "").replace(",", ".")
    elif re.match(r"^\\d+,\\d{2}$", raw_n):
        raw_n = raw_n.replace(",", ".")
    else:
        raw_n = raw_n.replace(",", "")
    try:
        return float(raw_n)
    except ValueError:
        return None'''

s = s.replace(old_num, new_num)

# 2. Extract 8-10 digit & dotted HS codes near HS/HSN/Tariff anchors + clean party names
hs_party_fix = '''
    # Recover 8-10 digit HS/HSN codes across document & clean party names
    for i, t in enumerate(all_tokens):
        txt_clean = re.sub(r"[^0-9.]", "", t["text"])
        if re.match(r"^\\d{4}(?:\\.\\d{2}){1,2}$", txt_clean) or re.match(r"^\\d{8,10}$", txt_clean):
            ctx = " ".join(x["text"].lower() for x in all_tokens[max(0, i-4):min(len(all_tokens), i+3)])
            if any(k in ctx for k in ("hs", "hsn", "tariff", "commodity", "code", "customs")) or re.match(r"^\\d{4}\\.\\d{2}", txt_clean):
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
                output[pk] = re.sub(r"\\s+", " ", val_p)
'''

if "Recover 8-10 digit HS/HSN" not in s:
    h, t = s.rsplit("return output", 1)
    s = h + hs_party_fix + "\n    return output" + t

p.write_text(s, encoding="utf-8")
print("Applied European decimal, HS code, and party name fixes!")
