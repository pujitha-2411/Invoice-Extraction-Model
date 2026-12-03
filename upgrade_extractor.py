from pathlib import Path

p = Path("predict_invoice_json.py")
s = p.read_text(encoding="utf-8")
s = s.replace('re.match(r"^\\d{6,10}$", x.strip())', 're.match(r"^\\d{4}(?:\\.\\d{2}){1,2}$|^\\d{6,10}$", x.strip())')
s = s.replace('        if party_info.get(pkey):\n            output[pkey] = party_info[pkey]', '        if not output[pkey] and party_info.get(pkey):\n            output[pkey] = party_info[pkey]')
s = s.replace('if grp["page"] == 1 and len(dec_nums) >= 2:', 'if len(dec_nums) >= 2 and not any(k in low_line for k in ("total", "subtotal", "freight", "tax", "weight")):')

extra = '''
    CMAP = {"china": "CN", "germany": "DE", "india": "IN", "vietnam": "VN", "usa": "US", "united states": "US", "singapore": "SG", "japan": "JP", "taiwan": "TW", "hong kong": "HK", "uk": "GB", "korea": "KR"}
    ftxt = " ".join(t["text"].lower() for t in sorted_t)
    if not output["country_of_origin"]:
        for cn, cc in CMAP.items():
            if f"origin: {cn}" in ftxt or f"origin {cn}" in ftxt or f"made in {cn}" in ftxt:
                output["country_of_origin"] = cc
                break
    for t in sorted_t:
        if re.match(r"^\\d{4}(?:\\.\\d{2}){1,2}$", t["text"].strip()):
            hc = clean_hs(t["text"])
            if hc and hc not in output["hs_code"]:
                output["hs_code"].append(hc)
'''
if "CMAP =" not in s:
    h, t = s.rsplit("return output", 1)
    s = h + extra + "\n    return output" + t
p.write_text(s, encoding="utf-8")
print("Upgrade applied!")
