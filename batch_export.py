import json
import pandas as pd
from pathlib import Path
from predict_invoice_json import predict_pdf_to_json

def get_doc_type(page_sources: dict) -> str:
    vals = [v.lower() for v in (page_sources or {}).values()]
    has_digi = any("pymupdf" in v for v in vals)
    has_scan = any("rapidocr" in v for v in vals)
    if has_digi and has_scan:
        return "mixed"
    if has_scan:
        return "scanned"
    return "digital"

out_base = Path("json_outputs")
for sub in ("digital", "scanned", "mixed"):
    (out_base / sub).mkdir(parents=True, exist_ok=True)

pdfs = sorted(Path("raw_invoices").rglob("*.pdf"))
rows, items = [], []

for idx, pdf in enumerate(pdfs, 1):
    res = predict_pdf_to_json(str(pdf))
    dtype = get_doc_type(res.get("page_sources"))
    res["doc_type"] = dtype
    print(f"[{idx}/{len(pdfs)}] [{dtype.upper():<7}] {pdf.name}")

    (out_base / dtype / f"{pdf.stem}.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    hdr = {
        "doc_type": dtype,
        **{k: (", ".join(v) if isinstance(v, list) else str(v) if isinstance(v, dict) else v)
           for k, v in res.items() if k not in ("line_items", "doc_type")}
    }
    rows.append(hdr)
    for it in res.get("line_items", []):
        items.append({"doc_type": dtype, "file_name": res["file_name"], "invoice_number": res["invoice_number"], **it})

df_all = pd.DataFrame(rows)
with pd.ExcelWriter("invoice_extractions.xlsx") as w:
    df_all.to_excel(w, sheet_name="All_Invoices", index=False)
    for dtype in ("digital", "scanned", "mixed"):
        df_all[df_all["doc_type"] == dtype].to_excel(w, sheet_name=dtype.capitalize(), index=False)
    pd.DataFrame(items).to_excel(w, sheet_name="Line_Items", index=False)

print(f"\nDone! Digital: {sum(df_all['doc_type']=='digital')}, Scanned: {sum(df_all['doc_type']=='scanned')}, Mixed: {sum(df_all['doc_type']=='mixed')}")
print("Saved JSONs to json_outputs/<digital|scanned|mixed>/ and Excel to invoice_extractions.xlsx")
