import json
import re
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
from step1_ocr_reader import extract_document_tokens
from main_pipeline import HeadlessInvoicePipeline, OUTPUT_FOLDER

UOM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(EA|PCS|PC|SET|SETS|NOS|UNIT|UNITS|KG|KGS|BOX|BOXES|PALLET|PALLETS|MTR|ROLL)\b", re.I)


def extract_party_block(full_text: str, name: str | None) -> str | None:
    if not name:
        return None
    idx = full_text.lower().find(name.lower())
    if idx == -1:
        return name
    lines = [ln.strip() for ln in full_text[idx: idx + len(name) + 220].splitlines() if ln.strip()]
    kept = []
    for ln in lines[:4]:
        if len(kept) > 0 and re.search(r"\b(?:invoice|date|order|po\b|terms|currency|item|qty|total|tax\s*id|gstin|iec|pan|bill\s*to|consignee|shipper)\b", ln, re.I):
            break
        kept.append(ln)
    return ", ".join(kept) if kept else name


def map_to_custom_schema(inv_data: dict, full_text: str) -> list[dict]:
    consigner = extract_party_block(full_text, inv_data.get("consignor_name"))
    consignee = extract_party_block(full_text, inv_data.get("consignee_name"))
    items = inv_data.get("line_items") or [{}]
    records = []
    for li in items:
        desc = li.get("description") or ""
        m_uom = UOM_RE.search(desc)
        records.append({
            "invoice no": inv_data.get("invoice_number"),
            "invoice date": inv_data.get("invoice_date"),
            "invoice value": inv_data.get("invoice_value"),
            "consignee name and address": consignee,
            "consigner name and address": consigner,
            "country of origin": li.get("country_of_origin") or inv_data.get("country_of_origin"),
            "unit price": li.get("unit_price"),
            "item description": desc or None,
            "quantity": li.get("quantity") or (float(m_uom.group(1)) if m_uom else None),
            "item value": li.get("amount"),
            "item code": li.get("material_no"),
            "UOM units": m_uom.group(2).upper() if m_uom else None,
            "hs/tariff no": li.get("hs_code") or inv_data.get("hs_code"),
            "currency": inv_data.get("currency"),
            "inco terms": inv_data.get("incoterms"),
        })
    return records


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
    for pdf_path in pdfs:
        pages = extract_document_tokens(str(pdf_path))
        full_text = "\n".join(t["text"] for p in pages for t in p["tokens"])
        res = pipeline.process_file(str(pdf_path))
        custom_rows = [row for inv in res["invoices"] for row in map_to_custom_schema(inv["data"], full_text)]
        out_file = OUTPUT_FOLDER / f"{pdf_path.stem}_custom.json"
        out_file.write_text(json.dumps(custom_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== {pdf_path.name} ({res['processing_time_ms']} ms) -> {out_file.name} ===")
        print(json.dumps(custom_rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

