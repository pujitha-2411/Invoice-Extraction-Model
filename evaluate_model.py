import json, re
from collections import defaultdict
from pathlib import Path
from predict_invoice_json import predict_pdf_to_json

VAL_PATH = Path("training_data/val.jsonl")
RAW_DIR = Path("raw_invoices")
OUT_DIR = Path("outputs")

CHECK_FIELDS = [
    "invoice_number", "invoice_date", "invoice_value", "purchase_order_number",
    "currency", "consignor_name", "consignee_name", "number_of_packages",
    "gross_weight", "net_weight", "incoterms", "country_of_origin",
    "eccn", "container_number", "hs_code", "cbm", "freight_charges", "tracking_id"
]

ISO_NORM = {"de":"germany","cn":"china","in":"india","vn":"vietnam","us":"unitedstates","usa":"unitedstates","sg":"singapore","jp":"japan","tw":"taiwan","hk":"hongkong","gb":"unitedkingdom","uk":"unitedkingdom","kr":"southkorea","bg":"bulgaria","dk":"denmark","ch":"switzerland","fr":"france","it":"italy","nl":"netherlands"}
def norm(val):
    if val is None or val == [] or val == "":
        return ""
    if isinstance(val, list):
        return ",".join(sorted(re.sub(r"[^a-z0-9]", "", str(x).lower()) for x in val))
    if isinstance(val, float):
        return f"{val:.2f}"
    v = re.sub(r"[^a-z0-9]", "", str(val).lower()); return ISO_NORM.get(v, v)

def main():
    val_records = [json.loads(line) for line in VAL_PATH.open("r", encoding="utf-8")]
    seen_pdfs = []
    for r in val_records:
        pdf_path = RAW_DIR / r["pdf_file"]
        if pdf_path.exists() and pdf_path not in seen_pdfs:
            seen_pdfs.append(pdf_path)

    stats = defaultdict(lambda: {"gt_present": 0, "exact_match": 0, "predicted_non_null": 0})
    line_item_hits = 0
    detailed_results = []

    print(f"Testing trained model on {len(seen_pdfs)} unseen validation PDFs...\n")
    for pdf in seen_pdfs:
        gt_file = OUT_DIR / f"{pdf.stem}_result.json"
        if not gt_file.exists():
            continue
        gt_doc = json.loads(gt_file.read_text(encoding="utf-8"))
        valid_invs = [inv for inv in gt_doc.get("invoices", []) if inv.get("status") == "VALID"]
        if not valid_invs:
            continue
        gt = valid_invs.pop(0).get("data", {})
        pred = predict_pdf_to_json(str(pdf))

        if pred.get("line_items"):
            line_item_hits += 1

        for f in CHECK_FIELDS:
            gt_val = gt.get(f)
            if f == "purchase_order_number" and not gt_val:
                gt_val = gt.get("po_number")
            if f == "number_of_packages" and not gt_val:
                gt_val = gt.get("packages_count")

            p_val = pred.get(f)
            if norm(p_val):
                stats[f]["predicted_non_null"] += 1
            if norm(gt_val):
                stats[f]["gt_present"] += 1
                if norm(gt_val) == norm(p_val) or (len(norm(gt_val)) >= 4 and norm(gt_val) in norm(p_val)):
                    stats[f]["exact_match"] += 1

        detailed_results.append({
            "file": pdf.name,
            "sources": pred.get("page_sources"),
            "predicted": pred,
            "ground_truth": gt
        })

    print(f"{'FIELD':<25} {'GT COUNT':<10} {'MATCHED':<10} {'ACCURACY':<10} {'TOTAL EXTRACTED'}")
    print("-" * 72)
    for f in CHECK_FIELDS:
        gt_c = stats[f]["gt_present"]
        m_c = stats[f]["exact_match"]
        ext_c = stats[f]["predicted_non_null"]
        acc = f"{(m_c / gt_c * 100):.1f}%" if gt_c > 0 else "N/A"
        print(f"{f:<25} {gt_c:<10} {m_c:<10} {acc:<10} {ext_c}/{len(seen_pdfs)}")

    print("-" * 72)
    print(f"Line-Item Table Extracted : {line_item_hits}/{len(seen_pdfs)} validation PDFs")
    Path("validation_report.json").write_text(json.dumps(detailed_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Full side-by-side comparison saved to: validation_report.json")

if __name__ == "__main__":
    main()
