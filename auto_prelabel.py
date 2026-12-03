import re
import json
from pathlib import Path

OCR_FOLDER = Path(r"C:\Users\Administrator\Desktop\invoice_ml\ocr_outputs")
PRELABEL_FOLDER = Path(r"C:\Users\Administrator\Desktop\invoice_ml\labeled_data")
PRELABEL_FOLDER.mkdir(exist_ok=True)

PATTERNS = {
    "CONTAINER_NUMBER": re.compile(r"^[A-Z]{4}\d{7}$"),
    "HS_CODE": re.compile(r"^\d{4}\.\d{2}(\.\d{2,4})?$"),
    "CURRENCY": re.compile(r"^(USD|EUR|CNY|RMB|INR|GBP|JPY|¥|\$|€|₹)$", re.I),
    "INVOICE_DATE": re.compile(r"^(\d{4}[-/]\d{2}[-/]\d{2}|\d{2}[-/]\d{2}[-/]\d{4}|\d{2}-[A-Za-z]{3}-\d{2,4})$"),
}

def prelabel_tokens(tokens: list) -> list:
    labeled = []
    for idx, tok in enumerate(tokens):
        text = tok["text"].strip()
        prev_text = tokens[idx - 1]["text"].lower() if idx > 0 else ""
        prev_two = " ".join(t["text"].lower() for t in tokens[max(0, idx - 2):idx])
        tag = "O"

        for label, pattern in PATTERNS.items():
            if pattern.match(text):
                tag = f"B-{label}"
                break

        if tag == "O":
            if any(k in prev_two for k in ["invoice no", "inv no", "inv.", "invoice #", "发票号"]):
                if re.match(r"^[A-Za-z0-9\-/]{4,}$", text):
                    tag = "B-INVOICE_NUMBER"
            elif any(k in prev_two for k in ["po no", "p.o.", "order no", "purchase order"]):
                if re.match(r"^[A-Za-z0-9\-/]{4,}$", text):
                    tag = "B-PO_NUMBER"
            elif any(k in prev_two for k in ["gross weight", "gr. weight", "g.w.", "毛重"]):
                if re.match(r"^[\d,.]+$", text):
                    tag = "B-GROSS_WEIGHT"
            elif any(k in prev_two for k in ["net weight", "n.w.", "净重"]):
                if re.match(r"^[\d,.]+$", text):
                    tag = "B-NET_WEIGHT"
            elif any(k in prev_two for k in ["packages", "no. of pkgs", "total pkgs", "件数"]):
                if re.match(r"^\d+$", text):
                    tag = "B-PACKAGES_COUNT"

        labeled.append({
            "text": tok["text"],
            "box": tok["box"],
            "label": tag
        })
    return labeled

def run_prelabel():
    ocr_files = list(OCR_FOLDER.glob("*_ocr.json"))
    for ocr_file in ocr_files:
        pages = json.loads(ocr_file.read_text(encoding="utf-8"))
        for page in pages:
            page["tokens"] = prelabel_tokens(page["tokens"])
        out_path = PRELABEL_FOLDER / ocr_file.name.replace("_ocr.json", "_labeled.json")
        out_path.write_text(json.dumps(pages, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Pre-labeled {len(ocr_files)} files into {PRELABEL_FOLDER}")

if __name__ == "__main__":
    run_prelabel()
