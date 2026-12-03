import json
from pathlib import Path
from step1_ocr_reader import extract_document_tokens

INVOICE_FOLDER = Path(r"C:\Users\Administrator\Desktop\invoice_ml\raw_invoices")
OUTPUT_FOLDER = Path(r"C:\Users\Administrator\Desktop\invoice_ml\ocr_outputs")
OUTPUT_FOLDER.mkdir(exist_ok=True)

def run_batch():
    supported_exts = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    files = [f for f in INVOICE_FOLDER.iterdir() if f.suffix.lower() in supported_exts]
    print(f"Found {len(files)} invoice files.")

    for file_path in files:
        try:
            pages_data = extract_document_tokens(str(file_path))
            out_file = OUTPUT_FOLDER / f"{file_path.stem}_ocr.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(pages_data, f, indent=2, ensure_ascii=False)
            total_tokens = sum(len(p["tokens"]) for p in pages_data)
            sources = set(p["source"] for p in pages_data)
            print(f"[OK] {file_path.name} -> {len(pages_data)} page(s), {total_tokens} tokens via {sources}")
        except Exception as e:
            print(f"[ERROR] {file_path.name}: {e}")

if __name__ == "__main__":
    run_batch()
