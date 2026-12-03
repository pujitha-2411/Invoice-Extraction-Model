import json
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
from main_pipeline import HeadlessInvoicePipeline, OUTPUT_FOLDER


def get_targets() -> list[Path]:
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        return sorted(p.glob("*.pdf")) if p.is_dir() else [p]
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    files = filedialog.askopenfilenames(
        title="Select Commercial Invoice PDF(s)",
        filetypes=[("PDF files", "*.pdf")],
    )
    root.destroy()
    return [Path(f) for f in files]


def main():
    pdf_files = get_targets()
    if not pdf_files:
        print("No files selected.")
        return

    pipeline = HeadlessInvoicePipeline()
    all_results = []
    for pdf_path in pdf_files:
        res = pipeline.process_file(str(pdf_path))
        out_file = OUTPUT_FOLDER / f"{pdf_path.stem}_result.json"
        out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        records = [inv["data"] for inv in res["invoices"]]
        all_results.append({"file": pdf_path.name, "invoices": records})
        print(f"\n=== {pdf_path.name} ({res['processing_time_ms']} ms) ===")
        print(json.dumps(records, indent=2, ensure_ascii=False))

    (OUTPUT_FOLDER / "batch_combined.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
