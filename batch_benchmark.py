import json
import time
import statistics
from pathlib import Path
from collections import Counter
from main_pipeline import HeadlessInvoicePipeline

INPUT_FOLDER = Path(__file__).resolve().parent / "raw_invoices"
OUTPUT_FOLDER = Path(__file__).resolve().parent / "outputs"
OUTPUT_FOLDER.mkdir(exist_ok=True)


def run_batch_benchmark():
    pdf_files = sorted(INPUT_FOLDER.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {INPUT_FOLDER}")
        return

    pipeline = HeadlessInvoicePipeline()

    # Warm-up pass on first file so ONNX session initialization isn't counted in latency stats
    _ = pipeline.process_file(str(pdf_files[0]))

    all_results = []
    latencies_ms = []
    valid_count = 0
    error_count = 0
    field_fill_counts = Counter()
    total_invoices = 0
    failure_reasons = []

    print(f"\nRunning benchmark across {len(pdf_files)} PDFs...\n")

    for idx, pdf_path in enumerate(pdf_files, start=1):
        res = pipeline.process_file(str(pdf_path))
        latencies_ms.append(res["processing_time_ms"])
        all_results.append(res)

        out_file = OUTPUT_FOLDER / f"{pdf_path.stem}_result.json"
        out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

        for inv in res["invoices"]:
            total_invoices += 1
            if inv["status"] == "VALID":
                valid_count += 1
                for k, v in inv["data"].items():
                    if v is not None and v != "":
                        field_fill_counts[k] += 1
            else:
                error_count += 1
                failure_reasons.append({
                    "file": pdf_path.name,
                    "pages": inv.get("pages"),
                    "error": inv.get("validation_errors", "").splitlines()[0:3],
                    "raw_fields": inv.get("raw_merged_fields", {}),
                })

        status_summary = ", ".join(inv["status"] for inv in res["invoices"]) or "NO_INVOICES"
        print(f"[{idx:02d}/{len(pdf_files):02d}] {pdf_path.name[:45]:<45} | {res['processing_time_ms']:>7.2f} ms | {status_summary}")

    report = {
        "total_pdfs_processed": len(pdf_files),
        "total_invoices_extracted": total_invoices,
        "valid_invoices": valid_count,
        "validation_errors": error_count,
        "pass_rate_pct": round((valid_count / max(1, total_invoices)) * 100, 2),
        "latency_stats_ms": {
            "mean_ms": round(statistics.mean(latencies_ms), 2),
            "median_ms": round(statistics.median(latencies_ms), 2),
            "min_ms": round(min(latencies_ms), 2),
            "max_ms": round(max(latencies_ms), 2),
            "total_batch_seconds": round(sum(latencies_ms) / 1000, 2),
        },
        "field_coverage_on_valid": {
            field: f"{count}/{valid_count} ({round((count / max(1, valid_count)) * 100, 1)}%)"
            for field, count in sorted(field_fill_counts.items())
        },
        "failures": failure_reasons,
    }

    report_path = OUTPUT_FOLDER / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 75)
    print("BATCH BENCHMARK SUMMARY")
    print("=" * 75)
    print(f"PDFs Processed      : {report['total_pdfs_processed']}")
    print(f"Invoices Extracted  : {report['total_invoices_extracted']}")
    print(f"Valid Schema Pass   : {report['valid_invoices']} ({report['pass_rate_pct']}%)")
    print(f"Validation Errors   : {report['validation_errors']}")
    print(f"Mean Latency / PDF  : {report['latency_stats_ms']['mean_ms']} ms")
    print(f"Median Latency / PDF: {report['latency_stats_ms']['median_ms']} ms")
    print(f"Total Batch Time    : {report['latency_stats_ms']['total_batch_seconds']} s")
    print("=" * 75)
    print(f"Full report saved to: {report_path}")


if __name__ == "__main__":
    run_batch_benchmark()
