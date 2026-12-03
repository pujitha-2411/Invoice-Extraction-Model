import hashlib, json, random, shutil
from pathlib import Path

RAW_DIR = Path("raw_invoices")
SPLIT_DIR = Path("dataset_split")
TRAIN_PDF_DIR = SPLIT_DIR / "train"
TEST_PDF_DIR = SPLIT_DIR / "test"

for d in (TRAIN_PDF_DIR, TEST_PDF_DIR):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)

# Deduplicate by SHA-256 content hash
seen_hashes = {}
unique_pdfs = []
for pdf in sorted(RAW_DIR.rglob("*.pdf")):
    h = hashlib.sha256(pdf.read_bytes()).hexdigest()
    if h not in seen_hashes:
        seen_hashes[h] = pdf
        unique_pdfs.append(pdf)

rng = random.Random(42)
rng.shuffle(unique_pdfs)

cut = int(len(unique_pdfs) * 0.80)
train_pdfs = sorted(unique_pdfs[:cut], key=lambda p: p.name.lower())
test_pdfs = sorted(unique_pdfs[cut:], key=lambda p: p.name.lower())

for p in train_pdfs:
    shutil.copy2(p, TRAIN_PDF_DIR / p.name)
for p in test_pdfs:
    shutil.copy2(p, TEST_PDF_DIR / p.name)

Path("dataset_split/split_manifest.json").write_text(
    json.dumps({"total_unique": len(unique_pdfs), "train_80": [p.name for p in train_pdfs], "test_20": [p.name for p in test_pdfs]}, indent=2),
    encoding="utf-8"
)
print(f"Total Unique PDFs: {len(unique_pdfs)} | Train (80%): {len(train_pdfs)} -> {TRAIN_PDF_DIR} | Test (20%): {len(test_pdfs)} -> {TEST_PDF_DIR}")
