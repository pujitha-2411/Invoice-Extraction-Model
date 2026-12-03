import hashlib
from collections import defaultdict
from pathlib import Path
import pymupdf

RAW_DIR = Path("raw_invoices").resolve()
all_pdfs = sorted({p.resolve() for p in list(RAW_DIR.rglob("*.pdf")) + list(RAW_DIR.rglob("*.PDF"))})

hash_groups = defaultdict(list)
text_groups = defaultdict(list)

for pdf in all_pdfs:
    h = hashlib.sha256(pdf.read_bytes()).hexdigest()
    hash_groups[h].append(pdf)

    try:
        doc = pymupdf.open(pdf)
        full_txt = " ".join(page.get_text("text").strip() for page in doc).strip()
        if len(full_txt) > 50:
            txt_hash = hashlib.sha256(" ".join(full_txt.split()).encode("utf-8")).hexdigest()
            text_groups[txt_hash].append(pdf)
    except Exception:
        pass

exact_dups = {k: v for k, v in hash_groups.items() if len(v) > 1}
content_dups = {k: v for k, v in text_groups.items() if len(v) > 1}

print(f"Total PDFs scanned : {len(all_pdfs)}")
print(f"Unique binary PDFs : {len(hash_groups)}")
print(f"Extra copies found : {len(all_pdfs) - len(hash_groups)}")

print(f"\n=== 1. EXACT FILE DUPLICATES ({len(exact_dups)} groups) ===")
for i, paths in enumerate(exact_dups.values(), 1):
    print(f"Group {i}:")
    for p in paths:
        print(f"  - {p.relative_to(RAW_DIR)}")

print(f"\n=== 2. SAME-TEXT / RE-SAVED DUPLICATES ({len(content_dups)} groups) ===")
seen_sets = {tuple(sorted(v)) for v in exact_dups.values()}
extra_count = 0
for paths in content_dups.values():
    if tuple(sorted(paths)) not in seen_sets:
        extra_count += 1
        print(f"Content Group {extra_count}:")
        for p in paths:
            print(f"  - {p.relative_to(RAW_DIR)}")
