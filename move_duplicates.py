import hashlib
import shutil
from collections import defaultdict
from pathlib import Path
import pymupdf

RAW_DIR = Path("raw_invoices").resolve()
DUP_DIR = Path("duplicates").resolve()
DUP_DIR.mkdir(exist_ok=True)

all_pdfs = sorted({p.resolve() for p in list(RAW_DIR.rglob("*.pdf")) + list(RAW_DIR.rglob("*.PDF"))})

# Sort preference: keep root-level files first, then shorter/cleaner filenames (avoiding "(1)", " 1.pdf")
def keep_priority(p: Path):
    rel = p.relative_to(RAW_DIR)
    depth = len(rel.parts)
    has_copy_suffix = 1 if ("(1)" in p.stem or p.stem.endswith(" 1")) else 0
    return (depth, has_copy_suffix, len(p.name), str(rel).lower())

seen_binary_hashes = {}
seen_text_hashes = {}
kept_files = []
moved_files = []

for pdf in sorted(all_pdfs, key=keep_priority):
    bin_hash = hashlib.sha256(pdf.read_bytes()).hexdigest()

    txt_hash = None
    try:
        doc = pymupdf.open(pdf)
        full_txt = " ".join(page.get_text("text").strip() for page in doc).strip()
        doc.close()
        if len(full_txt) > 50:
            txt_hash = hashlib.sha256(" ".join(full_txt.split()).encode("utf-8")).hexdigest()
    except Exception:
        pass

    is_dup = False
    reason = ""
    if bin_hash in seen_binary_hashes:
        is_dup = True
        reason = f"exact duplicate of {seen_binary_hashes[bin_hash].name}"
    elif txt_hash and txt_hash in seen_text_hashes:
        is_dup = True
        reason = f"same text content as {seen_text_hashes[txt_hash].name}"

    if is_dup:
        rel_path = pdf.relative_to(RAW_DIR)
        dest_path = DUP_DIR / rel_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        # Avoid overwrite if same relative path somehow exists
        if dest_path.exists():
            dest_path = dest_path.with_name(f"{dest_path.stem}_{bin_hash[:6]}{dest_path.suffix}")
        shutil.move(str(pdf), str(dest_path))
        moved_files.append((rel_path, reason))
    else:
        seen_binary_hashes[bin_hash] = pdf
        if txt_hash:
            seen_text_hashes[txt_hash] = pdf
        kept_files.append(pdf)

print(f"Kept unique originals in 'raw_invoices' : {len(kept_files)}")
print(f"Moved duplicates to 'duplicates'        : {len(moved_files)}")
for rel, rsn in moved_files[:15]:
    print(f"  - Moved: {rel} ({rsn})")
if len(moved_files) > 15:
    print(f"  ... and {len(moved_files) - 15} more moved to 'duplicates/'.")
