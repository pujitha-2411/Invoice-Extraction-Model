#!/usr/bin/env python3
"""
Builds an enriched, scan-augmented BIO-tagged dataset covering ALL 28 canonical
commercial invoice fields (including UOM, addresses, logistics codes, and line items).
"""

import json
import random
import re
from pathlib import Path
from main_pipeline import HeadlessInvoicePipeline
from step1_ocr_reader import extract_document_tokens
from party_extractor import extract_sender_and_purchaser

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_invoices"
OUT_DIR = BASE_DIR / "outputs"
TRAIN_DIR = BASE_DIR / "training_data"
OUT_DIR.mkdir(exist_ok=True)
TRAIN_DIR.mkdir(exist_ok=True)

FIELD_ALIASES = {
    "po_number": "purchase_order_number",
    "packages_count": "number_of_packages",
    "material_no": "item_code",
    "description": "item_description",
    "amount": "item_value",
    "total_amount": "item_value",
    "uom_units": "UOM",
    "uom": "UOM",
    "unit": "UOM",
    "qty": "quantity",
    "discount": "item_disc",
}

CANONICAL_FIELDS = [
    "invoice_number",
    "invoice_date",
    "invoice_value",
    "purchase_order_number",
    "currency",
    "consignor_name",
    "consignor_address",
    "consignee_name",
    "consignee_address",
    "number_of_packages",
    "gross_weight",
    "net_weight",
    "incoterms",
    "country_of_origin",
    "eccn",
    "container_number",
    "hs_code",
    "cbm",
    "freight_charges",
    "tracking_id",
    "item_no",
    "item_code",
    "item_description",
    "quantity",
    "UOM",
    "unit_price",
    "item_disc",
    "item_value",
]

RE_UOM = re.compile(r"^(PCS|NOS|KGS|KG|MTS|MT|BOX|CTN|CTNS|PLT|SET|SETS|LTR|MTR|EA|UNIT|UNITS)$", re.I)
RE_CONTAINER = re.compile(r"^[A-Z]{4}\d{7}$", re.I)
RE_ECCN = re.compile(r"^[0-9][A-E][0-9]{3}$|^EAR99$", re.I)


def build_label_list() -> list[str]:
    labels = ["O"]
    for field in CANONICAL_FIELDS:
        upper = field.upper()
        labels.append(f"B-{upper}")
        labels.append(f"I-{upper}")
    return labels


def _norm_tok(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9./-]", "", str(s)).lower()


def _tag_value(norm_words: list[str], tags: list[str], canonical_field: str, val) -> None:
    if val is None or val == "" or isinstance(val, (list, dict)):
        return
    val_parts = [_norm_tok(p) for p in str(val).split() if _norm_tok(p)]
    if not val_parts:
        return

    span_len = len(val_parts)
    for i in range(len(norm_words) - span_len + 1):
        if norm_words[i : i + span_len] == val_parts:
            if all(tags[j] == "O" for j in range(i, i + span_len)):
                tags[i] = f"B-{canonical_field.upper()}"
                for j in range(i + 1, i + span_len):
                    tags[j] = f"I-{canonical_field.upper()}"
                break


def _enrich_missing_tags(tokens: list[dict], tags: list[str]) -> list[str]:
    for i, tok in enumerate(tokens):
        if tags[i] != "O":
            continue
        w = tok["text"].strip()
        prev2_w = " ".join(t["text"].lower() for t in tokens[max(0, i - 2):i])

        if RE_CONTAINER.match(w):
            tags[i] = "B-CONTAINER_NUMBER"
        elif RE_ECCN.match(w):
            tags[i] = "B-ECCN"
        elif RE_UOM.match(w) and (
            i > 0 and (
                re.match(r"^[\d,.]+$", tokens[i - 1]["text"])
                or tags[i - 1] in ("B-QUANTITY", "B-ITEM_VALUE", "B-UNIT_PRICE")
            )
        ):
            tags[i] = "B-UOM"
            if i > 0 and tags[i - 1] == "O" and re.match(r"^[\d,.]+$", tokens[i - 1]["text"]):
                tags[i - 1] = "B-QUANTITY"
        elif any(k in prev2_w for k in ("cbm", "volume", "measurement")) and re.match(r"^[\d,.]+$", w):
            tags[i] = "B-CBM"
        elif any(k in prev2_w for k in ("freight", "shipping charge")) and re.match(r"^[\d,.]+$", w):
            tags[i] = "B-FREIGHT_CHARGES"
        elif any(k in prev2_w for k in ("qty", "quantity")) and re.match(r"^[\d,.]+$", w):
            tags[i] = "B-QUANTITY"
        elif any(k in prev2_w for k in ("disc", "discount")) and re.match(r"^[\d,.%]+$", w):
            tags[i] = "B-ITEM_DISC"
    return tags


def align_bio_tags(tokens: list[dict], invoice_data: dict, party_data: dict) -> list[str]:
    words = [t["text"] for t in tokens]
    norm_words = [_norm_tok(w) for w in words]
    tags = ["O"] * len(words)

    merged_data = {**party_data, **invoice_data}
    for raw_key, val in merged_data.items():
        if raw_key in ("line_items", "items"):
            continue
        canonical = FIELD_ALIASES.get(raw_key, raw_key)
        if canonical in CANONICAL_FIELDS:
            _tag_value(norm_words, tags, canonical, val)

    items_list = invoice_data.get("line_items") or invoice_data.get("items") or []
    for item in items_list:
        if not isinstance(item, dict):
            continue
        for raw_key, val in item.items():
            canonical = FIELD_ALIASES.get(raw_key, raw_key)
            if canonical in CANONICAL_FIELDS:
                _tag_value(norm_words, tags, canonical, val)

    return _enrich_missing_tags(tokens, tags)


def augment_scanned_sample(sample: dict, rng: random.Random) -> dict:
    aug_words = []
    aug_bboxes = []
    dx_shift = rng.randint(-6, 6)
    dy_shift = rng.randint(-6, 6)

    for w, box in zip(sample["words"], sample["bboxes"]):
        if len(w) >= 3 and rng.random() < 0.08:
            w = w.replace("0", "O", 1) if "0" in w else w.replace("1", "l", 1)
        aug_words.append(w)

        x0, y0, x1, y1 = box
        jx0 = max(0, min(1000, x0 + dx_shift + rng.randint(-3, 3)))
        jy0 = max(0, min(1000, y0 + dy_shift + rng.randint(-3, 3)))
        jx1 = max(jx0 + 1, min(1000, x1 + dx_shift + rng.randint(-3, 3)))
        jy1 = max(jy0 + 1, min(1000, y1 + dy_shift + rng.randint(-3, 3)))
        aug_bboxes.append([jx0, jy0, jx1, jy1])

    return {
        **sample,
        "id": f"{sample['id']}_aug",
        "words": aug_words,
        "bboxes": aug_bboxes,
    }


def main():
    labels = build_label_list()
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}
    id2label = {idx: lbl for idx, lbl in enumerate(labels)}

    (TRAIN_DIR / "labels.json").write_text(
        json.dumps({"labels": labels, "label2id": label2id, "id2label": id2label}, indent=2),
        encoding="utf-8",
    )

    all_pdfs = sorted({p.resolve() for p in list(RAW_DIR.rglob("*.pdf")) + list(RAW_DIR.rglob("*.PDF"))})
    pipeline = None
    samples = []
    stats = {"pymupdf": 0, "rapidocr": 0}

    for pdf_path in all_pdfs:
        json_candidate = OUT_DIR / f"{pdf_path.stem}_result.json"
        if not json_candidate.exists():
            if pipeline is None:
                pipeline = HeadlessInvoicePipeline(use_gpu=False)
            doc_res = pipeline.process_file(str(pdf_path))
            json_candidate.write_text(json.dumps(doc_res, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            doc_res = json.loads(json_candidate.read_text(encoding="utf-8"))

        valid_invoices = [inv for inv in doc_res.get("invoices", []) if inv.get("status") == "VALID"]
        if not valid_invoices:
            continue

        pages = extract_document_tokens(str(pdf_path))
        rel_pdf_path = str(pdf_path.relative_to(RAW_DIR))

        for inv in valid_invoices:
            target_pages = set(inv.get("pages", [1]))
            merged_tokens = []
            page_sources = set()
            cells_for_party = []
            for p in pages:
                if p["page"] in target_pages:
                    merged_tokens.extend(p["tokens"])
                    page_sources.add(p.get("source", "pymupdf"))
                    for tok in p["tokens"]:
                        b = tok["bbox"]
                        cells_for_party.append((p["page"], {"text": tok["text"], "x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3]}))
            if not merged_tokens:
                continue

            for src in page_sources:
                stats[src] = stats.get(src, 0) + 1

            party_data = extract_sender_and_purchaser(cells_for_party) or {}
            merged_tokens = merged_tokens[:512]
            tags = align_bio_tags(merged_tokens, inv["data"], party_data)
            if sum(1 for t in tags if t != "O") < 3:
                continue

            samples.append({
                "id": f"{pdf_path.stem}_p{'_'.join(map(str, sorted(target_pages)))}",
                "pdf_file": rel_pdf_path,
                "pages": sorted(target_pages),
                "words": [t["text"] for t in merged_tokens],
                "bboxes": [t["bbox"] for t in merged_tokens],
                "ner_tags": [label2id[t] for t in tags],
            })

    rng = random.Random(42)
    rng.shuffle(samples)
    split_idx = max(1, int(len(samples) * 0.85))
    raw_train = samples[:split_idx]
    val_samples = samples[split_idx:] if len(samples) > 1 else samples

    train_samples = list(raw_train)
    for s in raw_train:
        train_samples.append(augment_scanned_sample(s, rng))
        train_samples.append(augment_scanned_sample(s, rng))
    rng.shuffle(train_samples)

    with (TRAIN_DIR / "train.jsonl").open("w", encoding="utf-8") as f:
        for row in train_samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (TRAIN_DIR / "val.jsonl").open("w", encoding="utf-8") as f:
        for row in val_samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\n================ ENRICHED DATASET SUMMARY ================")
    print(f"Unique Valid Invoices               : {len(samples)}")
    print(f"Train samples (with 2x scan aug)    : {len(train_samples)}")
    print(f"Validation samples (pure, unaug)    : {len(val_samples)}")
    print(f"Digital vs Scanned sources          : {stats}")
    print(f"Total Schema BIO Labels (with UOM)  : {len(labels)}")


if __name__ == "__main__":
    main()
