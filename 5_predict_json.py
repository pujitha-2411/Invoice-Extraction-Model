from importlib import import_module
import json
from pathlib import Path
import re
import time
import joblib
from optimum.onnxruntime import ORTModelForTokenClassification
import pandas as pd
from schema_config import ID2LABEL
from transformers import AutoTokenizer

step1 = import_module("1_extract_tokens")
step3 = import_module("3_train_page_splitter")

HEADER_FIELDS = {
    "invoice_number",
    "invoice_date",
    "invoice_value",
    "consignor_name",
    "consignee_name",
    "po_number",
    "currency",
    "container_number",
    "gross_weight",
    "net_weight",
    "country_of_origin",
}
HYBRID_FIELDS = {"hs_code", "packages_count"}
LINE_ITEM_FIELDS = {
    "item_description",
    "item_quantity",
    "item_unit_price",
    "item_amount",
    "hs_code",
    "packages_count",
}


def clean_num(val: str) -> float:
  s = re.sub(r"[^\d.]", "", val)
  try:
    return float(s) if s else 0.0
  except ValueError:
    return 0.0


def clean_container(val: str) -> str:
  compact = re.sub(r"[^A-Za-z0-9]", "", val).upper()
  m = re.search(r"[A-Z]{4}\d{7}", compact)
  return m.group(0) if m else val.strip()


def assemble_line_items(cells: list[dict], y_tol: int = 18) -> list[dict]:
  if not cells:
    return []
  cells.sort(key=lambda c: (c["y_center"], c["x0"]))
  rows, curr = [], []
  anchor_y = cells["y_center"]

  for c in cells:
    has_num = any(
        x["field"] in {"item_quantity", "item_unit_price", "item_amount"}
        for x in curr
    )
    if abs(c["y_center"] - anchor_y) > y_tol and has_num:
      rows.append(curr)
      curr = [c]
      anchor_y = c["y_center"]
    else:
      curr.append(c)
  if curr:
    rows.append(curr)

  items = []
  for r in rows:
    desc = " ".join(
        x["text"] for x in r if x["field"] == "item_description"
    ).strip()
    hs = " ".join(x["text"] for x in r if x["field"] == "hs_code").strip()
    pkgs = next(
        (clean_num(x["text"]) for x in r if x["field"] == "packages_count"), None
    )
    qty = next(
        (clean_num(x["text"]) for x in r if x["field"] == "item_quantity"), None
    )
    rate = next(
        (clean_num(x["text"]) for x in r if x["field"] == "item_unit_price"),
        None,
    )
    amt = next(
        (clean_num(x["text"]) for x in r if x["field"] == "item_amount"), None
    )
    if desc or amt is not None or hs:
      items.append({
          "description": desc,
          "hs_code": hs or None,
          "packages_count": int(pkgs) if pkgs is not None else None,
          "quantity": qty,
          "unit_price": rate,
          "amount": amt,
      })
  return items


class FastInvoiceExtractor:

  def __init__(self, splitter_path: str, lilt_onnx_dir: str):
    self.splitter = joblib.load(splitter_path)
    self.tokenizer = AutoTokenizer.from_pretrained(lilt_onnx_dir)
    self.model = ORTModelForTokenClassification.from_pretrained(lilt_onnx_dir)

  def extract(self, file_path: Path) -> list[dict]:
    t0 = time.perf_counter()
    cache_dir = Path("step1_tokens")
    cache_dir.mkdir(exist_ok=True)
    step1.process_file(file_path, cache_dir)
    doc = json.loads(
        (cache_dir / f"{file_path.stem}.json").read_text(encoding="utf-8")
    )

    pages = doc["pages"]
    grouped_pages, curr_inv = [], []
    for i, p in enumerate(pages):
      feats = pd.DataFrame(
          [step3.extract_page_features(p, pages[i - 1] if i > 0 else None)]
      )
      if self.splitter.predict(feats) == 1 and curr_inv:
        grouped_pages.append(curr_inv)
        curr_inv = [p]
      else:
        curr_inv.append(p)
    if curr_inv:
      grouped_pages.append(curr_inv)

    results = []
    for inv_idx, inv_pages in enumerate(grouped_pages, start=1):
      headers, item_cells = {}, []
      for p in inv_pages:
        if not p["words"]:
          continue
        enc = self.tokenizer(
            p["words"],
            boxes=p["boxes"],
            truncation=True,
            max_length=512,
            return_overflowing_tokens=True,
            stride=128,
            return_tensors="pt",
        )
        for ci in range(enc["input_ids"].shape):
          out = self.model(
              input_ids=enc["input_ids"][ci : ci + 1],
              attention_mask=enc["attention_mask"][ci : ci + 1],
              bbox=enc["bbox"][ci : ci + 1],
          )
          preds = out.logits.argmax(dim=-1).squeeze().tolist()
          seen = set()
          for tid, wid in enumerate(enc.word_ids(batch_index=ci)):
            if wid is None or wid in seen:
              continue
            seen.add(wid)
            tag = ID2LABEL[preds[tid]]
            if tag == "O":
              continue
            fname = tag.split("-", 1).lower()
            wtxt, box = p["words"][wid], p["boxes"][wid]
            if fname in LINE_ITEM_FIELDS:
              item_cells.append({
                  "field": fname,
                  "text": wtxt,
                  "x0": box,
                  "y_center": (box + box) // 2,
              })
            if fname in HEADER_FIELDS or fname in HYBRID_FIELDS:
              headers.setdefault(fname, []).append(wtxt)

      results.append({
          "source_file": file_path.name,
          "invoice_index": inv_idx,
          "invoice_number": " ".join(headers.get("invoice_number", [])).strip(),
          "invoice_date": " ".join(headers.get("invoice_date", [])).strip(),
          "invoice_value": clean_num(" ".join(headers.get("invoice_value", []))),
          "currency": " ".join(headers.get("currency", [])).strip().upper(),
          "consignor_name": " ".join(headers.get("consignor_name", [])).strip(),
          "consignee_name": " ".join(headers.get("consignee_name", [])).strip(),
          "po_number": " ".join(headers.get("po_number", [])).strip(),
          "container_number": clean_container(
              " ".join(headers.get("container_number", []))
          ),
          "gross_weight": clean_num(" ".join(headers.get("gross_weight", []))),
          "net_weight": clean_num(" ".join(headers.get("net_weight", []))),
          "packages_count": int(
              clean_num(" ".join(headers.get("packages_count", [])))
          ),
          "country_of_origin": " ".join(
              headers.get("country_of_origin", [])
          ).strip(),
          "hs_codes": list(dict.fromkeys(headers.get("hs_code", []))),
          "line_items": assemble_line_items(item_cells),
      })

    elapsed = round(time.perf_counter() - t0, 3)
    out_file = Path("outputs") / f"{file_path.stem}.json"
    out_file.parent.mkdir(exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Step 5] Extracted {file_path.name} in {elapsed}s -> {out_file}")
    return results


if __name__ == "__main__":
  extractor = FastInvoiceExtractor(
      "models/lgbm_page_splitter.pkl", "models/lilt_onnx_int8"
  )
  for f in Path("raw_invoices").iterdir():
    if f.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".tiff"}:
      extractor.extract(f)
