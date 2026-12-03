import json, os, tempfile
from pathlib import Path
import pymupdf as fitz
import pdfplumber

try:
    from rapidocr import RapidOCR
except ImportError:
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        RapidOCR = None

_OCR_ENGINE = RapidOCR() if RapidOCR else None


def _run_rapidocr_pix(pix) -> list[tuple]:
    if not _OCR_ENGINE:
        return []
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    tmp.write(pix.tobytes("png"))
    tmp.close()
    try:
        res = _OCR_ENGINE(tmp.name)
    finally:
        os.unlink(tmp.name)
    if res is None:
        return []
    if hasattr(res, "boxes") and hasattr(res, "txts"):
        boxes = res.boxes if res.boxes is not None else []
        txts = res.txts if res.txts is not None else []
        scores = res.scores if res.scores is not None else []
        return [(boxes[i] if i < len(boxes) else None, str(txts[i]), float(scores[i]) if i < len(scores) else 0.9) for i in range(len(txts))]
    if isinstance(res, tuple):
        res = res[0]
    return [(l[0], str(l[1]), float(l[2]) if len(l) > 2 else 0.9) for l in (res or []) if l and len(l) > 1]


def read_document_smart(file_path: str) -> tuple[list[dict], list[dict]]:
    p = Path(file_path)
    pages_out, tables_out = [], []

    if p.suffix.lower() != ".pdf":
        from step1_ocr_reader import extract_document_tokens
        return extract_document_tokens(str(p)), []

    doc = fitz.open(str(p))
    with pdfplumber.open(str(p)) as pdf:
        for idx, (fz_pg, pl_pg) in enumerate(zip(doc, pdf.pages)):
            w_pt, h_pt = float(fz_pg.rect.width or 1), float(fz_pg.rect.height or 1)
            raw_words = fz_pg.get_text("words")
            for tbl in (pl_pg.extract_tables() or []):
                cleaned = [[(c or "").strip() for c in row] for row in tbl if any(c and c.strip() for c in row)]
                if cleaned:
                    tables_out.append({"page": idx + 1, "rows": cleaned})

            if len(raw_words) >= 15:
                tokens = [
                    {
                        "text": w[4],
                        "x0": w[0], "y0": w[1], "x1": w[2], "y1": w[3],
                        "bbox": [int(w[0] / w_pt * 1000), int(w[1] / h_pt * 1000), int(w[2] / w_pt * 1000), int(w[3] / h_pt * 1000)],
                        "confidence": 0.95,
                    }
                    for w in raw_words if len(w) >= 5 and str(w[4]).strip()
                ]
                # Read top-left logo strip (hf=0.16, wf=0.70) via RapidOCR so image-only seller logos are captured
                clip = fitz.Rect(0, 0, w_pt * 0.70, h_pt * 0.16)
                logo_pix = fz_pg.get_pixmap(matrix=fitz.Matrix(200 / 72, 200 / 72), clip=clip)
                existing_txt = " ".join(t["text"].lower() for t in tokens)
                for box, txt, conf in _run_rapidocr_pix(logo_pix):
                    clean_logo = txt.strip()
                    if len(clean_logo) >= 3 and clean_logo.lower() not in existing_txt:
                        x0 = (float(box) * 72 / 200) if box is not None else 25.0
                        y0 = (float(box) * 72 / 200) if box is not None else 20.0
                        x1 = (float(box) * 72 / 200) if box is not None else 180.0
                        y1 = (float(box) * 72 / 200) if box is not None else 42.0
                        tokens.insert(0, {
                            "text": clean_logo,
                            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                            "bbox": [int(x0 / w_pt * 1000), int(y0 / h_pt * 1000), int(x1 / w_pt * 1000), int(y1 / h_pt * 1000)],
                            "confidence": round(conf, 4),
                            "is_logo": True,
                        })
                pages_out.append({"page": idx + 1, "width": w_pt, "height": h_pt, "tokens": tokens, "source": "pymupdf+rapidocr_header"})
            else:
                # Full 300 DPI RapidOCR fallback for scanned / image-only pages
                pix = fz_pg.get_pixmap(matrix=fitz.Matrix(300 / 72, 300 / 72))
                w_px, h_px = float(pix.width or 1), float(pix.height or 1)
                tokens = []
                for box, txt, conf in _run_rapidocr_pix(pix):
                    if not txt.strip():
                        continue
                    x0, y0 = (float(box), float(box)) if box is not None else (0.0, 0.0)
                    x1, y1 = (float(box), float(box)) if box is not None else (0.0, 0.0)
                    tokens.append({
                        "text": txt.strip(),
                        "x0": x0 * 72 / 300, "y0": y0 * 72 / 300, "x1": x1 * 72 / 300, "y1": y1 * 72 / 300,
                        "bbox": [int(x0 / w_px * 1000), int(y0 / h_px * 1000), int(x1 / w_px * 1000), int(y1 / h_px * 1000)],
                        "confidence": round(conf, 4),
                    })
                pages_out.append({"page": idx + 1, "width": w_pt, "height": h_pt, "tokens": tokens, "source": "rapidocr_300dpi"})
    doc.close()
    return pages_out, tables_out
