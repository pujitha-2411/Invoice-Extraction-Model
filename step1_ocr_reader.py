import io
import re
import numpy as np
import pymupdf
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

ocr_engine = RapidOCR()
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f]+")


def _clean_english(text: str) -> str:
    return CJK_RE.sub("", text).replace("\uffe5", "?").replace("\uff1a", ":").strip()


def extract_document_tokens(file_path: str) -> list[dict]:
    doc = pymupdf.open(file_path)
    pages_data = []

    for page_num, page in enumerate(doc):
        width, height = page.rect.width, page.rect.height
        words = page.get_text("words")
        tokens = []

        pix = page.get_pixmap(dpi=100)
        page_image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")

        if len(words) > 10:
            for w in words:
                x0, y0, x1, y1, text = w[:5]
                clean_txt = _clean_english(text)
                if not clean_txt:
                    continue
                norm_bbox = [
                    max(0, min(1000, int((x0 / width) * 1000))),
                    max(0, min(1000, int((y0 / height) * 1000))),
                    max(0, min(1000, int((x1 / width) * 1000))),
                    max(0, min(1000, int((y1 / height) * 1000))),
                ]
                tokens.append({"text": clean_txt, "box": norm_bbox, "bbox": norm_bbox})
            source = "pymupdf"
        else:
            pix_ocr = page.get_pixmap(dpi=250)
            img_array = np.frombuffer(pix_ocr.samples, dtype=np.uint8).reshape(
                pix_ocr.height, pix_ocr.width, pix_ocr.n
            )
            ocr_result, _ = ocr_engine(img_array)

            if ocr_result:
                for item in ocr_result:
                    box, text, _ = item
                    clean_txt = _clean_english(text)
                    if not clean_txt:
                        continue
                    xs = [pt[0] for pt in box]
                    ys = [pt[1] for pt in box]
                    x0 = max(0, min(1000, int((min(xs) / pix_ocr.width) * 1000)))
                    y0 = max(0, min(1000, int((min(ys) / pix_ocr.height) * 1000)))
                    x1 = max(0, min(1000, int((max(xs) / pix_ocr.width) * 1000)))
                    y1 = max(0, min(1000, int((max(ys) / pix_ocr.height) * 1000)))

                    sub_words = clean_txt.split()
                    if len(sub_words) == 1:
                        tokens.append({"text": clean_txt, "box": [x0, y0, x1, y1], "bbox": [x0, y0, x1, y1]})
                    else:
                        total_chars = sum(len(sw) for sw in sub_words)
                        curr_x = x0
                        box_width = x1 - x0
                        for sw in sub_words:
                            sw_w = int(box_width * (len(sw) / max(1, total_chars)))
                            w_box = [curr_x, y0, min(1000, curr_x + sw_w), y1]
                            tokens.append({"text": sw, "box": w_box, "bbox": w_box})
                            curr_x += sw_w
            source = "rapidocr"

        pages_data.append({
            "page": page_num + 1,
            "source": source,
            "tokens": tokens,
            "image": page_image,
        })

    return pages_data
