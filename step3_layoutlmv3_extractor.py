import json
import re
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image
from transformers import AutoProcessor

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]+")

LABEL_MAP = {
    "BILLER": "consignor_name",
    "TOTAL": "invoice_value",
    "INVOICE_NUMBER": "invoice_number",
    "INVOICE_DATE": "invoice_date",
    "INVOICE_VALUE": "invoice_value",
    "CURRENCY": "currency",
    "CONSIGNOR_NAME": "consignor_name",
    "CONSIGNEE_NAME": "consignee_name",
    "PO_NUMBER": "po_number",
    "INCOTERMS": "incoterms",
    "HS_CODE": "hs_code",
    "GROSS_WEIGHT": "gross_weight",
    "NET_WEIGHT": "net_weight",
    "PACKAGES_COUNT": "packages_count",
    "COUNTRY_OF_ORIGIN": "country_of_origin",
    "FREIGHT_CHARGES": "freight_charges",
    "TRACKING_ID": "tracking_id",
}


class LayoutLMv3InvoiceExtractor:
    def __init__(self, model_dir: str = "layoutlmv3_onnx_int8", use_gpu: bool = False):
        self.model_dir = Path(model_dir)
        self.processor = AutoProcessor.from_pretrained(str(self.model_dir), apply_ocr=False)

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_gpu
            else ["CPUExecutionProvider"]
        )
        onnx_path = self.model_dir / "model_quantized.onnx"
        if not onnx_path.exists():
            onnx_path = self.model_dir / "model.onnx"

        self.session = ort.InferenceSession(str(onnx_path), providers=providers)

        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.id2label = {int(k): v for k, v in cfg["id2label"].items()}

    def extract_entities(self, tokens: list[dict], page_image: Image.Image) -> dict[str, str]:
        words, boxes = [], []
        for t in tokens:
            clean_txt = CJK_RE.sub("", t["text"]).strip()
            if not clean_txt:
                continue
            words.append(clean_txt)
            boxes.append(t["bbox"])

        if not words:
            return {}

        encoding = self.processor(
            images=page_image.convert("RGB"),
            text=words,
            boxes=boxes,
            truncation=True,
            max_length=512,
            return_tensors="np",
        )

        ort_inputs = {
            "input_ids": encoding["input_ids"].astype(np.int64),
            "attention_mask": encoding["attention_mask"].astype(np.int64),
            "bbox": encoding["bbox"].astype(np.int64),
            "pixel_values": encoding["pixel_values"].astype(np.float32),
        }

        logits = self.session.run(None, ort_inputs)[0]
        pred_ids = np.argmax(logits, axis=-1)[0]
        word_ids = encoding.word_ids(batch_index=0)

        entities: dict[str, list[str]] = {}
        seen_words = set()

        for token_idx, word_idx in enumerate(word_ids):
            if word_idx is None or word_idx in seen_words:
                continue
            seen_words.add(word_idx)

            raw_label = self.id2label.get(int(pred_ids[token_idx]), "O")
            if raw_label == "O":
                continue

            base_label = re.sub(r"^[BI]-", "", raw_label).upper()
            schema_field = LABEL_MAP.get(base_label)
            if schema_field:
                entities.setdefault(schema_field, []).append(words[word_idx])

        return {k: " ".join(v).strip() for k, v in entities.items() if v}
