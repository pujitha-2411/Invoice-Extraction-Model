import re
from PIL import Image
from step3_layoutlmv3_extractor import LayoutLMv3InvoiceExtractor

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]+")

NOISE_PHRASES = (
    "buyer", "consignee", "shipper", "seller", "exporter", "tax id",
    "country of origin", "of goods", "invoice no", "invoice number",
    "page 1", "quantity", "coo", "code:", "phone:", "fax:",
)

ANCHOR_PATTERNS = {
    "invoice_number": re.compile(r"^(?:invoice|inv)\s*(?:no|number|#)[.:;]?$", re.I),
    "invoice_date": re.compile(r"^(?:invoice\s*)?date[.:;]?$", re.I),
    "po_number": re.compile(r"^(?:p\.?o\.?|purchase\s*order|buyer'?s\s*ref)[.:;#]?$", re.I),
    "hs_code": re.compile(r"^(?:hs|h\.s\.|tariff|commodity)\s*(?:code|no)[.:;]?$", re.I),
    "consignee_name": re.compile(r"^(?:consignee|buyer|bill\s*to|ship\s*to)[.:;]?$", re.I),
    "consignor_name": re.compile(r"^(?:consignor|seller|shipper|exporter)[.:;]?$", re.I),
    "country_of_origin": re.compile(r"^(?:country\s*of\s*)?origin[.:;]?$", re.I),
    "gross_weight": re.compile(r"^gross\s*(?:wt|weight)[.:;]?$", re.I),
    "net_weight": re.compile(r"^net\s*(?:wt|weight)[.:;]?$", re.I),
    "packages_count": re.compile(r"^(?:packages|cartons|pkgs)[.:;]?$", re.I),
    "invoice_value": re.compile(r"^(?:grand\s*)?total(?:\s*amount|\s*value)?[.:;]?$", re.I),
}


def _is_noise(val: str) -> bool:
    v = val.lower().strip()
    if len(v) < 2:
        return True
    return any(p in v for p in NOISE_PHRASES)


class UniversalInvoiceExtractor:
    def __init__(self, model_dir: str = "layoutlmv3_onnx_int8", use_gpu: bool = False):
        self.lm_extractor = LayoutLMv3InvoiceExtractor(model_dir=model_dir, use_gpu=use_gpu)

    def _spatial_pair(self, tokens: list[dict]) -> dict[str, str]:
        clean_toks = []
        for t in tokens:
            txt = CJK_RE.sub("", t["text"]).strip()
            box = t.get("bbox") or t.get("box")
            if txt and isinstance(box, list) and len(box) == 4:
                clean_toks.append({"text": txt, "box": box})

        extracted: dict[str, str] = {}
        for idx, tok in enumerate(clean_toks):
            tx0, ty0, tx1, ty1 = tok["box"]
            cand_label = tok["text"]
            end_x1 = tx1
            if idx + 1 < len(clean_toks):
                nxt = clean_toks[idx + 1]
                nx0, ny0, nx1, ny1 = nxt["box"]
                if abs(ny0 - ty0) <= 12 and 0 <= (nx0 - tx1) <= 35:
                    two_w = f"{tok['text']} {nxt['text']}"
                    for pat in ANCHOR_PATTERNS.values():
                        if pat.match(two_w):
                            cand_label = two_w
                            end_x1 = nx1
                            break
            matched_field = None
            for field, pat in ANCHOR_PATTERNS.items():
                if pat.match(cand_label):
                    matched_field = field
                    break
            if not matched_field or matched_field in extracted:
                continue

            lx0, ly0, lx1, ly1 = tok["box"]
            right_vals, below_vals = [], []
            for other in clean_toks:
                if other is tok:
                    continue
                ox0, oy0, ox1, oy1 = other["box"]
                if abs(oy0 - ly0) <= 14 and 0 < (ox0 - end_x1) <= 280:
                    right_vals.append((ox0, other["text"]))
                elif 4 < (oy0 - ly1) <= 55 and abs(ox0 - lx0) <= 110:
                    below_vals.append((oy0, ox0, other["text"]))

            chosen = ""
            if right_vals:
                right_vals.sort(key=lambda item: item)
                chosen = " ".join(w for _, w in right_vals[:4]).strip()
            elif below_vals:
                below_vals.sort(key=lambda item: (item, item))
                first_y, _, _ = next(iter(below_vals))
                chosen = " ".join(w for y, _, w in below_vals if abs(y - first_y) <= 12)[:50].strip()

            if chosen and not _is_noise(chosen):
                extracted[matched_field] = chosen

        return extracted

    def extract_entities(self, tokens: list[dict], page_image: Image.Image) -> dict[str, str]:
        lm_fields = self.lm_extractor.extract_entities(tokens, page_image)
        clean_lm = {k: v for k, v in lm_fields.items() if not _is_noise(v)}
        spatial_fields = self._spatial_pair(tokens)
        return {**spatial_fields, **clean_lm}
