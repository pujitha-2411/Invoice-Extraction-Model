#!/usr/bin/env python3
import re
from typing import Dict, List, Optional

FIELD_PATTERNS: Dict[str, List[str]] = {
    "invoice_number": [
        r"(?:invoice|inv)[.\s]*(?:no|number|#)[.:;]?\s*([A-Z]{2,5}\s*-\s*[A-Z0-9]{4,14})",
        r"(?:invoice|billing\s*document|billing|shipment|doc|bill|tax\s*invoice|rechnung|发票)\s*(?:no|number|nr|#|num|号)[.:;]?\s*(?:&?\s*date)?[.:;]?\s*[:#]?\s*((?=[A-Za-z0-9/-]*\d)[A-Za-z0-9][-A-Za-z0-9/]{3,24})",
        r"(?:inv[.\s]*no|document\s*number|ref[.\s]*no)[.:;]?\s*[:#]?\s*((?=[A-Za-z0-9/-]*\d)[A-Za-z0-9][-A-Za-z0-9/]{3,24})",
        r"^INVOICE\s+#?\s*((?=[A-Za-z0-9/-]*\d)[A-Za-z0-9][-A-Za-z0-9/]{3,24})",
        r"Intercompany\s+Billing[\s\S]{0,250}?Number/Date[\s\S]{0,200}?\b(\d{8,12})\b",
        r"Invoice\s+No\.[\s\S]{0,120}?\b(\d{8,12})\s+\d{7,12}\s+\d{8,12}\b",
        r"\b(?:Invoice|Billing)\s+(?:No|Doc|Document)\.?\b[^\d\n]{0,80}?(\d{7,12})\b",
    ],
    "invoice_date": [
        r"(?:date\s*(?:of\s+)?(?:issue|invoice|shipment|billing)?)[:\s]+(\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4})",
        r"(?:invoice|shipment|billing)\s*date[:\s]+(\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4})",
        r"(?:invoice\s*date|date\s*of\s*(?:invoice|issue)|issued?\s*on?)[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
        r"\b(\d{1,2}[-/\s](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/,\s]+\d{2,4})\b",
        r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4})\b",
        r"\b(\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})\b",
    ],
    "invoice_value": [
        r"(?:total\s+(?:net\s+)?(?:value|amount)|grand\s+total|invoice\s+(?:total|value)|amount\s+(?:due|payable)|net\s+amount|total\s+price|合计|总计)\s*(?:\([A-Z]{3}\))?[:\s]*(?:USD|EUR|GBP|CNY|RMB|INR|[$€£¥₹])?\s*([\d.,]+)",
        r"(?:total|fifal|final)\s*(?:price\s*net|amount)\s*(?:\[?[A-Z]{3}\]?)?[^\d]{0,20}([\d.,]{2,})",
        r"([\d.,]{3,})\s*(?:Value\s+Added\s+Tax|Final\s+amount)",
        r"(?:total\s+ext(?:\.)?\s*price)[:\s]*[$€£¥₹]?\s*([\d.,]+)",
        r"\bTOTAL\b\s*(?:\([A-Z]{3}\))?[:\s]+(?:USD|EUR|GBP|CNY|RMB|INR|[$€£¥₹])?\s*([\d,]{1,12}\.\d{2})\b",
        r"\b(?:USD|EUR|GBP|CNY|RMB|INR)\s*[:$]?\s*([\d,]{1,12}\.\d{2})\b",
    ],
    "po_number": [
        r"(?:po|p\.?o\.?|customer\s*po|purchase\s*order)\s*(?:#|number|no)[.:;]?\s*[:#]?\s*((?=[A-Za-z0-9/-]*\d)[A-Za-z0-9][-A-Za-z0-9/]{2,})",
        r"Order\s+No\.[\s\S]{0,120}?\b\d{8,12}\s+\d{7,12}\s+(\d{8,12})\b",
        r"\bOrder\s+No\.?\b[^\d\n]{0,60}?(\d{7,12})\b",
        r"(?:customer\s+ref(?:erence)?)[:\s]+((?=[A-Za-z0-9/-]*\d)[A-Za-z0-9][-A-Za-z0-9/]{2,})",
    ],
    "currency": [
        r"(?:currency|cur|curr|币种)[:\s]*([A-Za-z]{3}|[$€£¥₹]|RMB)",
        r"\b(USD|EUR|GBP|JPY|CNY|RMB|INR|AED|SGD)\b",
    ],
    "consignor_name": [
        r"\b(Thermo\s+Fisher\s+Scientific(?:\s*\([^)]+\))?(?:\s+GmbH|\s+Inc\.?|\s+Ltd\.?)?)",
        r"(?:shipper|seller|consignor|exporter|vendor|supplier|发货人)[:\s]*\n*([A-Z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff\s.,&()-]{3,70}?(?:Co\.?,?\s*Ltd\.?|Pvt\.?\s*Ltd\.?|Ltd\.?|Inc\.?|GmbH|Corp\.?|LLC))",
        r"(?:shipper|seller|consignor|exporter|vendor|supplier|发货人)[:\s]*\n*([A-Z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff\s.,&()-]{3,70})",
    ],
    "consignee_name": [
        r"\b(OTIS\s+ELEVATOR(?:\s+CO(?:MPANY)?\.?(?:\s*\(INDIA\))?(?:\s+LTD\.?)?)?)",
        r"\b(HONEYWELL\s+MEASUREX[^\n,]{0,40})",
        r"(?:sold\s*to(?:\s*party)?|consignee|bill[-\s]*to(?:\s*party)?|ship[-\s]*to(?:\s*party)?|payer|buyer|importer|messrs|for\s+account\s*&?\s*risk\s+of|收货人)[:\s]*(?:[A-Z]{2,4}\d{3,6}\s+)?([A-Z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff\s.,&()-]{3,60}?(?:Pvt\.?\s*Ltd\.?|Ltd\.?|Inc\.?|GmbH|Corp\.?|Co\.?))",
        r"(?:sold\s*to(?:\s*party)?|consignee|bill[-\s]*to(?:\s*party)?|ship[-\s]*to(?:\s*party)?|payer|buyer|importer|messrs|收货人)[:\s]*\n*([A-Z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff\s.,&()-]{3,70})",
    ],
    "packages_count": [r"(?:total\s+)?(?:packages?|ctn|pcs|pieces?|cartons?|件数)[:\s]*(\d+)"],
    "gross_weight": [r"(?:gross\s*weight|g\.?\s*w\b|毛重)[:\s]*([\d,]+(?:\.\d+)?)\s*(?:kgs?|lbs?)?"],
    "net_weight": [r"(?:net\s*weight|n\.?\s*w\b|净重)[:\s]*([\d,]+(?:\.\d+)?)\s*(?:kgs?|lbs?)?"],
    "incoterms": [r"\b(CIF|FOB|CIP|DAP|DDP|EXW|FCA|CPT|DAT|DDU|CFR)\b"],
    "country_of_origin": [r"(?:made\s*in|country\s*of\s*origin|origin|原产国)[:\s]+([A-Z]{2}|[A-Za-z\u4e00-\u9fff]{3,15})\b"],
    "eccn": [r"(?:ECCN|export\s*control\s*classification\s*number)[:\s]*((?=[A-Z0-9]*\d)[A-Z0-9]{5})"],
    "container_number": [r"\b([A-Z]{4}\d{7})\b"],
    "hs_code": [r"(?:HS\s*code|commodity\s*code|harmonized\s*code|tariff|海关编码)[:\s]*(\d{4}\.?\d{2}(?:\.?\d{2,4})?)"],
    "cbm": [r"(?:cbm|cubic\s*meters?)[:\s]*([\d.]+)"],
    "freight_charges": [r"(?:freight|freight\s*charges)[:\s]*[$€£¥₹]?\s*([\d,]+(?:\.\d+)?)"],
    "tracking_id": [
        r"(?:MAWB|HAWB|AWB|tracking)\s*(?:no|number|#)?[.:;]?\s*((?=[A-Z0-9-]*\d)[A-Z0-9-]{6,})",
        r"\b(\d{3}-?\d{8})\b",
    ],
}
INCOTERMS_2020 = {"CIF", "FOB", "CIP", "DAP", "DDP", "EXW", "FCA", "CPT", "DAT", "DDU", "CFR"}
CURRENCY_MAP = {"$": "USD", "US$": "USD", "€": "EUR", "£": "GBP", "¥": "CNY", "RMB": "CNY", "₹": "INR"}

_FIELD_VALUE_LIMITS: Dict[str, int] = {
    "consignor_name": 80, "consignee_name": 80, "supplier_name": 80,
    "importer_name": 80, "exporter_name": 80, "carrier_name": 80,
    "vessel_name": 80, "forwarder_name": 80, "broker_name": 80,
    "manufacturer_name": 80, "consignor_address": 120, "consignee_address": 120,
}

_NUMERIC_FIELDS = {
    "invoice_value", "total_net", "subtotal", "gross_weight", "net_weight",
    "freight_charges", "insurance_charges", "total_tax", "cbm",
    "number_of_packages", "packages_count", "line_item_count", "total_line_items",
}

_DATE_FIELDS = {"invoice_date", "shipping_date", "date_of_shipment"}

_CODE_FIELDS = {
    "invoice_number", "purchase_order_number", "po_number", "hs_code",
    "eccn", "container_number", "seal_number", "tracking_id",
    "package_tracking_id", "license_number", "document_number", "reference",
}

_KNOWN_INCOTERMS = INCOTERMS_2020
_KNOWN_CURRENCIES = {
    "USD", "EUR", "GBP", "JPY", "CNY", "INR", "AED", "SGD",
    "MYR", "THB", "VND", "KRW", "AUD", "CAD", "CHF", "NZD",
}

_PURE_LABEL_VALUES = {
    "invoice", "invoice no", "invoice number", "invoice date", "invoice value",
    "shipper", "consignor", "consignee", "seller", "buyer", "bill to", "to",
    "from", "currency", "terms", "incoterms", "made in", "origin", "freight",
    "gross weight", "net weight", "packages", "hs code", "hs tariff", "eccn",
    "consignor address", "consignee address", "ship to", "ship from",
    "port of loading", "port of discharge", "tracking", "awb", "hawb", "mawb",
    "container", "seal", "reference", "importer", "exporter", "carrier",
    "notify party", "destination", "port", "vessel", "payment terms",
    "delivery", "customer", "page", "no", "thermo", "commodity",
    "co., ltd", "co.,ltd", "co.ltd", "co. ltd", "ltd", "inc", "gmbh", "corp",
}

_BOILERPLATE_SNIPPETS = (
    "u.s. government", "otherwise auth", "contrary to u.s.",
    "diversion contrary", "delivery address", "port of loading",
    "final destination", "commercial invoice", "packing list",
    "purchase order is accepted", "acceptance of buyers", "terms and conditions", "of origin eccn", "quantity value", "eccn quantity",
)


def _clean_value(field: str, value: str) -> Optional[str]:
    v = value.strip()
    if not v:
        return None
    if field in {"invoice_number", "po_number"}:
        v = re.sub(r"^(?:date|no|number|ref)[.:#\s]+", "", v, flags=re.IGNORECASE).strip()
    if field == "incoterms":
        v_upper = v.upper()
        return v_upper if v_upper in INCOTERMS_2020 else None
    if field == "currency":
        if v in CURRENCY_MAP:
            return CURRENCY_MAP[v]
        v_upper = v.upper()
        if v_upper in CURRENCY_MAP:
            return CURRENCY_MAP[v_upper]
        if len(v) == 3 and v.isalpha():
            return v_upper
        return None
    if field == "invoice_date" and not re.search(r"\d", v):
        return None
    if field == "invoice_value":
        if "," in v and "." in v and v.rfind(",") > v.rfind("."):
            v = v.replace(".", "").replace(",", ".")
        elif "," in v and "." not in v and len(v.split(",")[-1]) == 2:
            v = v.replace(",", ".")
    return v


def validate_field_value(field: str, value: str) -> Optional[str]:
    v = (value or "").strip()
    if not v:
        return None
    if field in {"invoice_number", "po_number"}:
        v = re.sub(r"^(?:date|no|number|ref)[.:#\s]+", "", v, flags=re.IGNORECASE).strip()

    v_lower = v.lower().rstrip(":.").strip()
    if v_lower in _PURE_LABEL_VALUES:
        return None

    if field in {"consignor_name", "consignee_name"}:
        if any(bad in v_lower for bad in _BOILERPLATE_SNIPPETS):
            return None
        if len(v) < 4 or v.isdigit() or len(v.split()) < 2:
            return None

    alpha_words = [w for w in re.split(r"[^A-Za-z]+", v_lower) if w]
    if alpha_words and all(w in _PURE_LABEL_VALUES for w in alpha_words):
        return None

    if len(v) > _FIELD_VALUE_LIMITS.get(field, 120):
        return None

    word_count = len(v.split())
    if word_count > 12 and field not in _FIELD_VALUE_LIMITS:
        return None

    if field in _NUMERIC_FIELDS:
        cleaned_num = v.replace(",", "").replace(" ", "")
        if not re.search(r"^\d+(\.\d+)?$", cleaned_num):
            return None

    if field in _DATE_FIELDS:
        has_num = bool(re.search(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", v))
        has_mon = bool(re.search(r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*", v, re.I))
        if not (has_num or has_mon):
            return None

    if field == "hs_code":
        digits = re.sub(r"\D", "", v)
        if " " in v or not (6 <= len(digits) <= 10):
            return None

    if field in _CODE_FIELDS:
        if word_count > 8 or not re.search(r"\d", v):
            return None

    if field == "incoterms":
        return v.upper() if v.upper() in _KNOWN_INCOTERMS else None

    if field == "currency":
        v_norm = CURRENCY_MAP.get(v.upper(), v.upper())
        return v_norm if v_norm in _KNOWN_CURRENCIES else None

    if field in {"country_of_origin", "country_of_destination"}:
        if word_count > 6 or len(v) > 60:
            return None

    return v


def extract_regex_fields(text: str) -> Dict[str, str]:
    text = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2015]", "-", text).replace("\uffe5", "?")
    result: Dict[str, str] = {}
    seen_patterns: set = set()

    sections = {
        "invoice_number": text[:1500],
        "invoice_date": text[:1200],
        "invoice_value": text,
        "po_number": text[:1200],
        "currency": text[:1200],
        "consignor_name": text[:1500],
        "consignee_name": text[:1500],
        "packages_count": text,
        "gross_weight": text,
        "net_weight": text,
        "incoterms": text,
        "country_of_origin": text[:1500],
        "eccn": text,
        "container_number": text,
        "hs_code": text,
        "cbm": text,
        "freight_charges": text,
        "tracking_id": text,
    }

    for field, patterns in FIELD_PATTERNS.items():
        search_text = sections.get(field, text)
        for pattern in patterns:
            pattern_key = f"{field}:{pattern}"
            if pattern_key in seen_patterns:
                continue
            seen_patterns.add(pattern_key)
            m = re.search(pattern, search_text, re.IGNORECASE)
            if m:
                cleaned = _clean_value(field, m.group(1))
                if cleaned:
                    result[field] = cleaned
                    break

    if "consignee_name" not in result:
        tf_in = re.search(r"\b(Thermo\s+Fisher\s+Scientific\s+India\s+Pvt\.?\s*Ltd\.?)", text, re.I)
        if tf_in:
            result["consignee_name"] = tf_in.group(1)

    if "consignor_name" not in result:
        top_corp = re.search(
            r"\b([A-Z][A-Za-z0-9&.,-]+\s+[A-Za-z0-9&.,\s-]{2,55}?(?:Co\.?,?\s*Ltd\.?|Pvt\.?\s*Ltd\.?|Ltd\.?|Inc\.?|GmbH|Corp\.?|LLC|S\.A\.|B\.V\.))",
            text[:600],
        )
        if top_corp:
            candidate = top_corp.group(1).strip()
            if validate_field_value("consignor_name", candidate):
                result["consignor_name"] = candidate

    case_weights = re.findall(r"\b\d+\.\s*Case\s+(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*KG\b", text, re.IGNORECASE)
    if case_weights:
        if "packages_count" not in result:
            result["packages_count"] = str(len(case_weights))
        if "gross_weight" not in result:
            result["gross_weight"] = str(sum(float(g) for g, _ in case_weights))
        if "net_weight" not in result:
            result["net_weight"] = str(sum(float(n) for _, n in case_weights))

    for field in list(result.keys()):
        if validate_field_value(field, result[field]) is None:
            del result[field]

    _apply_extra_vendor_rules(text, result)

    for field in list(result.keys()):
        if validate_field_value(field, result[field]) is None:
            del result[field]

    return result


def _apply_extra_vendor_rules(text: str, result: Dict[str, str]) -> None:
    if "invoice_number" not in result:
        m_osc = re.search(r"INVOICE\s+NO[^A-Z0-9]{1,8}([A-Z]{2,5}\s*-\s*[A-Z0-9]{4,14})", text[:1500], re.I)
        if m_osc:
            result["invoice_number"] = re.sub(r"\s+", "", m_osc.group(1))
        else:
            m_fvi = re.search(r"\b(FVI\d{2}\s*-\s*\d{3,6})\b", text[:2000], re.I)
            if m_fvi:
                result["invoice_number"] = re.sub(r"\s+", "", m_fvi.group(1))
            else:
                m_eu = re.search(r"(?:Rechnung|Beleg|Factura|Invoice\s+No\.?)\s*[:#]?\s*([A-Z0-9/-]*\d{5,12})\b", text[:2500], re.I)
                if m_eu:
                    result["invoice_number"] = m_eu.group(1)

    if "invoice_date" not in result:
        m_cn = re.search(r"(\d{4})\s*?\s*(\d{1,2})\s*?\s*(\d{1,2})\s*?", text[:2500])
        if m_cn:
            result["invoice_date"] = f"{m_cn.group(1)}-{int(m_cn.group(2)):02d}-{int(m_cn.group(3)):02d}"
        else:
            m_iso = re.search(r"\b(202\d[-/.]\d{1,2}[-/.]\d{1,2})\b", text[:3000])
            if m_iso:
                result["invoice_date"] = m_iso.group(1)

    if "currency" not in result:
        if re.search(r"(?:US\$|\$\s*\d|\bU\.S\.A\.?\b)", text):
            result["currency"] = "USD"
        elif "?" in text:
            result["currency"] = "EUR"

    if "consignor_name" not in result:
        m_corp = re.search(
            r"\b([A-Z][A-Za-z0-9&.,()-]+(?:\s+[A-Za-z0-9&.,()-]+){0,6}\s+(?:Co\.?,?\s*Ltd\.?|Pvt\.?,?\s*Ltd\.?|Ltd\.?|Inc\.?|GmbH|Corp\.?|LLC|B\.V\.|S\.A\.))",
            text[:1000],
        )
        if m_corp and validate_field_value("consignor_name", m_corp.group(1)):
            result["consignor_name"] = m_corp.group(1).strip()

    if "consignee_name" not in result:
        m_otis = re.search(r"\b(OTIS\s+Elevator(?:\s+Company|\s+Co\.?)?(?:\s*\(India\))?(?:\s+Ltd\.?)?)", text[:2500], re.I)
        if m_otis:
            result["consignee_name"] = re.sub(r"\s+", " ", m_otis.group(1)).strip()

    # Fix BST26 where "732PCS" appeared before "?45,356.45"
    m_yen_tot = re.search(r"TOTAL\s+AMOUNT[\s\S]{0,40}?[?$?]\s*([\d,]{1,12}\.\d{2})", text, re.I)
    if m_yen_tot:
        result["invoice_value"] = m_yen_tot.group(1)
    elif "invoice_value" not in result:
        m_tot = re.search(
            r"(?:Total\s+(?:Amount|Value|Net|Invoice|USD|EUR|CNY)|Grand\s+Total|Net\s+Amount)[\s\S]{0,60}?([\d,]{1,12}\.\d{2})\b",
            text,
            re.I,
        )
        if m_tot:
            result["invoice_value"] = m_tot.group(1)
