import re
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class LineItemSchema(BaseModel):
    item_no: Optional[str] = None
    material_no: Optional[str] = None
    description: Optional[str] = None
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    amount: Optional[float] = None
    hs_code: Optional[str] = None
    country_of_origin: Optional[str] = None


class CommercialInvoiceSchema(BaseModel):
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    invoice_value: Optional[float] = None
    currency: Optional[str] = None
    consignor_name: Optional[str] = None
    consignee_name: Optional[str] = None
    po_number: Optional[str] = None
    hs_code: Optional[str] = None
    container_number: Optional[str] = None
    gross_weight: Optional[float] = None
    net_weight: Optional[float] = None
    packages_count: Optional[int] = None
    country_of_origin: Optional[str] = None
    incoterms: Optional[str] = None
    line_items: list[LineItemSchema] = Field(default_factory=list)

    @field_validator("invoice_value", "gross_weight", "net_weight", mode="before")
    @classmethod
    def parse_float(cls, v):
        if v in (None, ""):
            return None
        if isinstance(v, (int, float)):
            return float(v)
        s = re.sub(r"[^0-9.,']", "", str(v)).replace("'", "")
        if re.match(r"^\d{1,3}(?:\.\d{3})+,\d{2}$", s) or re.match(r"^\d+,\d{2}$", s):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
        try:
            return float(s) if s else None
        except ValueError:
            return None

    @field_validator("packages_count", mode="before")
    @classmethod
    def parse_int(cls, v):
        if v in (None, ""):
            return None
        m = re.search(r"\b(\d{1,4})\b", str(v))
        return int(m.group(1)) if m else None

    @field_validator("incoterms", mode="before")
    @classmethod
    def clean_inco(cls, v):
        if not v:
            return None
        s = re.sub(r"[^A-Za-z]", "", str(v)).upper()
        return "EXW" if s.startswith("EXW") else (s[:3] if len(s) >= 3 else None)

    @field_validator("currency", mode="before")
    @classmethod
    def clean_curr(cls, v):
        if not v:
            return None
        s = re.sub(r"[^A-Za-z]", "", str(v)).upper()
        return s[:3] if len(s) >= 3 else None


def normalize_and_validate(raw_fields: dict) -> str:
    cleaned = {k: (v.strip() if isinstance(v, str) else v) for k, v in raw_fields.items() if v not in (None, "")}
    return CommercialInvoiceSchema(**cleaned).model_dump_json()
