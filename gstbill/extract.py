"""Prompts for Patram and tolerant parsing of its JSON answers."""
import json
import re

FIELDS = ["seller_name", "seller_gstin", "buyer_name", "buyer_gstin", "invoice_no", "invoice_date",
          "taxable_value", "gst_rate", "cgst", "sgst", "igst", "round_off", "total", "amount_in_words"]
ITEM_FIELDS = ["description", "hsn", "qty", "rate", "amount"]

SCHEMA_PROMPT = (
    "Extract the following fields from this invoice as JSON, using exactly these keys: "
    + ", ".join(FIELDS) + ", items. items is a list of objects with keys " + ", ".join(ITEM_FIELDS)
    + ". Copy every value as printed. gst_rate is the full GST percentage (CGST plus SGST, or IGST). "
      "Use null for any value that is absent or cannot be read. Do not calculate or guess values."
)
PROMPTS = {"schema": SCHEMA_PROMPT, "markdown": "Parse this document to Markdown."}


def parse_json(text):
    """First JSON object in the answer, or None. Never repairs values."""
    text = re.sub(r"```(?:json)?", "", text or "")
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def to_bill(text, fields=FIELDS, item_fields=ITEM_FIELDS):
    """Normalise an answer to the bill shape; None when it is not usable JSON."""
    obj = parse_json(text)
    if obj is None:
        return None
    # Patram marks text it cannot read with <illegible_...> tags; a partly unreadable value is not a value.
    clean = lambda v: None if v is None or isinstance(v, (dict, list)) or "<illegible" in str(v) or str(v).strip().lower() in {"", "null", "none", "n/a"} else str(v).strip()
    bill = {k: clean(obj.get(k)) for k in fields}
    if bill.get("gst_rate"):
        bill["gst_rate"] = bill["gst_rate"].rstrip("% ")
    items = obj.get("items")
    bill["items"] = [{k: clean(i.get(k)) for k in item_fields} for i in items if isinstance(i, dict)] if isinstance(items, list) else []
    return bill
