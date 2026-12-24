"""Second look at a bill: enlarged crops, and how sure Patram was of each value.

Patram sees at most about 1.7 megapixels per image, so an enlarged part of the page gives
it more detail than the full page, and a different view is less likely to repeat an invention.
"""
import re

from PIL import Image

from .extract import FIELDS, ITEM_FIELDS, to_bill

MAX_PIXELS = 1_600_000  # just under Patram's 24-tile limit
BANDS = {  # name: (top, bottom, fields); bands overlap so no row is lost at an edge
    "header": (0.0, 0.5, ["seller_name", "seller_gstin", "buyer_name", "buyer_gstin", "invoice_no", "invoice_date"]),
    "items": (0.12, 0.85, []),
    "totals": (0.4, 1.0, ["taxable_value", "gst_rate", "cgst", "sgst", "igst", "round_off", "total", "amount_in_words"]),
}
_TAIL = " Copy every value as printed. Use null for any value that is absent or cannot be read. Do not calculate or guess values."


def band_prompt(name):
    fields = BANDS[name][2]
    if name == "items":
        keys = "items. items is a list with one object per product row, with keys " + ", ".join(ITEM_FIELDS)
    else:
        keys = ", ".join(fields)
    rate = " gst_rate is the full GST percentage (CGST plus SGST, or IGST)." if name == "totals" else ""
    return "This is part of an invoice. Extract the following as JSON, using exactly these keys: " + keys + "." + rate + _TAIL


def crops(image, bands=BANDS):
    out = {}
    for name, (top, bottom, _) in bands.items():
        part = image.crop((0, int(image.height * top), image.width, int(image.height * bottom)))
        scale = min(2.5, (MAX_PIXELS / (part.width * part.height)) ** 0.5)
        if scale > 1:
            part = part.resize((int(part.width * scale), int(part.height * scale)), Image.LANCZOS)
        out[name] = part
    return out


def merge_bands(answers, bands=BANDS, fields=FIELDS, item_fields=ITEM_FIELDS):
    """One bill from the crop answers, or None. Each field comes only from its own crop."""
    bills = {name: to_bill(answers.get(name), fields, item_fields) for name in bands}
    if not any(bills.values()):
        return None
    merged = dict.fromkeys(fields)
    for name, (_, _, own) in bands.items():
        for f in own:
            merged[f] = (bills[name] or {}).get(f)
    merged["items"] = (bills["items"] or {}).get("items") or []
    return merged


_PAIR = re.compile(r'"(\w+)"\s*:\s*(?:"((?:[^"\\]|\\.)*)"|(-?[\d.]+|null))')


def field_confidence(pieces, fields=FIELDS, item_fields=ITEM_FIELDS):
    """pieces: [(text, probability)] per generated token. Returns the weakest token inside each value."""
    text, spans = "", []
    for piece, p in pieces:
        spans.append((len(text), len(text) + len(piece), p))
        text += piece
    out, seen = {}, {}
    for m in _PAIR.finditer(text):
        key, group = m.group(1), 2 if m.group(2) is not None else 3
        if key in item_fields:
            i = seen[key] = seen.get(key, -1) + 1
            key = f"items.{i}.{key}"
        elif key not in fields:
            continue
        a, b = m.span(group)
        inside = [p for s, e, p in spans if s < b and e > a]
        if inside and key not in out:
            out[key] = min(inside)
    return out
