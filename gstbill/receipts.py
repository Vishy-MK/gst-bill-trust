"""Shop receipts from the public CORD benchmark, judged by the same decision logic as GST bills."""
import re
from decimal import Decimal

from .decide import Schema
from .rules import Check, _equal, _sum

FIELDS = ("subtotal", "tax", "service", "discount", "total", "cash", "change")
ITEM_FIELDS = ("name", "qty", "price")
TOL = Decimal(1)
_TAIL = " Copy every value as printed. Use null for any value that is absent or cannot be read. Do not calculate or guess values."
_KEYS = ("subtotal, tax, service, discount, total, cash, change. service is a service charge, cash is the amount the customer "
         "handed over in cash, change is the money returned.")
FULL_PROMPT = ("Extract the following fields from this receipt as JSON, using exactly these keys: items, " + _KEYS
               + " items is a list of objects with keys name, qty, price, where price is the line total." + _TAIL)
BANDS = {"items": (0.0, 0.8, []), "totals": (0.35, 1.0, list(FIELDS))}
PROMPTS = {
    "items": "This is part of a receipt. Extract the following as JSON, using exactly these keys: items. items is a list with one "
             "object per product, with keys name, qty, price, where price is the line total." + _TAIL,
    "totals": "This is part of a receipt. Extract the following as JSON, using exactly these keys: " + _KEYS + _TAIL,
}


def rupiah(value):
    """Indonesian amounts use . or , for thousands and rarely print decimals."""
    s = re.sub(r"(?i)rp\.?|idr|\s", "", str(value or ""))
    s = re.sub(r"[.,]\d{2}$", "", s)
    if not re.fullmatch(r"-?\d{1,3}([.,]\d{3})+|-?\d+", s):
        return None
    return Decimal(re.sub(r"[.,]", "", s))


def canonical(field, value):
    if value is None:
        return None
    number = rupiah(value) if field.rsplit(".", 1)[-1] != "name" else None
    return number if number is not None else re.sub(r"[\W_]", "", str(value)).lower()


def check_receipt(r):
    get = lambda k: rupiah(r.get(k))
    optional = lambda k: get(k) if r.get(k) else Decimal(0)
    items = r.get("items") or []
    out = [_equal("items_sum", tuple(f"items.{i}.price" for i in range(len(items))) + ("subtotal",),
                  _sum(rupiah(i.get("price")) for i in items), get("subtotal"), TOL)]
    discount = optional("discount")
    parts = _sum([get("subtotal"), optional("tax"), optional("service"), None if discount is None else -abs(discount)])
    used = ("subtotal", "total") + tuple(k for k in ("tax", "service", "discount") if r.get(k))
    out.append(_equal("total_sum", used, parts, get("total"), TOL))
    cash, change = get("cash"), get("change")
    out.append(_equal("cash_change", ("cash", "change", "total"), None if cash is None or change is None else cash - change, get("total"), TOL))
    return out


# English and Indonesian words printed beside the amounts. First match wins.
LABELS = (
    ("other", r"non[\s-]*(tunai|cash)|pembulatan|round|total\s*(item|qty|pcs)"),
    ("change", r"kembal|change|\bcg\b"), ("subtotal", r"sub\W*(total|ttl)"),
    ("tax", r"\btax|pajak|\bppn|\bpb\s*-?[1il]|\bp\.?\s*rest|\bvat\b|\bgst\b"), ("service", r"serv|\bsvc|\bsc\b|layanan"),
    ("discount", r"disc|diskon|potongan|promo|voucher"),
    ("other", r"card|visa|master|debit|debet|kredit|credit|\bedc\b|go-?pay|\bovo\b|\bbca\b|flazz"),
    ("cash", r"tunai|cash|tender"), ("total", r"total|jumlah|\bttl\b|\btl\b|\bdue?\b"))
RECEIPT = Schema(FIELDS, ITEM_FIELDS, check_receipt, canonical, lambda field, flat, checks: field != "total" and "." not in field,
                 parse=rupiah, labels=LABELS, numbers=frozenset({"qty", "price"}))


def cord_truth(annotation):
    """The printed summary amounts from a CORD label. A list means the same line was printed more than once; the last is final."""
    gt = annotation["gt_parse"]

    def pick(section, key):
        part = gt.get(section) or {}
        if isinstance(part, list):
            part = part[-1] if part else {}
        value = part.get(key)
        if isinstance(value, list):
            value = value[-1] if value else None
        return value if isinstance(value, str) else None

    return dict(subtotal=pick("sub_total", "subtotal_price"), tax=pick("sub_total", "tax_price"),
                service=pick("sub_total", "service_price"), discount=pick("sub_total", "discount_price"),
                total=pick("total", "total_price"), cash=pick("total", "cashprice"), change=pick("total", "changeprice"), items=[])
