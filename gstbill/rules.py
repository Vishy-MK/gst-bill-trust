"""Cross-field checks. Each names the fields it covers so errors can be localised.

status: pass | fail | skip. Skip means an input was missing or unparseable and is
never evidence that a value is right.
"""
from dataclasses import dataclass
from decimal import Decimal

from .gst import amount_words, money, normal_words, valid_gstin

TOL = Decimal("0.02")


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    fields: tuple
    detail: str = ""


def _equal(name, fields, left, right, tol=TOL):
    if left is None or right is None:
        return Check(name, "skip", fields, "missing or unreadable input")
    ok = abs(left - right) <= tol
    return Check(name, "pass" if ok else "fail", fields, "" if ok else f"{left} != {right}")


def _sum(values):
    values = list(values)
    return None if not values or None in values else sum(values, Decimal(0))


def check_bill(bill):
    get = lambda k: money(bill.get(k))
    out = []
    for f in ("seller_gstin", "buyer_gstin"):
        if not bill.get(f):
            out.append(Check(f"{f}_valid", "skip", (f,), "missing"))
        else:
            out.append(Check(f"{f}_valid", "pass" if valid_gstin(bill[f]) else "fail", (f,)))

    items = bill.get("items") or []
    amounts = []
    for i, it in enumerate(items):
        q, r, a = (money(it.get(k)) for k in ("qty", "rate", "amount"))
        amounts.append(a)
        out.append(_equal(f"item{i}_product", tuple(f"items.{i}.{k}" for k in ("qty", "rate", "amount")),
                          None if q is None or r is None else q * r, a))
    amount_fields = tuple(f"items.{i}.amount" for i in range(len(items)))
    out.append(_equal("items_sum", amount_fields + ("taxable_value",), _sum(amounts), get("taxable_value")))

    taxable, rate = get("taxable_value"), get("gst_rate")
    cgst, sgst, igst = get("cgst"), get("sgst"), get("igst")
    split = bool(bill.get("cgst") or bill.get("sgst"))
    taxes = ("cgst", "sgst") if split else ("igst",)
    tax = _sum([cgst, sgst]) if split else igst
    if split:
        out.append(_equal("cgst_equals_sgst", taxes, cgst, sgst))
    out.append(_equal("tax_rate", taxes + ("taxable_value", "gst_rate"),
                      None if taxable is None or rate is None else taxable * rate / 100, tax))

    # Seller/buyer state approximates place of supply; real bills can differ legally.
    a, b = bill.get("seller_gstin"), bill.get("buyer_gstin")
    if valid_gstin(a) and valid_gstin(b) and tax is not None:
        ok = (str(a).strip()[:2] == str(b).strip()[:2]) == split
        out.append(Check("tax_type_matches_states", "pass" if ok else "fail",
                         ("seller_gstin", "buyer_gstin") + taxes))
    else:
        out.append(Check("tax_type_matches_states", "skip", ("seller_gstin", "buyer_gstin") + taxes))

    total = get("total")
    round_off = get("round_off") if bill.get("round_off") else Decimal(0)
    out.append(_equal("total_sum", ("taxable_value",) + taxes + ("round_off", "total"),
                      _sum([taxable, tax, round_off]), total))
    words = bill.get("amount_in_words")
    if total is None or total < 0 or not words:
        out.append(Check("words_match_total", "skip", ("amount_in_words", "total")))
    else:
        ok = normal_words(words) == normal_words(amount_words(total))
        out.append(Check("words_match_total", "pass" if ok else "fail", ("amount_in_words", "total")))
    return out
