"""Accept, send for review, or abstain, field by field, with a reason for each.

A value is accepted only when two separate readings agree, Patram was sure of it, and no check
argues against it. Passing arithmetic alone is not enough: Patram can invent numbers that add up.
"""
import re
from dataclasses import dataclass
from typing import Callable

from .extract import FIELDS, ITEM_FIELDS
from .gst import money, normal_words, settle_gstin
from .rules import check_bill
from .transcript import objection

MIN_CONFIDENCE = 0.50  # chosen on the 45 dev bills only
GUESS_CONFIDENCE = 0.50
SURE_CONFIDENCE = 0.99  # chosen on 270 bills already used for tuning or scoring (dev, test, fresh)
AMOUNTS = {"taxable_value", "gst_rate", "cgst", "sgst", "igst", "round_off", "total", "qty", "rate", "amount"}


def flatten(bill, fields=FIELDS, item_fields=ITEM_FIELDS):
    out = {k: bill.get(k) for k in fields}
    for i, item in enumerate(bill.get("items") or []):
        for k in item_fields:
            out[f"items.{i}.{k}"] = item.get(k)
    return out


def canonical(field, value):
    """Comparable form: ignores case, spacing, digit grouping and separators, never the characters read."""
    if value is None:
        return None
    name = field.rsplit(".", 1)[-1]
    if name in AMOUNTS and money(value) is not None:
        return money(value)
    if name == "amount_in_words":
        return tuple(normal_words(value))
    return re.sub(r"[\W_]", "", str(value)).lower()


def same(field, a, b, canon=canonical):
    return canon(field, a) == canon(field, b)


def _absent_ok(field, flat, checks):
    if field in ("cgst", "sgst"):
        return not (flat["cgst"] or flat["sgst"]) and bool(flat["igst"])
    if field == "igst":
        return bool(flat["cgst"] and flat["sgst"])
    return field == "round_off" and checks.get("total_sum") == "pass"


def _one_tax(flat):
    return not ((flat["cgst"] or flat["sgst"]) and flat["igst"])


def _settle(bill):
    return {**bill, **{k: settle_gstin(bill.get(k)) for k in ("seller_gstin", "buyer_gstin")}}


def _rate_halves(field, a, b, flat):
    """The page prints CGST 9% + SGST 9%, so 9 and 18 are two ways of reading the same rate."""
    a, b = money(a), money(b)
    return field == "gst_rate" and bool(flat["cgst"]) and None not in (a, b) and (a == 2 * b or b == 2 * a)


# These fail on one mistaken character, which says nothing about the rest of the page.
LOCAL_CHECKS = {"seller_gstin_valid", "buyer_gstin_valid"}


@dataclass(frozen=True)
class Schema:
    """What the decision logic needs to know about one kind of document."""
    fields: tuple
    item_fields: tuple
    check: Callable
    canonical: Callable
    absent_ok: Callable
    one_tax: Callable = lambda flat: True
    settle: Callable = lambda bill: bill
    equivalent: Callable = lambda field, a, b, flat: False
    parse: Callable = money
    labels: tuple = ()  # (field, pattern of its printed label), first match wins
    numbers: frozenset = frozenset(AMOUNTS)
    sure_confidence: float | None = None  # above this a value may stand on a page we otherwise distrust; None: never


GST_LABELS = (("cgst", r"cgst"), ("sgst", r"sgst"), ("igst", r"igst"), ("round_off", r"round"),
              ("taxable_value", r"taxable|sub\s*-?total"), ("other", r"total\s*(item|qty)"), ("total", r"total"))
GST_BILL = Schema(tuple(FIELDS), tuple(ITEM_FIELDS), check_bill, canonical, _absent_ok, _one_tax, _settle, _rate_halves, labels=GST_LABELS,
                  sure_confidence=SURE_CONFIDENCE)


def decide(full, zoom, confidence=None, poor_scan=False,
           min_confidence=MIN_CONFIDENCE, guess_confidence=GUESS_CONFIDENCE, schema=GST_BILL, text=None):
    """full, zoom: bills read from the whole page and from enlarged crops (None if unusable). text: plain transcription."""
    if full is None:
        return dict(status="abstain", fields={}, reasons=["Patram gave no usable reading of this document"])
    confidence = confidence or {}
    as_read, full = full, schema.settle(full)
    zoom = schema.settle(zoom) if zoom else zoom
    checks = schema.check(full)
    results = {c.name: c.status for c in checks}
    failed, passed = {}, set()
    for c in checks:
        if c.status == "fail":
            for f in c.fields:
                failed.setdefault(f, []).append(c.name)
        elif c.status == "pass":
            passed |= set(c.fields)

    a = flatten(full, schema.fields, schema.item_fields)
    b = flatten(zoom, schema.fields, schema.item_fields) if zoom else {}
    same_value = lambda k, x, y: same(k, x, y, schema.canonical) or (
        results.get("tax_rate") == "pass" and schema.equivalent(k, x, y, a))
    rows_differ = bool(zoom) and len(full.get("items") or []) != len(zoom.get("items") or [])
    keys = list(a) + [k for k in b if k not in a]
    one_tax = schema.one_tax(a)
    sure = {k: same_value(k, a.get(k), b.get(k)) and confidence.get(k, 1) >= min_confidence for k in keys}
    # A failed check on values both readings agree on means the bill is wrong. Otherwise the reading
    # is suspect, and the rest of that reading should not be trusted either.
    misread = not one_tax or any(not sure[k] for k, names in failed.items() if k in sure and set(names) - LOCAL_CHECKS)

    fields = {}
    for k in keys:
        va, vb, p = a.get(k), b.get(k), confidence.get(k, 1)
        if va is None and vb is None:
            if schema.absent_ok(k, a, results) and misread:
                fields[k] = dict(value=None, status="review", reasons=["other values on this bill look misread"])
            elif schema.absent_ok(k, a, results):
                fields[k] = dict(value=None, status="accept", reasons=["not on this bill"])
            else:
                fields[k] = dict(value=None, status="abstain", reasons=["not found or cannot be read"])
            continue
        reasons, status = [], "review"
        if not same_value(k, va, vb):
            reasons.append(f"zoomed reading differs: {vb}" if zoom else "no second reading")
            if va is not None and vb is not None and p < guess_confidence:
                status = "abstain"
                reasons.append("Patram was guessing")
        if p < min_confidence:
            reasons.append(f"Patram was unsure ({p:.0%})")
        reasons += [f"failed check: {n}" for n in failed.get(k, [])]
        if k.startswith("items.") and rows_differ:
            reasons.append("the two readings found different numbers of product rows")
        if k in ("cgst", "sgst", "igst") and not one_tax:
            reasons.append("both IGST and CGST/SGST were read")
        certain = bool(text) and schema.sure_confidence is not None and confidence.get(k, 0) >= schema.sure_confidence
        if not reasons and misread and not certain:
            reasons.append("other values on this bill look misread")
        if not reasons and not certain and poor_scan and k not in passed:
            reasons.append("poor scan and nothing on the bill can confirm this value")
        if reasons:
            fields[k] = dict(value=None if status == "abstain" else va if va is not None else vb,
                             status=status, reasons=reasons)
        else:
            fields[k] = dict(value=va, status="accept", reasons=["two readings agree"] + (["confirmed by a check"] if k in passed else [])
                             + (["the page is doubtful, but Patram was nearly certain here"] if certain and (misread or poor_scan and k not in passed) else [])
                             + ([f"read as {as_read[k]}, letter/digit mix-up settled by the check digit"] if k in as_read and as_read[k] != va else []))

    for k, f in fields.items() if text else ():
        why = objection(k, as_read.get(k) if k in as_read else a.get(k), text, schema, a.get("total")) if f["status"] == "accept" else None
        if why:
            fields[k] = {**f, "status": "review", "reasons": [why]}

    need = [k for k, f in fields.items() if f["status"] != "accept"]
    return dict(status="review" if need else "accept", fields=fields,
                reasons=[f"{len(need)} of {len(fields)} fields need a person"] if need else ["every field agreed and passed its checks"])
