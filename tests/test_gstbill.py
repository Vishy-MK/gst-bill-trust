import copy
import random
from decimal import Decimal

import numpy as np
import pytest

from gstbill.gst import amount_words, fmt, money, valid_gstin
from gstbill.rules import check_bill
from gstbill.synth import VARIANTS, make_bill, make_case


def status(bill):
    return {c.name: c.status for c in check_bill(bill)}


def test_gstin():
    assert valid_gstin("27AAPFU0939F1ZV")
    assert not valid_gstin("27AAPFU0939F1ZW")
    assert not valid_gstin("27AAPFU0989F1ZV")
    assert not valid_gstin(None)


@pytest.mark.parametrize("raw,want", [("₹1,23,456.50", "123456.50"), ("Rs. 500/-", "500"), ("-0.40", "-0.40")])
def test_money(raw, want):
    assert money(raw) == Decimal(want)


@pytest.mark.parametrize("raw", [None, "", "12O.00", "10 or 20", "I don't know"])
def test_money_rejects(raw):
    assert money(raw) is None


def test_format_and_words():
    assert fmt(Decimal("1234567.5")) == "12,34,567.50"
    assert amount_words(Decimal("120305.50")) == "Rupees One Lakh Twenty Thousand Three Hundred Five and Fifty Paise Only"


def test_generated_bills_pass_every_check():
    for seed in range(500):
        got = status(make_bill(random.Random(seed)))
        assert set(got.values()) == {"pass"}, (seed, got)


@pytest.mark.parametrize("field", ["total", "taxable_value"])
def test_single_misread_is_caught(field):
    for seed in range(100):
        bill = make_bill(random.Random(seed))
        bill[field] = fmt(money(bill[field]) + 10)
        assert "fail" in status(bill).values()


def test_item_and_tax_misreads_are_caught():
    bill = make_bill(random.Random(1))
    for key in ("qty", "rate", "amount"):
        bad = copy.deepcopy(bill)
        bad["items"][0][key] = fmt(money(bad["items"][0][key]) + 1)
        assert status(bad)["item0_product"] == "fail"
    bad = copy.deepcopy(bill)
    key = "cgst" if bad["cgst"] else "igst"
    bad[key] = fmt(money(bad[key]) + 1)
    assert status(bad)["tax_rate"] == "fail"


def test_missing_values_skip_not_pass():
    assert "pass" not in status({}).values()
    bill = make_bill(random.Random(2))
    bill["total"] = None
    got = status(bill)
    assert got["total_sum"] == got["words_match_total"] == "skip"


@pytest.mark.parametrize("variant", VARIANTS)
def test_cases_are_deterministic(variant):
    a, ra = make_case(random.Random("x"), variant)
    b, rb = make_case(random.Random("x"), variant)
    assert ra == rb and np.array_equal(np.asarray(a), np.asarray(b))


def test_mismatch_is_flagged_and_occluded_total_is_null():
    _, rec = make_case(random.Random(3), "mismatch")
    got = status(rec["truth"])
    assert got["total_sum"] == got["words_match_total"] == "fail"
    _, rec = make_case(random.Random(3), "occluded")
    assert rec["truth"]["total"] is None
