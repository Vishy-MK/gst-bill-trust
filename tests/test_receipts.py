from decimal import Decimal

import pytest

from gstbill.receipts import RECEIPT, check_receipt, cord_truth, rupiah
from gstbill.decide import decide

R = dict(subtotal="60.000", tax="6.000", service=None, discount=None, total="66.000", cash="100.000", change="34.000",
         items=[dict(name="Nasi", qty="2", price="40.000"), dict(name="Teh", qty="1", price="20.000")])


@pytest.mark.parametrize("raw,want", [("60.000", 60000), ("Rp 60,000", 60000), ("45.500,00", 45500), ("1,234.00", 1234), ("-5,000", -5000), ("800", 800)])
def test_rupiah(raw, want):
    assert rupiah(raw) == Decimal(want)


@pytest.mark.parametrize("raw", [None, "", "abc", "6O.000"])
def test_rupiah_rejects(raw):
    assert rupiah(raw) is None


def test_receipt_checks():
    assert {c.name: c.status for c in check_receipt(R)} == {"items_sum": "pass", "total_sum": "pass", "cash_change": "pass"}
    assert {c.name: c.status for c in check_receipt({**R, "total": "68.000"})}["total_sum"] == "fail"
    assert "pass" not in {c.status for c in check_receipt({})}


def test_receipt_decisions_use_the_same_logic():
    out = decide(R, R, schema=RECEIPT)
    assert out["status"] == "accept" and out["fields"]["total"]["status"] == "accept"
    out = decide(R, {**R, "total": "68.000"}, schema=RECEIPT)
    assert out["fields"]["total"]["status"] == "review"


def test_optional_receipt_lines_may_be_absent_but_total_may_not():
    out = decide({**R, "total": None}, {**R, "total": None}, schema=RECEIPT)
    assert out["fields"]["total"]["status"] == "abstain"
    assert out["fields"]["service"]["status"] == "accept"


def test_cord_truth_reads_the_annotation():
    gt = {"gt_parse": {"menu": {"nm": "Teh", "cnt": "1", "price": "20.000"},
                       "sub_total": {"subtotal_price": "20.000", "tax_price": ["2.000"]},
                       "total": {"total_price": "22.000", "cashprice": "50.000", "changeprice": "28.000"}}}
    t = cord_truth(gt)
    assert (t["subtotal"], t["tax"], t["total"], t["cash"], t["change"]) == ("20.000", "2.000", "22.000", "50.000", "28.000")
    assert t["service"] is None
