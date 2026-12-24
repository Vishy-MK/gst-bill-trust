import pytest

from gstbill import receipts
from gstbill.decide import GST_BILL, decide
from gstbill.receipts import RECEIPT, rupiah
from gstbill.transcript import amounts, name_of
from tests.test_decide import bill, run

RECEIPT_TEXT = "```markdown\nNasi 1 x 36.000 36.000\n\nSub Total 36.000\n**Tunai**\n50.000\n| Kembalian | 14.000 |\nTotal Item: 1\n```"
R = dict(subtotal="36.000", tax=None, service=None, discount=None, total=None, cash="50.000", change="14.000", items=[])
BILL_TEXT = """# Shree Demo Traders
GSTIN: 29ZZRUX8407J1ZB
Invoice No: SB/1851
Date: 17/01/2026
Bill To: Metro Test Electricals
GSTIN: 29ZZVEN4510R1ZA
| No | Description | HSN | Qty | Rate | Amount |
|---|---|---|---|---|---|
| 1 | Wall Paint 1L | 3209 | 10 | 365.72 | 3,657.20 |
| 2 | PVC Pipe 1in | 3917 | 44 | 134.88 | 5,934.72 |
| 3 | Notebook A4 | 4820 | 13 | 40.83 | 530.79 |
Taxable Value 10,122.71
CGST @ 2.5% 253.07
SGST @ 2.5% 253.07
Round Off 0.15
**Grand Total 10,629.00**
Amount in words: Rupees Ten Thousand Six Hundred Twenty Nine Only"""


def test_amounts_keep_their_printed_label_even_on_the_line_above():
    found = [(name_of(label, receipts.LABELS), value) for label, value in amounts(RECEIPT_TEXT, rupiah)]
    assert ("subtotal", 36000) in found and ("cash", 50000) in found and ("change", 14000) in found


def test_percentages_are_not_amounts():
    assert [v for _, v in amounts("PPN 10% 6,818", rupiah)] == [6818]


@pytest.mark.parametrize("label,want", [
    ("Sub Total", "subtotal"), ("GRAND TOTAL", "total"), ("Total Kembalian", "change"), ("Total Item:", "other"), ("TOTAL (2 item)", "total"),
    ("NON TUNAI", "other"), ("Tunai", "cash"), ("VISA MASTER", "other"), ("Debet Card", "other"), ("PEMBULATAN", "other"), ("PAJAK PPN", "tax"),
    ("Service Charge", "service"), ("Diskon", "discount"), ("Nasi Goreng", None)])
def test_receipt_labels(label, want):
    assert name_of(label, receipts.LABELS) == want


def test_a_card_payment_is_not_accepted_as_cash():
    r = {**R, "subtotal": None, "total": "47.000", "cash": "47.000", "change": None}
    out = decide(r, r, schema=RECEIPT, text="GRAND TOTAL 47.000\nVISA 8945 47.000")
    assert out["fields"]["total"]["status"] == "accept"
    assert out["fields"]["cash"]["status"] == "review"


def test_a_missing_value_the_transcription_shows_goes_to_review():
    r = {**R, "cash": None, "change": None, "tax": "50.000", "service": "14.000"}
    out = decide(r, r, schema=RECEIPT, text=RECEIPT_TEXT)
    assert {out["fields"][k]["status"] for k in ("cash", "change", "tax", "service")} == {"review"}
    assert out["fields"]["subtotal"]["status"] == "accept"


def test_matching_transcription_changes_nothing():
    assert run(bill(), text=BILL_TEXT) == run(bill())


def test_value_not_in_the_transcription_goes_to_review():
    out = run(bill(), text=BILL_TEXT.replace("17/01/2026", "17/01/2025").replace("| 44 |", "| 14 |").replace("Pipe 1in", "Pipe lin"))
    review = {k for k, f in out["fields"].items() if f["status"] == "review"}
    assert review == {"invoice_date", "items.1.qty", "items.1.description"}


def test_no_transcription_leaves_the_decision_alone():
    assert run(bill(), text=None) == run(bill())
