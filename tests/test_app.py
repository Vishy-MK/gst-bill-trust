import json

from PIL import Image

from tests.test_transcript import BILL_TEXT
from app import decide_from_answers, label, to_html
from gstbill.readings import BANDS
from test_decide import BILL, bill, run


def test_page_escapes_text_read_from_the_bill():
    page = to_html(run(bill(seller_name="<script>alert(1)</script>")))
    assert "<script>" not in page and "&lt;script&gt;" in page


def test_answers_to_decision():
    text = json.dumps(BILL)
    out = decide_from_answers(Image.new("RGB", (1000, 1000), "white"), {**{n: (text, []) for n in ["full", *BANDS]}, "text": (BILL_TEXT, [])})
    assert out["fields"]["total"]["value"] == BILL["total"]
    assert out["fields"]["total"]["status"] == "accept"


def test_labels():
    assert label("items.0.hsn") == "Item 1: HSN" and label("invoice_no") == "Invoice number"


def test_failed_checks_are_explained_in_plain_words():
    page = to_html(run(bill(total="10,729.00")))
    assert "total in words and in figures are different" in page and "words_match_total" not in page
