import json

from PIL import Image

from app import decide_from_answers, label, to_html
from gstbill.readings import BANDS
from test_decide import BILL, bill, run


def test_page_escapes_text_read_from_the_bill():
    page = to_html(run(bill(seller_name="<script>alert(1)</script>")))
    assert "<script>" not in page and "&lt;script&gt;" in page


def test_answers_to_decision():
    text = json.dumps(BILL)
    out = decide_from_answers(Image.new("RGB", (1000, 1000), "white"), {n: (text, []) for n in ["full", *BANDS]})
    assert out["fields"]["total"]["value"] == BILL["total"]
    assert out["fields"]["total"]["status"] == "accept"


def test_labels():
    assert label("items.0.hsn") == "Item 1: HSN" and label("invoice_no") == "Invoice number"
