import json
import random

from gstbill.extract import parse_json, to_bill
from gstbill.rules import check_bill
from gstbill.synth import make_bill


def test_round_trip_through_fenced_json():
    bill = make_bill(random.Random(4))
    got = to_bill("Here it is:\n```json\n" + json.dumps(bill) + "\n```")
    assert got == bill
    assert {c.status for c in check_bill(got)} == {"pass"}


def test_unusable_answers():
    assert to_bill("I don't know") is None
    assert parse_json('{"total": 12') is None


def test_nulls_and_percent():
    got = to_bill('{"total": null, "igst": "N/A", "gst_rate": "18%", "items": null}')
    assert got["total"] is None and got["igst"] is None
    assert got["gst_rate"] == "18" and got["items"] == []
