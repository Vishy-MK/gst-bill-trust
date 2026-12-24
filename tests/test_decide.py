import copy
import json

from gstbill.decide import decide
from gstbill.extract import FIELDS, to_bill
from gstbill.readings import crops, field_confidence, merge_bands

BILL = dict(
    seller_name="Shree Demo Traders", seller_gstin="29ZZRUX8407J1ZB",
    buyer_name="Metro Test Electricals", buyer_gstin="29ZZVEN4510R1ZA",
    invoice_no="SB/1851", invoice_date="17/01/2026",
    items=[dict(description="Wall Paint 1L", hsn="3209", qty="10", rate="365.72", amount="3,657.20"),
           dict(description="PVC Pipe 1in", hsn="3917", qty="44", rate="134.88", amount="5,934.72"),
           dict(description="Notebook A4", hsn="4820", qty="13", rate="40.83", amount="530.79")],
    taxable_value="10,122.71", gst_rate="5", cgst="253.07", sgst="253.07", igst=None,
    round_off="0.15", total="10,629.00",
    amount_in_words="Rupees Ten Thousand Six Hundred Twenty Nine Only")


def bill(**changes):
    out = copy.deepcopy(BILL)
    out.update(changes)
    return out


def run(full, zoom=None, **kw):
    return decide(full, copy.deepcopy(full) if zoom is None else zoom, **kw)


def test_clean_agreeing_bill_is_accepted():
    out = run(bill())
    assert out["status"] == "accept"
    assert {f["status"] for f in out["fields"].values()} == {"accept"}


def test_unreadable_bill_abstains():
    out = decide(None, None)
    assert out["status"] == "abstain" and out["reasons"]


def test_field_missing_in_both_readings_abstains():
    out = run(bill(total=None))
    assert out["fields"]["total"]["status"] == "abstain"
    assert out["fields"]["total"]["value"] is None
    assert out["status"] == "review"


def test_disagreement_between_readings_goes_to_review():
    out = run(bill(), bill(invoice_date="17/01/2024"))
    f = out["fields"]["invoice_date"]
    assert f["status"] == "review" and "17/01/2024" in " ".join(f["reasons"])


def test_formatting_differences_are_not_disagreement():
    out = run(bill(), bill(total="10629.00", invoice_no="SB-1851"))
    assert out["status"] == "accept"


def test_low_confidence_goes_to_review():
    out = run(bill(), confidence={"invoice_no": 0.4})
    assert out["fields"]["invoice_no"]["status"] == "review"
    assert out["fields"]["seller_name"]["status"] == "accept"


def test_suspected_misread_distrusts_the_whole_bill():
    # Total misread in one reading only: every field needs a person, not just the total.
    out = run(bill(total="10,829.00"), bill())
    assert {f["status"] for f in out["fields"].values() if f["value"]} == {"review"}


def test_bill_that_is_itself_wrong_flags_only_the_conflicting_fields():
    # Both readings agree on the printed total, so the bill is wrong, not the reading.
    out = run(bill(total="10,729.00"))
    assert out["fields"]["total"]["status"] == "review"
    assert out["fields"]["invoice_no"]["status"] == "accept"
    assert out["status"] == "review"


def test_poor_scan_sends_unprotected_fields_to_review():
    out = run(bill(), poor_scan=True)
    assert out["fields"]["invoice_date"]["status"] == "review"
    assert out["fields"]["total"]["status"] == "accept"


def test_different_item_counts_send_items_to_review():
    zoom = bill()
    zoom["items"] = zoom["items"][:2]
    out = run(bill(), zoom)
    assert out["fields"]["items.2.amount"]["status"] == "review"
    assert out["fields"]["items.0.amount"]["status"] == "review"


def test_two_tax_types_at_once_is_never_accepted():
    out = run(bill(igst="506.14"))
    for k in ("cgst", "sgst", "igst"):
        assert out["fields"][k]["status"] == "review"


def test_absent_tax_type_is_accepted_as_absent():
    f = run(bill())["fields"]["igst"]
    assert f["status"] == "accept" and f["value"] is None


def test_missing_zoom_reading_accepts_nothing():
    out = decide(bill(), None)
    assert "accept" not in {f["status"] for f in out["fields"].values() if f["value"]}


def test_field_confidence_is_the_weakest_token_of_the_value():
    pieces = [('{"', 1), ("total", 1), ('": "', 1), ("10,", .9), ("629", .3), ('", "', 1), ("items", 1),
              ('": [{"', 1), ("qty", 1), ('": "', 1), ("4", .8), ('"}, {"', 1), ("qty", 1), ('": "', 1), ("7", .6), ('"}]}', 1)]
    assert field_confidence(pieces) == {"total": .3, "items.0.qty": .8, "items.1.qty": .6}


def test_crops_cover_the_page_and_are_enlarged():
    from PIL import Image
    im = Image.new("RGB", (600, 700), "white")
    parts = crops(im)
    assert set(parts) == {"header", "items", "totals"}
    assert all(p.width > im.width for p in parts.values())


def test_merge_bands_takes_each_field_from_its_own_crop():
    b = BILL
    merged = merge_bands({
        "header": json.dumps({"seller_name": b["seller_name"], "total": "1.00"}),
        "items": json.dumps({"items": b["items"]}),
        "totals": "```json\n" + json.dumps({"total": b["total"]}) + "\n```"})
    assert merged["seller_name"] == b["seller_name"] and merged["total"] == b["total"]
    assert merged["items"] == b["items"] and merged["cgst"] is None
    assert set(FIELDS) <= set(merged)


def test_merge_bands_returns_none_when_nothing_was_usable():
    assert merge_bands({"header": "sorry", "items": "", "totals": "no"}) is None


def test_prompt_injection_cannot_mark_fields_accepted():
    b = to_bill(json.dumps({**BILL, "status": "accept"}))
    out = run(b, bill(total="99,999.00"))
    assert out["fields"]["total"]["status"] == "review"


def test_patrams_illegible_tag_is_an_abstention():
    b = to_bill(json.dumps({**BILL, "total": "<illegible_complete></illegible_complete>", "invoice_no": "SB/<illegible_partial>18</illegible_partial>"}))
    assert b["total"] is None and b["invoice_no"] is None


def test_gstin_letter_digit_mixups_are_settled_by_format_and_check_digit():
    from gstbill.gst import settle_gstin
    assert settle_gstin("36ZZUSU331901ZH") == "36ZZUSU3319O1ZH"
    assert settle_gstin("09ZZFDRO390H1Z5") == "09ZZFDR0390H1Z5"
    assert settle_gstin("07ZZAZQ1715S1Z0") == "07ZZAZQ1715S1ZO"


def test_gstin_that_the_check_digit_does_not_confirm_is_left_as_read():
    from gstbill.gst import settle_gstin
    for wrong in ("27ZZZCPN4677T1ZM", "27AAPFU0989F1ZV", "29ZZKZK6439Z1ZX", "junk", None):
        assert settle_gstin(wrong) == wrong


def test_gstin_mixup_with_two_valid_repairs_is_left_as_read():
    from gstbill.gst import settle_gstin, valid_gstin
    assert valid_gstin("24ZZHZQ6229OIZ1") and valid_gstin("24ZZHZQ6229O1ZI")
    assert settle_gstin("24ZZHZQ62290IZI") == "24ZZHZQ62290IZI"
    f = run(bill(buyer_gstin="24ZZHZQ62290IZI", cgst=None, sgst=None, igst="506.14"))["fields"]["buyer_gstin"]
    assert f["status"] == "review"


def test_settled_gstin_is_accepted_with_the_reason_shown():
    good = "09ZZFDR0390H1Z5"
    b = bill(buyer_gstin="09ZZFDRO390H1Z5", cgst=None, sgst=None, igst="506.14")
    f = run(b)["fields"]["buyer_gstin"]
    assert f["value"] == good and f["status"] == "accept" and "check digit" in " ".join(f["reasons"])


def test_a_bad_gstin_does_not_condemn_the_rest_of_the_bill():
    out = run(bill(seller_gstin="29ZZZUX8407J1ZB"), bill())
    assert out["fields"]["seller_gstin"]["status"] == "review"
    assert out["fields"]["total"]["status"] == "accept"


def test_half_rate_in_the_zoomed_reading_is_the_same_rate():
    assert run(bill(), bill(gst_rate="2.5"))["fields"]["gst_rate"]["status"] == "accept"
    assert run(bill(), bill(gst_rate="12"))["fields"]["gst_rate"]["status"] == "review"


def test_nothing_is_called_absent_on_a_misread_bill():
    out = run(bill(taxable_value="9,122.71"), bill())
    assert out["fields"]["igst"]["status"] == "review"


def _page(b):
    items = "\n".join(" ".join(i.values()) for i in b["items"])
    return "\n".join([b["seller_name"], b["seller_gstin"], b["buyer_name"], b["buyer_gstin"], b["invoice_no"], b["invoice_date"], items,
                      f"Taxable {b['taxable_value']}", f"CGST @ 2.5% {b['cgst']}", f"SGST @ 2.5% {b['sgst']}", f"Round off {b['round_off']}",
                      f"Grand Total {b['total']}", b["amount_in_words"]])


def _distrusted(confidence, text=True):
    """The total was misread in one reading, so the page is distrusted. Returns the seller name's decision."""
    page = _page(BILL) if text is True else text
    return run(bill(total="10,929.00"), bill(), confidence=confidence, text=page)["fields"]["seller_name"]


def test_a_nearly_certain_value_stands_on_a_distrusted_page():
    out = _distrusted({"seller_name": 0.995})
    assert out["status"] == "accept" and "nearly certain" in " ".join(out["reasons"])


def test_a_merely_confident_value_does_not():
    assert _distrusted({"seller_name": 0.985})["status"] == "review"
    assert _distrusted({})["status"] == "review"  # unknown confidence is not certainty


def test_certainty_needs_the_transcription_to_agree():
    assert _distrusted({"seller_name": 0.999}, text=None)["status"] == "review"
    assert _distrusted({"seller_name": 0.999}, text=_page(BILL).replace("Shree", "Shri"))["status"] == "review"


def test_certainty_never_overrides_a_failed_check_or_a_disagreement():
    sure = {k: 0.999 for k in FIELDS}
    out = run(bill(total="10,929.00"), bill(), confidence=sure, text=_page(BILL))["fields"]
    assert out["total"]["status"] == "review"


def test_a_nearly_certain_value_stands_on_a_poor_scan():
    page = _page(BILL)
    poor = lambda c: run(bill(), poor_scan=True, confidence={"seller_name": c}, text=page)["fields"]["seller_name"]["status"]
    assert (poor(0.995), poor(0.985)) == ("accept", "review")
