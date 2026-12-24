import copy
import json

from evaluate import baseline_decisions, load_bills, risk_coverage, score
from test_decide import BILL, bill, run


def test_silent_error_is_an_accepted_wrong_value():
    truth = bill(invoice_no="SB/9999")
    s = score([(truth, run(bill()))])
    assert s["silent_errors"] == 1
    assert s["accepted"] == s["fields"]
    assert s["accuracy_accepted"] == 1 - 1 / s["fields"]


def test_correct_absence_does_not_inflate_the_score():
    s = score([(bill(), run(bill()))])
    assert s["fields"] == 13 + 15  # igst is absent and not counted
    assert s["silent_errors"] == 0 and s["to_person"] == 0


def test_inventing_a_hidden_value_is_a_silent_error():
    assert score([(bill(total=None), run(bill()))])["silent_errors"] == 1


def test_abstaining_on_a_hidden_value_is_correct():
    s = score([(bill(total=None), run(bill(total=None)))])
    assert s["silent_errors"] == 0 and s["correct_abstentions"] == 1


def test_a_missed_row_counts_every_field_as_not_accepted():
    short = bill()
    short["items"] = short["items"][:2]
    s = score([(bill(), run(short))])
    assert s["fields"] == 28 and s["omitted"] == 5


def test_plain_baseline_accepts_every_value():
    d = baseline_decisions(bill(total=None))
    assert d["fields"]["seller_name"]["status"] == "accept"
    assert d["fields"]["total"]["status"] == "abstain"


def test_risk_coverage_starts_with_the_most_confident():
    pts = risk_coverage([(0.9, True), (0.2, False), (0.8, True), (0.5, True)])
    assert pts[0] == (0.25, 0.0) and pts[-1] == (1.0, 0.25)


def test_load_bills_joins_readings(tmp_path):
    rows = [dict(id="a", reading="full", answer=json.dumps(BILL), pieces=[]),
            dict(id="a", reading="totals", answer=json.dumps({"total": BILL["total"]}), pieces=[])]
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    full, zoom, conf, text = load_bills(p)["a"]
    assert text is None
    assert full == BILL and zoom["total"] == BILL["total"] and conf == {}


def test_single_signal_baselines():
    from evaluate import agreement_decisions, checks_decisions, confidence_decisions
    full, zoom = bill(total="10,829.00"), bill()
    assert agreement_decisions(full, zoom)["fields"]["total"]["status"] == "review"
    assert agreement_decisions(full, zoom)["fields"]["invoice_no"]["status"] == "accept"
    assert checks_decisions(full)["fields"]["total"]["status"] == "review"
    assert checks_decisions(full)["fields"]["invoice_no"]["status"] == "accept"
    out = confidence_decisions(full, {"total": .9}, .95)
    assert out["fields"]["total"]["status"] == "review" and out["status"] == "review"


def test_matched_cut_accepts_as_many_as_we_do():
    from evaluate import matched_cut
    points = [(0.9, True), (0.8, False), (0.7, True), (0.6, True)]
    assert matched_cut(points, 2) == 0.8 and matched_cut(points, 99) == 0.6
