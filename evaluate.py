"""Scores saved Patram answers against the labels and prints every result in the write-up.

python evaluate.py                  every set
python evaluate.py --split test     one set
No GPU needed: readings are in results/readings_<split>.jsonl (made by kaggle_jobs/read_bills.py).
"""
import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from PIL import Image

from gstbill import receipts
from gstbill.decide import GST_BILL, decide, flatten, same
from gstbill.extract import to_bill
from gstbill.quality import scan_problems
from gstbill.readings import BANDS, field_confidence, merge_bands


def load_bills(path, schema=GST_BILL, bands=BANDS):
    """{bill id: (full reading, zoomed reading, confidence, transcription or None)}"""
    keys = (schema.fields, schema.item_fields)
    rows = defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        rows[r["id"]][r["reading"]] = r
    out = {}
    for case_id, r in rows.items():
        full = r.get("full", {})
        zoom = merge_bands({n: r[n]["answer"] for n in bands if n in r}, bands, *keys)
        out[case_id] = (to_bill(full.get("answer"), *keys), zoom, field_confidence(full.get("pieces", []), *keys),
                        r.get("text", {}).get("answer"))
    return out


def baseline_decisions(full, schema=GST_BILL):
    """Patram on its own: every value it gives is used; a null counts as its own abstention."""
    if full is None:
        return dict(status="abstain", fields={})
    return dict(status="accept", fields={k: dict(value=v, status="accept" if v is not None else "abstain")
                                         for k, v in flatten(full, schema.fields, schema.item_fields).items()})


def _flag(full, schema, needs_person):
    """Patram's own answers, with the fields named by needs_person(key) sent to review."""
    out = baseline_decisions(full, schema)
    for k, d in out["fields"].items():
        if d["status"] == "accept" and needs_person(k):
            d["status"] = out["status"] = "review"
    return out


CONFIDENCE_CUT = 0.99  # on the dev bills this sends the same share to a person as our system does


def confidence_decisions(full, confidence, cut=CONFIDENCE_CUT, schema=GST_BILL):
    return _flag(full, schema, lambda k: confidence.get(k, 1) < cut)


def checks_decisions(full, schema=GST_BILL):
    failed = {f for c in schema.check(full or {}) if c.status == "fail" for f in c.fields}
    return _flag(full, schema, failed.__contains__)


def agreement_decisions(full, zoom, schema=GST_BILL):
    a, b = (flatten(x or {}, schema.fields, schema.item_fields) for x in (full, zoom))
    return _flag(full, schema, lambda k: not same(k, a.get(k), b.get(k), schema.canonical))


def field_results(pairs, schema=GST_BILL):
    """Yields (field, truth, decision) for every field that is on the bill or was claimed to be."""
    for truth, decision in pairs:
        t = flatten(truth, schema.fields, schema.item_fields)
        claimed = {k: d for k, d in decision["fields"].items() if schema is GST_BILL or "." not in k}
        for k in {**t, **claimed}:
            d = decision["fields"].get(k, dict(value=None, status="omitted"))
            hidden = schema is GST_BILL and k in t and t[k] is None and k not in ("cgst", "sgst", "igst", "round_off")
            if t.get(k) is None and d["value"] is None and not hidden:
                continue  # correctly absent, so neither credit nor blame
            yield k, t.get(k), d


def score(pairs, schema=GST_BILL):
    pairs = list(pairs)
    c = Counter()
    for k, t, d in field_results(pairs, schema):
        right = same(k, d["value"], t, schema.canonical)
        c["fields"] += 1
        c[d["status"]] += 1
        if d["status"] == "accept" and not right:
            c["silent"] += 1
        if d["status"] == "abstain" and t is None:
            c["good_abstain"] += 1
        if d["status"] in ("review", "abstain") and not right:
            c["caught"] += 1
    bills_silent = sum(any(d["status"] == "accept" and not same(k, d["value"], t, schema.canonical) for k, t, d in field_results([p], schema)) for p in pairs)
    n, a = c["fields"], c["accept"]
    return dict(bills=len(pairs), fields=n, accepted=a, silent_errors=c["silent"],
                accuracy_accepted=1 - c["silent"] / a if a else None,
                to_person=(n - a) / n if n else 0, errors_stopped=c["caught"],
                correct_abstentions=c["good_abstain"], omitted=c["omitted"],
                bills_with_silent_error=bills_silent, bills_auto=sum(d["status"] == "accept" for _, d in pairs))


def risk_coverage(points):
    """[(confidence, correct)] -> [(share accepted, error rate among accepted)], most confident first."""
    out, wrong = [], 0
    points = sorted(points, key=lambda p: -p[0])
    for i, (_, ok) in enumerate(points, 1):
        wrong += not ok
        out.append((i / len(points), wrong / i))
    return out


def matched_cut(points, accepted):
    """The confidence cut-off that accepts as many fields as our system did. Chosen on the test set itself, which favours the baseline."""
    ranked = sorted((p for p, _ in points), reverse=True)
    return ranked[min(accepted, len(ranked)) - 1]


def upper_bound(errors, n):
    """95% upper limit on the true error rate (Clopper-Pearson), found by bisection."""
    from math import comb
    if n == 0 or errors >= n:
        return 1.0
    lo, hi = errors / n, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        tail = sum(comb(n, k) * p**k * (1 - p)**(n - k) for k in range(errors + 1))
        lo, hi = (p, hi) if tail > 0.05 else (lo, p)
    return hi


def show(title, rows):
    print(f"\n{title}\n{'':26}{'fields':>7}{'accepted':>9}{'silent':>7}{'accuracy':>9}{'to person':>10}{'bills ok to post':>18}")
    for name, s in rows:
        acc = "-" if s["accuracy_accepted"] is None else f"{s['accuracy_accepted']:.2%}"
        print(f"{name:26}{s['fields']:>7}{s['accepted']:>9}{s['silent_errors']:>7}{acc:>9}{s['to_person']:>10.1%}{s['bills_auto']:>12}/{s['bills']}")


def load_split(split, data):
    """({id: label row with truth, variant, layout}, {id: scan is poor}, schema, bands)"""
    if not split.startswith("cord"):
        folder = data / split
        labels = {r["id"]: r for r in map(json.loads, open(folder / "labels.jsonl", encoding="utf-8"))}
        poor = {i: bool(scan_problems(Image.open(folder / r["image"]))) for i, r in labels.items()}
        return labels, poor, GST_BILL, BANDS
    labels = {r["id"]: r for r in map(json.loads, open(f"results/labels_{split}.jsonl", encoding="utf-8"))}
    return labels, {i: r["poor_scan"] for i, r in labels.items()}, receipts.RECEIPT, receipts.BANDS


SPLITS = {
    "dev": "45 GST bills used for tuning",
    "cord_train": "150 real receipts from CORD's training split, used for tuning",
    "test": "135 GST bills, held out; scored once before the transcription check existed and once after",
    "cord": "100 real receipts from CORD's test split, held out; its first scoring led to the transcription check",
    "fresh": "90 GST bills, held out in round 2; later used to choose the round 3 rule",
    "fresh2": "180 GST bills, held out; scored only after the round 3 rule was frozen. One GSTIN bug was fixed afterwards",
    "cord_val": "100 real receipts from CORD's validation split, held out; scored only after all rules were frozen",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="all", choices=["all", *SPLITS])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--readings", type=Path)
    p.add_argument("--errors", action="store_true", help="list every silent error")
    a = p.parse_args()
    for split in SPLITS if a.split == "all" else [a.split]:
        print(f"\n===== {split}: {SPLITS[split]}")
        run(split, a)


def run(split, a):
    labels, poor, schema, bands = load_split(split, a.data)
    bills = load_bills(a.readings or Path("results") / f"readings_{split}.jsonl", schema, bands)
    missing = set(labels) - set(bills)
    if missing:
        print(f"WARNING: {len(missing)} documents have no readings and are left out")

    systems, meta, points = defaultdict(list), [], []
    for case_id, (full, zoom, conf, text) in bills.items():
        rec = labels[case_id]
        plain = baseline_decisions(full, schema)
        before = decide(full, zoom, conf, poor[case_id], schema=schema)
        ours = decide(full, zoom, conf, poor[case_id], schema=schema, text=text)
        older = decide(full, zoom, conf, poor[case_id], schema=replace(schema, sure_confidence=None), text=text)
        for name, d in (("Patram alone", plain),
                        ("Confidence cut-off only", confidence_decisions(full, conf, schema=schema)),
                        ("Arithmetic checks only", checks_decisions(full, schema)),
                        ("Two readings agree only", agreement_decisions(full, zoom, schema)),
                        ("Without transcription", before), ("Round 2 rules", older), ("Our system", ours)):
            systems[name].append((rec["truth"], d))
        meta.append(rec)
        points += [(conf.get(k, 0), same(k, d["value"], t, schema.canonical))
                   for k, t, d in field_results([(rec["truth"], plain)], schema) if d["status"] == "accept"]

    cut = matched_cut(points, score(systems["Our system"], schema)["accepted"])
    systems["Confidence, same share"] = [(labels[i]["truth"], confidence_decisions(full, conf, cut, schema)) for i, (full, _, conf, _) in bills.items()]
    show(f"All {len(meta)} documents ({split})", [(n, score(systems[n], schema)) for n in
         sorted(systems, key=["Patram alone", "Arithmetic checks only", "Two readings agree only", "Confidence cut-off only",
                              "Confidence, same share", "Without transcription", "Round 2 rules", "Our system"].index)])
    s = score(systems["Our system"], schema)
    print(f"95% upper limit on our silent error rate: {upper_bound(s['silent_errors'], s['accepted']):.2%} (fields treated as independent)")
    for group in ("variant", "layout") if schema is GST_BILL else ():
        names = list(dict.fromkeys(m[group] for m in meta))
        for system in ("Patram alone", "Our system"):
            show(f"{system}, by {group}", [(g, score([p for p, m in zip(systems[system], meta) if m[group] == g])) for g in names])
    if a.errors:
        for m, pair in zip(meta, systems["Our system"]):
            for k, t, d in field_results([pair], schema):
                if d["status"] == "accept" and not same(k, d["value"], t, schema.canonical):
                    print(f"SILENT {m['id']} {m.get('layout', '')} {k}: read {d['value']!r}, label says {t!r}")
    curve = risk_coverage(points)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/summary_{split}.json").write_text(json.dumps(
        dict(systems={n: score(v, schema) for n, v in systems.items()},
             risk_coverage=curve[:: max(1, len(curve) // 200)] + curve[-1:]), indent=1))


if __name__ == "__main__":
    main()
