import random

import numpy as np
import pytest

from gstbill.quality import scan_problems
from gstbill.rules import check_bill
from gstbill.synth import LAYOUTS, VARIANTS, make_case


@pytest.mark.parametrize("layout", LAYOUTS)
def test_layout_keeps_everything_on_the_page_and_labels_consistent(layout):
    for seed in range(12):
        im, rec = make_case(random.Random(seed), "clean", layout)
        a = np.asarray(im.convert("L"))
        edge = np.concatenate([a[:4].ravel(), a[-4:].ravel(), a[:, :4].ravel(), a[:, -4:].ravel()])
        assert edge.min() > 200, seed
        assert rec["layout"] == layout
        assert {c.status for c in check_bill(rec["truth"])} == {"pass"}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_occluding_changes_only_the_total_area(layout):
    clean, _ = make_case(random.Random(5), "clean", layout)
    hidden, rec = make_case(random.Random(5), "occluded", layout)
    diff = np.abs(np.asarray(clean, int) - np.asarray(hidden, int)).sum(-1) > 0
    assert rec["truth"]["total"] is None
    assert 0 < diff.mean() < 0.05


def test_photo_variant_exists():
    assert "photo" in VARIANTS


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("variant,poor", [("clean", False), ("mismatch", False), ("blur", True), ("photocopy", True), ("low_res", True)])
def test_scan_problems_separate_good_and_poor_scans(layout, variant, poor):
    for seed in range(4):
        im, _ = make_case(random.Random(seed), variant, layout)
        assert bool(scan_problems(im)) == poor, (seed, scan_problems(im))
