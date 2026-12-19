"""The four INT8 / FP32 situations (decision D7-6: information only, no combined decision)."""

from dataclasses import replace

import pytest

from app.inference import CASES, comparison


@pytest.fixture(scope="module")
def base(svc):
    return svc.inference.predict(svc.examples.array(0), "int8")


def _pred(base, variant, cls, ok):
    return replace(base, variant=variant, class_index=cls, accepted=ok)


@pytest.mark.parametrize("c8,a8,c32,a32,case", [
    (0, True, 0, True, "agree"),
    (0, True, 0, False, "status_differs"),
    (0, False, 3, False, "class_differs"),
    (0, True, 3, False, "class_and_status_differ"),
])
def test_four_situations(base, c8, a8, c32, a32, case):
    r = comparison(_pred(base, "int8", c8, a8), _pred(base, "fp32", c32, a32))
    assert r["case"] == case
    assert r["agree_class"] == (c8 == c32) and r["agree_status"] == (a8 == a32)
    # each variant keeps its own result; nothing combined is added
    assert set(r) == {"int8", "fp32", "agree_class", "agree_status", "case"}
    assert r["int8"]["accepted"] == a8 and r["fp32"]["accepted"] == a32


def test_cases_table_is_complete():
    assert set(CASES.values()) == {"agree", "status_differs", "class_differs", "class_and_status_differ"}


def test_real_examples_cover_the_observed_cases(svc):
    seen = {svc.inference.compare(svc.examples.array(e["position"]))["case"] for e in svc.examples.public()}
    assert {"agree", "status_differs", "class_differs"} <= seen     # the 4th case is covered synthetically above
