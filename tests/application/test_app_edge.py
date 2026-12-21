"""Step 7.4, part that needs the local artefacts (ONNX files and validation examples): the Overview payload and the
server function of the Edge AI space. The public part is in test_app_edge_public.py."""

import pytest

from app import api
from app.qr0 import QR0Store


@pytest.fixture(scope="module")
def qr0(config):
    return QR0Store(config)


def test_edge_server_function(svc):
    r = api.edge_data()
    assert "error" not in r and len(r["sessions"]) == 3


def test_overview_cards_are_checked_against_qr0(svc, qr0):
    ov = api.overview_data()
    for key, var in (("int8", "INT8"), ("fp32", "FP32ONNX")):
        for name, ind in svc.QR0_OF_CARD.items():
            c = ov["cards"][key][name]
            assert c["source"]["qr0_cell"] == f"{ind}.{var}.seed_0"
            assert c["value"] == qr0.cell(c["source"]["qr0_cell"])["value"]
    assert ov["n_bench"]["value"] == 50 and ov["n_bench"]["source"]["field"] == "E5-decision.bench_indices"
