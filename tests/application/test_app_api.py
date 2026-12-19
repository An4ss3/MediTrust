import base64
import io
import logging

import numpy as np
import pytest
from PIL import Image

from app import api
from app.preprocessing import MAX_BYTES


def _data_url(img: Image.Image, fmt="PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def _tissue(seed=0, size=(64, 64)):
    rng = np.random.default_rng(seed)
    w, h = size
    a = np.stack([rng.integers(150, 255, (h, w)), rng.integers(40, 160, (h, w)), rng.integers(120, 230, (h, w))], -1)
    return Image.fromarray(a.astype(np.uint8), "RGB")


def test_placeholder_argument_is_ignored(svc):
    assert "cards" in api.overview_data(None)
    assert "examples" in api.examples_data(None)


def test_missing_argument_is_an_error(svc):
    assert api.compare_example()["error"] == "Invalid request."
    assert api.compare_example(None, None)["error"] == "Invalid example."     # extra argument ignored


@pytest.mark.parametrize("pos", [-1, 18, "x", None, 3.7e9])
def test_invalid_example_positions(svc, pos):
    assert api.compare_example(pos)["error"] == "Invalid example."
    assert api.explain_example(pos)["error"] == "Invalid example."


def test_invalid_variant(svc):
    assert api.predict_example(0, "int4")["error"] == "Invalid model variant."


def test_predict_example_returns_both_variants(svc):
    r = api.predict_example(0, "int8")
    assert r["prediction"]["variant"] == "int8" and r["other"]["variant"] == "fp32"


def test_overview_payload(svc):
    r = api.overview_data()
    assert len(r["atlas"]) == 9 and r["n_examples"] == 18
    assert r["tau"]["value"] == svc.registry.tau["tau"]
    assert all(row["file"] for row in r["sources"])


def test_examples_payload(svc):
    r = api.examples_data()
    assert len(r["examples"]) == 18
    assert r["cards"]["int8"]["temperature"] == svc.inference.spec("int8").temperature
    assert all(e["src"].startswith("data:image/png;base64,") for e in r["examples"])


@pytest.mark.parametrize("bad", [None, 12, "hello", "data:image/png;base64,@@@", "data:text/plain,abc"])
def test_malformed_uploads(svc, bad):
    assert api.analyze_upload(bad)["error"] == "The file could not be read by the browser."


def test_oversized_upload_is_refused_before_decoding(svc):
    url = "data:image/png;base64," + "A" * (MAX_BYTES * 4 // 3 + 16)
    assert "larger than 10 MB" in api.analyze_upload(url)["error"]


def test_non_image_upload(svc):
    url = "data:application/octet-stream;base64," + base64.b64encode(b"%PDF-1.4 not an image").decode()
    assert api.analyze_upload(url)["error"] == "The file is not a readable image."


def test_upload_result(svc):
    r = api.analyze_upload(_data_url(_tissue(size=(200, 120))))
    assert set(r) == {"compare", "preview_src", "warnings", "source"}
    assert r["source"] == {"format": "PNG", "mode": "RGB", "width": 200, "height": 120, "resized": True}
    assert "aspect" in {w["code"] for w in r["warnings"]}
    assert set(r["compare"]) == {"int8", "fp32", "agree_class", "agree_status", "case"}


def test_upload_explanation_is_not_cached(svc, has_checkpoint):
    before = svc._explain_example.cache_info().currsize
    r = api.explain_upload(_data_url(_tissue(1)))
    assert r["overlay_src"].startswith("data:image/png;base64,") and r["finite"]
    assert svc._explain_example.cache_info().currsize == before


def test_unexpected_errors_are_not_exposed(svc, monkeypatch):
    monkeypatch.setattr(svc.inference, "compare", lambda *_: 1 / 0)
    r = api.compare_example(0)
    assert r == {"error": "Unexpected error. The details were written to the local log."}


def test_logs_contain_no_image_content(svc, caplog):
    url = _data_url(_tissue(2))
    with caplog.at_level(logging.DEBUG, logger="meditrust"):
        api.analyze_upload(url)
        api.analyze_upload("data:image/png;base64," + url.split(",", 1)[1][:200])      # truncated image: error path
    text = caplog.text
    assert "analyze_upload" in text
    assert "base64" not in text and url.split(",", 1)[1][:40] not in text
