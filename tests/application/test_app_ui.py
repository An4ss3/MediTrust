import re

import pytest

from app.ui import PAGES, page_template, renderer, stylesheet

ALLOWED_LINKS = {"https://github.com/An4ss3/MediTrust/tree/c07b4c8a1fb7699f67ddbd3ff37c6e7a89f8325f/results",
                 "https://medmnist.com/", "https://creativecommons.org/licenses/by/4.0/"}


def test_fonts_are_embedded_and_no_remote_resource():
    css = stylesheet()
    assert css.count("@font-face") == 2 and css.count("data:font/woff;base64,") == 2
    assert not re.search(r"url\(\s*['\"]?(https?:)?//", css)
    assert "@import" not in css


def test_renderer_only_links_to_allowed_pages():
    js = renderer()
    links = set(re.findall(r"https?://[^\s\"'<>]+", js))
    assert links <= ALLOWED_LINKS
    assert "fetch(" not in js and "XMLHttpRequest" not in js and "localStorage" not in js


def test_permanent_non_clinical_warning():
    js = renderer()
    assert js.count("Not for clinical use") >= 2           # header pill + footer, on every page
    assert "not class-specific" in js


def test_attention_class_difference_message():
    js = renderer()
    assert "The models predict different classes." in js
    assert "Attention rollout comes from the PyTorch FP32 model and is not class-specific." in js
    assert "explains another class" not in js
    for name in ("PyTorch FP32: ", "ONNX FP32: ", "ONNX INT8 dynamic: "):
        assert name in js


def test_page_templates():
    for page in PAGES:
        assert f'data-page="{page}"' in page_template(page)
    with pytest.raises(ValueError):
        page_template("admin")


def test_blocks_have_one_route_per_space():
    from app.app import build

    demo = build()
    paths = {p[0] if isinstance(p, (tuple, list)) else p for p in demo.pages}
    assert {"", "analysis", "federated", "trust", "edge"} <= {str(p).strip("/") for p in paths}
