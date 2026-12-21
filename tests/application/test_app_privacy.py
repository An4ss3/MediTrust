import base64
import io
import logging
import os

import numpy as np
from PIL import Image

from app import api
from app.privacy import configure_environment, empty_dir, files_in, log_event


def test_environment_is_local_and_silent(tmp_path, monkeypatch):
    for k in ("GRADIO_ANALYTICS_ENABLED", "GRADIO_TEMP_DIR", "HF_HUB_OFFLINE"):
        monkeypatch.delenv(k, raising=False)
    d = tmp_path / "gradio_tmp"
    (d / "sub").mkdir(parents=True)
    (d / "sub" / "left.png").write_bytes(b"x")
    configure_environment(d)
    assert os.environ["GRADIO_ANALYTICS_ENABLED"] == "False"
    assert os.environ["GRADIO_TEMP_DIR"] == str(d)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert files_in(d) == [] and d.is_dir()


def test_empty_dir_counts_removed_files(tmp_path):
    for i in range(3):
        (tmp_path / f"f{i}").write_bytes(b"1")
    assert empty_dir(tmp_path) == 3 and files_in(tmp_path) == []


def test_log_event_drops_sensitive_fields(caplog):
    with caplog.at_level(logging.INFO, logger="meditrust"):
        log_event("upload", ok=True, ms=1.234, filename="patient.png", name="x", data="AAAA", image=[1, 2], size=3)
    assert "patient" not in caplog.text and "AAAA" not in caplog.text and "[1, 2]" not in caplog.text
    assert "ok=True" in caplog.text and "ms=1.23" in caplog.text and "size=3" in caplog.text


def test_upload_writes_no_file(svc, config, tmp_path):
    """The application decodes uploads in memory: nothing appears in the Gradio folder or the repository cache."""
    watched = [config.temp_dir, config.cache_dir]
    before = {p: set(files_in(p)) for p in watched}
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(3).integers(0, 255, (80, 80, 3)).astype(np.uint8)).save(buf, "PNG")
    r = api.analyze_upload("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    assert "compare" in r
    assert {p: set(files_in(p)) for p in watched} == before


def test_services_hold_no_user_data(svc):
    """Server functions are stateless: the shared services only hold models, archives and the 18 examples."""
    allowed = {"config", "registry", "inference", "explanation", "examples", "results", "qr0", "_expl_lock"}   # qr0: published QR0 table, read-only
    assert set(vars(svc)) <= allowed
