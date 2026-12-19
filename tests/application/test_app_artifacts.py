import json
import shutil
from dataclasses import replace

import pytest

from app.artifacts import FREEZE_ENTRIES, ArtifactRegistry
from app.errors import ArtifactError
from app.inference import InferenceService


def test_freeze_is_the_published_one(config):
    reg = ArtifactRegistry(config)
    assert len(reg.freeze) == FREEZE_ENTRIES == 45
    assert reg.tau["tau"] == 0.9968 and reg.tau["threshold_bin"] == 9968


def test_modified_freeze_is_refused(config, tmp_path):
    (tmp_path / "results").mkdir()
    entries = json.loads(config.freeze_path.read_text(encoding="utf-8"))
    entries[0]["items"]["note"] = "edited"
    (tmp_path / "results" / "freeze.json").write_text(json.dumps(entries), encoding="utf-8")
    with pytest.raises(ArtifactError, match="differs from the published"):
        ArtifactRegistry(replace(config, repo_root=tmp_path))


def test_missing_artefacts_are_reported(config, tmp_path):
    reg = ArtifactRegistry(replace(config, artifacts_root=tmp_path))
    rows = reg.report()
    assert {r["status"] for r in rows} == {"missing"}
    assert all("Copy it from" in r["message"] for r in rows)
    with pytest.raises(ArtifactError):
        reg.verify_named("E5-E2-DIR05-s0-dynamic.onnx")


def test_altered_onnx_is_never_loaded(config, tmp_path):
    cfg = replace(config, artifacts_root=tmp_path)
    reg = ArtifactRegistry(cfg)
    spec = reg.variant("int8")
    spec.onnx_path.parent.mkdir(parents=True)
    spec.onnx_path.write_bytes(b"not the frozen model")
    assert {r["name"]: r["status"] for r in reg.report()}[spec.onnx_path.name] == "mismatch"
    with pytest.raises(ArtifactError, match="differs from the frozen file"):
        InferenceService(reg).session("int8")


def test_real_artefacts_verify(svc):
    assert all(r["status"] == "ok" for r in svc.registry.report() if r["name"].endswith(".onnx"))


def test_copied_artefact_verifies_by_content(svc, config, tmp_path):
    src = svc.registry.variant("int8").onnx_path
    cfg = replace(config, artifacts_root=tmp_path)
    reg = ArtifactRegistry(cfg)
    dst = reg.variant("int8").onnx_path
    dst.parent.mkdir(parents=True)
    shutil.copyfile(src, dst)
    assert reg.verify_named(dst.name) == dst
