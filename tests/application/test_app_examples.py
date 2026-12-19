import json
import shutil
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from app.errors import ArtifactError
from app.examples import ExampleStore

REPO = Path(__file__).resolve().parents[2]


def test_manifest_is_validation_only(svc):
    man = json.loads((svc.examples.dir / "manifest.json").read_text(encoding="utf-8"))
    assert man["split"] == "validation" and man["test_read"] is False
    ex = man["examples"]
    assert len(ex) == 18 and [e["position"] for e in ex] == list(range(18))
    assert len({e["index"] for e in ex}) == 18
    assert Counter(e["reason"] for e in ex) == {"typical": 9, "near_threshold": 3, "expert_review": 3, "disagreement": 3}
    assert sorted(e["label"] for e in ex if e["reason"] == "typical") == list(range(9))
    assert man["val_logits_sha256"] == svc.registry.freeze["E5-decision"]["val_logits_sha256"]


def test_rule_uses_frozen_values(svc):
    man = json.loads((svc.examples.dir / "manifest.json").read_text(encoding="utf-8"))
    assert man["tau"] == svc.registry.tau
    assert man["temperatures"]["int8"] == svc.inference.spec("int8").temperature
    for e in man["examples"]:
        a = e["archived"]["int8"]
        assert a["accepted"] == (a["bin"] >= man["tau"]["threshold_bin"])
        if e["reason"] == "near_threshold":
            assert abs(a["bin"] - man["tau"]["threshold_bin"]) <= man["near_bins"]
        if e["reason"] == "expert_review":
            assert not a["accepted"]
        if e["reason"] == "disagreement":
            b = e["archived"]["fp32"]
            assert a["class"] != b["class"] or a["accepted"] != b["accepted"]


def test_builder_reads_validation_members_only():
    src = (REPO / "scripts" / "build_examples.py").read_text(encoding="utf-8")
    assert '"val_images"' in src and '"val_labels"' in src
    assert "test_images" not in src and "test_labels" not in src


def test_tampered_example_is_refused(svc, config, tmp_path):
    dst = tmp_path / "app_cache" / "examples"
    shutil.copytree(svc.examples.dir, dst)
    first = sorted(dst.glob("*.png"))[0]
    first.write_bytes(first.read_bytes()[:-8] + b"\0" * 8)
    with pytest.raises(ArtifactError, match="differs from its manifest"):
        len(ExampleStore(replace(config, artifacts_root=tmp_path)))


def test_non_validation_manifest_is_refused(svc, config, tmp_path):
    dst = tmp_path / "app_cache" / "examples"
    shutil.copytree(svc.examples.dir, dst)
    man = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    man["split"] = "test"
    (dst / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(ArtifactError, match="not a validation manifest"):
        len(ExampleStore(replace(config, artifacts_root=tmp_path)))
