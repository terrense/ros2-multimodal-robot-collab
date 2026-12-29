"""Operator-side diagnostics use public calibration without changing the active rig."""

from hashlib import sha256

import pytest

from agent_harness.manipulation import protocol, rig
from agent_harness.scripts import inspect_station as doctor


def test_card_is_public_and_read_only():
    initial = rig.PROFILE
    report = doctor.inspect("suite_table")
    assert report["offline_checks_passed"]
    assert report["station"]["actions"] == protocol.BOUNDS
    assert report["assets"] is None and not report["clip_requested"]
    assert rig.PROFILE == initial
    with pytest.raises(KeyError):
        doctor.describe("unregistered")


def test_corrupt_missing_and_valid(tmp_path):
    digest = sha256(b"valid").hexdigest()
    (tmp_path / "one").write_bytes(b"invalid")
    (tmp_path / "two").write_bytes(b"valid")
    assert doctor.verify_weights(tmp_path, dict.fromkeys(("one", "two", "three"), digest)) == {
        "one": "mismatch",
        "two": "ok",
        "three": "unreadable",
    }


def test_no_hidden_remediation(monkeypatch):
    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(doctor.importlib, "import_module", missing)
    report = doctor.inspect("floor")
    assert not report["offline_checks_passed"]
    assert set(report["imports"].values()) == {"ImportError"}
