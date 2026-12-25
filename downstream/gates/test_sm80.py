"""Keep sm_80 independent of the existing sm_86 signature set."""

import json
from hashlib import sha256

import pytest

from tools.ampere_gate import spill_policy as policy


def test_reference_is_arch_specific(monkeypatch, tmp_path):
    lock = json.loads(policy.SM80.read_bytes())
    source, tu = next(iter(lock["files"].items()))
    signature, (stores, loads) = next(iter(tu["entries"].items()))
    row = {
        "source": source,
        "signature": signature,
        "sm": "sm_80",
        "deps_sha256": tu["deps_sha256"],
        "spill_stores_bytes": stores,
        "spill_loads_bytes": loads,
        "entry_function": "foo",
        "products": [],
    }
    monkeypatch.setattr(policy, "identify", lambda rows: None)
    changed = dict(row, signature=signature + " different")
    header = dict(row, source=source, signature=signature, deps_sha256="changed")
    policy.apply([row, changed], [], [])
    assert row["policy"] == "upstream" and row["spill_delta_bytes"] == [0, 0]
    assert changed["policy"] == "new"
    policy.apply([header], [], [])
    assert header["policy"] == "changed source or header"
    binary = tmp_path / "strata"
    binary.write_bytes(b"synthetic image")
    trace = tmp_path / "trace.json"
    trace.write_text(
        json.dumps(
            {
                "profile": "unit",
                "binary_sha256": {"strata": sha256(binary.read_bytes()).hexdigest()},
                "entries": [
                    {"binary": "strata", "sm": "sm_80", "entry_function": "foo"}
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="active kernel spills"):
        policy.apply([dict(row, products=["strata"])], [binary], [trace])
    with pytest.raises(ValueError, match="SM mismatch"):
        policy.decide([row], lock)


def test_reference_is_pinned(monkeypatch, tmp_path):
    altered = tmp_path / "altered"
    altered.write_bytes(policy.SM80.read_bytes() + b" ")
    monkeypatch.setattr(policy, "SM80", altered)
    monkeypatch.setattr(policy, "identify", lambda rows: None)
    with pytest.raises(ValueError, match="unreviewed"):
        policy.apply(
            [{"sm": "sm_80", "spill_stores_bytes": 1, "spill_loads_bytes": 0}], [], []
        )
