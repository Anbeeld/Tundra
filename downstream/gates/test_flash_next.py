"""Flash-Next and q4_lite must not share a geometry-specific spill allowance."""

import pytest

from tools.ampere_gate import spill_policy as policy


def test_distinct_geometry_references():
    flash = policy.sm86_reference("flash_next")
    q4 = policy.sm86_reference("q4_lite")
    path = "engine/src/kernels/cuda/kv_stream.cu"
    record = flash["files"][path]
    signature, costs = next(iter(record["entries"].items()))
    row = {
        "source": path,
        "sm": "sm_86",
        "signature": signature,
        "deps_sha256": record["deps_sha256"],
        "spill_stores_bytes": costs[0],
        "spill_loads_bytes": costs[1],
    }
    policy.decide([row], flash)
    assert row["policy"] == "upstream"
    policy.decide([row], q4)
    assert row["policy"] == "changed source or header"
    changed = row | {"deps_sha256": "modified"}
    policy.decide([changed], flash)
    assert changed["policy"] == "changed source or header"
    edited = row | {"signature": "another signature"}
    policy.decide([edited], flash)
    assert edited["policy"] == "new"
    with pytest.raises(ValueError):
        policy.sm86_reference("other")


def test_flash_digest(monkeypatch, tmp_path):
    altered = tmp_path / "reference"
    altered.write_bytes(policy.FLASH86.read_bytes() + b" ")
    monkeypatch.setattr(policy, "FLASH86", altered)
    with pytest.raises(ValueError, match="unreviewed"):
        policy.sm86_reference("flash_next")
