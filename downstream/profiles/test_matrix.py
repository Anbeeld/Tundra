"""The hardware matrix must carry the release requirements even outside the overlap."""
import pytest
from jsonschema import ValidationError

from downstream.profiles.validate import HERE, read, validate


def test_overlap():
    rows = read(HERE / "ampere-matrix.json")
    assert len(validate(rows, HERE.parents[1] / "configs/ampere-profiles")) == 36


@pytest.mark.parametrize("case", ["missing", "vision", "limit", "mode", "parity"])
def test_small_card_qualification(case):
    rows = read(HERE / "ampere-matrix.json")
    small = next(row for row in rows if row["id"] == "looped-qwen38/1x12")
    if case == "missing":
        small["required_features"].remove("tools")
    elif case == "vision":
        small["run"]["vision"] = "off"
    elif case == "limit":
        small["invariants"]["mean_kl_lt"] = 0.011
    elif case == "mode":
        small["invariants"]["mode"] = "fast-adaptive"
    else:
        small["invariants"]["id_parity"] = False
    with pytest.raises(ValidationError):
        validate(rows)
