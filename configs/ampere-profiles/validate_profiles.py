"""Validate one expanded profile or the entire template matrix."""

import itertools
import json
import sys
from pathlib import Path

from jsonschema import Draft7Validator

ROOT = Path(__file__).resolve().parent


def validate(paths=()):
    schema = json.loads((ROOT / "schema.json").read_text())
    Draft7Validator.check_schema(schema)
    validator = Draft7Validator(schema)
    seen = set()
    for path in paths or sorted(ROOT.glob("*.profiles.json")):
        profiles = json.loads(Path(path).read_text())
        for p in profiles if isinstance(profiles, list) else [profiles]:
            validator.validate(p)
            key = p["model"], p["cards"], p["mode"]
            if key in seen:
                raise ValueError(f"duplicate profile {key}")
            seen.add(key)
    if not paths:
        expected = set(
            itertools.product(*(schema["properties"][k]["enum"] for k in ("model", "cards", "mode")))
        )
        if seen != expected:
            raise ValueError(f"missing templates {expected - seen}")
    return len(seen)


if __name__ == "__main__":
    print(validate(sys.argv[1:]), "valid profiles")
