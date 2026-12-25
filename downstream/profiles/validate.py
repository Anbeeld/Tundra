"""Validate the matrix and optionally check the overlapping W5 profiles."""
import argparse
import itertools
import json
from pathlib import Path

from jsonschema import Draft7Validator

HERE = Path(__file__).resolve().parent
HARDWARE = {"1x12": ("RTX 3060", 1, 12, 28), "1x24": ("RTX 3090", 1, 24, 82),
            "2x24": ("RTX 3090", 2, 24, 82), "4x24": ("RTX 3090", 4, 24, 82)}
TARGETS = {"qwen4-35b-a3b": "strata", "mistral5-nano-95b": "strata-nemochonk",
           "muse-glimmer-15-30b": "strata-glimmer", "hy41-flash": "strata-hy4",
           "inkling2-mini": "strata-inkling", "dsv41-flash": "strata-dsv41",
           "looped-qwen38": "strata"}


VARIANTS = {"mistral5-nano-95b": "strata-nemochonk-sm86", "muse-glimmer-15-30b": "strata-glimmer-sm86",
            "hy41-flash": "strata-hy4-gguf"}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def validate(rows, w5=None):
    schema = read(HERE / "ampere-matrix.schema.json")
    canonical = read((w5 or HERE.parents[1] / "configs/ampere-profiles") / "schema.json")
    if schema["items"]["properties"]["required_features"] != canonical["properties"]["required_features"]:
        raise ValueError("required features differ from the release schema")
    Draft7Validator.check_schema(schema)
    Draft7Validator(schema).validate(rows)
    left = set(itertools.product(TARGETS, HARDWARE))
    projections = []
    for row in rows:
        name, hw = row["id"].split("/")
        if (name, hw) not in left:
            raise ValueError("duplicate or unknown " + row["id"])
        left.remove((name, hw))
        gpu, count, ram, sm = HARDWARE[hw]
        cards, run = row["cards"], row["run"]
        if (cards["gpu"], cards["count"], cards["min_vram_gib"], cards["min_sm"]) != (gpu, count, ram, sm):
            raise ValueError(row["id"])
        if (run["gpu"] != list(range(count)) or run["exe"] != VARIANTS.get(name, TARGETS[name])
                or row["invariants"].get("w5_target") != TARGETS[name]
                or row["invariants"].get("qualified") is not False or "{weights}" not in run["args"]):
            raise ValueError("target mismatch " + row["id"])
        if row["status"] == "stable":
            raise ValueError("template matrix has no qualified release passports")
        if w5 and gpu == "RTX 3090" and name != "looped-qwen38":
            modes = [p for p in read(w5 / (name + ".profiles.json")) if p["cards"] == count]
            if {p["mode"] for p in modes} != {"strict", "fast-adaptive"} or len(modes) != 2:
                raise ValueError("incomplete W5 profiles")
            for p in modes:
                Draft7Validator(canonical).validate(p)
                if (p["model"], p["gpu"], p["logical_devices"], p["engine_target"]) != (
                        name, gpu, run["gpu"], TARGETS[name]):
                    raise ValueError("W5 mismatch " + row["id"])
                projections.append(p)
    if left:
        raise ValueError(left)
    return projections


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--w5", type=Path, default=HERE.parents[1] / "configs/ampere-profiles", help="path to configs/ampere-profiles")
    parser.add_argument("--export", type=Path, help="emit matching W5 templates")
    args = parser.parse_args()
    data = read(HERE / "ampere-matrix.json")
    output = validate(data, args.w5)
    if args.export:
        if not output:
            parser.error("--export requires --w5")
        args.export.write_text(json.dumps(output, indent=2) + "\n")
    print(len(data), "profiles,", len(output), "W5 projections validated")
