#!/usr/bin/env python3
"""Hold the modular tree to zero spills and zero stack frames. Run inside the binary directory.

SpillGate audits the Ninja closure of ampere-products. This check proves
that every CUDA object of the modular targets is inside that closure, then
applies the strict rule to each translation unit under the modular roots.
No upstream allowance applies to them.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/ampere_gate"))
import check_ptxas_spills as gate  # noqa: E402

# Relative to the engine source directory.
SCOPE = ("src/modular", "src/tp", "tests/modular")
COSTS = ("stack_frame_bytes", "spill_stores_bytes", "spill_loads_bytes")


def cuda_objects(commands):
    """Map each CUDA object to its translation unit. Empty for a host-only closure."""
    try:
        return gate.objects(commands)
    except ValueError as error:
        if str(error) != "empty CUDA build graph":
            raise
        return {}


def closure(targets):
    return cuda_objects(subprocess.check_output(["ninja", "-t", "commands", *targets], text=True))


def in_scope(tu, roots):
    path = Path(tu).resolve()
    return any(path.is_relative_to(root) for root in roots)


def violations(rows, stack_frames=True):
    keys = COSTS if stack_frames else COSTS[1:]
    return [row for row in rows if any(row[key] for key in keys)]


def audit(products, modular, roots, sms, cuobjdump, stack_frames=True):
    """Return the report for the two closures. Pure apart from gate.verify."""
    outside = sorted(str(obj) for obj in modular if obj not in products)
    scope = {obj: tu for obj, tu in {**products, **modular}.items() if in_scope(tu, roots)}
    rows, errors = [], []
    for obj, tu in sorted(scope.items()):
        try:
            rows.extend(gate.verify(obj, tu, sms, cuobjdump)[0])
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            errors.append(f"{obj}: {error}")
    bad = violations(rows, stack_frames)
    frames = [row for row in rows if row["stack_frame_bytes"]]
    return {
        "passed": not (outside or errors or bad),
        "stack_frames": "reject" if stack_frames else "report",
        "objects": len(scope),
        "entries": len(rows),
        "outside_spillgate": outside,
        "errors": errors,
        "violations": bad,
        "stack_frame_entries": frames,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cuobjdump", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--source", type=Path, default=ROOT / "engine", help="engine source directory")
    ap.add_argument("--products", default="ampere-products", help="target whose closure SpillGate audits")
    ap.add_argument("--report-stack-frames", action="store_true",
                    help="list a stack frame with no spill instead of failing on it")
    ap.add_argument("targets", nargs="*", help="modular targets")
    a = ap.parse_args(argv)
    sms = {"sm_" + x.removesuffix("-real") for x in a.arch.split(";")}
    roots = [(a.source / part).resolve() for part in SCOPE]
    try:
        products = closure([a.products])
        modular = closure(a.targets) if a.targets else {}
        result = audit(products, modular, roots, sms, a.cuobjdump, not a.report_stack_frames)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        result = {"passed": False, "objects": 0, "entries": 0, "outside_spillgate": [],
                  "errors": [str(error)], "violations": [], "stack_frame_entries": []}
    Path("modular-spills.json").write_text(json.dumps(result, indent=2))
    for name in result["outside_spillgate"]:
        print("OUTSIDE SpillGate", name)
    for error in result["errors"]:
        print("ERROR", error)
    for row in result["violations"]:
        print("VIOLATION {tu} {sm} {entry_function}: {stack_frame_bytes} bytes stack frame, "
              "{spill_stores_bytes} bytes spill stores, {spill_loads_bytes} bytes spill loads".format(**row))
    print(f"{'PASS' if result['passed'] else 'FAIL'}: {result['objects']} modular CUDA objects, "
          f"{result['entries']} entries, {len(result['violations'])} violations, "
          f"{len(result['stack_frame_entries'])} with a stack frame, "
          f"{len(result['outside_spillgate'])} outside SpillGate, {len(result['errors'])} errors")
    return int(not result["passed"])


if __name__ == "__main__":
    sys.exit(main())
