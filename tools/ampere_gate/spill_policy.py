"""Policy over fully verified CUDA objects. The release trace uses raw SASS names."""

import json
import subprocess
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE_SHA256 = "381f7939c66f355bfbde9d7e63ee44a4bc5315b570a59b5ad77fda3004e29800"
UPSTREAM = "5a390ff9c9b4091b4dfa290328e0588fcdf18537"
BASELINE = ROOT / "downstream/gates/upstream-0243-sm86.json"
FLASH86 = ROOT / "downstream/gates/upstream-0243-flash-next-sm86.json"
FLASH86_SHA256 = "feb09c9d47db0e8174b6426a0031b424d619dbb25fb6d16eaae5dad98427742d"
SM80 = ROOT / "downstream/gates/upstream-0243-sm80-audit.json"
SM80_SHA256 = "58fbc7467899863568e32c824224aa07a710e5cddc885023481ef0b38f0f7723"


def dependency_hash(obj, tu):
    # Include transitive project headers. Local build outputs do not establish
    # ownership. The selected geometry source is itself a dep of its wrapper.
    lines = subprocess.check_output(["ninja", "-t", "deps", obj], text=True).splitlines()
    if not lines or not lines[0].endswith("(VALID)"):
        raise ValueError(f"missing or stale Ninja dependencies: {obj}")
    sources = set()
    for line in lines[1:]:
        if not line.strip():
            continue
        path = Path(line.strip()).resolve()
        if path.is_relative_to(ROOT) and not path.is_relative_to(Path.cwd()):
            sources.add(path)
    if Path(tu).resolve() not in sources:
        raise ValueError(f"missing TU dependency: {tu}")
    digest = sha256()
    for path in sorted(sources):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def identify(rows):
    # nvcc puts checkout-specific hashes into anonymous namespaces. Demangle
    # the full signature, including template arguments. Never match prefixes.
    if not rows:
        return
    names = subprocess.check_output(
        ["c++filt", "-n"],
        input="".join(r["entry_function"] + "\n" for r in rows),
        text=True,
    ).splitlines()
    if len(names) != len(rows):
        raise ValueError("incomplete symbol table")
    hashes = {}
    for row, name in zip(rows, names):
        obj = row["object"]
        if obj not in hashes:
            hashes[obj] = dependency_hash(obj, row["tu"])
        row["deps_sha256"] = hashes[obj]
        row["signature"] = name
        row["source"] = Path(row["tu"]).resolve().relative_to(ROOT).as_posix()


def costs(row):
    return [row["spill_stores_bytes"], row["spill_loads_bytes"]]


def decide(rows, lock, sm="sm_86"):
    if lock["upstream"] != UPSTREAM or lock["sm"] != sm:
        raise ValueError("baseline revision or SM mismatch")
    seen = set()
    for r in rows:
        key = r["source"], r["signature"], r["sm"]
        if key in seen:
            raise ValueError(f"ambiguous spill identity {key}")
        seen.add(key)
        tu = lock["files"].get(r["source"])
        reason = "new"
        if r["sm"] == lock["sm"] and tu:
            old = tu["entries"].get(r["signature"])
            if tu["deps_sha256"] != r["deps_sha256"]:
                reason = "changed source or header"
            elif old is not None:
                reason = "upstream"
                r["baseline_bytes"] = old
                r["spill_delta_bytes"] = [a - b for a, b in zip(costs(r), old, strict=True)]
        r["policy"] = reason


def check_trace(entries, trace, products, required=None):
    """Trace format binds each observed symbol to an actual linked product."""
    inventory = defaultdict(list)
    for row in entries:
        for product in row["products"]:
            inventory[product, row["sm"], row["entry_function"]].append(row)
    paths = {Path(p).name: Path(p) for p in products}
    if not trace["entries"] or not trace["profile"].strip():
        raise ValueError("empty active profile")
    used = set()
    for launch in trace["entries"]:
        name = launch["binary"]
        if name not in used:
            if sha256(paths[name].read_bytes()).hexdigest() != trace["binary_sha256"][name]:
                raise ValueError(f"wrong binary for active profile: {name}")
            used.add(name)
        key = name, launch["sm"], launch["entry_function"]
        if key not in inventory:
            raise ValueError(f"unknown active entry {key}")
        for row in inventory[key]:
            if any(costs(row)):
                raise ValueError(f"active kernel spills: {key}")
    if required is not None and required not in used:
        raise ValueError("missing candidate in active profile")
    return len(trace["entries"])


def sm86_reference(geometry):
    reference = BASELINE.read_bytes()
    if sha256(reference).hexdigest() != BASELINE_SHA256:
        raise ValueError("unreviewed change to frozen baseline")
    lock = json.loads(reference)
    if geometry == "flash_next":
        raw = FLASH86.read_bytes()
        if sha256(raw).hexdigest() != FLASH86_SHA256:
            raise ValueError("unreviewed Flash-Next baseline")
        replacements = json.loads(raw)
        if (replacements["geometry"] != geometry or replacements["sm"] != "sm_86"
                or replacements["upstream"] != UPSTREAM or replacements["toolkit"] != lock["toolkit"]):
            raise ValueError("Flash-Next control mismatch")
        # Replace complete TU records. Never union the signatures of two shapes.
        lock["files"].update(replacements["files"])
        lock["geometry"] = geometry
    if lock["geometry"] != geometry:
        raise ValueError("no reference for this geometry")
    return lock


def apply(rows, products, active, geometry="q4_lite"):
    bad = [row for row in rows if any(costs(row))]
    identify(bad)
    decide([r for r in bad if r["sm"] != "sm_80"], sm86_reference(geometry))
    ampere80 = [r for r in bad if r["sm"] == "sm_80"]
    if ampere80:
        reference = SM80.read_bytes()
        if sha256(reference).hexdigest() != SM80_SHA256:
            raise ValueError("unreviewed change to frozen sm_80 baseline")
        decide(ampere80, json.loads(reference), "sm_80")
    for path in active:
        check_trace(rows, json.loads(Path(path).read_text()), products)
