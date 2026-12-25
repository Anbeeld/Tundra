"""Inventory tracked changes and bound edits to the imported upstream tree."""

import argparse
import subprocess
from pathlib import Path

ISLANDS = (
    "engine/src/glimmer/sm86/",
    "engine/src/nemochonk/sm86/",
    "third_party/project-maya/",
)
NANO_MAIN = "engine/src/nemochonk/nc_main.cpp"
HOT = {
    "engine/src/program/generate.cpp",
    "engine/src/core/verify.cpp",
    "engine/src/core/mtp.cpp",
    "engine/src/prefill/prefill.cpp",
    NANO_MAIN,
    "engine/src/nemochonk/nc_engine.cu",
    "engine/src/nemochonk/nc_engine.hpp",
    "engine/src/nemochonk/nc_http_server.hpp",
    "terminal/serve/server.py",
    "terminal/setup.py",
}
# Keep separate headroom for frequent merge points and the rest of the tree.
LIMITS = {"hot": 700, "cold": 2500}


def changes(sha, kinds):
    data = subprocess.check_output([
        "git", "diff", "--no-renames", "--numstat", "-z", "--diff-filter=" + kinds,
        sha, "--", ".", ":(exclude)downstream/",
    ])
    for record in data.split(b"\0"):
        if record:
            add, delete, name = record.decode().split("\t", 2)
            if "-" in (add, delete):
                raise SystemExit(f"Binary change outside downstream: {name!r}")
            yield name, (int(add), int(delete))


def measure(base):
    sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", base + "^{commit}"],
        text=True,
    ).strip()
    groups = {key: {} for key in ("island", "standalone", "hot", "cold")}
    # Disable rename detection so moving an upstream file always charges its deletion.
    for kinds in ("A", "MD", "TUXB"):
        for name, counts in changes(sha, kinds):
            if kinds == "TUXB":
                raise SystemExit(f"Review file type or unresolved change: {name!r}")
            if name.startswith(ISLANDS):
                key = "island"
            elif kinds == "A":
                key = "standalone"
            elif name in HOT or Path(name).name == "CMakeLists.txt":
                key = "hot"
            else:
                key = "cold"
            groups[key][name] = counts
    return groups


def check_workflows():
    for name in ("shuntmod-ci.yml", "shuntmod-release.yml"):
        installed = Path(".github/workflows") / name
        template = Path(__file__).resolve().parents[1] / "ci" / name
        if installed.is_file() and (not template.is_file() or installed.read_bytes() != template.read_bytes()):
            raise SystemExit(f"Workflow drift: {installed}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", nargs="?", default=Path(__file__).with_name("upstream.rev").read_text().strip())
    p.add_argument("--limit", type=int, help="additional cap on total upstream edits")
    p.add_argument("--against-w5", action="store_true", help="legacy spelling for the integrated budget")
    args = p.parse_args()
    check_workflows()
    groups = measure(args.base)
    total = files = charged = 0
    errors = []
    for key, paths in groups.items():
        for name, (added, deleted) in sorted(paths.items()):
            print(f"{key:10} +{added:<6} -{deleted:<6} {name!r}")
        lines = sum(a + d for a, d in paths.values())
        files += len(paths)
        total += lines
        if key in LIMITS:
            charged += lines
            limit = LIMITS[key]
            if lines > limit:
                errors.append(f"{key} {lines} > {limit}")
            policy = f"limit {limit}"
        else:
            policy = "inventory only, charged 0"
        print(f"{key}: {len(paths)} files, {lines} lines, {policy}")
    print(f"outside downstream: {files} files, {total} lines, charged {charged}")
    if NANO_MAIN in groups["hot"]:
        errors.append(f"{NANO_MAIN} must match upstream")
    if args.limit is not None and charged > args.limit:
        errors.append(f"total {charged} > {args.limit}")
    if errors:
        raise SystemExit("Diff budget exceeded: " + ", ".join(errors))


if __name__ == "__main__":
    main()
