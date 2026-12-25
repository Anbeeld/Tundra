"""Count additions AND deletions, including new files, outside downstream/."""

import argparse
import json
import subprocess
from pathlib import Path


def measure(base):
    sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", base + "^{commit}"],
        text=True,
    ).strip()
    data = subprocess.check_output(
        [
            "git",
            "diff",
            "--numstat",
            "--no-renames",
            "-z",
            sha,
            "--",
            ".",
            ":(exclude)downstream/",
        ]
    )
    result = {}
    for record in data.split(b"\0"):
        if record:
            add, delete, name = record.decode().split("\t", 2)
            if "-" in (add, delete):
                raise SystemExit(f"Binary change outside downstream: {name!r}")
            result[name] = [int(add), int(delete)]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "base",
        nargs="?",
        default=Path(__file__).with_name("upstream.rev").read_text().strip(),
    )
    p.add_argument("--limit", type=int, default=20)
    p.add_argument(
        "--against-w5",
        action="store_true",
        help="charge only per-file increases over the frozen overlay",
    )
    args = p.parse_args()
    allowance = (
        json.loads(Path(__file__).with_name("w5-lines.json").read_text())
        if args.against_w5
        else {}
    )
    actual = measure(args.base)
    total = charged = 0
    if args.against_w5:
        for name in ("shuntmod-ci.yml", "shuntmod-release.yml"):
            installed = Path(".github/workflows") / name
            template = Path(__file__).resolve().parents[1] / "ci" / name
            if installed.is_file() and template.is_file():
                if installed.read_bytes() != template.read_bytes():
                    raise SystemExit(f"Workflow drift: {installed}")
                print(f"Exact template copy: {installed}")
                allowance[str(installed)] = [len(template.read_bytes().splitlines()), 0]
    print("added deleted charged path")
    for name, (a, d) in sorted(actual.items()):
        old_a, old_d = allowance.get(name, (0, 0))
        cost = max(0, a - old_a) + max(0, d - old_d)
        print(f"{a:5} {d:7} {cost:7} {name!r}")
        total += a + d
        charged += cost
    print(
        f"outside downstream: {len(actual)} files, {total} lines, absolute target 20, "
        f"W5 allowances={bool(allowance)}, charged {charged}, limit {args.limit}"
    )
    if charged > args.limit:
        raise SystemExit("Diff budget exceeded")


if __name__ == "__main__":
    main()
