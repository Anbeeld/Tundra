"""Audit the exact Ninja product closure. Run inside the binary directory."""

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from . import spill_policy
else:
    import spill_policy

ENTRY = re.compile(r"Compiling entry function '([^']+)' for '(sm_\d+)'")
FRAME = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
USAGE = re.compile(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)")


def parse_ptxas(log, tu):
    rows = []
    matches = list(ENTRY.finditer(log))
    if not log.endswith("\n") or not matches or len(matches) != log.count("Compiling entry function"):
        raise ValueError("missing or malformed ptxas entries")
    for i, entry in enumerate(matches):
        name, sm = entry.groups()
        block = log[entry.end() : matches[i + 1].start() if i + 1 < len(matches) else None]
        props = re.search(r"Function properties for (\S+)\s+", block)
        frame = FRAME.search(block)
        used = re.search(r"Used (\d+) registers.*", block)
        if (
            not props
            or props[1] != name
            or not frame
            or not used
            or not props.start() < frame.start() < used.start()
        ):
            raise ValueError(f"incomplete diagnostics for {sm} {name}")
        stack, stores, loads = map(int, frame.groups())
        shared = re.search(r"(\d+) bytes smem", used[0])
        rows.append(
            {
                "tu": str(tu),
                "entry_function": name,
                "sm": sm,
                "stack_frame_bytes": stack,
                "spill_stores_bytes": stores,
                "spill_loads_bytes": loads,
                "regs": int(used[1]),
                "smem_bytes": int(shared[1]) if shared else 0,
            }
        )
        # Device callees (libdevice, etc.) do not get separate SASS entries.
        # Attribute any extra spills to the calling entry.
        for _, stores, loads in FRAME.findall(block)[1:]:
            rows[-1]["spill_stores_bytes"] += int(stores)
            rows[-1]["spill_loads_bytes"] += int(loads)
    if len(FRAME.findall(log)) != log.count("Function properties for ") or FRAME.search(
        log[: matches[0].start()]
    ):
        raise ValueError("unattributed function diagnostics")
    return rows


def resources(text, empty=False):
    sm = pending = None
    records = Counter()
    for line in text.splitlines():
        line = line.strip()
        if pending:
            usage = USAGE.match(line)
            if not usage:
                raise ValueError(f"missing resource usage for {pending}")
            regs, stack, shared, local = map(int, usage.groups())
            records[sm, pending, regs, shared, stack, local] += 1
            pending = None
        elif line.startswith("arch = "):
            sm = line.split()[-1]
        elif line.startswith("Function "):
            if not sm or not line.endswith(":"):
                raise ValueError("malformed function")
            pending = line[9:-1]
    if pending or (not records and not empty):
        raise ValueError("empty or truncated resource dump")
    return records


def dump(tool, path, sms, empty=False):
    proc = subprocess.run([tool, "--dump-resource-usage", path], text=True, capture_output=True, check=True)
    if proc.stderr.strip() or "Fatbin ptx code:" in proc.stdout:
        raise ValueError(f"unexpected dump diagnostics or virtual image: {proc.stderr}")
    if set(re.findall(r"^arch = (\S+)", proc.stdout, re.MULTILINE)) != sms or proc.stdout.count(
        "Resource usage:"
    ) < len(sms):
        raise ValueError("incomplete architecture inventory")
    data = resources(proc.stdout, empty)
    if data and {k[0] for k in data} != sms:
        raise ValueError("wrong SASS architecture set")
    return data


def objects(commands):
    found = {}
    for line in commands.splitlines():
        if sys.platform == "win32":
            # Ninja uses Windows paths. POSIX splitting consumes backslashes.
            args = [x.strip('"') for x in shlex.split(line, posix=False)]
        else:
            args = shlex.split(line)
        if not any(Path(x).name.lower() in ("nvcc", "nvcc.exe") for x in args):
            continue
        if "-c" not in args or not any(Path(x).name == "capture.py" for x in args):
            raise ValueError("untracked nvcc invocation")
        obj = Path(args[args.index("-o") + 1])
        found[obj] = args[args.index("-c") + 1]
    if not found:
        raise ValueError("empty CUDA build graph")
    return found


def verify(obj, tu, sms, tool):
    receipt = json.loads(Path(str(obj) + ".receipt").read_text())
    log = Path(str(obj) + ".ptxas").read_bytes()
    if (
        hashlib.sha256(obj.read_bytes()).hexdigest() != receipt["object"]
        or hashlib.sha256(log).hexdigest() != receipt["log"]
        or tu not in receipt["argv"]
    ):
        raise ValueError("stale object or truncated log")
    # A TU with no device entries still has ptxas global-memory diagnostics
    # and a resource section for each requested architecture.
    # nvcc can interleave localized MSVC diagnostics with ASCII ptxas output.
    diagnostics = log.decode("mbcs" if sys.platform == "win32" else "utf-8")
    empty = (
        not ENTRY.search(diagnostics)
        and len(re.findall(rb"ptxas info\s+: \d+ bytes gmem", log)) == len(sms)
        and b"Function properties" not in log
        and b"spill" not in log
    )
    rows = [] if empty else parse_ptxas(diagnostics, tu)
    actual = dump(tool, obj, sms, empty)
    expected = Counter((r["sm"], r["entry_function"], r["regs"], r["smem_bytes"]) for r in rows)
    observed = Counter()
    for key, n in actual.items():
        observed[key[:4]] += n
    if expected != observed:
        raise ValueError(f"ptxas vs SASS mismatch {list((expected - observed) or (observed - expected))[:1]}")
    resources_by_entry = {k[:4]: k[4:] for k in actual}
    for r in rows:
        k = r["sm"], r["entry_function"], r["regs"], r["smem_bytes"]
        r["sass_stack_bytes"], r["sass_local_bytes"] = resources_by_entry[k]
        r["object"] = str(obj)
        r["products"] = []
    return rows, actual


def spilled(r):
    return r["spill_stores_bytes"] != 0 or r["spill_loads_bytes"] != 0


def report(rows, errors, products, count, policy="strict", active=(), geometry="q4_lite", traces=()):
    bad = [r for r in rows if spilled(r)]
    blocked = [r for r in bad if policy == "strict" or r.get("policy") != "upstream"]
    drift = [r for r in bad if any(r.get("spill_delta_bytes", ()))]
    growth = [r for r in drift if max(r["spill_delta_bytes"]) > 0]
    if policy == "upstream-bytes":
        blocked.extend(growth)
    ok = bool(rows) and bool(products) and not (blocked or errors)
    summary = f"{'PASS' if ok else 'FAIL'}: {count} CUDA objects, {len(rows)} entries, {len(bad)} spills, {len(blocked)} blocked, {len(errors)} errors ({policy})"
    if policy != "strict":
        summary += f", {len(drift)} upstream byte changes ({len(growth)} increases)"
    print(summary)
    Path("spills.json").write_text(
        json.dumps(
            {
                "passed": ok,
                "strict_passed": ok and not bad,
                "policy": policy,
                "geometry": geometry,
                "byte_changes": len(drift) if policy != "strict" else None,
                "byte_growth": len(growth) if policy != "strict" else None,
                "active_profiles": list(active),
                "trace_checks": list(traces),
                "objects": count,
                "products": products,
                "errors": errors,
                "entries": rows,
            },
            indent=2,
        )
    )
    lines = ["# " + summary, "", *errors, "", "## Product images", ""]
    lines.extend(f"- {path}: {n} entries" for path, n in products.items())
    lines.extend(["", "## Decision", "", f"Profiles supplied: {len(active)}"])
    for trace in traces:
        message = (
            f"{trace['profile']}: {trace['owned_entries']} owned entries with zero spills "
            f"({trace['owned_launches']} launches), {len(trace['external_vendor'])} external_vendor "
            f"({trace['external_launches']} launches, spills not measured)"
        )
        print(message)
        lines.extend(["", message])
        for item in trace["external_vendor"]:
            lines.append(f"- {item['soname']} ({item['sha256']}), {item['launches']} launches: {item['entry_function']}")
    lines.extend(f"- {r}: {n}" for r, n in Counter(x.get("policy", "strict") for x in bad).most_common())
    if drift:
        lines.extend(
            [
                "",
                "## Upstream byte changes",
                "",
                "| TU | Signature | Store delta | Load delta |",
                "|---|---|---|---|",
            ]
        )
        for row in drift:
            stores, loads = row["spill_delta_bytes"]
            lines.append(f"| {row['source']} | `{row['signature']}` | {stores:+d} | {loads:+d} |")
    lines.extend(["", "## Spill counts by translation unit", ""])
    lines.extend(f"- {path}: {n}" for path, n in Counter(r["tu"] for r in bad).most_common())
    for title, group in [("Spills", bad)] + [
        (key, sorted(rows, key=lambda r: -r[key])[:20]) for key in ("regs", "smem_bytes", "stack_frame_bytes")
    ]:
        lines.extend(
            [
                "",
                "## " + title,
                "",
                "| TU | SM | Entry | Reg | Shared | Stack | Stores | Loads |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        lines.extend(
            "| {tu} | {sm} | {entry_function} | {regs} | {smem_bytes} | {stack_frame_bytes} | {spill_stores_bytes} | {spill_loads_bytes} |".format(
                **r
            )
            for r in group
        )
    Path("spills.md").write_text("\n".join(lines) + "\n")
    return int(not ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuobjdump", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--geometry", default="q4_lite")
    ap.add_argument("--compare-upstream", action="store_true")
    ap.add_argument("--reject-byte-growth", action="store_true")
    ap.add_argument("--active", action="append", default=[])
    ap.add_argument("--external-lib", type=Path, help="verify the pinned cuBLASLt image for an active trace")
    ap.add_argument("binaries", nargs="+")
    a = ap.parse_args()
    policy = "strict"
    if a.compare_upstream:
        policy = "upstream-bytes" if a.reject_byte_growth else "upstream-delta"
    elif a.reject_byte_growth:
        ap.error("--reject-byte-growth requires --compare-upstream")
    sms = {"sm_" + x.removesuffix("-real") for x in a.arch.split(";")}
    graph, rows, errors, products = {}, [], [], {}
    inventory = Counter()
    try:
        graph = objects(subprocess.check_output(["ninja", "-t", "commands", "ampere-products"], text=True))
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        errors.append(str(e))
    for obj, tu in graph.items():
        try:
            entries, data = verify(obj, tu, sms, a.cuobjdump)
            rows.extend(entries)
            inventory.update(data)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
            errors.append(f"{obj}: {e}")
    for path in a.binaries:
        try:
            data = dump(a.cuobjdump, path, sms)
            products[path] = sum(data.values())
            for row in rows:
                key = (
                    row["sm"],
                    row["entry_function"],
                    row["regs"],
                    row["smem_bytes"],
                    row["sass_stack_bytes"],
                    row["sass_local_bytes"],
                )
                if key in data:
                    row["products"].append(Path(path).name)
            if data - inventory:
                errors.append(f"{path}: {sum((data - inventory).values())} untracked entries")
        except (OSError, ValueError, subprocess.CalledProcessError) as e:
            errors.append(f"{path}: {e}")
    traces = []
    if not errors:
        try:
            if a.external_lib and not a.active:
                raise ValueError("--external-lib requires --active")
            vendor = spill_policy.verified_vendor(a.external_lib) if a.external_lib else None
            if a.compare_upstream:
                spill_policy.apply(rows, products, a.active, a.geometry, vendor=vendor, reports=traces)
            else:
                for path in a.active:
                    spill_policy.check_trace(rows, json.loads(Path(path).read_text()), products,
                                             vendor=vendor, reports=traces)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
            errors.append(f"spill policy: {e}")
    return report(rows, errors, products, len(graph), policy, a.active, a.geometry, traces)


if __name__ == "__main__":
    sys.exit(main())
