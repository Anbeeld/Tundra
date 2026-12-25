#!/usr/bin/env python3
"""Bound CI memory. check_no_mmq consumes only cuobjdump Function headers."""

import re
import subprocess
import sys
from collections import Counter
from pathlib import Path


def headers(path):
    names = []
    with subprocess.Popen(["cuobjdump", "-sass", path], stdout=subprocess.PIPE) as proc:
        for line in proc.stdout:
            match = re.match(rb"\s*Function : (\S+)", line)
            if match:
                names.append(match[1])
    if proc.returncode or not names:
        raise SystemExit(f"Cannot disassemble {path}")
    # Do not pass partial results to check_no_mmq, even if cuobjdump exits zero.
    dump = subprocess.check_output(["cuobjdump", "--dump-resource-usage", path])
    inventory = re.findall(rb"^\s*Function (\S+):\s*$", dump, re.MULTILINE)
    if Counter(names) != Counter(inventory):
        raise SystemExit(f"Incomplete SASS function list for {path}")
    return names


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "-sass":
        raise SystemExit("Expected -sass BINARY")
    for name in headers(Path(sys.argv[2])):
        sys.stdout.buffer.write(b"Function : " + name + b"\n")
