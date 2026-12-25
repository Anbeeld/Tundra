#!/usr/bin/env python3
"""Check source headers, attribution paths, public text and repository hooks."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

BASE = "5a390ff9c9b4091b4dfa290328e0588fcdf18537"
ROOT = Path(__file__).resolve().parents[2]
MAYA = "third_party/project-maya/"
DIGEST = "574cffb7c57769a9271043ac0c2b07c5e7e7621cfb81081b901d8981e791d121"
SOURCE = set(".py .cpp .cc .c .cu .cuh .h .hpp .hh .hip .mm .metal .rs .js .tsx .ts .sh .cmake .inl .inc .mjs .go .swift".split())
REF = re.compile(r"(?<![\w./-])(?:engine/)?third_party/(?:[\w.+-]+/)+(?:NOTICE|LICENSE)(?:[.\-][\w.-]+)?")
TRACES = re.compile(r"Co-Authored-By\s*:|via\s+Голова|Created with Perplexity|\b(?:Claude|Codex|Antigravity|Orca)\b", re.I)
SPDX = re.compile(r"SPDX-License-" r"Identifier:\s*([^\r\n*]+)", re.I)
RESTRICTED = re.compile(r"Project Maya Attribution" + r" License|(?<!zero )MITNC-1\.0|GNU (?:Affero |Lesser )?General Public License|"
                        r"licensed under (?:the )?(?:Apache|GPL|BSD|MPL|AGPL)|"
                        r"^\s*(?:[/#* -]+\s*)?(?:BSD(?:-\d-Clause)?|Apache|Mozilla Public|Proprietary) License", re.I | re.M)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def problems(name, data, files):
    path = Path(name)
    if path.suffix.lower() in SOURCE or path.name == "CMakeLists.txt":
        for tag in SPDX.findall(data):
            if tag.strip(" .\t/") not in {"MIT", "MIT OR Apache-2.0"}:
                yield "license " + tag[:90]
        header = "\n".join(line for line in data[:5000].splitlines() if
                           re.match(r"^\s*(?:[/#*]|GNU |Licensed |Copyright|Apache|BSD|MITNC)", line, re.I))
        if RESTRICTED.search(header) or ("project maya attribution" + " license") in data.lower():
            yield "restricted source"
    if name.startswith("downstream/legal/") or path.name.upper().startswith(("README", "NOTICE", "THIRD_PARTY_LICENSES")):
        if TRACES.search(data):
            yield "public marker"
    if "third_party/" not in data:
        return
    for ref in REF.findall(data):
        ref = ref.rstrip(".")
        if ".." in Path(ref).parts or not ({ref, "engine/" + ref} & files):
            yield "missing " + ref


def check_render():
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp) / "release"
        subprocess.run([sys.executable, str(ROOT / "downstream/legal/render.py"), str(stage)], check=True)
        for name in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.md"):
            text = (stage/name).read_text()
            if ("shuntmod" not in text or "{{" in text or TRACES.search(text)
                    or any(c in text for c in "\u2014\u00ab\u00bb")):
                raise ValueError("invalid release text " + name)
        if "alesha-pro/shuntmod" not in (stage/"NOTICE").read_text():
            raise ValueError("wrong repository")
        for name in ("LICENSE", "NOTICE.md"):
            if (stage/MAYA/name).read_bytes() != (ROOT/MAYA/name).read_bytes():
                raise ValueError("missing or altered Maya credit")


def audit(strict):
    tracked = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").decode().split("\0")
    files = {n for n in tracked if n and (ROOT/n).is_file() and not (ROOT/n).is_symlink()}
    changed = set(git("diff", "--name-only", "-z", BASE).decode().split("\0"))
    original = set(git("ls-tree", "-rz", "--name-only", BASE).decode().split("\0"))
    errors = []
    inherited = []
    for name in sorted(files):
        raw = (ROOT/name).read_bytes()
        if b"\x00" in raw[:8192]:
            continue
        for reason in problems(name, raw.decode("utf8", "replace"), files):
            legacy = name in original and name not in changed and (
                reason == "public marker" or (name.startswith("engine/sycl/include/dpct/") and
                reason == "license Apache-2.0 WITH LLVM-exception"))
            (inherited if legacy else errors).append(f"{name}: {reason}")
    for name in (MAYA + "LICENSE", MAYA + "NOTICE.md", "LICENSE"):
        if name not in files or not (ROOT/name).read_bytes().strip():
            errors.append("missing " + name)
    if MAYA + "LICENSE" in files and hashlib.sha256((ROOT/MAYA/"LICENSE").read_bytes()).hexdigest() != DIGEST:
        errors.append("Maya MIT text changed")
    for hook in ("tools/check_no_ggml.py", "tools/check_no_mmq.py"):
        if hook not in files or (ROOT/hook).read_bytes() != git("show", BASE + ":" + hook):
            errors.append("missing or changed hook " + hook)
    if TRACES.search(git("log", "--format=%an %ae %cn %ce %B", BASE+"..HEAD").decode("utf8", "replace")):
        errors.append("commit marker")
    print(f"files={len(files)} inherited={len(inherited)} errors={len(errors)}")
    for note in inherited:
        print("UPSTREAM", note)
    for error in errors:
        print("FAIL", error)
    return bool(errors or (strict and inherited))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict-tree", action="store_true", help="fail even on inherited public names and dpct")
    parser.add_argument("--binary", type=Path, help="also run the MMQ binary check")
    args = parser.parse_args()
    failed = audit(args.strict_tree)
    check_render()
    if not failed:
        subprocess.run([sys.executable, "tools/check_no_ggml.py", "--sources"], cwd=ROOT, check=True)
        if args.binary:
            subprocess.run([sys.executable, "tools/check_no_ggml.py", "--nm", "nm", "--tool-timeout", "600",
                            str(args.binary.resolve())], cwd=ROOT, check=True)
            subprocess.run([sys.executable, "tools/check_no_mmq.py", "--tool-timeout", "600", "--nm", "nm", "--cuobjdump", "cuobjdump",
                            str(args.binary.resolve())], cwd=ROOT, check=True)
        else:
            print("Binary scan pending (--binary PATH)")
    sys.exit(int(failed))
