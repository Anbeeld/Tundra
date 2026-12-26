"""Require all configured programs to pass both binary checks on Linux."""

import subprocess
import sys
from pathlib import Path

from package import ROOT, check_images, programs

if __name__ == "__main__":
    build = Path(sys.argv[1])
    check_images(build, ["sm_86"])
    allowances = {
        "shuntmod-inkling": "inkling-tokens.txt",
        "shuntmod-vision": "vision-tokens.txt",
    }
    for exe in programs(build):
        args = [sys.executable, ROOT / "tools/check_no_ggml.py", "--nm", "nm"]
        if exe.name in allowances:
            args.extend(["--allow", Path(__file__).with_name(allowances[exe.name])])
        subprocess.run([*args, exe], check=True)
    subprocess.run(
        [
            sys.executable,
            ROOT / "tools/check_no_mmq.py",
            "--nm",
            "nm",
            "--cuobjdump",
            Path(__file__).with_name("sass_names.py"),
            "--tool-timeout",
            "900",
            *programs(build),
        ],
        check=True,
    )
