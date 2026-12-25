"""Ninja CUDA compiler launcher. One receipt per successful object."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main(argv):
    obj = Path(argv[argv.index("-o") + 1])
    proc = subprocess.run(argv, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode:
        sys.stderr.buffer.write(proc.stdout)
        return proc.returncode
    for line in proc.stdout.splitlines():
        if b"warning" in line.lower():
            sys.stderr.buffer.write(line + b"\n")
    Path(str(obj) + ".ptxas").write_bytes(proc.stdout)
    Path(str(obj) + ".receipt").write_text(
        json.dumps(
            {
                "object": digest(obj.read_bytes()),
                "log": digest(proc.stdout),
                "argv": argv,
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
