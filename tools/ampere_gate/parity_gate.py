"""Standalone generate adapter. Oracle drafts control proposals, never output IDs."""

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "terminal"))
import numpy as np
from strata_control import brand_names as brand

from .kl_gate import require


def compare(base, spec, strict, vocab):
    a, x = base
    b, y = spec
    require(len(a) and list(a) == list(b), "base/spec token mismatch")
    for z in (x, y):
        require(
            z.shape == (len(a), vocab) and z.dtype == np.dtype("<f4") and np.isfinite(z).all(),
            "invalid or incomplete full logits",
        )
    if strict:
        require(np.array_equal(x.view("<u4"), y.view("<u4")), "nonidentical FP32 logits")


def run(command, ids, vocab, n, width, directory, extra=()):
    require(ids and all(type(t) is int and 0 <= t < vocab for t in ids), "bad prompt")
    require("--spec-follow" not in command, "forced outputs forbidden")
    path = directory / "rows.f32"
    inputs = directory / "input.ids"
    inputs.write_text(",".join(map(str, ids)))
    path.unlink(missing_ok=True)
    args = [*command, "--tokens-file", str(inputs), "--max-new", str(n), "--spec", str(width), *extra]
    # Upstream suffix lookup can widen a window by two and replace proposals.
    # q4_lite otherwise forces T=1 without MTP, including with an oracle file.
    args += ["--suffix-draft", "0", "--lookup-max-t", "0", "--lookup-chain", "0"]
    env = brand.internal_env(os.environ)
    for key in ("STRATA_FOLLOW", "STRATA_SPEC_T_CYCLE"):
        env.pop(key, None)
    env["STRATA_GATE_ROWS"] = str(path)
    if "--spec-oracle" in extra:
        env["STRATA_SPEC_T_CYCLE"] = str(width)
    env = brand.export_env(env)
    proc = subprocess.run(args, env=env, stdout=subprocess.PIPE, text=True, timeout=1800, check=True)

    def tokens(name):
        match = re.search(r"^" + name + r"[ \t]*:([ 0-9]+)$", proc.stdout, re.MULTILINE)
        require(match, "missing " + name)
        return list(map(int, match[1].split()))

    require(tokens("prompt") == ids, "different prompt")
    out = tokens("output")
    require(out and all(0 <= t < vocab for t in out), "invalid emitted IDs")
    logits = np.fromfile(path, dtype="<f4").reshape(len(out), vocab)
    require(path.stat().st_size == logits.nbytes, "partial FP32 row")
    return (out, logits), proc.stdout


def suite(cfg, work):
    command, prompt, vocab = cfg["command"], cfg["prompt"], cfg["vocab"]
    width, n = cfg["width"], cfg["limit"]
    require(2 <= width <= 8 and n >= width * 2 + 1, "insufficient verify windows")
    strict = cfg["mode"] == "strict"
    base, _ = run(command, prompt, vocab, n, 1, work)
    require(len(base[0]) == n, "base limit")
    # The final window may offer tokens beyond the output cap. A short
    # oracle would silently propose zero at that point and spoil all-accept.
    extended, _ = run(command, prompt, vocab, n + width - 1, 1, work)
    require(len(extended[0]) == n + width - 1, "short lookahead oracle")
    compare(base, (extended[0][:n], extended[1][:n]), strict, vocab)
    oracle = work / "oracle.ids"
    oracle.write_text(",".join(map(str, extended[0])))
    counts = {}
    for k in range(width):
        extra = ["--spec-oracle", str(oracle)]
        if k < width - 1:
            extra += ["--spec-corrupt", str(k + 1)]
        spec, text = run(command, prompt, vocab, n, width, work, extra)
        hist = re.search(r"^accepted per round\s+([0-9: ]+)$", text, re.MULTILINE)
        require(hist and re.search(rf"\b{k}:[1-9]\d*\b", hist[1]), f"accept depth {k} not exercised")
        totals = re.search(r"drafts accepted (\d+) of (\d+)", text)
        require(
            totals and int(totals[2]) > 0 and (int(totals[1]) == int(totals[2])) == (k == width - 1),
            "missing acceptance/rejection",
        )
        if k == 0:
            require(int(totals[1]) == 0, "not all rejected")
        compare(base, spec, strict, vocab)
        counts[str(k)] = hist[1]
    eos = next(t for t in base[0][1:] if t != base[0][0])
    stop = ["--stop-eos", "--eos-ids", str(eos)]
    short, _ = run(command, prompt, vocab, n, 1, work, stop)
    require(short[0] == base[0][: base[0].index(eos) + 1], "EOS not honored")
    spec, _ = run(command, prompt, vocab, n, width, work, stop + ["--spec-oracle", str(oracle)])
    compare(short, spec, strict, vocab)
    live, text = run(command, prompt, vocab, n, width, work, cfg["draft_args"])
    require(re.search(r"drafts accepted \d+ of [1-9]\d*", text), "real draft inactive")
    compare(base, live, strict, vocab)
    return {
        "passed": True,
        "histograms": counts,
        "ids": base[0],
        "eos_ids": short[0],
        "strict": strict,
        "logits_sha256": hashlib.sha256(base[1].tobytes()).hexdigest(),
    }
