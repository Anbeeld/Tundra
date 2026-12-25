"""Compare a GLIMMER_PP_SAVE run with same-plan M128 references.

A pair consists of two adjacent plan rows with the same prompt and model.
Append "128" to the first row, and leave the second on automatic dispatch.
Use the same generation limit to check the entire response. This also
compares the draft cache (including unused slots) and the anchor logits.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
        return h.hexdigest()


def metrics(a, b):
    x, y = (np.fromfile(p, dtype="<f4").astype(np.float64) for p in (a, b))
    if x.size != 202048 or y.size != x.size or not np.isfinite([x, y]).all():
        raise ValueError(f"bad logits {a}, {b}")
    def log_probability(v):
        v -= v.max()
        return v - np.log(np.exp(v).sum())
    absolute = float(np.abs(x-y).max())
    lp = log_probability(x)
    d = lp - log_probability(y)
    return dict(kl=float(np.dot(np.exp(lp), d)), max_abs=absolute,
                top1=bool(x.argmax() == y.argmax()), logits_equal=digest(a) == digest(b))


def evaluate(log, directory):
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.startswith("{")]
    if not rows or len(rows) % 2:
        raise ValueError("expected M128/wide pairs")
    for ref, candidate in zip(rows[::2], rows[1::2]):
        fields = ("prompt", "tp", "precision", "wire", "draft_tp", "mode", "n")
        if ref["prefill"] != 128 or any(ref[k] != candidate[k] for k in fields):
            raise ValueError("unpaired results")
        stem = ".".join([Path(ref["prompt"]).stem, ref["tp"], ref["precision"], ref["wire"]])
        def files(suffix):
            return [directory / (stem + tag + suffix) for tag in (".1280", "")]
        data = metrics(*files(".f32"))
        kv = []
        for rank in range(4 if ref["tp"] == "hybrid" else int(ref["tp"])):
            a, b = files(f".{rank}.kv")
            if min(a.stat().st_size, b.stat().st_size) != 41943040:
                raise ValueError("bad draft cache size")
            kv.append(digest(a) == digest(b))
        ids = ref["ids"]
        match = bool(ids and ids == candidate["ids"][:len(ids)])
        yield dict(case=stem, **data, draft_kv=kv, prefix=len(ids), ids_equal=match,
                   full=ids == candidate["ids"], before=ref["pp_s"], after=candidate["pp_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--full", action="store_true", help="require identical output lengths")
    args = parser.parse_args()
    ok = True
    for row in evaluate(args.log, args.directory):
        print(json.dumps(row))
        ok &= row["ids_equal"] and row["logits_equal"] and all(row["draft_kv"])
        ok &= row["full"] or not args.full
    raise SystemExit(0 if ok else 1)
