"""Validate the final six-prompt matrix and compute per-rank rooflines.

Use standard-library Python. Input is a run directory containing the runner's
raw JSON lines and stage stderr. Teacher logits are handled by parity/compare.py.
"""
import argparse
from pathlib import Path
from wave3_metrics import (BW, DRAFT, HEAD, H, PROMPTS, SHARDABLE, STAGES, VERIFY,
                           compare, key, records, stages, write_table)

FC = 114_216_960
MODES = [
    ("1", "a8", "fp32"), ("1", "mix", "fp32"),
    ("2", "a8", "fp32"), ("2", "mix", "bf16"),
    ("4", "a8", "fp32"), ("4", "mix", "bf16"),
    ("hybrid", "mix", "bf16"),
]


def roof(x):
    """Default joint KV and paired FC. Keep Phase 1B's fixed 8K attention floor.

    Each byte is charged once, with ideal communication at 12 GB/s.
    No latency, no repeated reads and no overlap between the three stages.
    """
    topology, dp = x["tp"], x["draft_tp"]
    nr = 4 if topology == "hybrid" else int(topology)
    na = 2 if topology == "hybrid" else nr
    draft = DRAFT - SHARDABLE - FC + (SHARDABLE + FC) // dp
    weights = draft + VERIFY[topology] + 2 * HEAD // nr
    attention = max(115_867_648 / min(2, na) / BW, 48_855_252_992 / na / 71e9)
    attention += max(41_943_040 / dp / BW, 2_684_354_560 / dp / 71e9)

    def rsag(ranks):
        return 2 * (ranks - 1) / ranks

    wire = {"bf16": 2, "fp32": 4}[x["wire"]]
    transfer = 16 * H * wire * (52 * (rsag(na) + rsag(nr)) + 10 * rsag(dp))
    # The two ranks each send their newly computed half of the shared FC.
    if dp == 2:
        transfer += 16 * H
    ideal = weights / BW + attention + transfer / 12e6
    return dict(bytes_rank=weights, bw_pct=100 * weights / BW / x["ms"],
                attn_floor=attention, comm_floor=transfer / 12e6, ideal_ms=ideal,
                ideal_pct=100 * ideal / x["ms"], ideal_tps=x["tau"] * 1000 / ideal)


def matrix(root):
    rows = {}
    for source in ("final1", "final2", "final4"):
        for x in records(root, source):
            assert key(x) not in rows and x["mode"] == "graph"
            assert x["draft_tp"] == (1 if x["tp"] == "1" else 2)
            assert x["eos"] if x["case"].startswith("P") else x["count"] == 129
            x.update(roof(x))
            rows[key(x)] = x
    assert set(rows) == {m + (q,) for m in MODES for q in PROMPTS}
    return rows


def run(root):
    rows = matrix(root)
    write_table(root / "matrix.csv", list(rows.values()))
    serial = list(records(root, "serial"))
    assert len(serial) == 6 and {x["case"] for x in serial} == set(PROMPTS)
    comparisons = []
    for x in serial:
        assert x["mode"] == "serial" and key(x)[:3] == MODES[0]
        for m in (MODES[0], MODES[2], MODES[4]):
            comparisons.append(compare(x, rows[m + (x["case"],)]))
    write_table(root / "serial-ids.csv", comparisons)
    profile = list(records(root, "final_profiles"))
    intervals = stages(root / "final_profiles.err")
    assert len(profile) == len(intervals) == 6
    for x, timing in zip(profile, intervals):
        assert x["rounds"] == timing["rounds"]
        assert x["ids"] == rows[key(x)]["ids"][:x["count"]]
        timing["prompt"] = x["case"]
        timing["observed_ms"] = x["ms"]
        timing["marked_ms"] = sum(timing[k] for k in STAGES)
    write_table(root / "intervals.csv", intervals)
    for tp in ("1", "2", "4"):
        found = [x for x in comparisons if x["tp"] == tp]
        print("serial vs", tp, "matched prefixes", sum(x["common"] for x in found),
              "of", sum(x["n1"] for x in found), "exact", sum(x["same"] for x in found))
    assert all(x["same"] for x in comparisons if x["tp"] == "1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
