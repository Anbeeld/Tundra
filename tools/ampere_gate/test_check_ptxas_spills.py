import hashlib
import json
from pathlib import Path

import pytest

from . import check_ptxas_spills as gate

LOG = """ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'test' for 'sm_86'
ptxas info    : Function properties for test
    8 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 38 registers, used 0 barriers, 128 bytes smem, 400 bytes cmem[0]
"""
DUMP = """arch = sm_86
Resource usage:
 Common:
  GLOBAL:0
 Function test:
  REG:38 STACK:8 SHARED:128 LOCAL:0
"""


def test_resources():
    rows = gate.parse_ptxas(LOG + LOG.replace("86", "80"), "a.cu")
    assert [r["sm"] for r in rows] == ["sm_86", "sm_80"]
    assert not gate.spilled(rows[0])
    assert rows[0]["smem_bytes"] == 128
    assert gate.resources(DUMP)[("sm_86", "test", 38, 128, 8, 0)] == 1


@pytest.mark.parametrize(
    "log",
    [
        "",
        LOG[:-1],
        LOG[:80],
        LOG[:180],
        LOG.replace("for test", "for other"),
        LOG.replace("bytes spill", "bytes X"),
        LOG + LOG[:120],
    ],
)
def test_truncated(log):
    with pytest.raises(ValueError):
        gate.parse_ptxas(log, "bad")


@pytest.mark.parametrize("what", ["loads", "stores"])
def test_any_spill(what, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    row = gate.parse_ptxas(LOG.replace("0 bytes spill " + what, "4 bytes spill " + what), "x")
    assert gate.spilled(row[0])
    assert gate.report(row, [], {}, 1) == 1
    assert not json.loads(Path("spills.json").read_text())["passed"]


def test_device_callee():
    rows = gate.parse_ptxas(
        LOG
        + """ptxas info : Function properties for device
    0 bytes stack frame, 1 bytes spill stores, 0 bytes spill loads
""",
        "x",
    )
    assert gate.spilled(rows[0])


def test_graph():
    assert gate.objects("python /x/capture.py /x/nvcc -c a.cu -o a.o") == {Path("a.o"): "a.cu"}
    for command in ("", "nvcc -c a.cu -o a.o"):
        with pytest.raises(ValueError):
            gate.objects(command)


def test_receipt(tmp_path):
    obj = tmp_path / "a.o"
    obj.write_bytes(b"obj")
    tool = tmp_path / "dump"
    tool.write_text("#!/bin/sh\ncat <<'EOF'\n" + DUMP + "EOF\n")
    tool.chmod(0o700)

    def verify():
        return gate.verify(obj, "a.cu", {"sm_86"}, tool)

    with pytest.raises(OSError):
        verify()
    log = tmp_path / "a.o.ptxas"
    log.write_text(LOG)
    (tmp_path / "a.o.receipt").write_text(
        json.dumps(
            {
                "object": hashlib.sha256(b"obj").hexdigest(),
                "log": hashlib.sha256(log.read_bytes()).hexdigest(),
                "argv": ["a.cu"],
            }
        )
    )
    assert verify()[0][0]["regs"] == 38
    with pytest.raises(ValueError):
        gate.verify(obj, "a.cu", {"sm_80", "sm_86"}, tool)
    tool.write_text(tool.read_text().replace("REG:38", "REG:37"))
    with pytest.raises(ValueError):
        verify()
    log.write_text(LOG[:-1])
    with pytest.raises(ValueError, match="truncated"):
        verify()


@pytest.mark.parametrize("data", ["", DUMP[:-23], DUMP + " Function other:\n"])
def test_bad_dump(data):
    with pytest.raises(ValueError):
        gate.resources(data)


def baseline_row():
    return {
        "tu": "src/k.cu",
        "source": "src/k.cu",
        "deps_sha256": "original",
        "signature": "kernel<1>",
        "sm": "sm_86",
        "spill_stores_bytes": 4,
        "spill_loads_bytes": 8,
        "products": ["strata"],
        "entry_function": "kernel",
        "stack_frame_bytes": 16,
        "smem_bytes": 0,
        "regs": 120,
    }


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({}, "upstream"),
        ({"spill_stores_bytes": 1}, "upstream"),
        ({"spill_loads_bytes": 9, "spill_stores_bytes": 1}, "upstream"),
        ({"spill_stores_bytes": 5}, "upstream"),
        ({"sm": "sm_80"}, "new"),
        ({"signature": "kernel<2>"}, "new"),
        ({"source": "src/b.cu"}, "new"),
        ({"deps_sha256": "header edit"}, "changed source or header"),
    ],
)
def test_policy(changes, reason, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = gate.spill_policy
    row = dict(baseline_row(), **changes)
    lock = {
        "upstream": p.UPSTREAM,
        "sm": "sm_86",
        "files": {"src/k.cu": {"deps_sha256": "original", "entries": {"kernel<1>": [4, 8]}}},
    }
    p.decide([row], lock)
    assert row["policy"] == reason
    assert gate.report([row], [], {"strata": 1}, 1, "upstream-delta") == int(reason != "upstream")
    result = json.loads(Path("spills.json").read_text())
    assert not result["strict_passed"]
    grew = False
    if reason == "upstream":
        delta = [row["spill_stores_bytes"] - 4, row["spill_loads_bytes"] - 8]
        grew = max(delta) > 0
        assert row["spill_delta_bytes"] == delta
        assert result["byte_growth"] == int(grew)
        assert result["byte_changes"] == int(any(delta))
        assert ("Upstream byte changes" in Path("spills.md").read_text()) == any(delta)
    assert gate.report([row], [], {"strata": 1}, 1, "upstream-bytes") == int(reason != "upstream" or grew)
    assert gate.report([row], [], {"strata": 1}, 1) == 1
    with pytest.raises(ValueError):
        p.decide([row, row], lock)


def test_active_trace(tmp_path):
    exe = tmp_path / "strata"
    exe.write_bytes(b"image")
    product = {str(exe): 1}
    sha = hashlib.sha256(exe.read_bytes()).hexdigest()
    trace = {
        "profile": "test",
        "binary_sha256": {"strata": sha},
        "entries": [{"binary": "strata", "sm": "sm_86", "entry_function": "kernel"}],
    }
    row = dict(baseline_row(), policy="upstream")
    check = gate.spill_policy.check_trace
    with pytest.raises(ValueError, match="active kernel spills"):
        check([row], trace, product)
    row.update(spill_stores_bytes=0, spill_loads_bytes=0)
    assert check([row], trace, product, "strata") == 1
    for broken in [
        dict(trace, entries=[]),
        dict(trace, binary_sha256={"strata": "stale"}),
        dict(trace, profile=""),
    ]:
        with pytest.raises(ValueError):
            check([row], broken, product)
    with pytest.raises(ValueError):
        check([row], trace, product, "missing")
    with pytest.raises(ValueError):
        check([], trace, product)


def test_transitive_dependency_hash(tmp_path, monkeypatch):
    p = gate.spill_policy
    monkeypatch.setattr(p, "ROOT", tmp_path)
    tu, header, build = tmp_path / "x.cu", tmp_path / "x.h", tmp_path / "build"
    build.mkdir()
    monkeypatch.chdir(build)
    tu.write_text('#include "x.h"')
    header.write_text("old")
    monkeypatch.setattr(
        p.subprocess, "check_output", lambda *a, **k: f"x.o: #deps 2 (VALID)\n    {tu}\n    {header}\n"
    )
    first = p.dependency_hash("x.o", tu)
    header.write_text("new")
    assert p.dependency_hash("x.o", tu) != first
