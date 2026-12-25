import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from . import gate
from . import parity_gate as pg
from .bench_passport import passport
from .kl_gate import measure


def test_kl():
    a = np.array([[10000.0, 10000.0]])
    b = a + [0, np.log(3)]
    result = measure(a, b, [1], 2)
    assert result["mean_kl"] == pytest.approx(0.5 * np.log(4 / 3))
    assert result["delta_nll"] == pytest.approx(np.log(2 / 3))
    assert result["top1_match"] == 0 and not result["passed"]
    assert measure(a, a, [0], 2)["passed"]
    assert not measure(a, a + [0, 0.29], [0], 2)["passed"]
    assert measure(a, a + [0, 0.28], [0], 2)["passed"]


@pytest.mark.parametrize("target,v", [([-1], 2), ([2], 2), ([1.2], 2), ([0], 3), ([], 2)])
def test_invalid_kl(target, v):
    with pytest.raises(ValueError):
        measure(np.ones((1, 2)), np.ones((1, 2)), target, v)


def test_parity():
    x = np.zeros((1, 2), dtype="<f4")
    y = x.copy()
    y[0, 1] = np.nextafter(np.float32(0), np.float32(1))
    pg.compare(([1], x), ([1], y), False, 2)
    for ids, z in [([0], x), ([1], y), ([1], -x), ([1], x[:, :1]), ([1], x + np.nan)]:
        with pytest.raises(ValueError):
            pg.compare(([1], x), (ids, z), True, 2)


def test_passport():
    data = {
        "sha": "1" * 40,
        "model_sha256": "a" * 64,
        "quant_sha256": "f" * 64,
        "model": "probe",
        "quant": "test",
        "ctx": 128,
        "power_limit_w": 1,
        "ttft_ms": 2,
        "prefill_tps": 1,
        "decode_tps": 2,
        "acceptance": 0.5,
        "peak_vram_mib": 3,
        "peak_ram_mib": 4,
        "kv_dtype": "fp32",
        "state": "cold",
        "drafter": "oracle",
        "gpu": "fixture",
        "pcie": "fixture",
        "p2p": "fixture",
    }
    assert passport(data) == data
    for extra in [
        {"ctx": 0},
        {"acceptance": 1.1},
        {"sha": "bad"},
        {"ttft_ms": float("nan")},
        {"state": ""},
    ]:
        with pytest.raises(ValueError):
            passport(dict(data, **extra))


def test_binary_adapter(tmp_path):
    exe = tmp_path / "fixture.py"
    exe.write_text("""import os,sys,struct
a=sys.argv
def get(flag):
    return a[a.index(flag)+1]
ids=[i%2 for i in range(int(get('--max-new')))]
assert get('--suffix-draft')=='0'
if '--spec-oracle' in a:
    assert os.environ['STRATA_SPEC_T_CYCLE']==get('--spec')
    assert len(open(get('--spec-oracle')).read().split(','))>int(get('--max-new'))
else:
    assert 'STRATA_SPEC_T_CYCLE' not in os.environ
if '--stop-eos' in a: ids=ids[:2]
open(os.environ['STRATA_GATE_ROWS'],'wb').write(struct.pack('<ff',1,2)*len(ids))
print('prompt  :',open(get('--tokens-file')).read().replace(',',' '))
print('output  :',*ids)
if '--spec-corrupt' in a:
    print('accepted per round 0:3 1:0')
    print('drafts accepted 0 of 3')
else:
    print('accepted per round 0:1 1:2')
    print('drafts accepted 2 of 2')
""")
    cfg = {
        "command": [sys.executable, str(exe)],
        "prompt": [1, 0],
        "limit": 5,
        "width": 2,
        "vocab": 2,
        "mode": "strict",
        "draft_args": ["--mtp", "test"],
    }
    assert pg.suite(cfg, tmp_path)["passed"]
    oracle = tmp_path / "ref"
    np.array([[1, 2]], dtype="<f4").tofile(oracle)
    cfg.update(
        teacher_ids=[0, 1],
        reference_ids=[0, 1],
        reference_f32=str(oracle),
        reference_sha256=hashlib.sha256(oracle.read_bytes()).hexdigest(),
    )
    assert gate.kl(cfg, tmp_path)["passed"]
    cfg.update(reference_ids=[1, 0])
    with pytest.raises(ValueError):
        gate.kl(cfg, tmp_path)


def test_fail_closed():
    result = gate.evaluate([("bad", lambda: 1 / 0), ("ok", lambda: None)])
    assert not result["passed"] and result["checks"]["ok"]["passed"]
    assert not gate.evaluate([("kl", lambda: {"passed": False})])["passed"]


def test_matrix(tmp_path):
    root = Path(__file__).resolve().parents[2] / "configs/ampere-profiles"
    cmd = [sys.executable, root / "validate_profiles.py"]
    assert b"48 valid" in subprocess.check_output(cmd)
    wrong = json.loads(next(root.glob("*.profiles.json")).read_text())[0]
    for feature in ("tools", "thinking", "vision", "prompt_cache"):
        assert feature in wrong["required_features"]
    wrong["cache"] = "adaptive"
    path = tmp_path / "wrong.json"
    path.write_text(json.dumps(wrong))
    assert subprocess.run(cmd + [path], capture_output=True, check=False).returncode != 0


@pytest.mark.parametrize("valid", [True, False])
def test_managed_server(tmp_path, monkeypatch, valid):
    class Child:
        pid = 42
        closed = False

        def __init__(self, args, cwd):
            assert args[args.index("--host") + 1] == "127.0.0.1"
            assert "--slot-save-path" in args
            Path(args[args.index("--ready-file") + 1]).write_text(
                json.dumps(
                    {
                        "pid": 42 if valid else 43,
                        "model_id": "probe",
                        "api_state": "ready",
                        "api_url": "http://localhost",
                    }
                )
            )

        def poll(self):
            return None

        def terminate(self):
            Child.closed = True

        def wait(self, timeout):
            assert Child.closed

    monkeypatch.setattr(gate.subprocess, "Popen", Child)
    cfg = {"model": "probe", "solo_config": "fake"}

    def launch():
        with gate.serving(cfg, "solo", tmp_path) as client:
            assert client.model == "probe"

    if valid:
        launch()
    else:
        with pytest.raises(ValueError):
            launch()
    assert Child.closed


def test_profile_binding(tmp_path):
    template = Path(__file__).with_name("release.example.json")
    cfg = json.loads(template.read_text())
    cfg["command"][0] = str(tmp_path / "strata")
    assert gate.select_profile(cfg)["cache"] == "frozen"
    cfg.update(cards=4, mode="fast-adaptive")
    assert gate.select_profile(cfg)["logical_devices"] == [0, 1, 2, 3]
    for change in ({"cards": 5}, {"cards": True}, {"model": "mistral5-nano-95b"}, {"mode": "fast"}):
        with pytest.raises(ValueError):
            gate.select_profile(dict(cfg, **change))


@pytest.mark.parametrize("fail", [True, False])
def test_release_command(tmp_path, monkeypatch, fail):
    cfg = json.loads(Path(__file__).with_name("release.example.json").read_text())
    cfg["command"][0] = str(tmp_path / "strata")
    cfg["passport"] = {"model": cfg["model"], "sha": "f" * 40}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    output = tmp_path / "check.json"
    monkeypatch.setattr(sys, "argv", ["ampere-gate", str(config), "--output", str(output)])
    monkeypatch.setattr(gate, "passport", lambda given: given)
    monkeypatch.setattr(gate.subprocess, "check_output", lambda *a, **k: cfg["passport"]["sha"])
    monkeypatch.setattr(gate, "contract", lambda data, work: [("test", lambda: {"passed": not fail})])
    assert gate.main() == int(fail)
    report = json.loads(output.read_text())
    assert report["passed"] != fail
    assert report["profile"]["cards"] == 1
    assert report["passport"] == cfg["passport"]
    assert report["config_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()


def test_release_requires_active_trace(tmp_path, monkeypatch):
    exe = tmp_path / "strata"
    exe.write_bytes(b"build")
    summary = {
        "passed": True,
        "strict_passed": False,
        "objects": 1,
        "products": {str(exe): 1},
        "entries": [
            {
                "sm": "sm_86",
                "entry_function": "k",
                "products": ["strata"],
                "spill_stores_bytes": 0,
                "spill_loads_bytes": 0,
            }
        ],
    }
    (tmp_path / "spills.json").write_text(json.dumps(summary))
    monkeypatch.setattr(gate.subprocess, "run", lambda *a, **k: None)
    trace = tmp_path / "trace.json"
    cfg = {
        "build_dir": str(tmp_path),
        "command": [str(exe)],
        "model": "probe",
        "cards": 1,
        "mode": "strict",
        "active_trace": str(trace),
    }
    with pytest.raises(FileNotFoundError):
        gate.spill_check(cfg)
    events = {
        "profile": "probe",
        "mode": "strict",
        "cards": 1,
        "binary_sha256": {"strata": hashlib.sha256(exe.read_bytes()).hexdigest()},
        "entries": [{"binary": "strata", "entry_function": "k", "sm": "sm_86"}],
    }
    trace.write_text(json.dumps(events))
    assert gate.spill_check(cfg)["active_entries"] == 1
    with pytest.raises(ValueError):
        gate.spill_check(dict(cfg, cards=2))
