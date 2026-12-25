"""Run the complete release contract. Never treat a skipped gate as success."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np
from jsonschema import Draft7Validator

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "ampere_gate"

from . import feature_gate as features
from . import parity_gate as parity
from .bench_passport import passport
from .kl_gate import measure, require
from .spill_policy import check_trace


def select_profile(cfg):
    root = Path(__file__).resolve().parents[2] / "configs/ampere-profiles"
    schema = json.loads((root / "schema.json").read_text())
    require(cfg["model"] in schema["properties"]["model"]["enum"], "unknown model")
    templates = json.loads((root / (cfg["model"] + ".profiles.json")).read_text())
    rows = [row for row in templates if all(row[k] == cfg[k] for k in ("model", "cards", "mode"))]
    require(len(rows) == 1 and type(cfg["cards"]) is int, "missing or ambiguous profile")
    profile = rows[0]
    Draft7Validator(schema).validate(profile)
    require(Path(cfg["command"][0]).resolve().name == profile["engine_target"], "wrong engine target")
    return profile


def kl(cfg, work):
    ids, vocab = cfg["teacher_ids"], cfg["vocab"]
    oracle = Path(cfg["reference_f32"])
    require(len(ids) >= 2 and oracle.stat().st_size == (len(ids) - 1) * vocab * 4, "reference size")
    require(cfg["reference_ids"] == ids, "unpaired teacher IDs")
    ref = np.memmap(oracle, dtype="<f4", mode="r", shape=(len(ids) - 1, vocab))
    digest = hashlib.sha256(ref).hexdigest()
    require(digest == cfg["reference_sha256"], "reference hash")
    cand = np.memmap(work / "candidate.f32", dtype="<f4", mode="w+", shape=ref.shape)
    for i in range(1, len(ids)):
        (_, row), _ = parity.run(cfg["command"], ids[:i], vocab, 1, 1, work)
        cand[i - 1] = row[0]
    return dict(measure(ref, cand, ids[1:], vocab), reference_sha256=digest)


@contextmanager
def serving(cfg, phase, work):
    """Launch one isolated profile at a time, or use a dedicated existing URL."""
    if phase + "_url" in cfg:
        yield features.Client(cfg[phase + "_url"], cfg["model"])
        return
    terminal = Path(__file__).resolve().parents[2] / "terminal"
    ready = work / (phase + ".ready")
    command = [
        sys.executable,
        "-m",
        "serve.server",
        "--engine",
        "strata",
        "--config",
        str(Path(cfg[phase + "_config"]).resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--ready-file",
        str(ready),
    ]
    if phase == "solo":
        command += ["--slot-save-path", str(work)]
    process = subprocess.Popen(command, cwd=terminal)
    try:
        deadline = time.monotonic() + cfg.get("startup_timeout_s", 900)
        while True:
            require(process.poll() is None, f"{phase} server exited early")
            require(time.monotonic() < deadline, f"{phase} startup timeout")
            try:
                state = json.loads(ready.read_text())
                break
            except (FileNotFoundError, json.JSONDecodeError):
                time.sleep(0.2)
        require(
            state["pid"] == process.pid
            and state["api_state"] == "ready"
            and state["model_id"] == cfg["model"],
            "wrong ready record",
        )
        yield features.Client(state["api_url"], cfg["model"])
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise


def spill_check(cfg):
    build = Path(cfg["build_dir"]).resolve()
    require(build.is_dir(), "missing build directory")
    subprocess.run(["cmake", "--build", str(build), "--target", "SpillGate", "-j", "3"], check=True)
    summary = json.loads((build / "spills.json").read_text())
    require(summary["passed"] and summary["entries"] and summary["products"], "incomplete spill report")
    exe = Path(cfg["command"][0]).resolve()
    require(exe in {Path(p).resolve() for p in summary["products"]}, "candidate outside release")
    trace_bytes = Path(cfg["active_trace"]).read_bytes()
    trace = json.loads(trace_bytes)
    require(
        trace["profile"] == cfg["model"] and trace["mode"] == cfg["mode"] and trace["cards"] == cfg["cards"],
        "wrong active profile",
    )
    launches = check_trace(summary["entries"], trace, summary["products"], required=exe.name)
    return {
        "active_entries": launches,
        "trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
        "strict_spill_free": summary["strict_passed"],
        "objects": summary["objects"],
        "entries": len(summary["entries"]),
        "binary_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
    }


def contract(cfg, work):
    yield "spills", partial(spill_check, cfg)
    yield "kl", partial(kl, cfg, work)
    yield "parity", partial(parity.suite, cfg, work)
    with serving(cfg, "solo", work) as api:
        for anth in (False, True):
            label = "messages" if anth else "openai"
            yield label + "_tools", partial(features.tools_case, api, anth)
            yield label + "_thinking", partial(features.thinking_case, api, anth)
        yield "sessions", partial(features.sessions, api)
    for backend in ("cpu", "gpu"):
        with serving(cfg, backend + "_vision", work) as client:
            yield (
                "vision_" + backend,
                partial(features.vision, client, cfg["images"], backend, cfg["unload_timeout_s"]),
            )
    with serving(cfg, "batch", work) as batch:
        yield "mixed", partial(features.mixed, batch, cfg["projection_probe"])


def evaluate(checks):
    results = {}
    iterator = iter(checks)
    while True:
        try:
            name, check = next(iterator)
        except StopIteration:
            break
        except Exception as exc:  # noqa: BLE001 - report any failed check and keep other evidence
            results["setup"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            break
        try:
            results[name] = dict({"passed": True}, **(check() or {}))
        except Exception as exc:  # noqa: BLE001 - report any failed check and keep other evidence
            results[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    require(results, "empty suite")
    return {"passed": all(r["passed"] is True for r in results.values()), "checks": results}


def main():
    ap = argparse.ArgumentParser(prog="ampere-gate")
    ap.add_argument("config", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    require(cfg["mode"] in ("strict", "fast-adaptive"), "unknown mode")
    profile = select_profile(cfg)
    meta = passport(cfg["passport"])
    require(meta["model"] == cfg["model"], "model mismatch")
    require("--greedy" in cfg["command"], "greedy generation required")
    require(
        meta["sha"]
        == subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
        ).strip(),
        "SHA mismatch",
    )
    require(
        any(x in cfg["draft_args"] for x in ("--mtp", "--draft"))
        and not any(
            x in cfg["draft_args"]
            for x in ("--spec-oracle", "--spec-follow", "--spec-corrupt", "--spec", "--adapt-swaps")
        ),
        "real drafter required",
    )
    require(
        not any(
            x in cfg["command"]
            for x in (
                "--spec-oracle",
                "--spec-follow",
                "--spec-corrupt",
                "--spec",
                "--mtp",
                "--draft",
                "--stop-eos",
                "--eos-ids",
            )
        ),
        "use plain base command",
    )
    if cfg["mode"] == "strict":
        require(
            "--adapt-swaps" in cfg["command"]
            and cfg["command"][cfg["command"].index("--adapt-swaps") + 1] == "0",
            "freeze adaptation",
        )
    else:
        require(
            "--adapt-swaps" in cfg["command"]
            and int(cfg["command"][cfg["command"].index("--adapt-swaps") + 1]) > 0,
            "adaptive mode requires positive swaps",
        )
    require(cfg["command"].count("--adapt-swaps") == 1, "ambiguous adaptation mode")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent.resolve()) as tmp:
        results = evaluate(contract(cfg, Path(tmp)))
    results.update(
        passport=meta,
        profile=profile,
        mode=cfg["mode"],
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
    )
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print("PASS" if results["passed"] else "FAIL", args.output)
    return int(not results["passed"])


if __name__ == "__main__":
    sys.exit(main())
