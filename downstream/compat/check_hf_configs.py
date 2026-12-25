"""Compare legacy and branded Terminal plans without starting a binary."""

import argparse
import json
import os
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "terminal"))
from serve import server
from strata_cli import cli
from strata_control import drafting, user_args


def verify_flags(requested, planned):
    for group in user_args.groups(requested):
        flag = user_args.flag_of(group)
        if not flag:
            raise ValueError("expected flag and value groups")
        if planned.count(flag) != 1:
            raise ValueError(f"missing or repeated option: {flag}")
        i = planned.index(flag)
        if planned[i : i + len(group)] != group:
            raise ValueError(f"value changed: {flag}")
        if flag == "--vision-mode" and group[1:] not in (["cpu"], ["gpu"], ["auto"]):
            raise ValueError("invalid --vision-mode")
        if flag == "--prompt-cache" and (len(group) != 2 or not group[1].isdigit()):
            raise ValueError("invalid --prompt-cache")


def check(path, parent=None):
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    requested = cfg["args"]
    if (
        not isinstance(requested, list)
        or not requested
        or not all(isinstance(x, str) for x in requested)
    ):
        raise ValueError("args must be a nonempty list of strings")
    if not isinstance(cfg.get("env", {}), dict):
        raise TypeError("env must be an object")
    parent = parent or {}
    with tempfile.TemporaryDirectory() as work, ExitStack() as stack:
        # No in-place migration of the input. Use only trusted local run configs.
        source = Path(work) / "run.json"
        source.write_text(json.dumps(cfg))
        stack.enter_context(
            patch.dict(
                os.environ,
                {**parent, "CUDA_VISIBLE_DEVICES": "", "HOME": work},
                clear=True,
            )
        )
        stack.enter_context(
            patch(
                "subprocess.Popen",
                side_effect=AssertionError("process launch during plan"),
            )
        )
        stack.enter_context(
            patch.object(
                drafting, "hardware_of_config", return_value=("cuda", ["sm_86"])
            )
        )
        stack.enter_context(
            patch.object(server, "drafting_vram_mib", return_value=None)
        )
        stack.enter_context(
            patch.object(server.qwen4_kind, "_card_mib", return_value=None)
        )
        stack.enter_context(
            patch.object(
                cli, "_move_saved_q4lite", side_effect=lambda path, cfg, notes: cfg
            )
        )
        plans = []
        for name in ("strata", "shuntmod"):
            args = cli.parser().parse_args(
                ["serve", "--engine", name, "--config", str(source)]
            )
            plan, server_args = cli._launch_plan(args.config, args)
            if (
                server_args[:2] != ["--engine", "strata"]
                or plan["engine_exe"] != cfg["exe"]
            ):
                raise ValueError("wrong engine selection")
            plans.append((plan["engine_argv"], server_args))
        if plans[0] != plans[1]:
            raise ValueError("legacy and branded plans differ")
        verify_flags(requested, plans[1][0])
        with patch.object(server.lifeline, "popen") as launch:
            server.popen("plan", [cfg["exe"], *plans[1][0]], env=server.child_env(cfg))
            child = launch.call_args.kwargs["env"]
        expected = {}
        for env in [cfg.get("env", {}), parent]:
            for prefix in ("STRATA_", "SHUNTMOD_"):
                expected.update(
                    {
                        k[len(prefix) :]: str(v)
                        for k, v in env.items()
                        if k.startswith(prefix)
                    }
                )
        for key, value in expected.items():
            if any(
                child.get(prefix + key) != value for prefix in ("SHUNTMOD_", "STRATA_")
            ):
                raise ValueError("environment alias mismatch: " + key)
        return len(requested), len(expected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("configs", nargs="*", type=Path)
    paths = p.parse_args().configs or sorted((HERE / "fixtures").glob("*.json"))
    if not paths:
        p.error("no run configs")
    for path in paths:
        tokens, keys = check(path)
        print(f"PASS {path.name}: {tokens} argv tokens, {keys} environment aliases")


if __name__ == "__main__":
    main()
