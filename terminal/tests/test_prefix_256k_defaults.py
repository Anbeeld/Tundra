"""Regression tests for default-ON prefix caching and 256K target context across all 7 Tundra families."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
TERMINAL = REPO / "terminal"
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

import modular_flags as mf
from serve import modular_env
from strata_cli import cli

try:
    from serve import server as _server_mod  # noqa: F401
    HAVE_SERVER = True
except ModuleNotFoundError:
    HAVE_SERVER = False


def _asked(*words: str) -> dict:
    env: dict[str, str] = {}
    mf.apply(["serve", "--config", "run.json", *words], env, check_files=False, cwd=REPO)
    return env


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class PrefixCacheAnd256kDefaultsTest(unittest.TestCase):
    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_cache_prompt_protocol_keys(self):
        keys = _server_mod.StrataEngine.sampling_keys
        with mock.patch.object(_server_mod.StrataEngine, "prefix_cache_off", False):
            for family in ({}, {"hy4": True}, {"inkling": True}, {"nemochonk": True}, {"muse": True}):
                self.assertNotIn("cache_prompt", keys({}, **family))
                for off in (False, 0):
                    self.assertEqual(keys({"cache_prompt": off}, **family).count("cache_prompt=0"), 1)
            for family in ({"split": True}, {"ling32": True}):
                self.assertNotIn("cache_prompt", keys({"cache_prompt": False}, **family))

    def test_all_modular_families_default_prompt_cache_on_and_support_opt_out(self):
        cfg, _ = mf.parse([], {})
        self.assertTrue(cfg.prompt_cache)
        off, _ = mf.parse(["--no-prompt-cache"], {})
        self.assertFalse(off.prompt_cache)
        for args in (["--prompt-cache", "0"], ["--prompt-cache=0"]):
            disabled, rest = mf.parse(args, {})
            self.assertFalse(disabled.prompt_cache)
            self.assertEqual(rest, [])
        for family in (*mf.FAMILIES, "hy4"):
            support = mf.FAMILY_SUPPORT[family]
            self.assertTrue(support.prompt_cache_switch, f"{family} must support --no-prompt-cache")
            self.assertEqual(mf.family_errors(family, cfg), [], family)
            self.assertEqual(mf.family_errors(family, off), [], family)

    def test_modular_env_passes_prompt_cache_opt_out_for_all_families(self):
        off = _asked("--no-prompt-cache")

        qwen4 = {"exe": "/b/tundra", "arch": "qwen4exp", "args": ["--native", "/m/q4.gguf", "--max-context", "262144"]}
        q4_out = modular_env.apply(qwen4, off)
        self.assertEqual(q4_out["args"][-2:], ["--prompt-cache", "0"])

        hy41 = {"exe": "/b/tundra", "arch": "hy4-flash", "args": ["--native", "/m/hy4.gguf", "--hy41-direct", "--context", "262144"]}
        hy_out = modular_env.apply(hy41, off)
        self.assertEqual(hy_out[modular_env.MARK]["env"], {"STRATA_HY4_FLASH_NO_REUSE": "1"})

        glimmer_sm86 = {
            "exe": "/b/tundra-glimmer-sm86",
            "arch": "muse-glimmer",
            "args": ["--model-dir", "/m", "--gguf", "/m/g.gguf", "--draft-gguf", "/m/d.gguf", "--capacity", "262144", "--kv-type", "auto"],
        }
        gl_out = modular_env.apply(glimmer_sm86, off)
        self.assertIn("--no-prompt-cache", gl_out["args"])
        base = modular_env.apply(glimmer_sm86, _asked("--specdec", "off"))
        self.assertIn("--no-draft", base["args"])
        self.assertNotIn("--draft-gguf", base["args"])

        nano = {"exe": "/b/tundra-nemochonk-sm86", "arch": "nemochonk", "args": ["--model", "/m/nano", "--ctx", "262144"]}
        self.assertIn("--no-prompt-cache", modular_env.apply(nano, off)["args"])

        inkling = {"exe": "/b/tundra-inkling", "arch": "inkling2_loop", "args": ["--native", "/m/ink.gguf", "--max-context", "262144"]}
        self.assertIn("--no-prompt-cache", modular_env.apply(inkling, off)["args"])

        dsv41 = {"exe": "/b/tundra-dsv41", "arch": "deepseek41", "args": ["--model", "/m/ds4.gguf", "--max-context", "262144"]}
        ds_out = modular_env.apply(dsv41, off)
        self.assertEqual(ds_out[modular_env.MARK]["env"], {"STRATA_DS4_REUSE": "0"})

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_glimmer_sm86_cli_allows_prompt_cache_opt_out_and_kv_auto(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exe = root / "tundra-glimmer-sm86"
            exe.write_text("#!/bin/sh\n", encoding="utf-8")
            exe.chmod(0o755)
            tok = root / "packed-int4"
            tok.mkdir()
            (tok / "tokenizer.json").write_text("{}", encoding="utf-8")
            cfg_path = root / "glimmer.json"
            cfg_path.write_text(json.dumps({
                "exe": str(exe),
                "arch": "muse-glimmer",
                "tokenizer": str(tok),
                "model_name": "glimmer",
                "port": 8080,
                "args": [
                    "--model-dir", str(root),
                    "--gguf", str(root / "target.gguf"),
                    "--draft-gguf", str(root / "draft.gguf"),
                    "--capacity", "262144",
                    "--kv-type", "auto",
                ],
            }), encoding="utf-8")
            env = {
                "STRATA_PROFILE_DIR": str(root / "profiles"),
                "STRATA_RUNTIME_DIR": str(root / "runtime"),
                "STRATA_API_KEY": "",
                **_asked("--no-prompt-cache"),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                args = cli.parser().parse_args(["serve", "--config", str(cfg_path), "--plan"])
                plan, server_args = cli._launch_plan(str(cfg_path), args)
            self.assertIn("--no-prompt-cache", server_args)
            self.assertIn("--kv-type", server_args)
            self.assertEqual(server_args[server_args.index("--capacity") + 1], "262144")
            self.assertEqual(plan["server_argv"], server_args)

    def test_glimmer_serve_defaults_256k_and_prefix_cache_on(self):
        sm86_dir = str(REPO / "engine/src/glimmer/sm86")
        if sm86_dir not in sys.path:
            sys.path.insert(0, sm86_dir)
        mod = _load_module("tundra_glimmer_serve_test", REPO / "engine/src/glimmer/sm86/glimmer_serve.py")
        argv = ["glimmer_serve.py", "serve", "--model-dir", "/m", "--runner", "/b/glimmer", "--kv-type", "auto"]
        for extra, disabled in (([], False), (["--no-prompt-cache"], True), (["--prompt-cache", "0"], True)):
            with mock.patch.object(sys, "argv", argv + extra), mock.patch.object(mod, "ChatFormat"), \
                    mock.patch.object(mod.signal, "signal"), mock.patch.object(mod.subprocess, "Popen") as popen, \
                    mock.patch.object(mod, "HTTPServer") as server:
                popen.return_value.stdout.readline.return_value = '{"ready":true,"capacity":65536}'
                mod.main()
                cmd = popen.call_args.args[0]
                self.assertNotIn("--capacity", cmd)  # implicit target allows step-down
                self.assertEqual("--no-prompt-cache" in cmd, disabled)
                self.assertEqual(server.return_value.__enter__.return_value.runner.args.capacity, 65536)

    def test_prepare_py_uses_256k_for_every_family(self):
        prepare = _load_module("tundra_prepare_256k_test", REPO / "configs/prepare.py")
        self.assertEqual(prepare.DEFAULT_CONTEXT, "262144")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build = root / "build"
            build.mkdir()
            for name in ("tundra", "tundra-hy4", "tundra-glimmer", "tundra-glimmer-sm86",
                         "tundra-inkling", "tundra-nemochonk", "tundra-nemochonk-sm86", "tundra-dsv41"):
                (build / name).write_text("", encoding="utf-8")

            models = root / "models"
            # Glimmer SM86
            gdir = models / "glimmer"
            (gdir / "gsq-rco-gguf").mkdir(parents=True)
            (gdir / "packed-int4").mkdir(parents=True)
            (gdir / "gsq-rco-gguf" / "Muse-Glimmer.gguf").write_bytes(b"")
            (gdir / "gsq-rco-gguf" / "dflash-Muse.gguf").write_bytes(b"")

            # Hy4.1
            hdir = models / "hy40"
            hdir.mkdir(parents=True)
            (hdir / "Hy4-00001-of-00002.gguf").write_bytes(b"")
            (hdir / "mmproj-hy4.gguf").write_bytes(b"")
            (hdir / "Hy4.1-flash-DFly2.1-Q8_0.gguf").write_bytes(b"")

            # Inkling
            idir = models / "inkling"
            idir.mkdir(parents=True)
            (idir / "Inkling-2-Mini.gguf").write_bytes(b"")
            (idir / "mmproj-Inkling.gguf").write_bytes(b"")
            (idir / "dspark-Inkling.gguf").write_bytes(b"")

            # Nano SM86 & Nano GGUF
            for nname in ("nano", "nano-gguf"):
                ndir = models / nname
                (ndir / "UD-Q4_K_XL").mkdir(parents=True)
                (ndir / "UD-Q4_K_XL" / "Nano-00001.gguf").write_bytes(b"")
                (ndir / "mtp-nano.gguf").write_bytes(b"")
                (ndir / "mmproj-nano.gguf").write_bytes(b"")

            # DeepSeek V4.1
            ddir = models / "dsv41"
            ddir.mkdir(parents=True)
            (ddir / "DS4-00001.gguf").write_bytes(b"")
            (ddir / "DS4-Engram.gguf").write_bytes(b"")
            (ddir / "mmproj-ds4.gguf").write_bytes(b"")
            (ddir / "dspark-ds4.gguf").write_bytes(b"")

            with mock.patch.object(prepare, "ROOT", root):
                gcfg = prepare.prepare("glimmer", build)
                self.assertNotIn("--capacity", gcfg["args"])
                self.assertEqual(gcfg["args"][gcfg["args"].index("--kv-type") + 1], "auto")

                hcfg = prepare.prepare("hy40", build)
                self.assertEqual(hcfg["args"][hcfg["args"].index("--context") + 1], "262144")

                icfg = prepare.prepare("inkling", build)
                self.assertEqual(icfg["args"][icfg["args"].index("--max-context") + 1], "262144")
                self.assertEqual(icfg["args"][icfg["args"].index("--draft") + 1], "dspark")

                ncfg = prepare.prepare("nano", build)
                self.assertEqual(ncfg["args"][ncfg["args"].index("--ctx") + 1], "262144")
                self.assertIn("--route-packet", ncfg["args"])
                self.assertIn("--split-early-cpu", ncfg["args"])
                self.assertEqual(ncfg["args"][ncfg["args"].index("--cache-budget") + 1], "4")
                self.assertEqual(ncfg["args"][ncfg["args"].index("--vram-reserve-gb") + 1], "1.0" if os.name == "nt" else "0.5")

                ngcfg = prepare.prepare("nano-gguf", build)
                self.assertEqual(ngcfg["args"][ngcfg["args"].index("--ctx") + 1], "262144")
                self.assertEqual(ngcfg["args"][ngcfg["args"].index("--elastic") + 1], "1")
                self.assertEqual(ngcfg["args"][ngcfg["args"].index("--kv") + 1], "q8_0")

                dcfg = prepare.prepare("dsv41", build)
                self.assertEqual(dcfg["args"][dcfg["args"].index("--max-context") + 1], "262144")

    def test_ampere_matrix_profiles_target_256k_with_prompt_cache_required(self):
        rows = json.loads((REPO / "downstream/profiles/ampere-matrix.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 28)
        for row in rows:
            self.assertIn("prompt_cache", row["required_features"], row["id"])
            args = row["run"]["args"]
            if row["id"] == "muse-glimmer-15-30b/1x12":
                self.assertIn("--no-draft", args)
                self.assertNotIn("--max-context", args)
                self.assertEqual(args[args.index("--kv-type") + 1], "auto")
            else:
                self.assertIn("262144", args, row["id"])
            if row["id"] == "mistral5-nano-95b/1x12":
                self.assertEqual(args[args.index("--dense-quant") + 1], "q6all")
                self.assertIn("--split-fast", args)
            self.assertNotIn("4096", args, row["id"])

    def test_cpp_engine_defaults_are_256k_and_prefix_cache_on(self):
        checks = [
            ("engine/src/program/generate.cpp", r"int prompt_cache = 6;"),
            ("engine/src/program/generate.cpp", r"o\.max_context = 262144;"),
            ("engine/src/program/generate.cpp", r"--no-prompt-cache"),
            ("downstream/hy41/include/strata/hy41/serve.hpp", r"bool prompt_cache = true;"),
            ("downstream/hy41/include/strata/hy41/session_plan.hpp", r"return 262144;"),
            ("downstream/hy41/src/hy4flash_gguf/cli_launch.hpp", r'key == "--no-prompt-cache"'),
            ("downstream/hy41/src/hy4flash_gguf/engine.cpp", r"std::min\(g\.max_context, 262144\)"),
            ("engine/src/hy4flash/run/hy4_serve.hip.h", r"int max_ctx = 262144;"),
            ("engine/src/hy4flash/run/hy4_serve.hip.h", r"bool session_reuse = true;"),
            ("engine/src/glimmer/glimmer_main.cpp", r"opts\.max_context = 262144;"),
            ("engine/src/glimmer/sm86/runner/glimmer_runner.cu", r"int devices=1,capacity=262144;"),
            ("engine/src/inkling2/ink_backend.h", r"int max_ctx = 262144;"),
            ("engine/src/inkling2/ink_serve.h", r"bool prompt_cache = true;"),
            ("engine/src/inkling2/ink_serve.h", r'key == "cache_prompt"'),
            ("engine/src/nemochonk/sm86/nc_engine.hpp", r"int max_ctx = 262144;"),
            ("engine/src/nemochonk/sm86/nc_serve_loop.inc", r"bool prompt_cache = true"),
            ("engine/src/nemochonk/nc_engine.hpp", r"int max_ctx = 262144;"),
            ("engine/src/dsv41/ds4_model.hpp", r"int64_t max_context = 262144;"),
            ("engine/src/dsv41/ds4_main.cpp", r'a == "--no-prompt-cache"'),
        ]
        for rel, pattern in checks:
            text = (REPO / rel).read_text(encoding="utf-8")
            self.assertRegex(text, re.compile(pattern), f"{rel} missing {pattern}")


if __name__ == "__main__":
    unittest.main()
