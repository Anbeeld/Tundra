"""The unified modular flags of `serve` (terminal/modular_flags.py): the grammar, the checks, the environment
handed to the engine, and the same result for every model family. No GPU, no model, no network.

The engine reads the same grammar (engine/tests/modular/core_cli_test.cpp checks that side): a case added here
belongs there too.
"""
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import modular_flags as mf

TERMINAL = Path(__file__).resolve().parents[1]
SERVER_PACKAGES = ("jinja2", "yaml", "regex", "psutil", "requests", "numpy", "PIL")
HAVE_SERVER = all(importlib.util.find_spec(name) is not None for name in SERVER_PACKAGES)
#: The caller's folder in these tests: absolute on every system, and never looked at on disk.
WORK = Path(os.path.abspath(os.sep)) / "work"


def at(name: str) -> str:
    return str(WORK / name)


def parse(words, env=None, **kw):
    kw.setdefault("check_files", False)
    kw.setdefault("cwd", WORK)
    return mf.parse(words, {} if env is None else env, **kw)


def errors_of(words, env=None, **kw):
    try:
        parse(words, env, **kw)
    except mf.ModularFlagError as exc:
        return exc.errors
    return []


class GrammarTests(unittest.TestCase):
    def assertRefused(self, words, part, env=None, **kw):
        errors = errors_of(words, env, **kw)
        self.assertTrue(any(part in line for line in errors), f"{words} {env}: {errors!r} lacks {part!r}")

    def test_nothing_asked_is_the_defaults_with_every_capability_on(self):
        config, rest = parse([])
        self.assertEqual(rest, [])
        self.assertEqual(config, mf.ModularConfig())
        self.assertEqual((config.parallel, config.tp, config.ep, config.offload, config.specdec),
                         ("single", 1, 1, "vram", "auto"))
        self.assertTrue(config.vision and config.prompt_cache and config.tools and config.thinking)
        self.assertEqual(config.to_env(), {})
        self.assertEqual(config.to_argv(), [])

    def test_every_flag_in_both_spellings(self):
        spaced = ["--parallel", "hybrid", "--tp", "2", "--ep", "4", "--offload", "nvme", "--expert-predictor",
                  "net.gguf", "--cvec", "a.gguf:0.75", "--cvec", "b.gguf", "--specdec", "dfly",
                  "--router-plugin", "topk:8", "--looped-adapter", "loop.gguf"]
        equals = ["--looped-adapter=loop.gguf", "--router-plugin=topk:8", "--specdec=DFLY", "--cvec=a.gguf:0.75",
                  "--cvec=b.gguf", "--expert-predictor=net.gguf", "--offload=NVME", "--ep=4", "--tp=2",
                  "--parallel=HYBRID"]
        config, rest = parse(spaced)
        self.assertEqual(rest, [])
        self.assertEqual((config.parallel, config.parallel_explicit, config.tp, config.ep), ("hybrid", True, 2, 4))
        self.assertEqual((config.offload, config.specdec, config.router_plugin), ("nvme", "dfly", "topk:8"))
        self.assertEqual(config.expert_predictor, at("net.gguf"))
        self.assertEqual(config.looped_adapter, at("loop.gguf"))
        self.assertEqual(config.cvec, [mf.ControlVec(at("a.gguf"), 0.75), mf.ControlVec(at("b.gguf"), 1.0)])
        self.assertEqual(parse(equals)[0], config)
        # the last word wins for a setting that holds one value
        last = parse(["--tp", "2", "--tp", "4", "--offload", "ram", "--offload", "vram"])[0]
        self.assertEqual((last.tp, last.offload), (4, "vram"))

    def test_the_mode_follows_the_degrees(self):
        self.assertEqual(mf.derive_parallel(1, 1), "single")
        for words, mode in ((["--tp", "4"], "tp"), (["--ep", "2"], "ep"), (["--tp", "2", "--ep", "2"], "hybrid"),
                            (["--tp", "1", "--ep", "1"], "single")):
            config = parse(words)[0]
            self.assertEqual((config.parallel, config.parallel_explicit), (mode, False), words)
            self.assertNotIn("SHUNTMOD_PARALLEL", config.to_env())     # the engine derives it the same way
        self.assertEqual(parse(["--parallel", "tp", "--tp", "2"])[0].parallel, "tp")
        self.assertEqual(parse(["--parallel", "ep", "--ep", "4"])[0].to_env()["SHUNTMOD_PARALLEL"], "ep")

    def test_a_mode_that_contradicts_the_degrees_is_refused(self):
        self.assertRefused(["--parallel", "tp"], "--parallel tp needs --tp 2 or --tp 4")
        self.assertRefused(["--parallel", "ep"], "--parallel ep needs --ep 2 or --ep 4")
        self.assertRefused(["--parallel", "hybrid", "--tp", "2"], "--parallel hybrid needs both")
        self.assertRefused(["--parallel", "tp", "--tp", "2", "--ep", "2"], "use --parallel hybrid")
        self.assertRefused(["--parallel", "ep", "--tp", "4", "--ep", "2"], "use --parallel hybrid")
        self.assertRefused(["--parallel", "mesh"], "--parallel: tp, ep or hybrid is expected, got 'mesh'")
        self.assertRefused(["--parallel"], "--parallel: a value is expected")
        self.assertRefused(["--parallel", "--plan"], "--parallel: a value is expected")

    def test_a_number_after_parallel_is_still_the_request_count(self):
        config, rest = parse(["--config", "run.json", "--parallel", "8", "--tp", "2", "--port", "8080",
                              "--parallel=16", "--plan"])
        self.assertEqual(rest, ["--config", "run.json", "--parallel", "8", "--port", "8080", "--parallel=16", "--plan"])
        self.assertEqual((config.tp, config.parallel, config.parallel_explicit), (2, "tp", False))
        config, rest = parse(["--parallel", "4", "--parallel", "ep", "--ep", "2"])     # both meanings on one line
        self.assertEqual(rest, ["--parallel", "4"])
        self.assertEqual((config.parallel, config.parallel_explicit), ("ep", True))

    def test_what_is_not_a_modular_flag_is_left_in_order(self):
        words = ["--profile", "x", "--host", "0.0.0.0", "--offline", "--batch-groups", "auto", "--output", "jsonl"]
        self.assertEqual(parse(words)[1], words)
        config, rest = parse(["--tp", "2", "--", "--tp", "9", "--no-vision"])            # after "--" nothing is ours
        self.assertEqual(rest, ["--", "--tp", "9", "--no-vision"])
        self.assertEqual((config.tp, config.vision), (2, True))

    def test_degrees_are_one_two_or_four(self):
        for bad in ("0", "3", "8", "-2", "two", "2.0"):
            self.assertRefused(["--tp", bad], f"--tp: 1, 2 or 4 is expected, got '{bad}'")
            self.assertRefused([f"--ep={bad}"], f"--ep: 1, 2 or 4 is expected, got '{bad}'")
        for good in ("1", "2", "4", "+4"):
            self.assertEqual(parse(["--ep", good])[0].ep, int(good))

    def test_control_vectors(self):
        for text, path, scale in (("vec.gguf", "vec.gguf", 1.0), ("/m/a.b/vec.gguf:2", "/m/a.b/vec.gguf", 2.0),
                                  ("vec.gguf:0", "vec.gguf", 0.0), ("vec.gguf:.5", "vec.gguf", 0.5),
                                  ("vec.gguf:2e-1", "vec.gguf", 0.2), ("vec.gguf:-0", "vec.gguf", 0.0),
                                  ("C:\\vec\\steer.gguf", "C:\\vec\\steer.gguf", 1.0),
                                  ("C:\\vec\\steer.gguf:0.5", "C:\\vec\\steer.gguf", 0.5),
                                  ("C:steer.gguf", "C:steer.gguf", 1.0), ("dir:2/steer.gguf", "dir:2/steer.gguf", 1.0),
                                  ("a:0.5", "a", 0.5)):
            vec = mf.parse_cvec(text)
            self.assertEqual((vec.path, vec.scale), (path, scale), text)
        for text, part in (("vec.gguf:-0.5", "cannot be negative"), ("a:-1", "cannot be negative"),
                           ("vec.gguf:", "must be a number"), ("vec.gguf:big", "must be a number"),
                           ("vec.gguf:nan", "must be a number"), ("vec.gguf:inf", "must be a number"),
                           ("vec.gguf:0x10", "must be a number"), ("vec.gguf:1e99", "finite"),
                           (":0.5", "a file is expected"), ("", "a file is expected"), ("a;b.gguf", "';'")):
            with self.assertRaises(ValueError, msg=text) as caught:
                mf.parse_cvec(text)
            self.assertIn(part, str(caught.exception), text)
        self.assertRefused(["--cvec", "a.gguf:-1"], "--cvec: the scale cannot be negative, got '-1'")
        self.assertRefused(["--cvec"], "--cvec: a value is expected")
        self.assertRefused(["--cvec", "--plan"], "--cvec: a value is expected")
        self.assertEqual(mf.ControlVec("a.gguf", 0.8).spec(), "a.gguf:0.8")

    def test_illegal_values_are_named(self):
        self.assertRefused(["--offload", "disk"], "--offload: vram, ram or nvme is expected, got 'disk'")
        self.assertRefused(["--specdec", "dflash"], "--specdec: auto, dflash2, dfly, dspark, mtp or off is expected")
        self.assertRefused(["--expert-predictor", "net.bin"], "--expert-predictor: a .gguf file is expected")
        self.assertRefused(["--looped-adapter", "loop.safetensors"], "--looped-adapter: a .gguf file is expected")
        self.assertEqual(parse(["--expert-predictor", "NET.GGUF"])[0].expert_predictor, at("NET.GGUF"))
        for flag in ("--tp", "--ep", "--offload", "--specdec", "--expert-predictor", "--cvec", "--router-plugin",
                     "--looped-adapter"):
            for words in ([flag], [flag + "="], [flag, "--plan"]):
                self.assertRefused(words, f"{flag}: a value is expected")
        for bad in (":arg", "name:", "bad name", "-lead", "a/b"):
            self.assertRefused(["--router-plugin", bad], "--router-plugin: name or name:arg is expected")
        for good in ("topk", "topk:8", "my_router.v2:a:b", "r-1"):
            self.assertEqual(parse(["--router-plugin", good])[0].router_plugin, good)

    def test_every_problem_is_reported_at_once(self):
        errors = errors_of(["--tp", "3", "--offload", "disk", "--cvec", "a.gguf:-1", "--parallel", "x"])
        self.assertEqual(len(errors), 4, errors)
        with self.assertRaises(mf.ModularFlagError) as caught:
            parse(["--tp", "3"])
        self.assertEqual(caught.exception.exit_code, 2)
        self.assertIsInstance(caught.exception, ValueError)

    def test_a_named_file_must_be_there_and_paths_become_absolute(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for name in ("net.gguf", "loop.gguf", "steer.gguf", "steer.bin"):
                (root / name).write_bytes(b"x")
            (root / "folder.gguf").mkdir()
            config, _ = mf.parse(["--expert-predictor", "net.gguf", "--looped-adapter", str(root / "loop.gguf"),
                                  "--cvec", "steer.gguf:0.5", "--cvec", "steer.bin"], {}, cwd=root)
            # the engine runs in its own folder: what it gets is absolute
            self.assertEqual(config.expert_predictor, str(root / "net.gguf"))
            self.assertEqual(config.looped_adapter, str(root / "loop.gguf"))
            self.assertEqual(config.cvec, [mf.ControlVec(str(root / "steer.gguf"), 0.5),
                                           mf.ControlVec(str(root / "steer.bin"), 1.0)])
            self.assertEqual(config.to_env()["SHUNTMOD_CVEC"], f"{root / 'steer.gguf'}:0.5;{root / 'steer.bin'}:1.0")
            for words, part in ((["--expert-predictor", "gone.gguf"], "--expert-predictor: file not found"),
                                (["--looped-adapter", "gone.gguf"], "--looped-adapter: file not found"),
                                (["--cvec", "gone.gguf:0.5"], "--cvec: file not found"),
                                (["--expert-predictor", "folder.gguf"], "--expert-predictor: file not found")):
                self.assertRefused(words, part, check_files=True, cwd=root)
            self.assertRefused([], "SHUNTMOD_EXPERT_PREDICTOR: file not found",
                               env={"SHUNTMOD_EXPERT_PREDICTOR": "gone.gguf"}, check_files=True, cwd=root)
            self.assertEqual(mf.parse(["--cvec", "gone.gguf"], {}, check_files=False, cwd=root)[0].cvec[0].path,
                             str(root / "gone.gguf"))

    def test_the_environment_fills_what_the_command_line_does_not_name(self):
        env = {"SHUNTMOD_PARALLEL": "hybrid", "SHUNTMOD_TP": "2", "SHUNTMOD_EP": "4", "SHUNTMOD_OFFLOAD": "ram",
               "SHUNTMOD_EXPERT_PREDICTOR": at("net.gguf"),
               "SHUNTMOD_CVEC": f"{at('a.gguf')}:0.5; b.gguf ;C:\\v\\c.gguf:2",
               "SHUNTMOD_SPECDEC": "mtp", "SHUNTMOD_ROUTER_PLUGIN": "topk:8", "SHUNTMOD_LOOPED_ADAPTER": at("loop.gguf")}
        config, rest = parse(["--plan"], env)
        self.assertEqual(rest, ["--plan"])
        self.assertEqual((config.parallel, config.parallel_explicit, config.tp, config.ep, config.offload),
                         ("hybrid", True, 2, 4, "ram"))
        self.assertEqual((config.expert_predictor, config.specdec, config.router_plugin, config.looped_adapter),
                         (at("net.gguf"), "mtp", "topk:8", at("loop.gguf")))
        self.assertEqual([vec.scale for vec in config.cvec], [0.5, 1.0, 2.0])
        self.assertEqual([vec.path for vec in config.cvec[:2]], [at("a.gguf"), at("b.gguf")])

    def test_a_flag_wins_over_shuntmod_which_wins_over_strata(self):
        self.assertEqual(parse([], {"STRATA_TP": "4"})[0].tp, 4)
        self.assertEqual(parse([], {"STRATA_EP": "2"})[0].parallel, "ep")
        self.assertEqual(parse([], {"STRATA_TP": "4", "SHUNTMOD_TP": "2"})[0].tp, 2)
        self.assertEqual(parse(["--tp", "1"], {"STRATA_TP": "4", "SHUNTMOD_TP": "2"})[0].tp, 1)
        self.assertEqual(parse([], {"STRATA_OFFLOAD": "nvme"})[0].offload, "nvme")
        self.assertEqual(parse(["--offload", "ram"], {"SHUNTMOD_OFFLOAD": "nvme"})[0].offload, "ram")
        self.assertEqual(parse(["--specdec", "off"], {"SHUNTMOD_SPECDEC": "mtp"})[0].specdec, "off")
        self.assertEqual([vec.path for vec in parse(["--cvec", "cli.gguf"], {"SHUNTMOD_CVEC": "env.gguf"})[0].cvec],
                         [at("cli.gguf")])
        self.assertEqual(parse(["--parallel", "tp", "--tp", "2"], {"SHUNTMOD_PARALLEL": "ep"})[0].parallel, "tp")
        self.assertEqual(parse([], {"SHUNTMOD_TP": "", "STRATA_TP": "2"})[0].tp, 2)      # empty is not set

    def test_a_wrong_variable_is_named(self):
        for env, part in (({"SHUNTMOD_TP": "3"}, "SHUNTMOD_TP: 1, 2 or 4 is expected"),
                          ({"STRATA_EP": "8"}, "STRATA_EP: 1, 2 or 4 is expected"),
                          ({"SHUNTMOD_PARALLEL": "4"}, "SHUNTMOD_PARALLEL: tp, ep or hybrid is expected"),
                          ({"SHUNTMOD_OFFLOAD": "disk"}, "SHUNTMOD_OFFLOAD"),
                          ({"SHUNTMOD_SPECDEC": "fast"}, "SHUNTMOD_SPECDEC"),
                          ({"SHUNTMOD_CVEC": "a.gguf:-2"}, "SHUNTMOD_CVEC: the scale cannot be negative"),
                          ({"SHUNTMOD_DISABLE": "vision,audio"},
                           "SHUNTMOD_DISABLE: vision, prompt-cache, tools or thinking is expected, got 'audio'")):
            self.assertRefused([], part, env=env)

    def test_capabilities_are_on_until_switched_off(self):
        config, rest = parse(["--no-vision", "--no-prompt-cache", "--no-tools", "--no-thinking", "--plan"])
        self.assertEqual(rest, ["--plan"])
        self.assertEqual((config.vision, config.prompt_cache, config.tools, config.thinking), (False,) * 4)
        self.assertEqual(config.to_env(legacy=False), {"SHUNTMOD_DISABLE": "vision,prompt-cache,tools,thinking"})
        one = parse(["--no-tools"])[0]
        self.assertEqual((one.vision, one.prompt_cache, one.tools, one.thinking), (True, True, False, True))
        env = parse([], {"SHUNTMOD_DISABLE": "vision, Prompt-Cache,tools ,thinking,"})[0]
        self.assertEqual((env.vision, env.prompt_cache, env.tools, env.thinking), (False,) * 4)
        self.assertFalse(parse([], {"STRATA_DISABLE": "prompt_cache"})[0].prompt_cache)
        both = parse(["--no-vision"], {"SHUNTMOD_DISABLE": "tools"})[0]                # they add up
        self.assertEqual((both.vision, both.tools, both.thinking), (False, False, True))
        # a name that meant something else before is not ours: it changes nothing and breaks nothing
        untouched = parse([], {"STRATA_TOOLS": "/opt/tools", "STRATA_VISION": "0"})[0]
        self.assertTrue(untouched.tools and untouched.vision)

    def test_flags_and_variables_read_back_to_the_same_config(self):
        config = parse(["--parallel", "hybrid", "--tp", "4", "--ep", "2", "--offload", "ram", "--expert-predictor",
                        "net.gguf", "--cvec", "a.gguf:0.8", "--cvec", "b.gguf", "--specdec", "dspark",
                        "--router-plugin", "topk:8", "--looped-adapter", "loop.gguf", "--no-vision",
                        "--no-thinking"])[0]
        self.assertEqual(parse(config.to_argv())[0], config)
        self.assertEqual(parse([], config.to_env(legacy=False))[0], config)
        legacy_only = {key: value for key, value in config.to_env().items() if key.startswith("STRATA_")}
        self.assertEqual(len(legacy_only), len(config.to_env(legacy=False)))
        self.assertEqual(parse([], legacy_only)[0], config)


class ApplyTests(unittest.TestCase):
    def test_only_serve_takes_the_flags(self):
        for words in (["launch", "--tp", "3"], ["status", "--cvec", "x"], ["runtime", "start", "--profile", "p", "--tp", "2"],
                      ["--version"], [], ["bench", "run", "--parallel", "tp"]):
            env = {"SHUNTMOD_TP": "9"}                     # not looked at either: the command is not serve
            self.assertEqual(mf.apply(words, env), words)
            self.assertEqual(env, {"SHUNTMOD_TP": "9"})

    def test_serve_hands_the_settings_to_the_engine_under_both_names(self):
        env = {"PATH": "/bin"}
        rest = mf.apply(["serve", "--config", "run.json", "--tp", "2", "--parallel", "8", "--offload", "ram",
                         "--cvec", "a.gguf:0.5", "--no-vision", "--port", "8080"], env, check_files=False, cwd=WORK)
        self.assertEqual(rest, ["serve", "--config", "run.json", "--parallel", "8", "--port", "8080"])
        self.assertEqual(env, {"PATH": "/bin", "SHUNTMOD_TP": "2", "STRATA_TP": "2", "SHUNTMOD_OFFLOAD": "ram",
                               "STRATA_OFFLOAD": "ram", "SHUNTMOD_CVEC": at("a.gguf") + ":0.5",
                               "STRATA_CVEC": at("a.gguf") + ":0.5", "SHUNTMOD_DISABLE": "vision",
                               "STRATA_DISABLE": "vision"})

    def test_a_flag_at_its_default_beats_a_variable(self):
        env = {"SHUNTMOD_TP": "4", "STRATA_TP": "4", "STRATA_OFFLOAD": "nvme", "SHUNTMOD_SPECDEC": "mtp", "KEEP": "1"}
        mf.apply(["serve", "--config", "x", "--tp", "1", "--offload", "vram"], env, check_files=False)
        self.assertEqual(env, {"KEEP": "1", "SHUNTMOD_SPECDEC": "mtp", "STRATA_SPECDEC": "mtp"})

    def test_variables_alone_are_checked_and_normalised(self):
        env = {"STRATA_TP": "2", "SHUNTMOD_CVEC": "rel.gguf"}
        self.assertEqual(mf.apply(["serve", "--config", "x"], env, check_files=False, cwd=WORK),
                         ["serve", "--config", "x"])
        self.assertEqual(env, {"SHUNTMOD_TP": "2", "STRATA_TP": "2", "SHUNTMOD_CVEC": at("rel.gguf") + ":1.0",
                               "STRATA_CVEC": at("rel.gguf") + ":1.0"})

    def test_a_refused_line_changes_nothing(self):
        env = {"SHUNTMOD_TP": "4"}
        with self.assertRaises(mf.ModularFlagError):
            mf.apply(["serve", "--config", "x", "--ep", "3"], env, check_files=False)
        self.assertEqual(env, {"SHUNTMOD_TP": "4"})

    def test_the_command_word_is_the_first_that_is_not_an_option(self):
        self.assertEqual(mf.command_index(["serve", "--tp", "2"]), 0)
        self.assertEqual(mf.command_index(["--version"]), None)
        self.assertEqual(mf.command_index([]), None)


def family_configs(root: Path) -> dict:
    """A run config for each of the six families, as the Terminal's own kinds recognise them."""
    from serve import dsv41_kind, glimmer_kind, hy4_kind, inkling_kind, nemochonk_kind, qwen4_kind
    kinds = {"hy41": (hy4_kind.ARCH, "strata-hy4", hy4_kind.is_hy4),
             "qwen4": (qwen4_kind.ARCH, "strata-q4-lite", qwen4_kind.is_qwen4),
             "glimmer": (glimmer_kind.ARCH, "strata-glimmer", glimmer_kind.is_glimmer),
             "nano": (nemochonk_kind.ARCH, "strata-nemochonk", nemochonk_kind.is_nemochonk),
             "inkling": (inkling_kind.ARCH, "strata-inkling", inkling_kind.is_inkling),
             "dsv41": (dsv41_kind.ARCH, "strata-dsv41", dsv41_kind.is_dsv41)}
    configs = {}
    for family, (arch, exe, is_family) in kinds.items():
        cfg = {"exe": str(root / exe), "arch": arch, "args": ["--model", str(root / f"{family}.gguf")],
               "cwd": str(root), "model_name": family}
        assert is_family(cfg), family
        assert [name for name, (_, _, other) in kinds.items() if other(cfg)] == [family], family
        path = root / f"{family}.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        configs[family] = path
    return configs


class FamilyTests(unittest.TestCase):
    """The flags are the same for every family: one line, one result, whichever config it starts."""

    FLAGS = ["--parallel", "hybrid", "--tp", "2", "--ep", "2", "--offload", "nvme", "--expert-predictor", "net.gguf",
             "--cvec", "a.gguf:0.5", "--cvec", "b.gguf", "--specdec", "dspark", "--router-plugin", "topk:8",
             "--looped-adapter", "loop.gguf"]

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        for name in ("net.gguf", "a.gguf", "b.gguf", "loop.gguf"):
            (self.root / name).write_bytes(b"x")
        self.configs = family_configs(self.root)

    def test_the_six_families_are_the_engines(self):
        self.assertEqual(tuple(self.configs), mf.FAMILIES)

    def test_one_line_gives_one_result_for_every_family(self):
        results = {}
        for family, path in self.configs.items():
            env = {}
            rest = mf.apply(["serve", "--config", str(path), *self.FLAGS, "--parallel", "4"], env, cwd=self.root)
            self.assertEqual(rest, ["serve", "--config", str(path), "--parallel", "4"], family)
            results[family] = env
        first = results["hy41"]
        self.assertEqual(first["SHUNTMOD_PARALLEL"], "hybrid")
        self.assertEqual((first["SHUNTMOD_TP"], first["SHUNTMOD_EP"], first["SHUNTMOD_OFFLOAD"]), ("2", "2", "nvme"))
        self.assertEqual(first["SHUNTMOD_EXPERT_PREDICTOR"], str(self.root / "net.gguf"))
        self.assertEqual(first["SHUNTMOD_CVEC"], f"{self.root / 'a.gguf'}:0.5;{self.root / 'b.gguf'}:1.0")
        self.assertEqual((first["SHUNTMOD_SPECDEC"], first["SHUNTMOD_ROUTER_PLUGIN"]), ("dspark", "topk:8"))
        self.assertEqual(first["SHUNTMOD_LOOPED_ADAPTER"], str(self.root / "loop.gguf"))
        self.assertEqual({key[len("STRATA_"):]: value for key, value in first.items() if key.startswith("STRATA_")},
                         {key[len("SHUNTMOD_"):]: value for key, value in first.items() if key.startswith("SHUNTMOD_")})
        for family, env in results.items():
            self.assertEqual(env, first, family)

    def test_capabilities_stay_on_for_every_family_until_switched_off(self):
        for family, path in self.configs.items():
            env = {}
            mf.apply(["serve", "--config", str(path)], env, cwd=self.root)
            self.assertEqual(env, {}, family)                          # nothing is switched off by default
            mf.apply(["serve", "--config", str(path), "--no-vision", "--no-prompt-cache"], env, cwd=self.root)
            self.assertEqual(env, {"SHUNTMOD_DISABLE": "vision,prompt-cache", "STRATA_DISABLE": "vision,prompt-cache"},
                             family)

    def test_a_wrong_line_is_refused_the_same_way_for_every_family(self):
        for family, path in self.configs.items():
            with self.assertRaises(mf.ModularFlagError, msg=family) as caught:
                mf.apply(["serve", "--config", str(path), "--tp", "3", "--cvec", "a.gguf:-1",
                          "--expert-predictor", "gone.gguf"], {}, cwd=self.root)
            self.assertEqual(len(caught.exception.errors), 3, family)


class CliTests(unittest.TestCase):
    """Through the real command line: `strata_cli.cli.main`, the way bin/shuntmod starts it."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.env = mock.patch.dict(os.environ, {"STRATA_PROFILE_DIR": str(self.root / "profiles"),
                                                "STRATA_RUNTIME_DIR": str(self.root / "runtime"),
                                                "STRATA_API_KEY": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        for name in mf.ENV_NAMES:
            for prefix in (mf.ENV_PREFIX, mf.LEGACY_ENV_PREFIX):
                os.environ.pop(prefix + name, None)
        engine = self.root / "engine"
        engine.write_text("engine placeholder", encoding="utf-8")
        engine.chmod(0o700)
        tokenizer = self.root / "tokenizer"
        tokenizer.mkdir()
        for name in ("vocab.json", "merges.txt", "token_type.json"):
            (tokenizer / name).write_text("{}", encoding="utf-8")
        (self.root / "pack").mkdir()
        (self.root / "model.gguf").write_bytes(b"model placeholder")
        for name in ("net.gguf", "steer.gguf"):
            (self.root / name).write_bytes(b"x")
        self.config = self.root / "run.json"
        self.config.write_text(json.dumps({
            "exe": str(engine), "args": ["--pack", str(self.root / "pack"), "--native", str(self.root / "model.gguf")],
            "cwd": str(self.root), "tokenizer": str(tokenizer), "model_name": "test-model", "port": 8095}),
            encoding="utf-8")

    def run_cli(self, *words):
        from strata_cli.cli import main
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(words))
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_serve_help_lists_the_flags(self):
        code, out, _ = self.run_cli("serve", "--help")
        self.assertEqual(code, 0)
        for flag in ("--parallel tp|ep|hybrid", "--tp 1|2|4", "--ep 1|2|4", "--offload vram|ram|nvme",
                     "--expert-predictor FILE.gguf", "--cvec FILE.gguf[:SCALE]",
                     "--specdec auto|dflash2|dfly|dspark|mtp|off", "--router-plugin NAME[:ARG]",
                     "--looped-adapter FILE.gguf", "--no-vision --no-prompt-cache --no-tools --no-thinking"):
            self.assertIn(flag, out)
        self.assertIn("requested concurrent engine slots", out)            # the request count is still there

    def test_a_wrong_flag_stops_before_anything_starts(self):
        with mock.patch("strata_cli.cli._serve", side_effect=AssertionError("serve ran")):
            code, out, err = self.run_cli("serve", "--profile", str(self.config), "--tp", "3", "--cvec", "x.gguf:-1")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("--tp: 1, 2 or 4 is expected, got '3'", err)
        self.assertIn("--cvec: the scale cannot be negative", err)
        self.assertNotIn("SHUNTMOD_TP", os.environ)

    def test_other_commands_do_not_take_the_flags(self):
        code, _, err = self.run_cli("status", "--tp", "2")
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments: --tp 2", err)

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_serve_plan_takes_the_flags_and_leaves_the_engine_line_alone(self):
        plain = ("serve", "--profile", str(self.config), "--plan", "--output", "json", "--parallel", "8")
        home = os.getcwd()
        with mock.patch("serve.server.main", side_effect=AssertionError("server started")):
            code, out, err = self.run_cli(*plain)
            self.assertEqual(code, 0, err)
            before = json.loads(out)["plan"]
            try:
                os.chdir(self.root)                                        # relative paths are the caller's
                code, out, err = self.run_cli(
                    *plain, "--parallel", "tp", "--tp", "2", "--offload", "ram", "--expert-predictor", "net.gguf",
                    "--cvec", "steer.gguf:0.5", "--specdec", "dfly", "--router-plugin", "topk:8", "--no-thinking")
            finally:
                os.chdir(home)
        self.assertEqual(code, 0, err)
        plan = json.loads(out)["plan"]
        self.assertEqual(plan["effective"]["parallel"], 8)                 # --parallel 8 is the request count, as before
        self.assertEqual(plan["origin"]["parallel"], "command")
        # no modular flag reaches the server's or the engine's own line: they go through the environment
        self.assertEqual(plan["engine_argv"], before["engine_argv"])
        self.assertEqual(plan["server_argv"], before["server_argv"])
        for word in ("--tp", "--offload", "--cvec", "--specdec", "--router-plugin", "--no-thinking"):
            self.assertNotIn(word, plan["server_argv"])
            self.assertNotIn(word, plan["engine_argv"])
        expect = {"PARALLEL": "tp", "TP": "2", "OFFLOAD": "ram", "EXPERT_PREDICTOR": str(self.root / "net.gguf"),
                  "CVEC": f"{self.root / 'steer.gguf'}:0.5", "SPECDEC": "dfly", "ROUTER_PLUGIN": "topk:8",
                  "DISABLE": "thinking"}
        for name in mf.ENV_NAMES:
            for prefix in (mf.ENV_PREFIX, mf.LEGACY_ENV_PREFIX):
                self.assertEqual(os.environ.get(prefix + name), expect.get(name), prefix + name)

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_the_engine_child_gets_the_settings_under_both_names(self):
        from serve import server
        self.run_cli("serve", "--profile", str(self.config), "--plan", "--tp", "4", "--no-vision")
        seen = {}

        def fake_popen(args, role, **kw):
            seen.update(kw["env"])
            raise OSError("not started in a test")

        with mock.patch.object(server.lifeline, "popen", fake_popen):
            with self.assertRaises(OSError):
                server.popen("the engine", ["engine"], env=dict(os.environ))
        self.assertEqual((seen["SHUNTMOD_TP"], seen["STRATA_TP"]), ("4", "4"))
        self.assertEqual((seen["SHUNTMOD_DISABLE"], seen["STRATA_DISABLE"]), ("vision", "vision"))

    @unittest.skipUnless(HAVE_SERVER, "the API server's packages are not installed")
    def test_a_missing_file_is_refused_by_serve(self):
        code, _, err = self.run_cli("serve", "--profile", str(self.config), "--plan", "--looped-adapter",
                                    str(self.root / "gone.gguf"))
        self.assertEqual(code, 2)
        self.assertIn("--looped-adapter: file not found", err)

    def test_a_bundle_without_the_module_serves_as_before(self):
        from strata_cli import cli
        with mock.patch.object(cli, "_modular_flags", return_value=None):
            code, out, _ = self.run_cli("serve", "--help")
            self.assertEqual(code, 0)
            self.assertNotIn("--expert-predictor", out)
            code, _, err = self.run_cli("serve", "--profile", str(self.config), "--tp", "2", "--plan")
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments: --tp 2", err)

    def test_the_module_is_loaded_when_a_command_runs_not_with_the_cli(self):
        # tests/terminal/test_no_acquisition.py: importing the CLI and building its grammar loads the three packages only
        script = ("import sys, os\n"
                  "sys.path.insert(0, os.getcwd())\n"
                  "import strata_cli.cli as c\n"
                  "c.parser()\n"
                  "print('modular_flags' in sys.modules)\n")
        r = subprocess.run([sys.executable, "-c", script], cwd=TERMINAL, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-1000:])
        self.assertEqual(r.stdout.strip().splitlines()[-1], "False")


if __name__ == "__main__":
    unittest.main()
