"""The unified modular flags of `serve`, the same for every model family.

    --parallel tp|ep|hybrid          SHUNTMOD_PARALLEL
    --tp 1|2|4                       SHUNTMOD_TP            (STRATA_TP)
    --ep 1|2|4                       SHUNTMOD_EP            (STRATA_EP)
    --offload vram|ram|nvme          SHUNTMOD_OFFLOAD
    --expert-predictor FILE.gguf     SHUNTMOD_EXPERT_PREDICTOR
    --cvec FILE.gguf[:SCALE]         SHUNTMOD_CVEC          (repeatable; ';' between entries)
    --specdec auto|dflash2|dfly|dspark|mtp|off   SHUNTMOD_SPECDEC
    --router-plugin NAME[:ARG]       SHUNTMOD_ROUTER_PLUGIN
    --looped-adapter FILE.gguf       SHUNTMOD_LOOPED_ADAPTER
    --no-vision --no-prompt-cache --no-tools --no-thinking
                                     SHUNTMOD_DISABLE=vision,prompt-cache,tools,thinking

The Terminal checks them before anything starts and hands them to the engine through
the environment, under both the SHUNTMOD_ and the STRATA_ name. The engine reads the
same grammar (engine/include/shuntmod/core/cli_parser.hpp), so a flag means the same
in `serve` and in a direct run of an engine program. A flag wins over SHUNTMOD_<NAME>,
which wins over STRATA_<NAME>.

`--parallel N` with a number keeps its meaning: the requests served at once.
Vision, Prompt Cache, Tools and Thinking stay on for every model that supports them
until a --no-... flag switches one off.

Standard library only: `--help`, `status` and the other light commands import this.
"""
from __future__ import annotations

import argparse
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

FAMILIES = ("hy41", "qwen4", "glimmer", "nano", "inkling", "dsv41")
PARALLEL_MODES = ("tp", "ep", "hybrid")
DEGREES = (1, 2, 4)
OFFLOAD_TIERS = ("vram", "ram", "nvme")
SPECDEC_KINDS = ("auto", "dflash2", "dfly", "dspark", "mtp", "off")
CAPABILITIES = ("vision", "prompt_cache", "tools", "thinking")

ENV_PREFIX = "SHUNTMOD_"
LEGACY_ENV_PREFIX = "STRATA_"
#: The commands that take the flags. Everything else is left to its own parser.
COMMANDS = ("serve",)
#: The variables this module owns, without their prefix.
ENV_NAMES = ("PARALLEL", "TP", "EP", "OFFLOAD", "EXPERT_PREDICTOR", "CVEC", "SPECDEC", "ROUTER_PLUGIN",
             "LOOPED_ADAPTER", "DISABLE")

_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_PLUGIN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?::.+)?", re.DOTALL)
_FLOAT32_MAX = 3.4028234663852886e38
_VALUE_FLAGS = ("--tp", "--ep", "--offload", "--expert-predictor", "--cvec", "--specdec", "--router-plugin",
                "--looped-adapter")
_SWITCHES = {"--no-vision": "vision", "--no-prompt-cache": "prompt_cache", "--no-tools": "tools",
             "--no-thinking": "thinking"}

HELP = """\
modular engine options (every model family):
  --parallel tp|ep|hybrid      how several GPUs share the model (SHUNTMOD_PARALLEL);
                               by default it follows --tp and --ep. A number keeps
                               its meaning: the requests served at once
  --tp 1|2|4                   tensor parallel degree (SHUNTMOD_TP, default 1)
  --ep 1|2|4                   expert parallel degree (SHUNTMOD_EP, default 1)
  --offload vram|ram|nvme      where experts live beyond VRAM (SHUNTMOD_OFFLOAD, default vram)
  --expert-predictor FILE.gguf a trained predictor that prefetches experts (SHUNTMOD_EXPERT_PREDICTOR)
  --cvec FILE.gguf[:SCALE]     a control vector, repeatable (SHUNTMOD_CVEC, ';' between entries)
  --specdec auto|dflash2|dfly|dspark|mtp|off
                               speculative decoding (SHUNTMOD_SPECDEC, default auto)
  --router-plugin NAME[:ARG]   a custom expert router hook (SHUNTMOD_ROUTER_PLUGIN)
  --looped-adapter FILE.gguf   a recurrent depth-looping adapter (SHUNTMOD_LOOPED_ADAPTER)
  --no-vision --no-prompt-cache --no-tools --no-thinking
                               switch off what is on by default when the model supports it
                               (SHUNTMOD_DISABLE=vision,prompt-cache,tools,thinking)
"""


class ModularFlagError(ValueError):
    """One or more flags or variables are wrong. `errors` holds a line for each."""

    exit_code = 2

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass
class ControlVec:
    path: str
    scale: float = 1.0

    def spec(self) -> str:
        return f"{self.path}:{self.scale!r}"


@dataclass
class ModularConfig:
    """What the flags and the environment ask for. The defaults are the engine's."""

    parallel: str = "single"            # single, tp, ep or hybrid
    parallel_explicit: bool = False     # --parallel or SHUNTMOD_PARALLEL named the mode
    tp: int = 1
    ep: int = 1
    offload: str = "vram"
    expert_predictor: str = ""
    cvec: list = field(default_factory=list)
    specdec: str = "auto"
    router_plugin: str = ""
    looped_adapter: str = ""
    vision: bool = True
    prompt_cache: bool = True
    tools: bool = True
    thinking: bool = True

    def to_env(self, legacy: bool = True) -> dict:
        """The settings that differ from the defaults, as SHUNTMOD_ variables (and their
        STRATA_ twins with `legacy`): what the engine's own parser reads back."""
        values = {}
        if self.parallel_explicit:
            values["PARALLEL"] = self.parallel
        if self.tp != 1:
            values["TP"] = str(self.tp)
        if self.ep != 1:
            values["EP"] = str(self.ep)
        if self.offload != "vram":
            values["OFFLOAD"] = self.offload
        if self.expert_predictor:
            values["EXPERT_PREDICTOR"] = self.expert_predictor
        if self.cvec:
            values["CVEC"] = ";".join(vec.spec() for vec in self.cvec)
        if self.specdec != "auto":
            values["SPECDEC"] = self.specdec
        if self.router_plugin:
            values["ROUTER_PLUGIN"] = self.router_plugin
        if self.looped_adapter:
            values["LOOPED_ADAPTER"] = self.looped_adapter
        disabled = [name.replace("_", "-") for name in CAPABILITIES if not getattr(self, name)]
        if disabled:
            values["DISABLE"] = ",".join(disabled)
        out = {ENV_PREFIX + key: value for key, value in values.items()}
        if legacy:
            out.update({LEGACY_ENV_PREFIX + key: value for key, value in values.items()})
        return out

    def to_argv(self) -> list:
        """The same settings as flags, for a direct run of an engine program."""
        argv = []
        if self.parallel_explicit:
            argv += ["--parallel", self.parallel]
        if self.tp != 1:
            argv += ["--tp", str(self.tp)]
        if self.ep != 1:
            argv += ["--ep", str(self.ep)]
        if self.offload != "vram":
            argv += ["--offload", self.offload]
        if self.expert_predictor:
            argv += ["--expert-predictor", self.expert_predictor]
        for vec in self.cvec:
            argv += ["--cvec", vec.spec()]
        if self.specdec != "auto":
            argv += ["--specdec", self.specdec]
        if self.router_plugin:
            argv += ["--router-plugin", self.router_plugin]
        if self.looped_adapter:
            argv += ["--looped-adapter", self.looped_adapter]
        argv += [flag for flag, name in _SWITCHES.items() if not getattr(self, name)]
        return argv


def derive_parallel(tp: int, ep: int) -> str:
    """The mode two degrees imply: tp when only --tp is above 1, ep when only --ep is,
    hybrid when both are, one GPU when neither is."""
    if tp > 1 and ep > 1:
        return "hybrid"
    if tp > 1:
        return "tp"
    if ep > 1:
        return "ep"
    return "single"


def parse_cvec(text: str) -> ControlVec:
    """`FILE` or `FILE:SCALE`. The scale is a finite number, zero or more. A Windows
    drive letter (C:\\vec.gguf) is part of the path. ValueError says what is wrong."""
    text = text.strip()
    if not text:
        raise ValueError("a file is expected")
    if ";" in text:
        raise ValueError("a control vector path cannot contain ';'")
    head, colon, tail = text.rpartition(":")
    if not colon or "/" in tail or "\\" in tail:
        return ControlVec(text)
    if not _NUMBER.fullmatch(tail):
        if len(head) == 1 and head.isascii() and head.isalpha():
            return ControlVec(text)     # C:steer.gguf
        raise ValueError(f"the scale after ':' must be a number, got '{tail}'")
    scale = float(tail)
    if not math.isfinite(scale) or abs(scale) > _FLOAT32_MAX:
        raise ValueError(f"the scale must be a finite number, got '{tail}'")
    if scale < 0:
        raise ValueError(f"the scale cannot be negative, got '{tail}'")
    if not head:
        raise ValueError("a file is expected before ':'")
    return ControlVec(head, scale + 0.0)


def _env(environ, suffix: str):
    """(name, value) of SHUNTMOD_<suffix>, else STRATA_<suffix>; an empty value is not set."""
    for prefix in (ENV_PREFIX, LEGACY_ENV_PREFIX):
        value = (environ.get(prefix + suffix) or "").strip()
        if value:
            return prefix + suffix, value
    return None


class _Reader:
    """Collects every problem instead of stopping at the first."""

    def __init__(self, cwd):
        self.cwd = Path(cwd) if cwd is not None else None
        self.errors = []

    def fail(self, origin: str, message: str) -> None:
        self.errors.append(f"{origin}: {message}")

    def path(self, text: str) -> str:
        """An absolute path: the engine runs in its own folder, not in the caller's."""
        path = Path(text).expanduser()
        if not path.is_absolute():
            path = (self.cwd or Path.cwd()) / path
        return str(path)

    def degree(self, origin: str, text: str):
        if not re.fullmatch(r"\+?\d+", text.strip()) or int(text) not in DEGREES:
            self.fail(origin, f"1, 2 or 4 is expected, got '{text}'")
            return None
        return int(text)

    def choice(self, origin: str, text: str, choices, words: str):
        low = text.strip().lower()
        if low not in choices:
            self.fail(origin, f"{words} is expected, got '{text}'")
            return None
        return low

    def gguf(self, origin: str, text: str, check_files: bool):
        if not text.lower().endswith(".gguf"):
            self.fail(origin, f"a .gguf file is expected, got '{text}'")
            return None
        full = self.path(text)
        if check_files and not Path(full).is_file():
            self.fail(origin, f"file not found: {full}")
            return None
        return full

    def cvec(self, origin: str, text: str, check_files: bool):
        try:
            vec = parse_cvec(text)
        except ValueError as exc:
            self.fail(origin, str(exc))
            return None
        vec.path = self.path(vec.path)
        if ";" in vec.path:
            self.fail(origin, "a control vector path cannot contain ';'")
            return None
        if check_files and not Path(vec.path).is_file():
            self.fail(origin, f"file not found: {vec.path}")
            return None
        return vec

    def plugin(self, origin: str, text: str):
        if not _PLUGIN.fullmatch(text):
            self.fail(origin, f"name or name:arg is expected, got '{text}'")
            return None
        return text


def parse(argv, environ=None, *, check_files: bool = True, cwd=None):
    """Splits the unified flags from `argv` (the words after the command).

    Returns (ModularConfig, the words that are left, in order). The environment fills
    what the command line does not name. ModularFlagError lists every problem.
    """
    environ = os.environ if environ is None else environ
    read = _Reader(cwd)
    config = ModularConfig()
    given = {}                          # flag -> its last value (--cvec: every value)
    switches = set()
    rest = []
    words = list(argv)
    i = 0
    while i < len(words):
        word = words[i]
        i += 1
        if word == "--":
            rest += [word, *words[i:]]
            break
        flag, eq, inline = word.partition("=") if word.startswith("--") else (word, "", "")
        if word in _SWITCHES:
            switches.add(_SWITCHES[word])
            continue
        if flag != "--parallel" and flag not in _VALUE_FLAGS:
            rest.append(word)
            continue
        following = words[i] if i < len(words) else None
        if eq:
            value = inline
        elif following is not None and not following.startswith("--"):
            value = following
        else:
            value = None
        if flag == "--parallel" and value is not None and re.fullmatch(r"[+-]?\d+", value.strip()):
            rest.append(word)           # the requests served at once: not ours
            if not eq:
                rest.append(following)
                i += 1
            continue
        if not eq and value is not None:
            i += 1
        if value is None or not value.strip():
            read.fail(flag, "a value is expected")
            continue
        value = value.strip()
        if flag == "--cvec":
            given.setdefault(flag, []).append(value)
        else:
            given[flag] = value

    def setting(flag: str, suffix: str):
        """(origin, text) from the command line, else from the environment."""
        if flag in given:
            return flag, given[flag]
        found = _env(environ, suffix)
        return found if found else (None, None)

    origin, text = setting("--parallel", "PARALLEL")
    if text is not None:
        mode = read.choice(origin, text, PARALLEL_MODES, "tp, ep or hybrid")
        if mode:
            config.parallel, config.parallel_explicit = mode, True
    for flag, suffix, name in (("--tp", "TP", "tp"), ("--ep", "EP", "ep")):
        origin, text = setting(flag, suffix)
        if text is not None:
            degree = read.degree(origin, text)
            if degree:
                setattr(config, name, degree)
    origin, text = setting("--offload", "OFFLOAD")
    if text is not None:
        config.offload = read.choice(origin, text, OFFLOAD_TIERS, "vram, ram or nvme") or config.offload
    origin, text = setting("--specdec", "SPECDEC")
    if text is not None:
        config.specdec = read.choice(origin, text, SPECDEC_KINDS,
                                     "auto, dflash2, dfly, dspark, mtp or off") or config.specdec
    origin, text = setting("--expert-predictor", "EXPERT_PREDICTOR")
    if text is not None:
        config.expert_predictor = read.gguf(origin, text, check_files) or ""
    origin, text = setting("--looped-adapter", "LOOPED_ADAPTER")
    if text is not None:
        config.looped_adapter = read.gguf(origin, text, check_files) or ""
    origin, text = setting("--router-plugin", "ROUTER_PLUGIN")
    if text is not None:
        config.router_plugin = read.plugin(origin, text) or ""
    if "--cvec" in given:
        items, origin = given["--cvec"], "--cvec"
    else:
        found = _env(environ, "CVEC")
        origin = found[0] if found else None
        items = [item.strip() for item in found[1].split(";") if item.strip()] if found else []
    for item in items:
        vec = read.cvec(origin, item, check_files)
        if vec:
            config.cvec.append(vec)
    found = _env(environ, "DISABLE")
    for item in (found[1].split(",") if found else []):
        name = item.strip().lower().replace("-", "_")
        if name in CAPABILITIES:
            switches.add(name)
        elif name:
            read.fail(found[0], f"vision, prompt-cache, tools or thinking is expected, got '{item.strip()}'")
    for name in switches:
        setattr(config, name, False)

    if not read.errors:
        tp, ep = config.tp, config.ep
        if not config.parallel_explicit:
            config.parallel = derive_parallel(tp, ep)
        elif config.parallel == "tp" and ep > 1:
            read.errors.append(f"--parallel tp cannot be combined with --ep {ep}: use --parallel hybrid")
        elif config.parallel == "tp" and tp < 2:
            read.errors.append("--parallel tp needs --tp 2 or --tp 4")
        elif config.parallel == "ep" and tp > 1:
            read.errors.append(f"--parallel ep cannot be combined with --tp {tp}: use --parallel hybrid")
        elif config.parallel == "ep" and ep < 2:
            read.errors.append("--parallel ep needs --ep 2 or --ep 4")
        elif config.parallel == "hybrid" and (tp < 2 or ep < 2):
            read.errors.append("--parallel hybrid needs both --tp and --ep at 2 or 4")
    if read.errors:
        raise ModularFlagError(read.errors)
    return config, rest


def command_index(argv):
    """Where the command word is: the first word that is not an option."""
    for at, word in enumerate(argv):
        if not word.startswith("-"):
            return at
    return None


def apply(argv, environ=None, *, check_files: bool = True, cwd=None) -> list:
    """The command line hook. For `serve`, the unified flags are taken out of `argv`,
    checked together with the environment, and written back to the environment for
    the engine. Other commands pass through untouched. Returns the words that are left."""
    environ = os.environ if environ is None else environ
    words = list(argv)
    at = command_index(words)
    if at is None or words[at] not in COMMANDS:
        return words
    config, rest = parse(words[at + 1:], environ, check_files=check_files, cwd=cwd)
    # The environment becomes exactly what was settled: a flag at its default must
    # also beat a variable that says otherwise.
    for name in ENV_NAMES:
        for prefix in (ENV_PREFIX, LEGACY_ENV_PREFIX):
            environ.pop(prefix + name, None)
    environ.update(config.to_env(legacy=True))
    return [*words[:at + 1], *rest]


def parser_options() -> dict:
    """What the `serve` parser needs to show the flags in its --help."""
    return {"epilog": HELP, "formatter_class": argparse.RawDescriptionHelpFormatter}
