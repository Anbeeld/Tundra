"""The unified modular flags, as `serve` hands them to the engine it starts.

`bin/tundra serve` checks the flags (terminal/modular_flags.py) and writes what was settled to TUNDRA_<NAME> and
STRATA_<NAME>.  This module reads those variables back, checks them against the model family of the run config and
writes them into the run config the server starts from, in the words of that family's engine program.  A setting the
family's engine cannot take stops the start with a ModularFlagError (exit code 2): nothing is dropped in silence.

    family    --tp, --ep  --offload ram | nvme                         --specdec                          --cvec
    hy41      --tp N or   --engram-mode ram | nvme                     --draft dfly | --mtp | none        --cvec FILE --cvec-scale S --cvec-layers A:B
              --ep N                                                                                      (one group for each vector, in order)
    qwen4     -           --ple-io ram | --ple-io direct               "drafting": dflash2 | mtp | off    --control-vector-scaled FILE:S,...
                          --mmap-experts                                                                  --control-vector-layer-range A B
    glimmer   -           -                                            --draft FILE kept | left out       --cvec FILE (SM86)
    nano      -           ram is the engine's own rule                 --mtp 1 | --mtp 0                  --cvec FILE (SM86)
    inkling   -           --ssd-experts left out | added               --draft dspark | --draft off       --control-bank FILE or --cvec FILE
    dsv41     --tp N      --mmap-experts off | on                      "drafting": auto | off             -

    --looped-adapter FILE     qwen4: --loop-adapter FILE
    --max-context N           every family, under its engine's own flag: hy41 --context; nano and ling32 --ctx; the
                              others --max-context.  A profile that spells it another way its engine reads (--ctx on
                              glimmer) keeps that spelling
    --no-vision               every family: no picture reader and no picture flags ("ui_vision_enabled": false)
    --no-prompt-cache         hy41: STRATA_HY4_FLASH_NO_REUSE=1; qwen4: --prompt-cache 0; dsv41: STRATA_DS4_REUSE=0;
                              hy4 (.strata): --session-reuse 0; glimmer, nano and inkling: --no-prompt-cache
    --no-tools                every family: a request's tools are not shown to the model and no MCP server is started
    --no-thinking             every family: a request that names no thinking level runs without thinking ("reasoning_effort": "none")

The command line wins over the run config: a flag replaces what the profile's arguments say.  What is not named stays
as the profile has it.  The variables are taken out of the engine's own environment, so one setting is applied once.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

#: The key of a run config that holds what this module settled (never written to a file).
MARK = "_modular"
#: Hy4.1 has 42 blocks: the last layer a control vector can name (downstream/hy41/src/hy4flash_gguf/cvec_load.hpp).
HY41_LAST_LAYER = 41
#: The request keys that offer tools to the model, on the three APIs.
TOOL_KEYS = ("tools", "tool_choice", "functions", "function_call", "parallel_tool_calls", "tundra_mcp")


def flags():
    """terminal/modular_flags.py, or None in a bundle that ships without it (the flags are then not offered at all)."""
    try:
        import modular_flags
    except ImportError:
        root = str(Path(__file__).resolve().parents[1])
        if root in sys.path:
            return None
        sys.path.insert(0, root)
        try:
            import modular_flags
        except ImportError:
            return None
    return modular_flags


def settled(environ=None):
    """What the environment asks for (ModularConfig), or None when nothing is asked.  ModularFlagError names a wrong variable."""
    shared = flags()
    if shared is None:
        return None
    environ = os.environ if environ is None else environ
    if not any(environ.get(prefix + name) for name in shared.ENV_NAMES for prefix in (shared.ENV_PREFIX, shared.LEGACY_ENV_PREFIX)):
        return None
    config, _ = shared.parse([], environ, check_files=False)
    return config if config != shared.ModularConfig() else None


def family_of(cfg: dict) -> str:
    """The model family of a run config, a key of modular_flags.FAMILY_SUPPORT.  The order is the order serve picks the engine's arguments in."""
    from serve import dsv41_kind, hy4_kind, inkling_kind, ling32_kind, muse_kind, nemochonk_kind
    words = [str(a) for a in cfg.get("args") or []]
    if hy4_kind.DIRECT_FLAG in words:
        return "hy41"
    if cfg.get("arch") in ("hy4-flash", "hy4flash"):
        model = hy4_kind.model_path(cfg)
        return "hy4" if model and model.suffix.lower() == ".strata" else "hy41"
    # Other families also take GGUFs. Without an arch, check the program too.
    exe = cfg.get("exe")
    if hy4_kind.is_direct_gguf(words) and (exe == hy4_kind.REFERENCE or hy4_kind.is_hy4_exe(exe)):
        return "hy41"
    if hy4_kind.is_hy4(cfg):
        return "hy4"
    if inkling_kind.is_inkling(cfg):
        return "inkling"
    if ling32_kind.is_ling32(cfg):
        return "ling32"
    if nemochonk_kind.is_nemochonk(cfg):
        return "nano"
    if muse_kind.is_muse(cfg):
        return "glimmer"
    if dsv41_kind.is_dsv41(cfg):
        return "dsv41"
    return "qwen4"


class _Args:
    """The run config's arguments, edited in place: the generated list and the person's own ("user_args"), which is merged over it at every start."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        cfg["args"] = [str(a) for a in cfg.get("args") or []]
        if isinstance(cfg.get("user_args"), list):
            cfg["user_args"] = [str(a) for a in cfg["user_args"]]

    @property
    def words(self) -> list:
        return self.cfg["args"]

    def has(self, flag: str) -> bool:
        return flag in self.words or any(word.startswith(flag + "=") for word in self.words)

    def value(self, flag: str):
        """The value after the last `flag`, or None."""
        found = None
        for at, word in enumerate(self.words):
            if word == flag and at + 1 < len(self.words):
                found = self.words[at + 1]
            elif word.startswith(flag + "="):
                found = word[len(flag) + 1:]
        return found

    @staticmethod
    def _without(words: list, flag: str, values: int) -> list:
        out, at = [], 0
        while at < len(words):
            word = words[at]
            if word == flag:
                at += 1
                taken = 0
                while taken < values and at < len(words) and not words[at].startswith("--"):
                    at += 1
                    taken += 1
                continue
            if values and word.startswith(flag + "="):
                at += 1
                continue
            out.append(word)
            at += 1
        return out

    def drop(self, flag: str, values: int = 1) -> None:
        """Takes every `flag` out, with the `values` words after it."""
        self.cfg["args"] = self._without(self.words, flag, values)
        if isinstance(self.cfg.get("user_args"), list):
            self.cfg["user_args"] = self._without(self.cfg["user_args"], flag, values)

    def drop_pair(self, flag: str, value: str) -> None:
        """Takes `flag value` out, and `flag=value`: only with this value."""
        def without(words: list) -> list:
            out, at = [], 0
            while at < len(words):
                if words[at] == flag and at + 1 < len(words) and words[at + 1].lower() == value:
                    at += 2
                elif words[at].lower() == f"{flag}={value}":
                    at += 1
                else:
                    out.append(words[at])
                    at += 1
            return out
        self.cfg["args"] = without(self.words)
        if isinstance(self.cfg.get("user_args"), list):
            self.cfg["user_args"] = without(self.cfg["user_args"])

    def put(self, flag: str, *values: str) -> None:
        """`flag` with `values`, in place of what the profile said."""
        self.drop(flag, len(values))
        self.cfg["args"] += [flag, *values]


class _Refused(Exception):
    pass


def _refuse(flag: str, label: str, why: str):
    raise _Refused(f"{flag}: {label}: {why}")


def _number(scale: float) -> str:
    return repr(float(scale))


def _hy41(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    if config.split_named():                         # one rank is one GPU: `--tp 1` replaces the profile's own degree too
        for flag in ("--tp", "--ep"):
            args.drop(flag)
        for mode in ("tp", "ep", "hybrid"):          # the profile's own mode word; `--parallel 4` (requests at once) stays
            args.drop_pair("--parallel", mode)
        if config.ep > 1:                            # expert parallel: the engine's parser takes the mode from the degree
            args.cfg["args"] += ["--ep", str(config.ep)]
        else:
            args.cfg["args"] += ["--tp", str(config.tp)]
    if config.offload != "vram":
        args.put("--engram-mode", config.offload)
    if config.specdec in ("off", "mtp"):
        for flag in ("--draft", "--draft-model", "--draft-max", "--draft-window"):
            args.drop(flag)
        args.drop("--mtp", 0)
        if config.specdec == "mtp":
            args.put("--mtp")
    elif config.specdec == "dfly" and args.value("--draft") not in ("dfly", "dfly2.1"):
        if args.value("--draft-model") is None:
            _refuse("--specdec dfly", label, 'the profile names no drafter file: add "--draft-model", "DRAFTER.gguf" to its args')
        args.drop("--mtp", 0)
        args.put("--draft", "dfly")
    if config.cvec:
        for flag in ("--cvec", "--cvec-scale", "--cvec-layers"):
            args.drop(flag)
        for vec in config.cvec:                      # one group for each vector, in the order they were given
            args.cfg["args"] += ["--cvec", vec.path, "--cvec-scale", _number(vec.scale)]
            if vec.ranged():
                last = HY41_LAST_LAYER if vec.layer_end < 0 else vec.layer_end
                if vec.layer_begin > HY41_LAST_LAYER or last > HY41_LAST_LAYER:
                    _refuse("--cvec-layers", label, f"its layers are 0..{HY41_LAST_LAYER}")
                args.cfg["args"] += ["--cvec-layers", f"{vec.layer_begin}:{last}"]
    if not config.prompt_cache:
        env["STRATA_HY4_FLASH_NO_REUSE"] = "1"


def _hy4(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    if config.specdec != "auto":
        cfg["drafting"] = "off" if config.specdec == "off" else "dfly2"
        args.drop("--draft")
    if not config.prompt_cache:
        args.put("--session-reuse", "0")


def _qwen4(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    if config.offload == "ram":
        args.drop("--mmap-experts", 0)
        args.put("--ple-io", "ram")
    elif config.offload == "nvme":
        args.put("--ple-io", "direct")
        args.put("--mmap-experts")
    if config.specdec != "auto":
        cfg["drafting"] = config.specdec             # strata_control/drafting.py writes the drafter's flags from it
        if config.specdec == "off":
            cfg["mtp"] = False
        elif cfg.get("mtp") is False:
            del cfg["mtp"]
    if config.cvec:
        for flag, values in (("--control-vector", 1), ("--control-vector-scaled", 1), ("--control-vector-layer-range", 2)):
            args.drop(flag, values)
        args.cfg["args"] += ["--control-vector-scaled", ",".join(f"{vec.path}:{_number(vec.scale)}" for vec in config.cvec)]
        first = config.cvec[0]
        if first.ranged():                           # the engine reads 0 as block zero and -1 as the model's last block
            args.cfg["args"] += ["--control-vector-layer-range", str(first.layer_begin), str(first.layer_end)]
    if config.looped_adapter:
        args.put("--loop-adapter", config.looped_adapter)
    if not config.prompt_cache:
        args.put("--prompt-cache", "0")


def _native_vector(args, config, label, last, runner=None):
    if not config.cvec:
        return
    exe = str(args.cfg.get("exe", "")).replace("\\", "/").split("/")[-1].lower().removesuffix(".exe")
    if runner and exe != runner:
        _refuse("--cvec", label + " does not take it", "use " + runner)
    vec = config.cvec[0]
    if vec.layer_begin > last or vec.layer_end > last:
        _refuse("--cvec-layers", label, f"last layer is {last}")
    for flag in ("--control-bank", "--cvec", "--cvec-scale", "--cvec-layers"):
        args.drop(flag, 2 if flag == "--cvec-layers" else 1)
    if not runner and not vec.ranged() and vec.scale == 1:
        args.put("--control-bank", vec.path)
        return
    args.put("--cvec", vec.path)
    args.put("--cvec-scale", _number(vec.scale))
    if vec.ranged():
        args.put("--cvec-layers", f"{vec.layer_begin}:{last if vec.layer_end < 0 else vec.layer_end}")


def _glimmer(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    _native_vector(args, config, label, 51, "tundra-glimmer-sm86")
    if args.has("--model-dir"):
        if config.specdec == "off":
            args.drop("--draft-gguf")
            args.put("--no-draft")
        if config.specdec == "dflash2" and args.has("--gguf") and not args.has("--draft-gguf"):
            _refuse("--specdec dflash2", label, "set --draft-gguf in the profile")
        if not config.prompt_cache:
            args.put("--no-prompt-cache")
        return
    if not config.prompt_cache:
        args.put("--no-prompt-cache")
    if config.specdec == "off":
        args.drop("--draft")
    elif config.specdec == "dflash2" and args.value("--draft") is None:
        _refuse("--specdec dflash2", label, 'the profile names no drafter file: add "--draft", "DRAFTER.gguf" to its args')


def _nano(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    _native_vector(args, config, label, 39, "tundra-nemochonk-sm86")
    if config.specdec == "off":
        cfg.pop("nemochonk_dmtp5", None)             # the drafter's key: a key that is gone means off (serve/nemochonk_kind.py)
        for flag in ("--dmtp5", "--spec-pack", "--mtp-dir", "--mtp-gguf"):
            args.drop(flag)
        args.put("--mtp", "0")
    elif config.specdec == "mtp" and not (cfg.get("nemochonk_dmtp5") or args.has("--dmtp5")):
        args.put("--mtp", "1")
    if not config.prompt_cache:
        args.put("--no-prompt-cache")


def _inkling(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    if config.offload == "ram":
        args.drop("--ssd-experts", 0)
    elif config.offload == "nvme":
        args.put("--ssd-experts")
    if config.specdec == "off":
        cfg["drafting"] = "off"
        args.put("--draft", "off")
    elif config.specdec == "dspark":
        cfg["drafting"] = "dspark"
        args.put("--draft", "dspark")
    _native_vector(args, config, label, 23)
    if not config.prompt_cache:
        args.put("--no-prompt-cache")


def _dsv41(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    if config.split_named():                         # one rank is one GPU: `--tp 1` replaces the profile's own degree too
        args.put("--tp", str(config.tp))
    if config.offload != "vram":
        args.put("--mmap-experts", "on" if config.offload == "nvme" else "off")
    if config.specdec == "off":
        cfg["drafting"] = "off"                      # serve/dsv41_kind.py turns it into --dspark off
    elif config.specdec != "auto":
        if cfg.get("drafting") == "off":
            cfg["drafting"] = "auto"
        if cfg.get("mtp") is False:
            del cfg["mtp"]
        if args.value("--dspark") in ("off", "none"):
            args.drop("--dspark")
    if not config.prompt_cache:
        env["STRATA_DS4_REUSE"] = "0"


def _nothing(args: _Args, config, cfg: dict, env: dict, label: str) -> None:
    pass


_TRANSLATE = {"hy41": _hy41, "hy4": _hy4, "qwen4": _qwen4, "glimmer": _glimmer, "nano": _nano, "inkling": _inkling,
              "dsv41": _dsv41, "ling32": _nothing}


def _context(args: _Args, tokens: int, spellings: tuple) -> None:
    """--max-context N: the context in the engine's arguments, in place of what the profile said.  `spellings` are the
    flags the family's engine reads it under, its own first; a profile that uses another of them keeps that one."""
    flag = next((name for name in spellings if args.has(name)), spellings[0])
    for name in spellings:
        args.drop(name)
    args.cfg["args"] += [flag, str(tokens)]


def _without_vision(args: _Args, cfg: dict) -> None:
    """No picture reader, whatever the profile says: the same rule as the Models page's Read pictures box (server_parts/http_api.py vision_policy)."""
    from serve.server_parts.http_api import strip_vision_flags
    cfg["ui_vision_enabled"] = False
    cfg.pop("vision", None)
    cfg.pop("nemochonk_vision", None)                # Nano: the Vision shard's key; a key that is gone means off
    cfg["args"] = strip_vision_flags(cfg["args"])
    if isinstance(cfg.get("user_args"), list):
        cfg["user_args"] = strip_vision_flags(cfg["user_args"])
    for flag in ("--vision-shard", "--vision-mode", "--vision-reader"):
        args.drop(flag)
    for flag in ("--vision-resident", "--vision-lazy"):
        args.drop(flag, 0)


def apply(cfg: dict, environ=None, *, engine: bool = True) -> dict:
    """The run config with the settled flags written in, for the engine and for the server.  `cfg` itself is not
    changed; a config that asks for nothing comes back as it is.  `engine=False` (the mock engine) keeps the engine's
    arguments and takes only the four capability switches.  ModularFlagError: a wrong variable, or a setting the
    family's engine cannot take."""
    shared = flags()
    if shared is None or not isinstance(cfg, dict):
        return cfg
    config = settled(environ)
    if config is None:
        return cfg
    out = dict(cfg)
    mark = {"family": None, "disable": [name.replace("_", "-") for name in config.disabled()], "env": {}, "flags": config.to_argv()}
    if engine and isinstance(cfg.get("args"), list):
        family = family_of(cfg)
        rules = shared.FAMILY_SUPPORT[family]
        errors = shared.family_errors(family, config)
        args = _Args(out)
        if not errors:
            try:
                _TRANSLATE[family](args, config, out, mark["env"], rules.label)
            except _Refused as exc:
                errors = [str(exc)]
        if errors:
            raise shared.ModularFlagError(errors)
        if config.max_context:
            _context(args, config.max_context, rules.context)
        if not config.vision:
            _without_vision(args, out)
        mark["family"] = family
    if not config.thinking:
        out["reasoning_effort"] = "none"             # the thinking level of a request that names none (#1641)
        if mark["family"] == "ling32":
            out["thinking"] = "off"
    if not config.tools:
        out.pop("mcp_servers", None)
    out[MARK] = mark
    return out


def disabled(cfg: dict, name: str) -> bool:
    """Is `name` (vision, prompt-cache, tools or thinking) switched off for this run config?"""
    mark = cfg.get(MARK) if isinstance(cfg, dict) else None
    return isinstance(mark, dict) and name in mark.get("disable", ())


def lines(cfg: dict) -> list:
    """What was applied, for the server's log: one line, or none."""
    mark = cfg.get(MARK) if isinstance(cfg, dict) else None
    if not isinstance(mark, dict) or not mark.get("flags"):
        return []
    family = f" ({mark['family']})" if mark.get("family") else ""
    return [f"[strata] modular flags{family}: " + " ".join(mark["flags"])]


def scrub(env: dict) -> dict:
    """The engine's environment without the variables this module owns: they were written into the arguments, and an
    engine that also read them would apply a setting twice."""
    shared = flags()
    if shared is not None:
        for name in shared.ENV_NAMES:
            for prefix in (shared.ENV_PREFIX, shared.LEGACY_ENV_PREFIX):
                env.pop(prefix + name, None)
    return env


def engine_env(env: dict, cfg: dict) -> dict:
    """The switches a family's engine takes from its environment (--no-prompt-cache on Hy4.1 and DeepSeek V4.1)."""
    mark = cfg.get(MARK) if isinstance(cfg, dict) else None
    if isinstance(mark, dict):
        env.update(mark.get("env") or {})
    return env


def without_tools(req: dict) -> dict:
    """The request without the keys that offer tools to the model.  Earlier tool calls in the conversation stay: they are history."""
    if not isinstance(req, dict) or not any(key in req for key in TOOL_KEYS):
        return req
    return {key: value for key, value in req.items() if key not in TOOL_KEYS}
