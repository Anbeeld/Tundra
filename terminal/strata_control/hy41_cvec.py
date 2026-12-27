"""Pass startup projection settings to the direct Hy4.1 engine."""
from pathlib import Path

#: `--engine` values that run the configured engine: the server's own word, and the product's names for it.
ENGINES = ("strata", "shuntmod", "shuntmod-hy4")


def engine_name(value):
    """`--engine shuntmod` and `--engine shuntmod-hy4` run the configured engine, as `--engine strata` does."""
    return "strata" if value in ENGINES else value


def options(parser):
    parser.add_argument("--cvec", type=Path, help="Hy4.1 control vector (.gguf or .bin)")
    parser.add_argument("--cvec-scale", type=float)
    parser.add_argument("--cvec-layers", help="Inclusive layer range, first:last")


def apply(parser, args, cfg):
    if args.cvec is None and args.cvec_scale is None and args.cvec_layers is None:
        return
    native = cfg.get("args", [])
    if args.engine not in ENGINES or cfg.get("arch") != "hy4-flash" or "--hy41-direct" not in native:
        parser.error("--cvec options require a direct Hy4.1 engine config")
    extra = []
    if args.cvec is not None:
        file = args.cvec.expanduser()
        if not file.is_file():
            parser.error("--cvec file missing")
        extra.extend(["--cvec", str(file.resolve())])
    if args.cvec_scale is not None:
        extra.extend(["--cvec-scale", str(args.cvec_scale)])
    if args.cvec_layers is not None:
        extra.extend(["--cvec-layers", args.cvec_layers])
    cfg["args"] = extra + native
