"""Prepare one downloaded model from the root of an extracted Tundra release."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "terminal/tools"


def binary(name):
    return str((ROOT / (name + (".exe" if os.name == "nt" else ""))).resolve(strict=True))


def one(folder, pattern):
    files = list(folder.glob(pattern))
    if len(files) != 1:
        raise ValueError(f"Expected one {pattern} under {folder}, found {len(files)}")
    return str(files[0])


def prepare(name):
    root = ROOT / "models" / name
    tok = root / "tokenizer"
    extra = {}
    if name in ("qwen4", "ud", "flash", "coder"):
        exe = "tundra"
        lite = name in ("qwen4", "ud")
        model = one(root, "**/*-00001-of-00002.gguf")
        ple = one(root, "ngram/*.gguf" if name == "qwen4" else "**/*-00002-of-00002.gguf")
        if lite:
            trunk = root / "trunk40.gguf"
            subprocess.run([sys.executable, TOOLS / "qwen4_split_gguf.py", "--gguf", model, "--out", trunk], check=True)
            model = str(trunk)
        pack = root / "pack"
        subprocess.run([sys.executable, TOOLS / "iq_pack.py", "--gguf", model, "--out", pack, "--compat-bf16"], check=True)
        tok = pack / "tokenizer"
        args = ["--pack", str(pack), "--native", model, "--ple-gguf", ple, "--ple-io", "ram" if lite else "direct",
                "--max-context", "8192", "--kv", "int8", "--expert-cache", "auto",
                "--cvec-mode", "project", "--cvec-dir", "per-layer"]
        if name == "qwen4":
            extra.update(drafting="dflash2", draft_model=one(root, "dflash*.pack"), draft_tap="block-input")
            args += ["--expert-profile", one(root, "expert-profile*.bin"), "--prefill", "auto"]
        else:
            extra["drafting"] = "off"
        if list(root.glob("mmproj*.gguf")):
            args += ["--vision"]
            extra["vision"] = dict(exe=binary("tundra-vision"), model=model, mmproj=one(root, "mmproj*.gguf"), gpu=False)
    elif name == "glimmer":
        extra["arch"] = "muse-glimmer"
        target = one(root, "gsq-rco-gguf/Muse*.gguf")
        draft = one(root, "gsq-rco-gguf/dflash*.gguf")
        if (ROOT / "tundra-glimmer-sm86").exists():
            exe = "tundra-glimmer-sm86"
            tok = root / "packed-int4"
            args = ["--model-dir", str(root), "--gguf", target, "--draft-gguf", draft, "--capacity", "8192"]
        else:
            exe = "tundra-glimmer"
            proj = one(root, "gsq-rco-gguf/mmproj*.gguf")
            extra.update(glimmer_mmproj=proj, glimmer_vision_device="cpu")
            args = ["--model", target, "--draft", draft, "--ctx", "8192", "--mmproj", proj, "--vision-mode", "cpu"]
    elif name == "hy40":
        exe = "tundra-hy4"
        extra["arch"] = "hy4-flash"
        args = ["--native", one(root, "*00001*.gguf"), "--hy41-direct", "--context", "8192",
                "--expert-vram", "12.5", "--engram-mode", "nvme", "--vision-shard", one(root, "mmproj*.gguf")]
    elif name == "inkling":
        exe = "tundra-inkling"
        extra["arch"] = "inkling2_loop"
        args = ["--native", one(root, "Inkling*.gguf"), "--vision", one(root, "mmproj*.gguf"),
                "--dspark", one(root, "dspark*.gguf"), "--draft", "dspark", "--max-context", "8192"]
    elif name in ("nano", "nano-gguf"):
        extra["arch"] = "nemochonk"
        if name == "nano":
            exe = "tundra-nemochonk-sm86"
            args = ["--model", str(root), "--ctx", "8192", "--placement", "split", "--dense-quant", "q6all",
                    "--split-fast", "--cpu-q8", "--mtp", "1"]
        else:
            exe = "tundra-nemochonk"
            args = ["--model", one(root, "UD-Q4_K_XL/*00001*.gguf"), "--ctx", "8192", "--mtp", "1",
                    "--mtp-gguf", one(root, "mtp*.gguf"), "--mmproj", one(root, "mmproj*.gguf")]
    else:
        exe = "tundra-dsv41"
        extra["arch"] = "deepseek41"
        args = ["--model", one(root, "*00001*.gguf"), "--engram", one(root, "*Engram*.gguf"),
                "--mmproj", one(root, "mmproj*.gguf"), "--max-context", "8192"]
    return dict(exe=binary(exe), cwd=str(ROOT), tokenizer=str(tok), backend="cuda", model_name=name,
                port=8080, args=args, **extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("qwen4", "ud", "flash", "coder", "glimmer", "inkling", "nano", "nano-gguf", "hy40", "dsv41"))
    name = parser.parse_args().name
    try:
        cfg = prepare(name)
        (ROOT / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
