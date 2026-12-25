"""Render release texts into a fresh staging directory."""
import argparse
from pathlib import Path
import re
import shutil


def render(stage, name="shuntmod", owner="alesha-pro"):
    for value in (name, owner):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", value):
            raise ValueError("use a plain product name and account")
    src = Path(__file__).resolve().parent
    stage.mkdir(parents=True, exist_ok=False)
    for source, target in [("LICENSE.mit.template", "LICENSE"), ("NOTICE.template", "NOTICE"),
                           ("THIRD_PARTY_LICENSES.md", "THIRD_PARTY_LICENSES.md")]:
        text = (src / source).read_text(encoding="utf8").replace("{{BRAND_NAME}}", name)
        (stage / target).write_text(text.replace("{{OWNER}}", owner), encoding="utf8")
    maya = Path("third_party/project-maya")
    shutil.copytree(src.parents[1] / maya, stage / maya)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", type=Path)
    parser.add_argument("--name", default="shuntmod")
    parser.add_argument("--owner", default="alesha-pro")
    args = parser.parse_args()
    render(args.stage, args.name, args.owner)
