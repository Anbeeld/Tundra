"""Offline validation of the artwork and workflow contracts."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import yaml

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "brand/assets"
WORDMARKS = json.loads((ASSETS.parent / "brand.json").read_text(encoding="utf-8"))[
    "wordmarks"
]
DIMS = {
    "mark-16": (16, 16),
    "mark-dark": (256, 256),
    "mark-light": (256, 256),
    "wordmark-dark": (1184, 256),
    "wordmark-light": (1184, 256),
    "social-preview": (1280, 640),
}


def require(condition, text):
    if not condition:
        raise ValueError(text)


def contrast(a, b):
    def lum(value):
        channels = [int(value[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        return sum(
            k * (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4)
            for k, x in zip((0.2126, 0.7152, 0.0722), channels)
        )

    low, high = sorted([lum(a), lum(b)])
    return (high + 0.05) / (low + 0.05)


def artwork(text, name):
    w, h = DIMS[name]
    require("<!" not in text and "<?" not in text, "unexpected XML directive")
    root = ET.fromstring(text)
    ns = "{http://www.w3.org/2000/svg}"
    require(root.tag == ns + "svg" and root.get("viewBox") == f"0 0 {w} {h}", "viewBox")
    require((root.get("width"), root.get("height")) == (str(w), str(h)), "dimensions")
    require(
        root.findtext(ns + "title", "").startswith("shuntmod"),
        "missing accessible title",
    )
    allowed = {
        "width",
        "height",
        "viewBox",
        "role",
        "aria-label",
        "fill",
        "stroke",
        "stroke-width",
        "stroke-linejoin",
        "stroke-linecap",
        "transform",
        "x",
        "y",
        "rx",
        "d",
    }
    colors = set()
    for node in root.iter():
        require(
            node.tag in {ns + t for t in ("svg", "g", "title", "path", "rect")},
            "unexpected SVG element",
        )
        require(
            set(node.attrib) <= allowed
            and all("url(" not in v.lower() for v in node.attrib.values()),
            "external or unsupported attribute",
        )
        colors.update(
            node.attrib[k]
            for k in ("fill", "stroke")
            if k in node.attrib and node.attrib[k] != "none"
        )
    require(
        text.count('aria-label="R005"') == (0 if name == "mark-16" else 2),
        "resistor labels",
    )
    if name.startswith("wordmark-"):
        theme = WORDMARKS[name.removeprefix("wordmark-")]
        require(theme["file"] == f"assets/shuntmod-{name}.svg", "wordmark path")
        require(root.find(ns + "rect") is None, "wordmark background")
        boxes = list(root.iter(ns + "rect"))
        pads = theme["contacts"]
        require(
            colors == {pads, theme["ink"], theme["lower"], "#0B0C0F", "#FF4A1C"},
            "wordmark palette",
        )
        require(
            [r.get("fill") for r in boxes]
            == [pads, pads, "#FF4A1C", pads, pads, theme["lower"]],
            "shunt colors",
        )
        if name == "wordmark-light":
            require(boxes[-1].get("stroke") == pads, "lower outline")
        logo = root.find(f".//{ns}g[@aria-label='shuntmod']")
        require(logo is not None and logo.get("stroke") == theme["ink"], "wordmark ink")
        labels = root.findall(f".//{ns}path[@aria-label='R005']")
        require(
            len(labels) == 2 and all(p.get("fill") == "#0B0C0F" for p in labels),
            "label ink",
        )
        # Check letters against the page and each R005 against its own resistor.
        ratios = [
            contrast(theme["surface"], theme["ink"]),
            contrast(theme["surface"], pads),
            contrast("#0B0C0F", "#FF4A1C"),
            contrast("#0B0C0F", theme["lower"]),
        ]
        require(min(ratios) >= 4.5, "wordmark contrast")
        print(name, *(f"{ratio:.2f}:1" for ratio in ratios))
        return
    bg, fg, accent = (
        ("#FFFFFF", "#0B0C0F", "#C93A12")
        if name == "mark-light"
        else ("#0B0C0F", "#C9CED3", "#FF4A1C")
    )
    background = root.find(ns + "rect")
    require(
        colors == {bg, fg, accent}
        and background is not None
        and background.get("fill") == bg,
        "wrong palette",
    )
    if name == "social-preview":
        lines = (
            "Ampere-first LLM inference engine.",
            "A software shunt mod, no soldering.",
        )
        require(
            root.findtext(ns + "title") == "shuntmod. " + " ".join(lines),
            "preview title",
        )
        labels = [path.get("aria-label") for path in root.findall(ns + "path")]
        require(labels == [*lines, "sm_86 / sm_80", "CUDA 12", "MIT"], "preview labels")
    for color in (fg, accent):
        require(contrast(bg, color) >= 4.5, "WCAG AA contrast")
    print(name, *(f"{contrast(bg, c):.2f}:1" for c in (fg, accent)))


def workflow(text, release):
    data = yaml.load(text, Loader=yaml.BaseLoader)
    expected = {"linux", "windows"} if release else {"linux"}
    events = (
        {"workflow_dispatch"} if release else {"pull_request", "merge_group", "push"}
    )
    require(
        set(data["on"]) == events and set(data["jobs"]) == expected, "jobs or events"
    )
    require(data["permissions"] == {"contents": "read"}, "permissions")
    for key, job in data["jobs"].items():
        require(
            job["runs-on"] == ("ubuntu-24.04" if key == "linux" else "windows-2022"),
            "runner",
        )
        if key == "linux":
            require(
                job["container"] == "nvidia/cuda:12.8.1-devel-ubuntu22.04", "container"
            )
        require(
            {**data.get("env", {}), **job.get("env", {})}.get("CUDA_VISIBLE_DEVICES")
            == "",
            "CPU build",
        )
        steps = job["steps"]
        require(
            all(bool(s.get("run")) != bool(s.get("uses")) for s in steps),
            "invalid step",
        )
        require(any(s.get("uses") == "actions/checkout@v4" for s in steps), "checkout")
        require(steps[-1]["uses"] == "actions/upload-artifact@v4", "artifacts")
        commands = "\n".join(s.get("run", "") for s in steps)
        checks = (
            ["ampere-pair", "package.py", "SHA256SUMS", "--version"]
            if release
            else [
                "ampere-first",
                "modular_check.py",
                "validate_profiles.py",
                "shuntmod_modular",
                "pytest -q tools/ampere_gate",
                "downstream/gate/check_licenses.py",
                "downstream/profiles/validate.py",
                "check_products.py",
            ]
        )
        if key == "linux":
            checks += ["SpillGate", "--ceiling 2.34", "package.py --scan"]
            require("--ceiling 2.35" not in commands, "loose ABI ceiling")
            legs = job["strategy"]["matrix"]["include"]
            shapes = {leg.get("geometry") or leg.get("target") for leg in legs}
            require(len(legs) == 2 and "flash_next" in shapes, "Flash-Next leg")
        for cmd in checks:
            require(cmd in commands, "missing " + cmd)


def main():
    for key in DIMS:
        artwork((ASSETS / f"shuntmod-{key}.svg").read_text(), key)
    for name in ("ci", "release"):
        workflow((HERE / f"shuntmod-{name}.yml").read_text(), name == "release")
        print(name, "OK")


if __name__ == "__main__":
    main()
