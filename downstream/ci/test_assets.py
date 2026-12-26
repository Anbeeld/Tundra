import json
from xml.etree import ElementTree as ET

import pytest
import validate


def test_valid():
    validate.main()


def test_preview_tagline():
    root = validate.HERE.parents[1]
    tagline = json.loads((root / "brand/brand.json").read_text())["tagline"]
    for path in ("README.md", "downstream/docs/README.shuntmod.md"):
        page = (root / path).read_text(encoding="utf-8")
        lines = [
            line.split(">", 1)[1].split("<", 1)[0]
            for line in page.splitlines()
            if line.startswith(('<h3 align="center">', '<p align="center">A software'))
        ]
        assert " ".join(lines) == tagline
    svg = (validate.ASSETS / "shuntmod-social-preview.svg").read_text()
    assert f"<title>shuntmod. {tagline}</title>" in svg
    stale = svg.replace('aria-label="Ampere-first', 'aria-label="Old')
    with pytest.raises(ValueError, match="preview labels"):
        validate.artwork(stale, "social-preview")


def test_wordmark_geometry_and_transparency():
    shapes = []
    for theme in ("light", "dark"):
        key = f"wordmark-{theme}"
        svg = (validate.ASSETS / f"shuntmod-{key}.svg").read_text()
        root = ET.fromstring(svg)
        assert len(root.findall(".//{*}path")) == 10
        shapes.append(
            [
                (
                    node.tag,
                    {
                        k: v
                        for k, v in node.items()
                        if k not in ("fill", "stroke", "stroke-width")
                    },
                )
                for node in root.iter()
            ]
        )
        background = '<rect x="0" y="0" width="1184" height="256" fill="#0B0C0F"/>'
        with pytest.raises(ValueError, match="wordmark background"):
            validate.artwork(svg.replace("</svg>", background + "</svg>"), key)
    assert shapes[0] == shapes[1]


@pytest.mark.parametrize(
    "needle",
    ["<script/>", '<image href="https://example.invalid"/>', "<text>R005</text>"],
)
def test_no_external(needle):
    text = (validate.ASSETS / "shuntmod-mark-dark.svg").read_text()
    with pytest.raises(ValueError):
        validate.artwork(text.replace("</svg>", needle + "</svg>"), "mark-dark")


@pytest.mark.parametrize(
    "old,new",
    [
        ("SpillGate", "all"),
        ("contents: read", "contents: write"),
        ("ubuntu-24.04", "self-hosted"),
    ],
)
def test_required_checks(old, new):
    text = (validate.HERE / "shuntmod-ci.yml").read_text()
    with pytest.raises(ValueError):
        validate.workflow(text.replace(old, new), False)
