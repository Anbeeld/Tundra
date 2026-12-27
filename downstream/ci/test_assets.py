import json
from xml.etree import ElementTree as ET

import pytest
import validate


def test_valid():
    validate.main()


def test_preview_tagline():
    root = validate.HERE.parents[1]
    tagline = json.loads((root / "brand/brand.json").read_text())["tagline"]
    for path in ("README.md", "downstream/docs/README.tundra.md"):
        page = (root / path).read_text(encoding="utf-8")
        lines = [
            line.split(">", 1)[1].split("<", 1)[0]
            for line in page.splitlines()
            if line.startswith('<h3 align="center">')
        ]
        assert " ".join(lines) == tagline
    svg = (validate.ASSETS / "tundra-social-preview.svg").read_text()
    assert f"<title>Tundra. {tagline}</title>" in svg
    stale = svg.replace(f'aria-label="{tagline}"', 'aria-label="Old"')
    with pytest.raises(ValueError, match="preview labels"):
        validate.artwork(stale, "social-preview")


def test_wordmark_geometry_and_transparency():
    shapes = []
    for theme in ("light", "dark"):
        key = f"wordmark-{theme}"
        svg = (validate.ASSETS / f"tundra-{key}.svg").read_text()
        root = ET.fromstring(svg)
        assert len(root.findall(".//{*}path")) == 11
        shapes.append(
            [
                (
                    node.tag,
                    {
                        k: v
                        for k, v in node.items()
                        if k != "fill"
                    },
                )
                for node in root.iter()
            ]
        )
        background = '<rect x="0" y="0" width="1184" height="256" fill="#0B1220"/>'
        with pytest.raises(ValueError, match="wordmark background"):
            validate.artwork(svg.replace("</svg>", background + "</svg>"), key)
    assert shapes[0] == shapes[1]


@pytest.mark.parametrize(
    "needle",
    ["<script/>", '<image href="https://example.invalid"/>', "<text>Tundra</text>"],
)
def test_no_external(needle):
    text = (validate.ASSETS / "tundra-mark-dark.svg").read_text()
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
    text = (validate.HERE / "tundra-ci.yml").read_text()
    with pytest.raises(ValueError):
        validate.workflow(text.replace(old, new), False)


def test_contrast_is_enforced():
    """A facet that fades into the page fails, whatever the theme says."""
    theme = validate.THEMES["light"]
    for key in ("wordmark-light", "mark-light"):
        svg = (validate.ASSETS / f"tundra-{key}.svg").read_text()
        with pytest.raises(ValueError, match="mark colors"):
            validate.artwork(svg.replace(theme["ice"], "#BAE6FD"), key)
    with pytest.raises(ValueError, match="WCAG contrast"):
        validate.check_contrast("probe", "#FFFFFF", [("ice", "#BAE6FD", validate.GRAPHIC)])
    with pytest.raises(ValueError, match="WCAG contrast"):
        validate.check_contrast("probe", "#FFFFFF", [("text", theme["ice"], validate.TEXT)])


def test_product_colors_match_the_artwork():
    root = validate.HERE.parents[1]
    palette = json.loads((root / "brand/brand.json").read_text())["palette"]
    light = validate.THEMES["light"]
    assert palette == {
        "background": light["canvas"],
        "foreground": light["ink"],
        "accent": light["accent"],
    }
    tokens = (root / "terminal/serve/web/tokens.css").read_text(encoding="utf-8")
    favicon = (root / "terminal/serve/web/favicon.svg").read_text(encoding="utf-8")
    for color in (light["canvas"], light["ink"], light["accent"], light["ice"]):
        assert color.lower() in tokens.lower(), color
    assert validate.BRAND["tile"]["surface"] in favicon
