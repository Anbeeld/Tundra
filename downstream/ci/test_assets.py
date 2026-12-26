import json

import pytest
import validate


def test_valid():
    validate.main()


def test_preview_tagline():
    root = validate.HERE.parents[1]
    tagline = json.loads((root / "brand/brand.json").read_text())["tagline"]
    for path in ("README.md", "downstream/docs/README.shuntmod.md"):
        assert tagline in (root / path).read_text().splitlines()
    svg = (validate.ASSETS / "shuntmod-social-preview.svg").read_text()
    assert f"<title>shuntmod. {tagline}</title>" in svg
    stale = svg.replace('aria-label="Ampere-first', 'aria-label="Old')
    with pytest.raises(ValueError, match="preview labels"):
        validate.artwork(stale, "social-preview")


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
