import pytest
import validate


def test_valid():
    validate.main()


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
