import json

import check_hf_configs as compat
import pytest

FIX = compat.HERE / "fixtures"


@pytest.mark.parametrize(
    "name",
    [
        "strata-qwen4-gsq-iq3s-1x3090-uncensored.json",
        "strata-qwen4-gsq-iq3xxs-1x3090-uncensored.json",
        "strata-qwen4-gsq-iq3xxs-batch-uncensored.json",
    ],
)
def test_card_command(name):
    env = {"STRATA_NO_ARENA_THP": "1", "STRATA_GDN_SPLIT": "16", "STRATA_MOE_SH9": "0"}
    assert compat.check(FIX / name, env)[1] == 3


def test_environment_precedence():
    assert compat.check(
        FIX / "cache.json", {"STRATA_MOE_SH9": "1", "SHUNTMOD_MOE_SH9": "0"}
    ) == (6, 2)


@pytest.mark.parametrize("mode", ["cpu", "gpu"])
def test_vision(mode, tmp_path):
    file = tmp_path / "config.json"
    cfg = json.loads((FIX / "vision.json").read_text())
    cfg["args"][5] = mode
    file.write_text(json.dumps(cfg))
    assert compat.check(file) == (8, 1)


@pytest.mark.parametrize(
    "actual", [[], ["--prompt-cache", "1"], ["--prompt-cache", "6"] * 2]
)
def test_detect_changed_cache(actual):
    with pytest.raises(ValueError):
        compat.verify_flags(["--prompt-cache", "6"], actual)


def test_detect_bad_vision():
    with pytest.raises(ValueError):
        compat.verify_flags(["--vision-mode", "cpu"], ["--vision-mode", "gpu"])


def test_environment_loss(monkeypatch):
    monkeypatch.setattr(compat.server.brand, "export_env", lambda env: {})
    with pytest.raises(ValueError, match="alias mismatch"):
        compat.check(FIX / "cache.json")


def test_readme_plan(tmp_path):
    doc = (compat.HERE.parent / "docs/README.shuntmod.md").read_text()
    raw = doc.split("```json\n", 1)[1].split("```", 1)[0]
    cfg = json.loads(raw)
    assert cfg["arch"] == "muse-glimmer"
    for flag in ("--model", "--mmproj"):
        filename = cfg["args"][cfg["args"].index(flag) + 1].split("/")[-1]
        assert f'--include "{filename}"' in doc or f'"{filename}" --local-dir' in doc
    path = tmp_path / "run.json"
    path.write_text(raw)
    assert compat.check(path) == (8, 0)


def test_product_guides_share_results_and_resolve_glimmer():
    root = compat.HERE.parents[1]
    target = "engine/src/glimmer/sm86/README.md"
    public = (root / "README.md").read_text()
    docs = root / "downstream/docs"
    template = (docs / "README.shuntmod.md").read_text()
    assert f"]({target})" in public and (root / target).is_file()
    assert public.replace(f"]({target})", f"](../../{target})") == template
    assert (docs / "../.." / target).resolve() == root / target
