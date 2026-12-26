"""Exercise both release filenames and legacy configurations on any host."""

import importlib
import sys
from pathlib import Path

import pytest
import package

sys.path.insert(0, str(package.ROOT / "terminal"))
from strata_control import brand_names as brand, engine_component


@pytest.mark.parametrize("suffix", ["", ".exe"])
def test_branded_discovery_and_fallback(tmp_path, suffix):
    old, new = (tmp_path / (base + suffix) for base in ("strata", "shuntmod"))
    reader = tmp_path / ("shuntmod-vision" + suffix)
    old.touch()
    assert brand.native_path(new) == old
    new.touch()
    reader.touch()
    cfg = {"cwd": str(tmp_path), "exe": old.name, "vision": {"exe": "strata-vision" + suffix}}
    found = brand.native_config(cfg)
    assert found["exe"] == new.name and found["vision"]["exe"] == reader.name
    assert cfg["exe"] == old.name
    # Windows resolves a .exe companion even for an extensionless entrypoint.
    companion = tmp_path / ("shuntmod-vision" + (suffix or package.SUFFIX))
    companion.touch()
    assert engine_component.program_path(new, "strata-vision") == companion
    ref = "component:strata-inkling"
    assert brand.native_config({"exe": ref})["exe"] == ref
    assert brand.native_path(old, files=[(old.name, "", 0)]) == old


@pytest.mark.parametrize("kind,model", [
    ("inkling", "inkling"), ("hy4", "hy4"), ("dsv41", "dsv41"),
    ("nemochonk", "nemochonk-sm86"), ("glimmer", "glimmer-sm86"), ("ling32", "ling32"),
])
def test_serve_recognizes_native_engine(kind, model):
    module = importlib.import_module("serve." + kind + "_kind")
    check = getattr(module, "is_" + kind + "_exe")
    for prefix in ("strata", "shuntmod"):
        assert check(f"/engine/{prefix}-{model}")
        assert check(f"C:\\engine\\{prefix}-{model}.exe")


@pytest.mark.parametrize("win", [False, True])
def test_release_programs_are_branded(tmp_path, monkeypatch, win):
    monkeypatch.setattr(package, "WIN", win)
    monkeypatch.setattr(package, "SUFFIX", ".exe" if win else "")
    (tmp_path / "CMakeCache.txt").write_text("STRATA_NANO_SM86:BOOL=ON\nSTRATA_GLIMMER_SM86:BOOL=ON\n")
    programs = package.programs(tmp_path)
    names = {p.stem for p in programs}
    assert all(name == "shuntmod" or name.startswith("shuntmod-") for name in names)
    assert len(names) == len(programs) == (9 if win else 11)
    assert all(p.suffix == package.SUFFIX for p in programs)


def test_plan_and_server_prefer_the_same_binary(tmp_path):
    import json
    from strata_control import local_engine, profiles, qwen4_family
    from serve.server_parts.http_api import with_component_engine

    suffix = package.SUFFIX
    old = tmp_path / ("strata" + suffix)
    new = tmp_path / ("shuntmod" + suffix)
    cfg = {"exe": str(old), "args": [], "tokenizer": "tokenizer"}
    path = tmp_path / "run.json"
    path.write_text(json.dumps(cfg))
    old.touch()
    assert profiles.read_run_config(path)["exe"] == str(old)
    new.touch()
    assert local_engine._entrypoint(tmp_path) == new
    assert profiles.read_run_config(path)["exe"] == str(new)
    assert with_component_engine(cfg)["exe"] == str(new)
    assert qwen4_family.program_of(new) == qwen4_family.GGUF_PROGRAM
    assert json.loads(path.read_text()) == cfg
