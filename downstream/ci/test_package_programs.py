import os
from types import SimpleNamespace

import pytest

import package
from package import PROGRAMS, SUFFIX, build_archs, programs
from strata_cli import bench_facts, bench_standard


@pytest.mark.parametrize("nano,glimmer", [(False, False), (True, False), (False, True), (True, True)])
def test_companions_follow_build_flags(tmp_path, nano, glimmer):
    cache = tmp_path / "CMakeCache.txt"
    defaults = [tmp_path / (p + SUFFIX) for p in PROGRAMS]
    assert programs(tmp_path) == defaults
    # Leftovers from an earlier build must never enter an unrelated archive.
    for sub, probe in (("nemochonk", "tundra-nano-tp-probe"), ("glimmer/sm86", "tundra-glimmer-tp-probe")):
        (tmp_path / sub).mkdir(parents=True)
        (tmp_path / sub / (probe + SUFFIX)).touch()
    cache.write_text(
        f"STRATA_NANO_SM86:BOOL={'ON' if nano else 'OFF'}\n"
        f"STRATA_GLIMMER_SM86:BOOL={'ON' if glimmer else 'OFF'}\n"
    )
    expected = defaults.copy()
    if nano:
        expected.extend(tmp_path / "nemochonk" / (name + SUFFIX) for name in ("tundra-nemochonk-sm86", "tundra-nano-tp-probe"))
    if glimmer and os.name != "nt":
        expected.extend(tmp_path / "glimmer/sm86" / name for name in ("tundra-glimmer-sm86", "tundra-glimmer-tp-probe"))
    assert programs(tmp_path) == expected


@pytest.mark.parametrize("profile,expected", [
    ("AMPERE_FIRST", ["sm_86"]), ("AMPERE_80", ["sm_80"]), ("AMPERE_PAIR", ["sm_86", "sm_80"]),
])
def test_product_architectures(tmp_path, profile, expected):
    (tmp_path / "CMakeCache.txt").write_text(f"AMPERE_PROFILE:UNINITIALIZED={profile}\n")
    assert build_archs(tmp_path) == expected


@pytest.mark.parametrize("windows", [False, True])
def test_release_benchmark(tmp_path, monkeypatch, windows):
    # Stage both layouts without a CUDA toolkit or native executables.
    monkeypatch.setattr(package, "WIN", windows)
    monkeypatch.setattr(package, "SUFFIX", ".exe" if windows else "")
    monkeypatch.setattr(package, "PLATFORM", ("windows" if windows else "linux") + "-x86_64")
    monkeypatch.setattr(package, "stage_windows_runtime", lambda folder: None)
    monkeypatch.setattr(package, "subprocess", SimpleNamespace(
        check_output=package.subprocess.check_output, run=lambda *args, **kwargs: None))
    for path in programs(tmp_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"runner")
        path.chmod(0o755)
    folder = tmp_path / "release"
    manifest = package.stage(tmp_path, folder, package.PRODUCT_VERSION, ["sm_86"])
    terminal = folder / "terminal"
    prompts = terminal / "bench/prompts/standard-v1"
    assert (prompts / "MANIFEST.sha256").is_file()
    assert bench_standard.load_corpus(prompts).sha256 == bench_standard.load_corpus().sha256
    assert (terminal / "COMMIT").read_text(encoding="utf-8").strip() == manifest["build_id"]
    assert bench_facts.git_commit(terminal) == manifest["build_id"]
