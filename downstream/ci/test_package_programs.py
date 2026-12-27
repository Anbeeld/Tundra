import os
import pytest

from package import PROGRAMS, SUFFIX, build_archs, programs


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
