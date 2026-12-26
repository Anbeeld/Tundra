import os
import pytest

from package import PROGRAMS, SUFFIX, programs


@pytest.mark.parametrize("nano,glimmer", [(False, False), (True, False), (False, True), (True, True)])
def test_companions_follow_build_flags(tmp_path, nano, glimmer):
    cache = tmp_path / "CMakeCache.txt"
    defaults = [tmp_path / (p + SUFFIX) for p in PROGRAMS]
    assert programs(tmp_path) == defaults
    # Leftovers from an earlier build must never enter an unrelated archive.
    for sub, probe in (("nemochonk", "shuntmod-nano-tp-probe"), ("glimmer/sm86", "shuntmod-glimmer-tp-probe")):
        (tmp_path / sub).mkdir(parents=True)
        (tmp_path / sub / (probe + SUFFIX)).touch()
    cache.write_text(
        f"STRATA_NANO_SM86:BOOL={'ON' if nano else 'OFF'}\n"
        f"STRATA_GLIMMER_SM86:BOOL={'ON' if glimmer else 'OFF'}\n"
    )
    expected = defaults.copy()
    if nano:
        expected.extend(tmp_path / "nemochonk" / (name + SUFFIX) for name in ("shuntmod-nemochonk-sm86", "shuntmod-nano-tp-probe"))
    if glimmer and os.name != "nt":
        expected.extend(tmp_path / "glimmer/sm86" / name for name in ("shuntmod-glimmer-sm86", "shuntmod-glimmer-tp-probe"))
    assert programs(tmp_path) == expected
