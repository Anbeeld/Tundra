import os
import pytest

from package import PROGRAMS, programs


@pytest.mark.skipif(os.name == "nt", reason="SM86 companion programs are Linux-only")
@pytest.mark.parametrize("nano,glimmer", [(False, False), (True, False), (False, True), (True, True)])
def test_companions_follow_build_flags(tmp_path, nano, glimmer):
    cache = tmp_path / "CMakeCache.txt"
    defaults = [tmp_path / p for p in PROGRAMS]
    assert programs(tmp_path) == defaults
    # Leftovers from an earlier build must never enter an unrelated archive.
    for sub, probe in (("nemochonk", "nc_tp_probe"), ("glimmer/sm86", "tp_probe")):
        (tmp_path / sub).mkdir(parents=True)
        (tmp_path / sub / probe).touch()
    cache.write_text(
        f"STRATA_NANO_SM86:BOOL={'ON' if nano else 'OFF'}\n"
        f"STRATA_GLIMMER_SM86:BOOL={'ON' if glimmer else 'OFF'}\n"
    )
    expected = defaults.copy()
    if nano:
        expected.extend(tmp_path / "nemochonk" / name for name in ("strata-nemochonk-sm86", "nc_tp_probe"))
    if glimmer:
        expected.extend(tmp_path / "glimmer/sm86" / name for name in ("strata-glimmer-sm86", "tp_probe"))
    assert programs(tmp_path) == expected
