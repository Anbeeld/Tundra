"""The front end can locate a bundled engine before any model is loaded."""

import runpy
import shutil
from pathlib import Path


def test_runner_in_archive_and_checkout(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[2] / "engine/src/glimmer/sm86"
    archive = tmp_path / "unpacked"
    archive.mkdir()
    for name in ("glimmer_serve.py", "glimmer_protocol.py"):
        shutil.copy2(src / name, archive)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(archive))
    choose = runpy.run_path(str(archive / "glimmer_serve.py"))["default_runner"]
    assert choose() == Path("build/glimmer/sm86/shuntmod-glimmer-sm86")
    bundled = archive / "strata-glimmer-sm86"
    bundled.touch()
    assert choose() == bundled
    preferred = archive / "shuntmod-glimmer-sm86"
    preferred.touch()
    assert choose() == preferred
