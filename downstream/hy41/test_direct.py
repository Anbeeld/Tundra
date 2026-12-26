"""Host-only checks for direct Hy4.1 startup and projection inputs."""
import json
from pathlib import Path
import os
import struct
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("cards", (1, 2, 4))
def test_launch(tmp_path, cards):
    weights = tmp_path / "weights"
    for name in ("Maya-S/test-00001-of-00002.gguf", "Engram/test-00002-of-00002.gguf_file",
                 "Engram/scales.bf16", "mmproj-Hy4.1-flash-bf16.gguf", "Hy4.1-flash-DFly2.1-Q8_0.gguf"):
        file = weights / name
        file.parent.mkdir(exist_ok=True, parents=True)
        file.touch()
    (tmp_path / "direction.bin").touch()
    env = dict(os.environ, SHUNTMOD=str(tmp_path), CUDA_VISIBLE_DEVICES=",".join(str(i) for i in range(cards)))
    env.pop("ENGINE", None)
    for binary in ("strata", "shuntmod"):
        exe = tmp_path / (binary + ".exe" if os.name == "nt" else binary)
        exe.touch(mode=0o755)
        launcher, = (ROOT / "configs").glob(f"hy41-{cards}gpu-*.sh")
        command = [sys.executable, ROOT / "configs/launch.py", str(cards)] if os.name == "nt" else ["sh", launcher]
        cfg = json.loads(subprocess.check_output(
            [*command, "--print-config", "--weights", "weights", "--cvec", "direction.bin",
             "--cvec-scale", "0.85", "--cvec-layers", "2:40"], cwd=tmp_path, env=env))
        assert cfg["exe"] == str(exe)
        assert cfg["args"][-6:] == ["--cvec", str(tmp_path / "direction.bin"), "--cvec-scale", "0.85",
                                    "--cvec-layers", "2:40"]
        assert "--vision-shard" in cfg["args"] and cfg["args"][cfg["args"].index("--draft-max")+1] == "7"
        assert cfg["env"]["SHUNTMOD_HY4_FLASH_DFLY_GRAPH"] == "1"


@pytest.fixture(scope="module")
def loader(tmp_path_factory):
    out = tmp_path_factory.mktemp("direct") / "loader"
    source = r"""
#include "cvec_load.hpp"
int main(int argc, char** argv) {
    try {
        strata::hy41_flash::CvecFile f(argv[1], argv[2], argv[3]);
        for (auto& row : f.rows) printf("%zu ", row.size() / f.width);
        return 0;
    } catch (const std::exception&) { return 1; }
}
"""
    if os.name == "nt":
        cpp = out.with_suffix(".cpp")
        cpp.write_text(source, encoding="utf-8")
        subprocess.run(["cl", "/nologo", "/std:c++17", "/EHsc", "/I", ROOT / "engine/include",
                        "/I", ROOT / "downstream/hy41/include", "/I", ROOT / "downstream/hy41/src/hy4flash_gguf",
                        cpp], cwd=out.parent, check=True)
        return out.with_suffix(".exe")
    subprocess.run(["c++", "-std=c++17", "-I", ROOT / "engine/include", "-I", ROOT / "downstream/hy41/include",
                    "-I", ROOT / "downstream/hy41/src/hy4flash_gguf", "-x", "c++", "-", "-o", out],
                   input=source, text=True, check=True)
    return out


def string(value):
    return struct.pack("<Q", len(value)) + value.encode()


@pytest.mark.parametrize("rank", (1, 3))
def test_cvec(tmp_path, loader, rank):
    legacy = rank == 1
    path = tmp_path / ("direction.bin" if legacy else "direction.gguf")
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1 if legacy else 42, 2 if legacy else 1)
    header += string("general.architecture") + struct.pack("<I", 8) + string("controlvector")
    if legacy:
        header += string("maya.ablate.fit_layer") + struct.pack("<II", 4, 7)
    body = bytearray()
    for layer in ([1] if legacy else range(42)):
        header += string(f"direction.{layer}") + struct.pack("<IQQIQ", 2, 3072, rank, 0, len(body))
        for i in range(rank):
            row = bytearray(3072 * 4)
            struct.pack_into("<f", row, 4 * i, 2.0)
            body.extend(row)
    path.write_bytes(header + bytes(-len(header) % 32) + body)
    assert list(map(int, subprocess.check_output([loader, path, "1", "2:40"]).split())) == [0, 0]+[rank]*39+[0]
    for gain, span in [("nan", "1:41"), ("1", "0:42"), ("1", "3:1"), ("1", "0:1x")]:
        assert subprocess.call([loader, path, gain, span]) == 1
    path.write_bytes(path.read_bytes()[:-4])
    assert subprocess.call([loader, path, "1", "0:41"]) == 1
