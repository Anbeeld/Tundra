"""Offline installation of an SM86 component, with the real archive reader."""

import hashlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup
from strata_control import components, engine_component as ec


@unittest.skipIf(setup.WIN or setup.is_arm64(), "Linux x86_64 component")
class LinuxComponent(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        root = mock.patch.object(setup, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        self.archive = self.root / setup.PREBUILT_ASSET

    def pack(self, *, corrupt=False, extra=None):
        files = {"strata": b"engine", "terminal/VERSION": b"0.1.95\n", "strata-vision": b"reader"}
        manifest = dict(schema_version=ec.SCHEMA_VERSION, id=ec.COMPONENT_ID,
                        version=setup.PRODUCT_VERSION, build_id="test", platform="linux-x86_64",
                        backend="cuda", variant="cuda12", archs=["sm_86"], entrypoint="strata",
                        files=[dict(path=k, bytes=len(v), sha256=hashlib.sha256(v).hexdigest())
                               for k, v in files.items()])
        if corrupt:
            files["strata-vision"] = b"broken"
        if extra:
            files[extra] = b"unexpected"
        files[ec.MANIFEST] = json.dumps(manifest).encode()
        with tarfile.open(self.archive, "w:gz") as out:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.mode, info.size = 0o755, len(data)
                out.addfile(info, io.BytesIO(data))

    def test_asset_and_libraries(self):
        self.assertEqual(setup.PREBUILT_ASSET, f"shuntmod-{setup.PRODUCT_VERSION}-linux-x86_64-cuda12.8.tar.gz")
        self.assertEqual(setup.CUDA_WHEELS, ["nvidia-cublas-cu12==12.8.4.1", "nvidia-cuda-runtime-cu12==12.8.90"])
        self.pack()
        for toolkit in (13, 12):
            with self.subTest(toolkit=toolkit):
                dest = setup.get_prebuilt(str(self.root), {"arch": 86}, "gpu", toolkit=toolkit)
                self.assertEqual(dest, setup.engine_dir(toolkit))
                meta = json.loads((dest / "BUILD.json").read_text())
                self.assertEqual((meta["version"], meta["release"]), ("0.1.95", setup.PRODUCT_VERSION))
                self.assertEqual(setup.prebuilt_vision(meta, {"arch": 86}, "gpu"), "gpu")
                with mock.patch.object(setup, "pip_install") as pip:
                    setup.pip_cuda_libs(toolkit)
                    self.assertEqual(pip.call_args.args[0], setup.CUDA_WHEELS)
                with mock.patch.object(setup, "cuda_lib_dirs", return_value=[]) as libs:
                    setup.engine_lib_dirs(dest, toolkit)
                    libs.assert_called_once_with(12)

    def test_product_tag_not_engine_build(self):
        with mock.patch.object(setup, "_urlopen", return_value=io.BytesIO()) as head, \
                mock.patch.object(setup, "download", side_effect=OSError("stop before download")):
            with self.assertRaises(OSError):
                setup.get_prebuilt(setup.PREBUILT_URL, {"arch": 86}, "gpu")
        self.assertEqual(head.call_args.args[0].full_url,
                         setup.PREBUILT_TAG_URL.format(version=setup.PRODUCT_VERSION) + setup.PREBUILT_ASSET)

    def test_corrupt_companion_rejected(self):
        self.pack(corrupt=True)
        with self.assertRaises(ec.IntegrityProblem):
            setup.get_prebuilt(str(self.root), {"arch": 86}, "gpu")
        self.assertFalse((setup.engine_dir() / "strata").exists())

    def test_unsafe_path_rejected(self):
        self.pack(extra="../escape")
        with self.assertRaises(components.UnsafeArchive):
            setup.get_prebuilt(str(self.root), {"arch": 86}, "gpu")
        self.assertFalse((setup.engine_dir() / "escape").exists())
