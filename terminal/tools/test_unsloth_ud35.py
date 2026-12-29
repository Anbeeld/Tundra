"""Unit tests for Unsloth UD3.5 Python support (iq_pack asym, drafting.py arch=dflash GGUF, configs/prepare.py)."""
import importlib.util
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
TERMINAL = ROOT / "terminal"
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import drafting  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_gguf(path: Path, kvs: list[tuple[str, int, object]], tensors: list[tuple[str, list[int], int, bytes]],
                *, magic: bytes = b"GGUF", version: int = 3, truncate: int = 0) -> None:
    out = bytearray()
    out += magic
    out += struct.pack("<IQQ", version, len(tensors), len(kvs))

    def put_str(s: str) -> None:
        b = s.encode("utf-8")
        out.extend(struct.pack("<Q", len(b)))
        out.extend(b)

    for key, vtype, val in kvs:
        put_str(key)
        out.extend(struct.pack("<I", vtype))
        if vtype == 8:
            put_str(str(val))
        elif vtype in (4, 5):
            out.extend(struct.pack("<I", int(val)))
        elif vtype == 6:
            out.extend(struct.pack("<f", float(val)))
        elif vtype == 7:
            out.extend(struct.pack("<B", 1 if val else 0))
        elif vtype == 9:
            arr = list(val)
            out.extend(struct.pack("<IQ", 4, len(arr)))
            for x in arr:
                out.extend(struct.pack("<I", int(x)))
        else:
            raise ValueError(f"unsupported test GGUF kv type {vtype}")

    off = 0
    for name, shape, ttype, payload in tensors:
        put_str(name)
        out.extend(struct.pack("<I", len(shape)))
        for d in shape:
            out.extend(struct.pack("<Q", int(d)))
        out.extend(struct.pack("<IQ", ttype, off))
        off = (off + len(payload) + 31) & ~31

    while len(out) & 31:
        out.append(0)
    for _name, _shape, _ttype, payload in tensors:
        out.extend(payload)
        while len(out) & 31:
            out.append(0)
    if truncate > 0:
        del out[-truncate:]
    path.write_bytes(bytes(out))


class TestUnslothUd35Python(unittest.TestCase):
    def test_drafting_accepts_arch_dflash_gguf_and_rejects_bad(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good = root / "dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
            _write_gguf(
                good,
                [
                    ("general.architecture", 8, "dflash"),
                    ("dflash.block_count", 4, 5),
                    ("dflash.embedding_length", 4, 2560),
                    ("dflash.target_layers", 9, [20, 24, 28, 32, 36]),
                    ("dflash.attention.causal", 7, True),
                    ("tokenizer.ggml.mask_token_id", 4, 128003),
                ],
                [
                    ("selector_predecessor.weight", [256, 248320], 12, b"\x00" * ((1 << 20) + 64)),
                ],
            )
            self.assertTrue(drafting.custom_pack_ok(good))
            tgt = drafting.pack_target(pack=good)
            self.assertEqual(tgt["hidden"], 2560)
            self.assertEqual(tgt["taps"], (19, 23, 27, 31, 35))

            too_many_layers = root / "dflash-9layers.gguf"
            _write_gguf(
                too_many_layers,
                [
                    ("general.architecture", 8, "dflash"),
                    ("dflash.block_count", 4, 9),
                    ("dflash.embedding_length", 4, 2560),
                    ("dflash.target_layers", 9, [20, 24, 28, 32, 36]),
                    ("dflash.attention.causal", 7, True),
                    ("tokenizer.ggml.mask_token_id", 4, 128003),
                ],
                [
                    ("selector_predecessor.weight", [256, 248320], 12, b"\x00" * ((1 << 20) + 64)),
                ],
            )
            self.assertFalse(drafting.custom_pack_ok(too_many_layers))

            bad_arch = root / "not-dflash.gguf"
            _write_gguf(
                bad_arch,
                [
                    ("general.architecture", 8, "qwen3moe"),
                    ("qwen3moe.embedding_length", 4, 2560),
                ],
                [("dummy", [256, 256], 12, b"\x00" * ((1 << 20) + 64))],
            )
            self.assertFalse(drafting.custom_pack_ok(bad_arch))

            tiny = root / "tiny.gguf"
            _write_gguf(
                tiny,
                [
                    ("general.architecture", 8, "dflash"),
                    ("dflash.embedding_length", 4, 2560),
                    ("dflash.target_layers", 9, [20, 24, 28, 32, 36]),
                ],
                [("selector_predecessor.weight", [256, 248320], 12, b"\x00" * 64)],
            )
            self.assertFalse(drafting.custom_pack_ok(tiny))

            bad_magic = root / "corrupt.gguf"
            bad_magic.write_bytes(b"NOPE" + b"\x00" * ((1 << 20) + 64))
            self.assertFalse(drafting.custom_pack_ok(bad_magic))

    def test_prepare_find_dflash(self):
        prepare = _load_module("tundra_test_prepare", ROOT / "configs" / "prepare.py")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertIsNone(prepare._find_dflash(root, required=False))
            with self.assertRaises(ValueError):
                prepare._find_dflash(root, required=True)

            mtp = root / "MTP"
            mtp.mkdir()
            q8 = mtp / "dflash-Qwen4-35B-A3B-Q8_0.gguf"
            q8.write_bytes(b"GGUF")
            self.assertEqual(prepare._find_dflash(root, required=True), str(q8))

            q4 = mtp / "dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
            q4.write_bytes(b"GGUF")
            # Optional lookup prefers Q4_K_M when both exist; required lookup flags ambiguity
            self.assertEqual(prepare._find_dflash(root, required=False), str(q4))
            with self.assertRaises(ValueError):
                prepare._find_dflash(root, required=True)

            pack = root / "dflash2-q4_0-sel4.pack"
            pack.write_bytes(b"DF2P")
            # Direct .pack wins over MTP/*.gguf
            self.assertEqual(prepare._find_dflash(root, required=True), str(pack))

            with self.assertRaises(ValueError):
                prepare.prepare("ud", drafting="bogus")

    def test_iq_pack_asymmetric_vs_symmetric_manifest(self):
        try:
            iq_pack = _load_module("tundra_test_iq_pack", TERMINAL / "tools" / "iq_pack.py")
        except ModuleNotFoundError as exc:
            self.skipTest(f"optional dependency missing: {exc}")

        class FakeFile:
            def __init__(self, data_start=4096):
                self.metadata = {}
                self.data_start = data_start

        class FakeTensor:
            def __init__(self, shape, type_id, type_name, nbytes, offset):
                self.shape = shape
                self.type_id = type_id
                self.type_name = type_name
                self._nbytes = nbytes
                self.offset = offset

            def expected_bytes(self):
                return self._nbytes

        class FakeModel:
            def __init__(self, where):
                self.files = [FakeFile()]
                self.where = where

        src = Path("/tmp/model-00001-of-00002.gguf")
        ff = FakeFile(4096)

        # 1. Symmetric model emits native_experts v3 with single gu_type column
        sym_where = {
            "blk.0.ffn_gate_inp.weight": (ff, FakeTensor([2560, 4], 30, "BF16", 20480, 0), None, src),
            "blk.0.ffn_gate_exps.weight": (ff, FakeTensor([2560, 512, 4], 17, "IQ2_XS", 4 * 512 * 740, 100), None, src),
            "blk.0.ffn_up_exps.weight": (ff, FakeTensor([2560, 512, 4], 17, "IQ2_XS", 4 * 512 * 740, 200), None, src),
            "blk.0.ffn_down_exps.weight": (ff, FakeTensor([512, 2560, 4], 2, "Q4_0", 4 * 2560 * 288, 300), None, src),
        }
        res_sym = iq_pack.expert_layout(FakeModel(sym_where), src)
        self.assertIsInstance(res_sym, tuple)
        _, txt_sym, n_exp, total_sym = res_sym
        self.assertEqual(n_exp, 4)
        self.assertTrue(txt_sym.startswith("# strata native experts v3:"))
        self.assertIn("\n0 17 2 0 ", txt_sym)
        self.assertEqual(total_sym, 4 * (512 * 740 + 512 * 740 + 2560 * 288))

        # 2. Asymmetric layers emit v4 with gate_type,up_type and exact per-role blob bytes
        asym_where = {
            "blk.0.ffn_gate_inp.weight": (ff, FakeTensor([2560, 4], 30, "BF16", 20480, 0), None, src),
            "blk.0.ffn_gate_exps.weight": (ff, FakeTensor([2560, 512, 4], 19, "IQ1_S", 4 * 512 * 500, 100), None, src),
            "blk.0.ffn_up_exps.weight": (ff, FakeTensor([2560, 512, 4], 17, "IQ2_XS", 4 * 512 * 740, 200), None, src),
            "blk.0.ffn_down_exps.weight": (ff, FakeTensor([512, 2560, 4], 16, "IQ2_XXS", 4 * 2560 * 132, 300), None, src),
            "blk.1.ffn_gate_inp.weight": (ff, FakeTensor([2560, 4], 30, "BF16", 20480, 400), None, src),
            "blk.1.ffn_gate_exps.weight": (ff, FakeTensor([2560, 512, 4], 29, "IQ1_M", 4 * 512 * 560, 500), None, src),
            "blk.1.ffn_up_exps.weight": (ff, FakeTensor([2560, 512, 4], 17, "IQ2_XS", 4 * 512 * 740, 600), None, src),
            "blk.1.ffn_down_exps.weight": (ff, FakeTensor([512, 2560, 4], 16, "IQ2_XXS", 4 * 2560 * 132, 700), None, src),
        }
        res_asym = iq_pack.expert_layout(FakeModel(asym_where), src)
        self.assertIsInstance(res_asym, tuple)
        _, txt_asym, _, total_asym = res_asym
        self.assertTrue(txt_asym.startswith("# strata native experts v4:"))
        blob0 = 512 * 500 + 512 * 740 + 2560 * 132
        blob1 = 512 * 560 + 512 * 740 + 2560 * 132
        self.assertIn(f"\n0 19,17 16 0 {blob0} ", txt_asym)
        self.assertIn(f"\n1 29,17 16 {4 * blob0} {blob1} ", txt_asym)
        self.assertEqual(total_asym, 4 * (blob0 + blob1))

        # 3. Mismatched gate/up shapes are rejected
        bad_shape = dict(asym_where)
        bad_shape["blk.0.ffn_up_exps.weight"] = (ff, FakeTensor([2560, 256, 4], 17, "IQ2_XS", 4 * 256 * 740, 200), None, src)
        err = iq_pack.expert_layout(FakeModel(bad_shape), src)
        self.assertIsInstance(err, str)
        self.assertIn("differ in shape", err)


if __name__ == "__main__":
    unittest.main()
