import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import modular_spills as ms

SMS = {"sm_86"}


def row(tu, stack=0, stores=0, loads=0):
    return {"tu": tu, "sm": "sm_86", "entry_function": "kernel", "stack_frame_bytes": stack,
            "spill_stores_bytes": stores, "spill_loads_bytes": loads}


class ModularSpills(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.engine = Path(scratch.name).resolve() / "engine"
        self.roots = [self.engine / part for part in ms.SCOPE]
        self.kernel = str(self.engine / "src/modular/parallel/shard.cu")
        self.tp = str(self.engine / "src/tp/comm.cu")
        self.legacy = str(self.engine / "src/kernels/cuda/iq_kernels.cu")

    def test_scope_is_the_modular_tree_only(self):
        for tu in (self.kernel, self.tp, str(self.engine / "tests/modular/gpu_plugins_test.cu")):
            self.assertTrue(ms.in_scope(tu, self.roots))
        for tu in (self.legacy, str(self.engine / "src/modular_old/x.cu"), str(self.engine.parent / "src/tp/x.cu")):
            self.assertFalse(ms.in_scope(tu, self.roots))

    def test_host_only_closure_has_no_cuda_objects(self):
        self.assertEqual(ms.cuda_objects("/usr/bin/c++ -c core.cpp -o core.o\n"), {})

    def test_cuda_object_needs_a_receipt_launcher(self):
        tracked = f"python3 /repo/tools/ampere_gate/capture.py /cuda/bin/nvcc -c {self.kernel} -o shard.o\n"
        self.assertEqual(ms.cuda_objects(tracked), {Path("shard.o"): self.kernel})
        with self.assertRaises(ValueError):
            ms.cuda_objects(f"/cuda/bin/nvcc -c {self.kernel} -o shard.o\n")

    def test_stack_frame_policy(self):
        clean, frame, spill = row(self.kernel), row(self.kernel, stack=64), row(self.kernel, stores=8, loads=8)
        self.assertEqual(ms.violations([clean, frame, spill]), [frame, spill])
        self.assertEqual(ms.violations([clean, frame, spill], stack_frames=False), [spill])

    def audit(self, products, modular, rows, **kwargs):
        def verify(obj, tu, sms, tool):
            self.assertEqual((sms, tool), (SMS, "cuobjdump"))
            if rows[obj] is None:
                raise ValueError("stale object or truncated log")
            return [dict(item) for item in rows[obj]], None

        with patch.object(ms.gate, "verify", side_effect=verify):
            return ms.audit(products, modular, self.roots, SMS, "cuobjdump", **kwargs)

    def test_clean_modular_objects_pass_and_legacy_spills_are_left_to_spillgate(self):
        a, b, old = Path("a.o"), Path("b.o"), Path("old.o")
        products = {a: self.kernel, b: self.tp, old: self.legacy}
        result = self.audit(products, {a: self.kernel, b: self.tp}, {a: [row(self.kernel)], b: [row(self.tp)]})
        self.assertTrue(result["passed"])
        self.assertEqual((result["objects"], result["entries"]), (2, 2))

    def test_object_outside_the_spillgate_closure_fails(self):
        a, b = Path("a.o"), Path("b.o")
        result = self.audit({a: self.kernel}, {a: self.kernel, b: self.tp}, {a: [row(self.kernel)], b: [row(self.tp)]})
        self.assertFalse(result["passed"])
        self.assertEqual(result["outside_spillgate"], ["b.o"])
        self.assertEqual(result["objects"], 2)

    def test_spill_and_stack_frame_fail(self):
        a = Path("a.o")
        for bad in (row(self.kernel, stores=16, loads=16), row(self.kernel, stack=32)):
            result = self.audit({a: self.kernel}, {a: self.kernel}, {a: [row(self.kernel), bad]})
            self.assertFalse(result["passed"])
            self.assertEqual(result["violations"], [bad])
        frame = row(self.kernel, stack=32)
        result = self.audit({a: self.kernel}, {a: self.kernel}, {a: [frame]}, stack_frames=False)
        self.assertTrue(result["passed"])
        self.assertEqual(result["stack_frame_entries"], [frame])

    def test_unverifiable_object_fails(self):
        a = Path("a.o")
        result = self.audit({a: self.kernel}, {a: self.kernel}, {a: None})
        self.assertFalse(result["passed"])
        self.assertIn("stale object", result["errors"][0])

    def test_modular_kernel_linked_only_into_a_product_is_still_strict(self):
        a = Path("strata-hy4.dir/comm.o")
        bad = row(self.tp, loads=4)
        result = self.audit({a: self.tp}, {}, {a: [bad]})
        self.assertFalse(result["passed"])
        self.assertEqual(result["violations"], [bad])

    def test_command_line_reports_and_exits(self):
        commands = {
            ("ampere-products",): f"python3 capture.py nvcc -c {self.legacy} -o old.o\n",
            ("shuntmod_core",): "c++ -c core.cpp -o core.o\n",
        }
        old = os.getcwd()
        os.chdir(self.engine.parent)
        try:
            with patch.object(ms.subprocess, "check_output",
                              side_effect=lambda cmd, text: commands[tuple(cmd[3:])]):
                code = ms.main(["--cuobjdump", "cuobjdump", "--arch", "86-real",
                                "--source", str(self.engine), "shuntmod_core"])
            report = json.loads(Path("modular-spills.json").read_text())
        finally:
            os.chdir(old)
        self.assertEqual(code, 0)
        self.assertEqual((report["passed"], report["objects"], report["stack_frames"]), (True, 0, "reject"))

    def test_broken_build_graph_fails_closed(self):
        old = os.getcwd()
        os.chdir(self.engine.parent)
        try:
            with patch.object(ms.subprocess, "check_output",
                              return_value=f"nvcc -c {self.kernel} -o shard.o\n"):
                code = ms.main(["--cuobjdump", "cuobjdump", "--arch", "86-real", "--source", str(self.engine)])
            report = json.loads(Path("modular-spills.json").read_text())
        finally:
            os.chdir(old)
        self.assertEqual(code, 1)
        self.assertEqual(report["errors"], ["untracked nvcc invocation"])


if __name__ == "__main__":
    sys.exit(unittest.main())
