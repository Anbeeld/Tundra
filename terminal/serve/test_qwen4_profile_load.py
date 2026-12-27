"""The saved CUDA GGUF run config receives the calibrated expert profile at Load."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from serve.server import engine_args, refresh_qwen4_gguf_profile
from strata_control import qwen4_family as family


class LoadProfileTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name).resolve()
        self.profile = folder / family.GGUF_PROFILE_FILE
        self.cfg = {
            "cwd": str(folder), "arch": family.ARCH, "model_name": family.model_key("UD-Q4_K_XL"),
            "args": ["--native", str(folder / "trunk.gguf"), "--ple-gguf", str(folder / "ple.gguf"),
                     "--expert-profile", str(self.profile)],
        }
        family.write_uniform_profile(self.profile, env={family.STRP_PROFILE_ENV: "0"})

    def test_existing_uniform_profile_is_migrated(self):
        self.assertTrue(family.is_uniform_profile_file(self.profile))
        refresh_qwen4_gguf_profile(self.cfg, {})
        self.assertEqual(self.profile.read_bytes(), family.load_calibrated_profile())

    def test_existing_layer_major_profile_is_migrated(self):
        self.profile.write_bytes(family._layer_major_profile_bytes())
        self.assertTrue(family.is_layer_major_profile_file(self.profile))
        refresh_qwen4_gguf_profile(self.cfg, {})
        self.assertEqual(self.profile.read_bytes(), family.load_calibrated_profile())

    def test_legacy_tundra_qwen4_config_without_arch_is_migrated(self):
        self.profile.write_bytes(family._layer_major_profile_bytes())
        legacy_cfg = {k: v for k, v in self.cfg.items() if k != "arch"}
        legacy_cfg["model_name"] = "qwen4"
        refresh_qwen4_gguf_profile(legacy_cfg, {})
        self.assertEqual(self.profile.read_bytes(), family.load_calibrated_profile())

    def test_legacy_release_paths_match_the_native_argv_from_another_cwd(self):
        root = self.profile.parent
        for name in ("qwen4", "ud"):
            rel = Path("models") / name
            (root / rel).mkdir(parents=True)
            profile = root / rel / family.GGUF_PROFILE_FILE
            for style in ("relative", "absolute_trunk", "windows", "windows_profile"):
                with self.subTest(name=name, style=style):
                    def path(p):
                        if style == "windows" or (style == "windows_profile" and p == profile):
                            return str(p.relative_to(root)).replace("/", "\\")
                        if style == "relative" or p == profile:
                            return str(p.relative_to(root))
                        return str(p)

                    profile.write_bytes(family._layer_major_profile_bytes())
                    cfg = dict(model_name=name, cwd=str(root), backend="cuda", drafting="off",
                               args=["--pack", path(root / rel / "pack"), "--native", path(root / rel / "trunk40.gguf"),
                                     "--ple-gguf", path(root / rel / "ple.gguf"), "--expert-profile", path(profile)])
                    before = list(cfg["args"])
                    argv = engine_args(cfg, announce=False)
                    refresh_qwen4_gguf_profile(cfg, {})
                    self.assertEqual(cfg["args"], before)
                    self.assertEqual(root / argv[argv.index("--expert-profile") + 1], profile)
                    self.assertEqual(root / argv[argv.index("--native") + 1], root / rel / "trunk40.gguf")
                    self.assertEqual(profile.read_bytes(), family.load_calibrated_profile())

    def test_model_card_name_without_arch_is_migrated(self):
        cfg = {**self.cfg, "model_name": "qwen4-35b-a3b-gsq-rco-uncensored"}
        del cfg["arch"]
        self.profile.write_bytes(family._layer_major_profile_bytes())
        refresh_qwen4_gguf_profile(cfg, {})
        self.assertEqual(self.profile.read_bytes(), family.load_calibrated_profile())

    def test_no_guess_from_model_dir_or_ambiguous_or_overridden_flags(self):
        raw = family._layer_major_profile_bytes()
        self.profile.write_bytes(raw)
        base = {**self.cfg, "model_name": "qwen4", "model_dir": str(self.profile.parent)}
        del base["arch"]
        args = base["args"]
        for changes in ({"args": args[:-2]}, {"args": args[:-1]}, {"arch": "qwen4exp"},
                        {"model_name": "flash"}, {"args": args + ["--expert-profile", "custom.bin"]},
                        {"user_args": ["--native", "custom.gguf"]}, {"args": args + ["--model", "custom.strata"]}):
            with self.subTest(changes=changes):
                refresh_qwen4_gguf_profile({**base, **changes}, {})
                self.assertEqual(self.profile.read_bytes(), raw)

    def test_missing_managed_profile_is_published(self):
        self.profile.unlink()
        refresh_qwen4_gguf_profile(self.cfg, {})
        self.assertEqual(self.profile.read_bytes(), family.load_calibrated_profile())

    def test_off_switch_preserves_uniform_profile(self):
        refresh_qwen4_gguf_profile(self.cfg, {family.STRP_PROFILE_ENV: "0"})
        self.assertTrue(family.is_uniform_profile_file(self.profile))

    def test_custom_content_is_preserved(self):
        self.profile.write_bytes(b"the person's measured expert ranks")
        refresh_qwen4_gguf_profile(self.cfg, {})
        self.assertEqual(self.profile.read_bytes(), b"the person's measured expert ranks")

    def test_explicit_profile_override_is_preserved_even_if_uniform(self):
        self.cfg["user_args"] = ["--expert-profile", str(self.profile)]
        refresh_qwen4_gguf_profile(self.cfg, {})
        self.assertTrue(family.is_uniform_profile_file(self.profile))

    def test_profile_outside_managed_path_is_left_alone(self):
        self.cfg["args"][:2] = ["--native", str(self.profile.parent / "other" / "trunk.gguf")]
        refresh_qwen4_gguf_profile(self.cfg, {})
        self.assertTrue(family.is_uniform_profile_file(self.profile))

    def test_non_cuda_and_other_builds_are_unchanged(self):
        for backend in ("hip", "sycl", "metal"):
            with self.subTest(backend=backend):
                refresh_qwen4_gguf_profile({**self.cfg, "backend": backend}, {})
                self.assertTrue(family.is_uniform_profile_file(self.profile))
        refresh_qwen4_gguf_profile({**self.cfg, "model_name": family.model_key("Compact")}, {})
        self.assertTrue(family.is_uniform_profile_file(self.profile))

    def test_io_error_does_not_prevent_startup(self):
        with mock.patch.object(family, "ensure_gguf_profile", side_effect=PermissionError):
            refresh_qwen4_gguf_profile(self.cfg, {})
        self.assertTrue(family.is_uniform_profile_file(self.profile))
