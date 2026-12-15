from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from colab_comfyui.env_manager import (
    GPUInfo,
    choose_vram_args,
    compute_env_abi_tag,
    hash_requirements_files,
    restore_venv_snapshot,
    save_venv_snapshot,
    venv_python_path,
)


class TestEnvManager(unittest.TestCase):
    def test_choose_vram_args(self) -> None:
        self.assertEqual(choose_vram_args("auto", GPUInfo("CPU", 0.0, 0.0, False)), ["--cpu"])
        self.assertEqual(choose_vram_args("auto", GPUInfo("GTX 1070", 8.0, 7.5, True)), ["--lowvram"])
        self.assertEqual(choose_vram_args("auto", GPUInfo("Tesla T4", 15.0, 14.5, True)), [])
        self.assertEqual(choose_vram_args("normalvram", GPUInfo("Tesla T4", 15.0, 14.5, True)), [])
        self.assertEqual(choose_vram_args("auto", GPUInfo("NVIDIA L4", 24.0, 23.0, True)), [])
        self.assertEqual(choose_vram_args("auto", GPUInfo("A100", 40.0, 39.0, True)), [])
        self.assertEqual(choose_vram_args("highvram", GPUInfo("Tesla T4", 15.0, 14.5, True)), ["--highvram"])
        self.assertEqual(choose_vram_args("lowvram", GPUInfo("A100", 40.0, 39.0, True)), ["--lowvram"])

    def test_compute_env_abi_tag(self) -> None:
        tag = compute_env_abi_tag("colab_overlay")
        self.assertTrue(tag.startswith("colab_overlay_py"))

    def test_hash_requirements_files_detects_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "requirements.txt"
            p.write_text("einops==0.8.0\n", encoding="utf-8")
            h1 = hash_requirements_files([p])
            h2 = hash_requirements_files([p])
            self.assertEqual(h1, h2)
            p.write_text("einops==0.8.1\n", encoding="utf-8")
            h3 = hash_requirements_files([p])
            self.assertNotEqual(h1, h3)

    def test_venv_snapshot_save_and_restore_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            venv_dir = root / "runtime" / ".venv"
            py_path = venv_python_path(venv_dir)
            py_path.parent.mkdir(parents=True)
            py_path.write_text("fake python binary", encoding="utf-8")
            marker = venv_dir / ".colab_comfyui_env_state.json"
            marker.write_text('{"fingerprint": "abc123"}', encoding="utf-8")

            snap_dir = root / "drive_env" / "venv_snapshots"
            # Force pure-Python tar.gz path so test works identically on Windows & Linux
            with mock.patch("colab_comfyui.env_manager.shutil.which", return_value=None):
                archive = save_venv_snapshot(venv_dir, snap_dir, "colab_overlay_py312_torch25_x86_64")
                self.assertTrue(archive.is_file())
                self.assertTrue(archive.name.endswith(".tar.gz"))

                # Remove local venv and restore from archive
                py_path.unlink()
                marker.unlink()
                ok = restore_venv_snapshot(venv_dir, snap_dir, "colab_overlay_py312_torch25_x86_64")
                self.assertTrue(ok)
                self.assertTrue(py_path.is_file())
                self.assertIn("abc123", marker.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
