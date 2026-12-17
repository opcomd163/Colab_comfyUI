from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from colab_comfyui.config import DRIVE_SUBDIRS, MODEL_SUBDIRS, load_config
from colab_comfyui.drive_layout import (
    LinkReport,
    bind_comfyui_to_drive,
    collect_bundle_model_urls,
    ensure_drive_layout,
    render_extra_model_paths_yaml,
    stage_hot_models_to_ssd,
)
from colab_comfyui.runner import ComfyUIRunner


class TestConfigAndDriveLayout(unittest.TestCase):
    def test_load_config_merge_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "comfyui.config.json"
            local = root / "comfyui.local.json"
            base.write_text(
                json.dumps({"drive_root_name": "BaseRoot", "comfyui": {"port": 8188}}),
                encoding="utf-8",
            )
            local.write_text(
                json.dumps({"comfyui": {"port": 9000}, "tunnel": {"provider": "ngrok"}}),
                encoding="utf-8",
            )
            cfg = load_config(
                config_path=base,
                local_override_path=local,
                overrides={"comfyui": {"vram_mode": "lowvram"}},
            )
            self.assertEqual(cfg.drive_root_name, "BaseRoot")
            self.assertEqual(cfg.comfyui.port, 9000)
            self.assertEqual(cfg.comfyui.vram_mode, "lowvram")
            self.assertEqual(cfg.tunnel.provider, "ngrok")

    def test_ensure_drive_layout_creates_all_dirs_and_guides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            drive_root = Path(tmp) / "Colab_ComfyUI"
            created = ensure_drive_layout(drive_root, write_guides=True)
            self.assertGreaterEqual(len(created), len(DRIVE_SUBDIRS))
            for rel in DRIVE_SUBDIRS:
                self.assertTrue((drive_root / rel).is_dir(), f"Missing dir: {rel}")
            for model_sub in MODEL_SUBDIRS:
                self.assertTrue((drive_root / "models" / model_sub).is_dir())
            self.assertTrue((drive_root / "README.txt").is_file())
            self.assertTrue((drive_root / "models" / "README.txt").is_file())
            self.assertTrue((drive_root / "env" / "README.txt").is_file())
            # Idempotent second call
            created_again = ensure_drive_layout(drive_root, write_guides=True)
            self.assertEqual(created_again, [])

    def test_render_extra_model_paths_yaml_modes(self) -> None:
        drive_models = Path("/content/drive/MyDrive/Colab_ComfyUI/models")
        yaml_symlink = render_extra_model_paths_yaml(drive_models, include_drive_models=False)
        self.assertIn("google_drive_crossmap:", yaml_symlink)
        self.assertNotIn("google_drive_comfyui:", yaml_symlink)

        yaml_full = render_extra_model_paths_yaml(
            drive_models,
            include_drive_models=True,
            extra_roots=["/content/drive/MyDrive/AI-models"],
        )
        self.assertIn("google_drive_comfyui:", yaml_full)
        self.assertIn("loras: loras/", yaml_full)
        self.assertIn("extra_drive_root_1:", yaml_full)

    def test_stage_hot_models_to_ssd_and_space_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive_models = root / "drive_models"
            staged_dir = root / "staged"
            (drive_models / "checkpoints").mkdir(parents=True)
            sample = drive_models / "checkpoints" / "demo.safetensors"
            sample.write_bytes(b"0" * 4096)

            staged, skipped = stage_hot_models_to_ssd(
                drive_models,
                staged_dir,
                ["checkpoints/demo.safetensors", "checkpoints/missing.safetensors"],
                min_free_ssd_gb=0.0001,
            )
            self.assertEqual(len(staged), 1)
            self.assertEqual(staged[0].read_bytes(), b"0" * 4096)
            self.assertEqual(len(skipped), 1)
            self.assertIn("missing.safetensors", skipped[0])

            # Space guard blocks copy when free space is below min_free_ssd_gb
            sample2 = drive_models / "checkpoints" / "huge.safetensors"
            sample2.write_bytes(b"1" * 2048)
            staged2, skipped2 = stage_hot_models_to_ssd(
                drive_models,
                staged_dir,
                ["checkpoints/huge.safetensors"],
                min_free_ssd_gb=999999.0,
            )
            self.assertEqual(staged2, [])
            self.assertEqual(len(skipped2), 1)
            self.assertIn("剩余空间不足", skipped2[0])

    def test_stage_hot_models_parallel_and_cumulative_space_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive_models = root / "drive_models"
            staged_dir = root / "staged"
            (drive_models / "loras").mkdir(parents=True)
            names = ["a.safetensors", "b.safetensors", "c.safetensors"]
            for idx, name in enumerate(names):
                (drive_models / "loras" / name).write_bytes(bytes([idx + 1]) * 1024)

            staged, skipped = stage_hot_models_to_ssd(
                drive_models,
                staged_dir,
                [f"loras/{n}" for n in names],
                min_free_ssd_gb=0.0,
                max_workers=3,
            )
            self.assertEqual([p.name for p in staged], names)
            self.assertEqual(skipped, [])
            self.assertEqual(list((staged_dir / "loras").glob("*.part")), [])

            # Cumulative budget only allows 2 of 3 files (2500 bytes free, 0 reserve)
            staged_dir2 = root / "staged2"
            with mock.patch("colab_comfyui.drive_layout.shutil.disk_usage", return_value=mock.Mock(free=2500)):
                staged2, skipped2 = stage_hot_models_to_ssd(
                    drive_models,
                    staged_dir2,
                    [f"loras/{n}" for n in names],
                    min_free_ssd_gb=0.0,
                    max_workers=3,
                )
            self.assertEqual(len(staged2), 2)
            self.assertEqual(len(skipped2), 1)
            self.assertIn("c.safetensors", skipped2[0])

    def test_bundle_url_collection_direct_hydration_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive_root = root / "Colab_ComfyUI"
            b1 = drive_root / "env" / "workflow_bundles" / "old-bundle"
            b2 = drive_root / "env" / "workflow_bundles" / "new-bundle"
            b1.mkdir(parents=True)
            b2.mkdir(parents=True)
            (b1 / "env_lock.json").write_text(
                json.dumps(
                    {
                        "saved_at": "2026-12-16T01:00:00+00:00",
                        "models": [
                            {"rel_path": "vae/ae.safetensors", "url": "https://example.org/old-ae.safetensors"},
                            {"rel_path": "loras/insecure.safetensors", "url": "http://example.org/insecure.safetensors"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (b2 / "env_lock.json").write_text(
                json.dumps(
                    {
                        "saved_at": "2026-12-16T02:00:00+00:00",
                        "models": [
                            {"rel_path": "vae/ae.safetensors", "url": "https://example.org/new-ae.safetensors"},
                            {"directory": "diffusion_models", "rel_name": "m.safetensors", "url": "https://example.org/m.safetensors"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            urls = collect_bundle_model_urls(drive_root)
            self.assertEqual(urls["vae/ae.safetensors"], "https://example.org/new-ae.safetensors")
            self.assertEqual(urls["diffusion_models/m.safetensors"], "https://example.org/m.safetensors")
            self.assertNotIn("loras/insecure.safetensors", urls)

            drive_models = drive_root / "models"
            (drive_models / "vae").mkdir(parents=True)
            (drive_models / "diffusion_models").mkdir(parents=True)
            ae_bytes = b"A" * 70000
            m_bytes = b"M" * 70000
            (drive_models / "vae" / "ae.safetensors").write_bytes(ae_bytes)
            (drive_models / "diffusion_models" / "m.safetensors").write_bytes(m_bytes)
            staged_dir = root / "staged"

            def fake_direct(url: str, tmp_path: Path, expected_size: int, st: os.stat_result) -> bool:
                if "new-ae" in url:
                    tmp_path.write_bytes(ae_bytes)
                    os.utime(tmp_path, ns=(st.st_atime_ns, st.st_mtime_ns))
                    return True
                return False

            with (
                mock.patch("colab_comfyui.drive_layout._download_model_fast_to_ssd", side_effect=fake_direct) as direct_mock,
                mock.patch("colab_comfyui.drive_layout._copy_file_fast", wraps=__import__("colab_comfyui.drive_layout", fromlist=["_copy_file_fast"])._copy_file_fast) as copy_mock,
            ):
                staged, skipped = stage_hot_models_to_ssd(
                    drive_models,
                    staged_dir,
                    ["vae/ae.safetensors", "diffusion_models/m.safetensors"],
                    min_free_ssd_gb=0.0,
                    fast_source_urls=urls,
                )
            self.assertEqual(skipped, [])
            self.assertEqual([p.name for p in staged], ["ae.safetensors", "m.safetensors"])
            self.assertEqual(direct_mock.call_count, 2)
            # Only m.safetensors fell back to DriveFS copy; ae.safetensors came from direct URL.
            self.assertEqual(copy_mock.call_count, 1)
            self.assertEqual(copy_mock.call_args.args[0].name, "m.safetensors")

    def test_runner_prepare_parallelizes_staging_with_env_prep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_config(
                overrides={
                    "drive_mount_point": str(root / "drive"),
                    "drive_root_name": "Colab_ComfyUI",
                    "local_runtime_root": str(root / "runtime"),
                    "storage": {"stage_models": ["vae/ae.safetensors"]},
                }
            )
            fake_staged = cfg.staged_models_dir / "vae" / "ae.safetensors"
            fake_venv_py = cfg.venv_dir / "bin" / "python"
            order: list[str] = []

            def fake_stage(**kwargs):
                order.append("stage")
                return [fake_staged], []

            def fake_bind(c, *, run_stage_models: bool = True):
                self.assertFalse(run_stage_models)
                order.append("bind")
                return LinkReport()

            def fake_prepare_env(c):
                order.append("env")
                return fake_venv_py, False

            with (
                mock.patch("colab_comfyui.runner.ensure_drive_layout"),
                mock.patch("colab_comfyui.runner.ensure_comfyui_repo"),
                mock.patch("colab_comfyui.runner.ensure_custom_nodes"),
                mock.patch("colab_comfyui.runner.install_comfyui_assistant_extension"),
                mock.patch("colab_comfyui.runner.ensure_system_tools"),
                mock.patch("colab_comfyui.runner.stage_hot_models_to_ssd", side_effect=fake_stage),
                mock.patch("colab_comfyui.runner.bind_comfyui_to_drive", side_effect=fake_bind),
                mock.patch("colab_comfyui.runner.prepare_environment", side_effect=fake_prepare_env),
                mock.patch("colab_comfyui.runner.attach_staged_models_to_comfyui") as attach_mock,
            ):
                runner = ComfyUIRunner(cfg)
                venv_py, _ = runner.prepare()
            self.assertEqual(venv_py, fake_venv_py)
            self.assertIn("stage", order)
            self.assertIn("env", order)
            attach_mock.assert_called_once()
            self.assertEqual(attach_mock.call_args.args[2], [fake_staged])

    def test_bind_comfyui_to_drive_records_links_and_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mount = root / "drive"
            (mount / "MyDrive").mkdir(parents=True)
            runtime = root / "runtime"
            comfy_dir = runtime / "ComfyUI"
            (comfy_dir / "models" / "checkpoints").mkdir(parents=True)
            (comfy_dir / "models" / "checkpoints" / "put_checkpoints_here").write_text("", encoding="utf-8")
            (comfy_dir / "output").mkdir(parents=True)
            (comfy_dir / "input").mkdir(parents=True)
            (comfy_dir / "user").mkdir(parents=True)
            (comfy_dir / "custom_nodes").mkdir(parents=True)

            cfg = load_config(
                overrides={
                    "drive_mount_point": str(mount),
                    "drive_root_name": "Colab_ComfyUI",
                    "local_runtime_root": str(runtime),
                    "storage": {"model_link_mode": "symlink", "custom_nodes_mode": "local_sync"},
                }
            )

            recorded_symlinks: list[tuple[str, str]] = []

            def fake_symlink(src: str, dst: str, target_is_directory: bool = False) -> None:
                recorded_symlinks.append((dst, src))
                Path(dst).mkdir(parents=True, exist_ok=True)

            # Use real symlinks if OS allows, otherwise gracefully fall back to mock on non-admin Windows
            try:
                probe_src = root / "_probe_src"
                probe_src.mkdir()
                os.symlink(str(probe_src), str(root / "_probe_dst"), target_is_directory=True)
                can_symlink = True
            except OSError:
                can_symlink = False

            if can_symlink:
                report = bind_comfyui_to_drive(cfg)
                self.assertTrue((comfy_dir / "output").is_symlink())
                self.assertTrue((comfy_dir / "models" / "loras").is_symlink())
            else:
                with mock.patch("colab_comfyui.drive_layout.os.symlink", side_effect=fake_symlink):
                    report = bind_comfyui_to_drive(cfg)
                self.assertGreaterEqual(len(recorded_symlinks), len(MODEL_SUBDIRS) + 3)

            self.assertIsNotNone(report.extra_model_paths_file)
            assert report.extra_model_paths_file is not None
            self.assertTrue(report.extra_model_paths_file.is_file())


if __name__ == "__main__":
    unittest.main()
