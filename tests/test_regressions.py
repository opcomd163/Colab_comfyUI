from __future__ import annotations

import base64
import contextlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from colab_comfyui import env_manager as env
from colab_comfyui import local_bridge as bridge
from colab_comfyui.auth_proxy import create_auth_proxy_app, verify_basic_auth_header
from colab_comfyui.config import FrameworkConfig
from colab_comfyui.drive_layout import _safe_replace_with_symlink, stage_hot_models_to_ssd
from colab_comfyui.runner import ComfyUIRunner, wait_for_comfyui

PROJECT = Path(__file__).resolve().parents[1]


class TestStorageAndStartup(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.cfg = FrameworkConfig(
            drive_mount_point=str(self.base / "drive"),
            local_runtime_root=str(self.base / "runtime"),
        )
        self.cfg.environment.save_snapshot = False

    def test_nested_workflows_merge_and_keep_conflicts(self):
        local = self.base / "local"
        drive = self.base / "drive"
        for root in (local, drive):
            (root / "default/workflows").mkdir(parents=True)
        (drive / "default/workflows/a.json").write_bytes(b"drive")
        (local / "default/workflows/a.json").write_bytes(b"local")
        (local / "default/workflows/b.json").write_bytes(b"other")
        with patch("os.symlink", side_effect=OSError("no permission")), self.assertRaises(OSError):
            _safe_replace_with_symlink(local, drive)
        self.assertEqual((local / "default/workflows/a.json").read_bytes(), b"local")
        self.assertEqual((drive / "default/workflows/a.json").read_bytes(), b"drive")
        self.assertEqual((drive / "default/workflows/b.json").read_bytes(), b"other")
        self.assertIn(b"local", [p.read_bytes() for p in drive.rglob("a.json")])

    def test_stage_invalid_and_duplicate_paths_and_same_size_change(self):
        drive = self.cfg.drive_root / "models"
        drive.mkdir(parents=True)
        cache = self.cfg.staged_models_dir
        sample = drive / "weights.bin"
        sample.write_bytes(b"old")
        (drive.parent / "outside").write_bytes(b"hidden")
        ready, skipped = stage_hot_models_to_ssd(drive, cache, ["weights.bin"] * 2 + ["../outside"], 0)
        self.assertEqual((len(ready), len(skipped)), (1, 1))
        sample.write_bytes(b"new")
        ready, _ = stage_hot_models_to_ssd(drive, cache, ["weights.bin"], 0)
        self.assertEqual(ready[0].read_bytes(), b"new")

    def test_staging_io_failure_falls_back_to_drive(self):
        drive = self.cfg.drive_root / "models"
        drive.mkdir(parents=True)
        (drive / "weights.bin").write_bytes(b"ok")
        with patch("colab_comfyui.drive_layout._copy_file_fast", side_effect=OSError("disk full")):
            ready, skipped = stage_hot_models_to_ssd(drive, self.cfg.staged_models_dir, ["weights.bin"], 0)
        self.assertFalse(ready)
        self.assertEqual(len(skipped), 1)
        self.assertFalse(list(self.cfg.staged_models_dir.glob("*.part")))

    def test_corrupted_snapshot_preserves_previous_environment(self):
        py = env.venv_python_path(self.cfg.venv_dir)
        py.parent.mkdir(parents=True)
        py.write_bytes(b"keep")
        (self.base / "tag.tar.gz").write_bytes(b"bad" * 50)
        self.assertFalse(env.restore_venv_snapshot(self.cfg.venv_dir, self.base, "tag"))
        self.assertEqual(py.read_bytes(), b"keep")

    def test_snapshot_only_accepts_venv_tree(self):
        with tarfile.open(self.base / "tag.tar.gz", "w:gz") as archive:
            archive.addfile(tarfile.TarInfo("unrelated.txt"))
        self.assertFalse(env.restore_venv_snapshot(self.cfg.venv_dir, self.base, "tag"))
        self.assertFalse((self.cfg.local_runtime_path / "unrelated.txt").exists())

    def test_dependency_install_retries_failed_node_then_skips_warm_start(self):
        py = env.venv_python_path(self.cfg.venv_dir)
        py.parent.mkdir(parents=True)
        py.touch()
        node = self.cfg.comfyui_dir / "custom_nodes" / "demo"
        node.mkdir(parents=True)
        req = node / "requirements.txt"
        req.write_text("alpha")
        self.cfg.environment.save_snapshot = True
        with (
            patch.object(env, "compute_env_abi_tag", return_value="tag"),
            patch.object(env, "ensure_system_tools", return_value={}) as tools,
            patch.object(env, "save_venv_snapshot", wraps=env.save_venv_snapshot) as save,
            patch.object(
                env, "_pip_install", side_effect=[subprocess.CalledProcessError(1, "pip"), None, None]
            ) as pip,
        ):
            env.prepare_environment(self.cfg)
            save.assert_not_called()
            self.assertTrue(env.prepare_environment(self.cfg)[1])
            tools.reset_mock()
            self.assertFalse(env.prepare_environment(self.cfg)[1])
            tools.assert_not_called()
            save.assert_called_once()
            req.write_text("beta")
            self.assertTrue(env.prepare_environment(self.cfg)[1])
            self.assertEqual(pip.call_count, 3)

    def test_skip_prepare_does_not_launch_installer(self):
        runner = ComfyUIRunner(self.cfg)
        with (
            patch.object(runner, "prepare") as prepare,
            self.assertRaisesRegex(FileNotFoundError, "skip-prepare"),
        ):
            runner.serve(skip_prepare=True)
        prepare.assert_not_called()

    def test_cancel_during_health_check(self):
        with self.assertRaises(KeyboardInterrupt):
            wait_for_comfyui("127.0.0.1", 8188, cancelled=lambda: True)

    def test_auto_uses_available_vram(self):
        self.assertEqual(env.choose_vram_args("auto", env.GPUInfo("GPU", 40, 6)), ["--lowvram"])

    def test_html_landing_page_is_not_a_live_session(self):
        response = contextlib.nullcontext(SimpleNamespace(status=200, read=lambda _: b"<html>error</html>"))
        with patch("urllib.request.urlopen", return_value=response):
            self.assertFalse(bridge.probe_remote_comfyui("https://test.invalid").online)

    def test_no_drive_cli_call_if_local_session_is_live(self):
        data = {"status": "running", "url": "https://test.invalid"}
        session = self.base / "session.json"
        session.write_text(json.dumps(data))
        with (
            patch.object(bridge, "find_local_gdrive_session", return_value=session),
            patch.object(bridge, "fetch_session_via_gdrive_cli") as fetch,
            patch.object(bridge, "probe_remote_comfyui", return_value=bridge.RemoteProbeResult(True)),
        ):
            self.assertEqual(bridge.discover_live_session(self.base)[0], data)
            fetch.assert_not_called()

    def test_drive_root_change_ignores_old_folder_ids(self):
        previous = {"drive_root_name": "Old", "folders": {"_root": "old-id"}}
        with (
            patch("shutil.which", return_value="gdrive"),
            patch.object(bridge, "load_drive_manifest", return_value=previous),
            patch.object(bridge, "_gdrive_ensure_folder", side_effect=RuntimeError("mock stop")) as ensure,
            self.assertRaisesRegex(RuntimeError, "mock stop"),
        ):
            bridge.sync_framework_to_gdrive(self.base)
        self.assertEqual(ensure.call_args.args[2], {})

    def test_missing_browser_probe_does_not_block_on_input(self):
        with (
            patch.object(bridge, "discover_live_session", return_value=(None, None)),
            patch("builtins.input", side_effect=AssertionError("unexpected interactive prompt")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(bridge.open_comfyui_interactive(self.base, open_browser=False), 1)

    def test_notebook_download_to_drive_only(self):
        nb = json.loads((PROJECT / "notebooks/download_models.ipynb").read_text(encoding="utf-8"))
        setup, hf, direct, *_ = ("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        (self.base / "MyDrive").mkdir()
        context = {}
        setup = setup.replace('"/content/drive/MyDrive"', repr(str(self.base / "MyDrive")))
        hf = hf.replace('HF_REPO_ID = ""', 'HF_REPO_ID = "demo/model"').replace(
            'HF_FILENAME = ""', 'HF_FILENAME = "sub/weights.safetensors"'
        )

        def download(**kwargs):
            dst = Path(kwargs["local_dir"]) / kwargs["filename"]
            self.assertTrue(dst.is_relative_to(self.base / "MyDrive"))
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"weights")
            return str(dst)

        with (
            patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(hf_hub_download=download)}),
            patch("subprocess.run") as run,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            exec(setup, context)
            exec(hf, context)
            exec(hf, context)
            run.assert_called_once()
            self.assertEqual(
                (context["MODELS_ROOT"] / "checkpoints/weights.safetensors").read_bytes(), b"weights"
            )
            direct = direct.replace('DOWNLOAD_URL = ""', 'DOWNLOAD_URL = "https://civitai.com/model"')
            direct = direct.replace('CIVITAI_API_KEY = ""', 'CIVITAI_API_KEY = "fake-secret"')
            run.return_value.returncode = 3
            with patch("shutil.which", return_value="aria2c"), self.assertRaises(RuntimeError):
                exec(direct, context)
            self.assertNotIn("fake-secret", str(run.call_args.args))
            self.assertIn("fake-secret", run.call_args.kwargs["input"])
            self.assertFalse((context["MODELS_ROOT"] / "loras").exists())

    def test_unicode_auth(self):
        encoded = base64.b64encode("comfy:测试密码".encode()).decode()
        self.assertTrue(verify_basic_auth_header("basic " + encoded, "comfy", "测试密码"))
        self.assertFalse(verify_basic_auth_header("Basic " + encoded, "comfy", "错误"))


try:
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
except ImportError:
    web = None


@unittest.skipIf(web is None, "Install aiohttp for local proxy integration tests")
class TestProxy(unittest.IsolatedAsyncioTestCase):
    async def test_http_upload_and_websocket(self):
        async def upload(request):
            self.assertNotIn("Authorization", request.headers)
            return web.Response(body=await request.read())

        async def socket(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            async for msg in ws:
                await ws.send_bytes(msg.data)
            return ws

        app = web.Application(client_max_size=8 * 1024**2)
        app.router.add_post("/upload", upload)
        app.router.add_get("/ws", socket)
        async with TestServer(app) as upstream:
            proxy = create_auth_proxy_app(str(upstream.make_url("/")), "comfy", "中文")
            async with TestClient(TestServer(proxy)) as client:
                self.assertEqual((await client.get("/")).status, 401)
                auth = {"Authorization": "Basic " + base64.b64encode("comfy:中文".encode()).decode()}
                data = b"z" * 2**21
                resp = await client.post("/upload", data=io.BytesIO(data), headers=auth)
                self.assertEqual(await resp.read(), data)
                async with client.ws_connect("/ws", headers=auth) as ws:
                    await ws.send_bytes(b"preview")
                    self.assertEqual(await ws.receive_bytes(timeout=3), b"preview")
