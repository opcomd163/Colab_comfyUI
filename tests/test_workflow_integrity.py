"""Regression checks for the workflow GUI and its persistent state."""
import errno
import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from colab_comfyui import env_manager as env, workflow_service as jobs, workflow_server as server
from colab_comfyui.config import FrameworkConfig
from colab_comfyui.runner import _write_sanitized_runtime_config


def graph(*files):
    return {"nodes": [
        {"id": i, "type": "LoraLoader", "properties": {"cnr_id": "comfy-core"},
         "widgets_values": [name, 1, 1]}
        for i, name in enumerate(files, 1)
    ]}


class WorkflowIntegrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = FrameworkConfig(drive_mount_point=str(self.root / "drive"),
                                   local_runtime_root=str(self.root / "runtime"))
        self.drive = self.cfg.drive_root
        self.service = jobs.WorkflowService(self.cfg, runtime_mode="cpu_predownload")

    def download(self, data, status, headers):
        response = io.BytesIO(data)
        response.status, response.headers = status, headers
        with patch.object(jobs.urllib.request, "build_opener") as opener:
            opener.return_value.open.return_value = response
            path = jobs._download_with_urllib(
                "https://example.org/model", self.root, "model.bin", headers={},
                cancel_event=threading.Event(), progress_cb=lambda *_: None, secrets=(),
            )
            return path, opener.return_value.open.call_args.args[0]

    def test_truncated_response_and_verified_resume(self):
        with self.assertRaisesRegex(RuntimeError, "下载不完整"):
            self.download(b"ab", 200, {"Content-Length": "4", "ETag": '"v1"'})
        for span, tag in [("bytes 1-3/4", '"v1"'), ("bytes 2-3/5", '"v1"'), ("bytes 2-3/4", '"v2"')]:
            with self.subTest(span=span, tag=tag), self.assertRaises(RuntimeError):
                self.download(b"cd", 206, {"Content-Range": span, "Content-Length": "2", "ETag": tag})
            self.assertEqual((self.root / "model.bin").read_bytes(), b"ab")
        path, req = self.download(b"cd", 206, {"Content-Range": "bytes 2-3/4", "Content-Length": "2"})
        self.assertEqual(req.get_header("Range"), "bytes=2-")
        self.assertEqual(req.get_header("If-range"), '"v1"')
        self.assertEqual(path.read_bytes(), b"abcd")

    def test_unverified_partial_download_restarts(self):
        (self.root / "model.bin").write_bytes(b"old")
        path, req = self.download(b"new", 200, {"Content-Length": "3"})
        self.assertFalse(req.has_header("Range"))
        self.assertEqual(path.read_bytes(), b"new")

    def test_cancel_silent_downloader(self):
        event = threading.Event()
        popen = subprocess.Popen

        def silent(cmd, **kwargs):
            return popen([sys.executable, "-c", "import time; time.sleep(6)"], **kwargs)

        timer = threading.Timer(0.2, event.set)
        with patch.object(jobs.shutil, "which", return_value="aria2c"), patch.object(jobs.subprocess, "Popen", silent):
            start = time.monotonic()
            timer.start()
            self.addCleanup(timer.cancel)
            with self.assertRaises(jobs._JobCancelled):
                jobs._download_with_aria2("https://example.org/m", self.root, "m.bin", headers={},
                                          cancel_event=event, progress_cb=lambda *_: None, secrets=())
            self.assertLess(time.monotonic() - start, 4)

    def test_aria2_uses_fast_non_prealloc_flags(self):
        captured: list[list[str]] = []

        class _DoneProc:
            def __init__(self, out_path: Path) -> None:
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("[#1 10MiB/10MiB(100%) CN:16 DL:120MiB]\n")
                out_path.write_bytes(b"weights")

            def poll(self) -> int:
                return 0

            def wait(self, timeout=None) -> int:
                return 0

        def fake_popen(cmd, **kwargs):
            captured.append(list(cmd))
            return _DoneProc(self.root / "fast.bin")

        with patch.object(jobs.shutil, "which", return_value="aria2c"), patch.object(jobs.subprocess, "Popen", fake_popen):
            path = jobs._download_with_aria2(
                "https://example.org/fast.bin",
                self.root,
                "fast.bin",
                headers={},
                cancel_event=threading.Event(),
                progress_cb=lambda *_: None,
                secrets=(),
            )
        self.assertEqual(path.read_bytes(), b"weights")
        cmd = captured[0]
        self.assertIn("--file-allocation=none", cmd)
        self.assertIn("--disk-cache=64M", cmd)
        self.assertEqual(cmd[cmd.index("-x") + 1], "16")
        self.assertEqual(cmd[cmd.index("-s") + 1], "16")
        self.assertEqual(cmd[cmd.index("-k") + 1], "8M")

    def test_publish_model_cross_device_and_staging_selection(self):
        src = self.root / "staged.safetensors"
        dest = self.drive / "models" / "loras" / "staged.safetensors"
        payload = b"ABCD" * 4096
        src.write_bytes(payload)
        orig_replace = Path.replace
        progress: list[str] = []

        def exdev_first(path_self: Path, target: Path):
            if path_self == src:
                raise OSError(errno.EXDEV, "Invalid cross-device link")
            return orig_replace(path_self, target)

        with patch.object(Path, "replace", exdev_first):
            size = jobs._validate_and_publish_model(
                src,
                dest,
                cancel_event=threading.Event(),
                progress_cb=lambda _pct, detail: progress.append(detail),
            )
        self.assertEqual(size, len(payload))
        self.assertEqual(dest.read_bytes(), payload)
        self.assertFalse(src.exists())
        self.assertTrue(any("写入云盘" in line for line in progress))
        self.assertEqual(list(dest.parent.glob("*.part-*")), [])

        self.cfg.local_runtime_path.mkdir(parents=True, exist_ok=True)
        self.drive.mkdir(parents=True, exist_ok=True)
        orig_stat = os.stat

        def fake_stat(p, *args, **kwargs):
            st = orig_stat(p, *args, **kwargs)
            dev = 1 if Path(p) == self.cfg.local_runtime_path else 2
            return types.SimpleNamespace(st_dev=dev, st_mode=st.st_mode, st_size=st.st_size)

        with (
            patch.object(jobs.os, "stat", side_effect=fake_stat),
            patch.object(jobs.shutil, "disk_usage", return_value=types.SimpleNamespace(free=100 * 1024**3)),
        ):
            chosen, is_local = self.service._choose_download_tmp_dir("abc123", size_bytes=8 * 1024**3)
            self.assertTrue(is_local)
            self.assertEqual(chosen, self.cfg.local_runtime_path / ".downloads" / "abc123")

            drive_partial = self.drive / ".downloads" / "abc123"
            drive_partial.mkdir(parents=True, exist_ok=True)
            (drive_partial / "partial.bin").write_bytes(b"123")
            chosen2, is_local2 = self.service._choose_download_tmp_dir("abc123", size_bytes=8 * 1024**3)
            self.assertFalse(is_local2)
            self.assertEqual(chosen2, drive_partial)

    def test_nested_bundles_do_not_collide(self):
        slugs = set()
        for name in ["a/demo.json", "b/demo.json", "demo.json"]:
            payload = {"workflow_name": "demo.json", "workflow_rel_path": name, "workflow": graph(name + ".pt")}
            res = self.service.save_bundle_only(payload)
            self.assertEqual(self.service.save_bundle_only(payload)["bundle"]["slug"], res["bundle"]["slug"])
            slugs.add(res["bundle"]["slug"])
        self.assertEqual(len(slugs), 3)
        listing = self.service.list_workflows()["workflows"]
        self.assertTrue(all(not row["is_modified"] and not row["is_new"] for row in listing))

    def test_root_workflow_does_not_overwrite_legacy_subfolder_bundle(self):
        original = {"workflow_name": "demo.json", "workflow": graph("a.pt")}
        old = self.service.save_bundle_only({**original, "save_workflow": False})["bundle"]
        folder = self.drive / old["bundle_rel_path"]
        # Previous versions indexed a/demo.json by the same slug as demo.json.
        env.write_json_atomic(folder / "env_lock.json", {**old["env_lock"], "workflow_rel_path": "a/demo.json"})
        nested = self.service.save_bundle_only({**original, "workflow_rel_path": "a/demo.json"})
        current = self.service.save_bundle_only({**original, "workflow": graph("b.pt")})
        self.assertEqual(nested["bundle"]["slug"], old["slug"])
        self.assertNotEqual(current["bundle"]["slug"], old["slug"])
        self.assertEqual(self.service.scan({"bundle_slug": old["slug"]})["models"][0]["name"], "a.pt")
        self.assertEqual(self.service.scan({"bundle_slug": current["bundle"]["slug"]})["models"][0]["name"], "b.pt")

    def test_same_filename_is_not_an_exact_model_or_url_match(self):
        other = self.drive / "models/loras/C/demo.pt"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"weights")
        wf = graph("A/demo.pt", "B/demo.pt")
        scan = self.service.scan({"workflow": wf})
        self.assertEqual(scan["summary"]["models_installed"], 0)
        self.assertEqual(scan["summary"]["missing_total"], 2)
        for row in scan["models"]:
            row["url"] = "https://example.org/" + row["rel_name"]
        bundle = self.service.save_bundle_only({"workflow": wf, "all_models": scan["models"]})["bundle"]
        rows = self.service.scan({"bundle_slug": bundle["slug"]})["models"]
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["url"], "https://example.org/" + row["rel_name"])
            self.assertFalse(row["selected"])

    def test_save_only_roundtrips_edits_and_explicit_clear(self):
        wf = graph("demo.pt")
        wf["nodes"].append({"id": 2, "type": "SyntheticTestNode", "properties": {}})
        data = self.service.scan({"workflow": wf})
        model = {**data["models"][0], "directory": "vae", "url": "hf:owner/repo/demo.pt"}
        node = {**data["nodes"][0], "repo_url": "owner/test-node"}
        opts = {"workflow": wf, "workflow_name": "test.json", "all_models": [model], "all_nodes": [node]}
        first = self.service.save_bundle_only(opts)["bundle"]
        row = self.service.scan({"bundle_slug": first["slug"]})
        self.assertEqual(row["nodes"][0]["repo_url"], "https://github.com/owner/test-node")
        self.assertEqual(row["models"][0]["directory"], "vae")
        self.assertIn("resolve/main/demo.pt", row["models"][0]["url"])
        again = self.service.save_bundle_only({"workflow": wf, "workflow_rel_path": "test.json"})
        self.assertTrue(again["bundle"]["env_lock"]["models"][0]["url"])
        model["url"] = ""
        self.assertEqual(self.service.save_bundle_only(opts)["bundle"]["env_lock"]["models"][0]["url"], "")

    def test_redaction_covers_both_copies_without_mutating_original(self):
        wf = graph("style.pt")
        url = "https://example.org/file?type=model&token=FIXTURE_KEY&X-Amz-Signature=FIXTURE_KEY"
        wf["nodes"][0]["properties"]["models"] = [{"name": "style.pt", "directory": "loras", "url": url}]
        result = self.service.save_bundle_only({"workflow": wf, "workflow_name": "demo.json"})
        bundle = self.drive / result["bundle"]["bundle_rel_path"]
        for path in (bundle / "env_lock.json", bundle / "workflow.json", self.drive / "user/default/workflows/demo.json"):
            text = path.read_text(encoding="utf8")
            self.assertNotIn("FIXTURE_KEY", text)
            self.assertIn("type=model", text)
        self.assertIn("FIXTURE_KEY", json.dumps(wf))
        self.assertFalse(self.service.list_workflows()["workflows"][0]["is_modified"])

    def test_interrupted_tar_or_concurrent_mutation_preserves_archive(self):
        self.cfg.venv_dir.mkdir(parents=True)
        archive = self.root / "abi.tar.zst"
        archive.write_bytes(b"good" * 100)

        def tar(cmd, **kwargs):
            Path(cmd[cmd.index("-cf") + 1]).write_bytes(b"new" * 100)
            return subprocess.CompletedProcess(cmd, code, "", "file changed")

        for code in [-15, 1, 0]:
            with (self.subTest(code=code), patch.object(env.shutil, "which", side_effect=lambda s: s),
                  patch.object(env.subprocess, "run", side_effect=tar),
                  patch.object(env, "compute_venv_packages_fingerprint", side_effect=["old", "new"])):
                with self.assertRaises(RuntimeError if code == 0 else subprocess.CalledProcessError):
                    env.save_venv_snapshot(self.cfg.venv_dir, self.root, "abi")
                self.assertEqual(archive.read_bytes(), b"good" * 100)

    def test_interrupted_snapshot_never_commits_fingerprint(self):
        py = env.venv_python_path(self.cfg.venv_dir)
        py.parent.mkdir(parents=True)
        py.touch()
        mgr = env.SnapshotManager(self.cfg, abi_tag="abi")
        with patch.object(env.shutil, "which", return_value=None):
            mgr.save_if_changed(force=True)
            before = env.read_env_state(self.cfg.venv_dir, self.drive, "abi")
            info = self.cfg.venv_dir / "Lib/site-packages/demo.dist-info/METADATA"
            info.parent.mkdir(parents=True)
            info.write_text("Name: demo")
            with patch.object(env, "save_venv_snapshot", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                mgr.save_if_changed()
            self.assertEqual(env.read_env_state(self.cfg.venv_dir, self.drive, "abi"), before)
            self.assertTrue(mgr.is_dirty()[0])
            self.assertEqual(mgr.save_if_changed()["status"], "saved")
            self.assertFalse(mgr.is_dirty()[0])

    def test_snapshot_waits_for_install_lock(self):
        mgr = env.SnapshotManager(self.cfg, abi_tag="abi")
        done = threading.Event()

        def save():
            mgr.save_if_changed()
            done.set()

        with env.file_lock(self.cfg.local_runtime_path / ".env_install.lock"):
            worker = threading.Thread(target=save, daemon=True)
            worker.start()
            self.assertFalse(done.wait(.2))
        worker.join(timeout=3)
        self.assertTrue(done.is_set())

    def test_install_py_notice_does_not_deadlock_job(self):
        node = self.drive / "custom_nodes/demo"
        node.mkdir(parents=True)
        (node / "install.py").touch()
        result = {}

        def install():
            job_id = self.service.start_install_job({"nodes": [{"name": "demo", "status": "reqs_pending"}]})["job_id"]
            while True:
                job = self.service.get_job(job_id)
                if job["status"] != "running":
                    result.update(job)
                    return
                time.sleep(.01)

        worker = threading.Thread(target=install, daemon=True)
        worker.start()
        worker.join(timeout=5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["install_py_notices"], ["demo"])

    def test_disabled_persistent_adapter_registers_nothing(self):
        ext = jobs.install_comfyui_assistant_extension(self.cfg)
        self.cfg.comfyui.enable_workflow_assistant = False
        cfg_file = _write_sanitized_runtime_config(self.cfg, self.root / "config.json")
        jobs.install_comfyui_assistant_extension(self.cfg)
        with (patch.dict(os.environ, {"COLAB_COMFYUI_RUNTIME_CONFIG": str(cfg_file)}),
              patch.dict(sys.modules, {"server": types.SimpleNamespace(PromptServer=None),
                                       "aiohttp": types.SimpleNamespace(web=None)})):
            loaded = runpy.run_path(str(ext / "__init__.py"))
        self.assertNotIn("WEB_DIRECTORY", loaded)

    def test_notebook_stops_old_server_before_module_reload(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/download_models.ipynb"
        code = "".join(json.loads(path.read_text(encoding="utf8"))["cells"][-1]["source"])
        self.assertLess(code.index("previous_ui.stop_workflow_ui_in_colab()"), code.index("del sys.modules"))
        with patch.dict(sys.modules, {"google.colab": None}):
            first, port = server.serve_workflow_ui_in_colab(self.cfg, port=0)
            self.addCleanup(server.stop_workflow_ui_in_colab)
            second, _ = server.serve_workflow_ui_in_colab(self.cfg, port=port)
            self.assertEqual(first.fileno(), -1)
            self.assertNotEqual(second.fileno(), -1)

    def test_active_job_blocks_panel_retirement(self):
        self.service._active_job_id = "demo"
        self.service._jobs["demo"] = {"status": "running"}
        with self.assertRaises(RuntimeError):
            self.service.close_if_idle()
        self.service._jobs["demo"]["status"] = "completed"
        self.service.close_if_idle()
        with self.assertRaisesRegex(RuntimeError, "关闭"):
            self.service.start_install_job({"workflow": graph("m.pt")})
