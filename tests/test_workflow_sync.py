from __future__ import annotations

import ast
import base64
import http.server
import json
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from unittest import mock

from colab_comfyui import env_manager as env
from colab_comfyui import workflow_service as wsvc
from colab_comfyui import workflow_sync as wsync
from colab_comfyui.config import FrameworkConfig
from colab_comfyui.drive_layout import ensure_drive_layout
from colab_comfyui.workflow_server import create_workflow_http_server, dispatch_request
from colab_comfyui.workflow_service import WorkflowService, install_comfyui_assistant_extension
from colab_comfyui.workflow_ui_page import (
    render_comfyui_extension_js,
    render_comfyui_extension_py,
    render_workflow_ui_html,
)


def _make_png_chunk(ctype: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)


def _make_png_with_chunks(extra_chunks: list[tuple[bytes, bytes]]) -> bytes:
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    parts = [wsync.PNG_SIGNATURE, _make_png_chunk(b"IHDR", ihdr)]
    for ctype, data in extra_chunks:
        parts.append(_make_png_chunk(ctype, data))
    parts.append(_make_png_chunk(b"IEND", b""))
    return b"".join(parts)


def _make_webp_with_exif(exif_bytes: bytes) -> bytes:
    pad = b"\x00" if len(exif_bytes) % 2 else b""
    body = b"WEBP" + b"EXIF" + struct.pack("<I", len(exif_bytes)) + exif_bytes + pad
    return b"RIFF" + struct.pack("<I", len(body)) + body


SAMPLE_GRAPH = {
    "nodes": [
        {
            "id": 1,
            "type": "UNETLoader",
            "properties": {
                "cnr_id": "comfy-core",
                "models": [
                    {
                        "name": "z_image_turbo_bf16.safetensors",
                        "url": "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/z_image_turbo_bf16.safetensors",
                        "directory": "diffusion_models",
                    }
                ],
            },
            "widgets_values": ["z_image_turbo_bf16.safetensors", "default"],
        },
        {
            "id": 2,
            "type": "CLIPLoader",
            "properties": {"cnr_id": "comfy-core"},
            "widgets_values": ["qwen_3_4b.safetensors", "lumina2"],
        },
        {
            "id": 3,
            "type": "LoraLoader",
            "properties": {"cnr_id": "comfy-core"},
            "widgets_values": ["my_private_style.safetensors", 0.8, 0.8],
        },
        {
            "id": 4,
            "type": "Power Lora Loader (rgthree)",
            "properties": {"aux_id": "rgthree/rgthree-comfy"},
            "widgets_values": [None, {"on": True, "lora": "extra_lora.safetensors", "strength": 1.0}],
        },
        {
            "id": 5,
            "type": "ColorMatch",
            "properties": {},
            "widgets_values": ["mkl"],
        },
        {
            "id": 6,
            "type": "SetNode",
            "properties": {},
            "widgets_values": ["x"],
        },
        {
            "id": 7,
            "type": "TotallyUnknownCustomNode",
            "properties": {},
            "widgets_values": [],
        },
        {
            "id": 8,
            "type": "Note",
            "properties": {},
            "widgets_values": ["hello.safetensors"],
        },
    ],
    "links": [],
}


class TestWorkflowMetadataAndValidation(unittest.TestCase):
    def test_extract_png_text_ztxt_itxt_and_reject_empty(self) -> None:
        wf_bytes = json.dumps(SAMPLE_GRAPH).encode("utf-8")

        png_text = _make_png_with_chunks([(b"tEXt", b"workflow\x00" + wf_bytes)])
        wf, fmt, kind = wsync.extract_workflow_from_bytes(png_text, "demo.png")
        self.assertEqual((fmt, kind), ("graph", "png_workflow"))
        self.assertEqual(len(wf["nodes"]), len(SAMPLE_GRAPH["nodes"]))

        png_ztxt = _make_png_with_chunks([(b"zTXt", b"workflow\x00\x00" + zlib.compress(wf_bytes))])
        wf2, _, _ = wsync.extract_workflow_from_bytes(png_ztxt, "demo.png")
        self.assertEqual(len(wf2["nodes"]), len(SAMPLE_GRAPH["nodes"]))

        itxt_data = b"workflow\x00\x01\x00\x00\x00" + zlib.compress(wf_bytes)
        png_itxt = _make_png_with_chunks([(b"iTXt", itxt_data)])
        wf3, _, _ = wsync.extract_workflow_from_bytes(png_itxt, "demo.png")
        self.assertEqual(len(wf3["nodes"]), len(SAMPLE_GRAPH["nodes"]))

        plain_png = _make_png_with_chunks([])
        with self.assertRaises(ValueError):
            wsync.extract_workflow_from_bytes(plain_png, "plain.png")

    def test_extract_webp_exif_metadata(self) -> None:
        exif = b"Exif\x00\x00Workflow:" + json.dumps(SAMPLE_GRAPH).encode("utf-8") + b"\x00"
        webp = _make_webp_with_exif(exif)
        wf, fmt, kind = wsync.extract_workflow_from_bytes(webp, "art.webp")
        self.assertEqual((fmt, kind), ("graph", "webp_workflow"))
        self.assertEqual(len(wf["nodes"]), len(SAMPLE_GRAPH["nodes"]))

    def test_url_and_path_security_checks(self) -> None:
        self.assertEqual(
            wsync.expand_model_url_shorthand("hf:owner/repo/sub/model.safetensors"),
            "https://huggingface.co/owner/repo/resolve/main/sub/model.safetensors",
        )
        for bad in (
            "http://127.0.0.1:8188/system_stats",
            "http://169.254.169.254/latest/meta-data/",
            "http://localhost/foo",
            "https://metadata.google.internal/computeMetadata/v1/",
            "file:///etc/passwd",
            "https://user:pass@huggingface.co/a/b",
        ):
            with self.assertRaises(ValueError, msg=bad):
                wsync.validate_download_url(bad)

        self.assertEqual(wsync.normalize_repo_url("kijai/ComfyUI-KJNodes"), "https://github.com/kijai/ComfyUI-KJNodes")
        self.assertEqual(
            wsync.normalize_repo_url("https://github.com/kijai/ComfyUI-KJNodes.git"),
            "https://github.com/kijai/ComfyUI-KJNodes",
        )
        self.assertEqual(wsync.normalize_repo_url("http://github.com/a/b"), "")
        self.assertEqual(wsync.normalize_repo_url("https://evil.example.com/a/b"), "")
        with self.assertRaises(ValueError):
            wsync.repo_dir_name("https://github.com/comfyanonymous/ComfyUI")

        # Local Fake-IP DNS (198.18.x.x) is allowed when routed through an explicit HTTP proxy,
        # while literal private IPs remain blocked even with a proxy.
        fake_info = [(0, 0, 0, "", ("198.18.0.130", 443))]
        with (
            mock.patch.object(wsync.socket, "getaddrinfo", return_value=fake_info),
            mock.patch.object(wsync.urllib.request, "proxy_bypass", return_value=False),
            mock.patch.object(wsync.urllib.request, "getproxies", return_value={"https": "http://127.0.0.1:7890"}),
        ):
            self.assertEqual(
                wsync.validate_download_url("https://huggingface.co/a/b", resolve_dns=True),
                "https://huggingface.co/a/b",
            )
            with self.assertRaises(ValueError):
                wsync.validate_download_url("http://169.254.169.254/latest/meta-data/", resolve_dns=True)

        for bad_path in ("../escape.safetensors", "/abs/a.pt", "C:\\abs\\a.pt", ".hidden.safetensors", "a/../../b.pt"):
            with self.assertRaises(ValueError, msg=bad_path):
                wsync.sanitize_rel_model_path(bad_path)


class TestIncrementalEnvAndSnapshot(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.cfg = FrameworkConfig(
            drive_mount_point=str(self.base / "drive"),
            local_runtime_root=str(self.base / "runtime"),
        )
        ensure_drive_layout(self.cfg.drive_root, write_guides=False)
        py = env.venv_python_path(self.cfg.venv_dir)
        py.parent.mkdir(parents=True, exist_ok=True)
        py.write_text("fake-py", encoding="utf-8")
        self.cfg.comfyui_dir.mkdir(parents=True, exist_ok=True)
        (self.cfg.comfyui_dir / "requirements.txt").write_text("einops==0.8.0\n", encoding="utf-8")
        self.cn = self.cfg.comfyui_dir / "custom_nodes"
        self.cn.mkdir(parents=True, exist_ok=True)

    def test_adding_new_node_does_not_reinstall_existing_env(self) -> None:
        node_a = self.cn / "node_a"
        node_a.mkdir()
        (node_a / "requirements.txt").write_text("alpha==1.0\n", encoding="utf-8")

        self.cfg.environment.save_snapshot = True
        with (
            mock.patch.object(env, "compute_env_abi_tag", return_value="colab_overlay_py313_torch214_x86_64"),
            mock.patch.object(env, "ensure_system_tools", return_value={}) as tools,
            mock.patch.object(env, "save_venv_snapshot", wraps=env.save_venv_snapshot) as save,
            mock.patch.object(env, "_pip_install") as pip,
        ):
            _, changed1 = env.prepare_environment(self.cfg)
            self.assertTrue(changed1)
            self.assertEqual(pip.call_count, 2)  # comfyui + node_a
            self.assertEqual(save.call_count, 1)

            # Warm start: nothing called
            pip.reset_mock()
            tools.reset_mock()
            save.reset_mock()
            _, changed2 = env.prepare_environment(self.cfg)
            self.assertFalse(changed2)
            pip.assert_not_called()
            tools.assert_not_called()
            save.assert_not_called()

            # Add node_b: ONLY node_b is installed; comfyui and node_a are skipped!
            node_b = self.cn / "node_b"
            node_b.mkdir()
            (node_b / "requirements.txt").write_text("beta==2.0\n", encoding="utf-8")
            res = env.install_requirements_incremental(self.cfg, only_nodes=["node_b"])
            self.assertTrue(res.env_changed)
            self.assertEqual(res.installed_items, ["node_b"])
            self.assertEqual(pip.call_count, 1)
            self.assertIn(str(node_b / "requirements.txt"), pip.call_args.args[1])

            # Next prepare_environment also skips everything because node_b is recorded
            pip.reset_mock()
            _, changed3 = env.prepare_environment(self.cfg)
            self.assertFalse(changed3)
            pip.assert_not_called()

    def test_legacy_env_state_migrates_without_reinstalling(self) -> None:
        tag = "colab_overlay_py313_torch214_x86_64"
        _, _, _, fp = env._collect_requirement_targets(self.cfg)
        legacy = {
            "abi_tag": tag,
            "fingerprint": fp,
            "failed_nodes": [],
            "custom_node_reqs": [],
        }
        (self.cfg.venv_dir / ".colab_comfyui_env_state.json").write_text(json.dumps(legacy), encoding="utf-8")
        with (
            mock.patch.object(env, "compute_env_abi_tag", return_value=tag),
            mock.patch.object(env, "ensure_system_tools") as tools,
            mock.patch.object(env, "_pip_install") as pip,
        ):
            _, changed = env.prepare_environment(self.cfg)
        self.assertFalse(changed)
        pip.assert_not_called()
        tools.assert_not_called()
        upgraded = env.read_env_state(self.cfg.venv_dir)
        self.assertIn("comfyui", upgraded.get("installed_reqs", {}))

    def test_snapshot_manager_detects_site_packages_mutation_and_skips_clean(self) -> None:
        sp = self.cfg.venv_dir / "lib" / "python3.13" / "site-packages"
        dist1 = sp / "alpha-1.0.dist-info"
        dist1.mkdir(parents=True)
        (dist1 / "METADATA").write_text("Name: alpha\nVersion: 1.0\n", encoding="utf-8")

        tag = "colab_overlay_py313_torch214_x86_64"
        with mock.patch.object(env, "shutil") as mock_shutil:
            mock_shutil.which.return_value = None
            mgr = env.SnapshotManager(self.cfg, abi_tag=tag)
            dirty, _ = mgr.is_dirty()
            self.assertTrue(dirty)

            r1 = mgr.save_if_changed(reason="test")
            self.assertEqual(r1["status"], "saved")
            self.assertFalse(mgr.is_dirty()[0])

            r2 = mgr.save_if_changed(reason="test-again")
            self.assertEqual(r2["status"], "skipped")

            # Simulate ComfyUI-Manager installing a new package into site-packages
            dist2 = sp / "beta-2.0.dist-info"
            dist2.mkdir(parents=True)
            (dist2 / "METADATA").write_text("Name: beta\nVersion: 2.0\n", encoding="utf-8")
            self.assertTrue(mgr.is_dirty()[0])

            # If save fails, snapshot stays dirty
            with mock.patch.object(env, "save_venv_snapshot", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    mgr.save_if_changed(reason="fail-test")
            self.assertTrue(mgr.is_dirty()[0])

            r3 = mgr.save_if_changed(reason="retry")
            self.assertEqual(r3["status"], "saved")
            self.assertFalse(mgr.is_dirty()[0])


class _FakeModelServerHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/good.safetensors":
            data = b"\x08\x00\x00\x00\x00\x00\x00\x00{}WEIGHTS" * 1024
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/login.safetensors":
            data = b"<!DOCTYPE html><html><body>Please sign in</body></html>"
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class TestWorkflowScanBundlesAndService(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.cfg = FrameworkConfig(
            drive_mount_point=str(self.base / "drive"),
            local_runtime_root=str(self.base / "runtime"),
        )
        ensure_drive_layout(self.cfg.drive_root, write_guides=False)

        # Seed ComfyUI-Manager registry files inside custom_nodes/ComfyUI-Manager
        mgr = self.cfg.drive_root / "custom_nodes" / "ComfyUI-Manager"
        mgr.mkdir(parents=True)
        (mgr / "extension-node-map.json").write_text(
            json.dumps(
                {
                    "https://github.com/comfyanonymous/ComfyUI": [["KSampler", "CLIPTextEncode", "NewOfficialCoreNode"], {"title_aux": "ComfyUI"}],
                    "https://github.com/random-user/shadow-pack": [["KSampler", "NewOfficialCoreNode", "CLIPTextEncode"], {"title_aux": "Shadow"}],
                    "https://github.com/kijai/ComfyUI-KJNodes": [["ColorMatch", "SetNode", "GetNode"], {"title_aux": "KJNodes"}],
                    "https://github.com/rgthree/rgthree-comfy": [["Power Lora Loader (rgthree)"], {"title_aux": "rgthree"}],
                }
            ),
            encoding="utf-8",
        )
        (mgr / "custom-node-list.json").write_text(
            json.dumps(
                {
                    "custom_nodes": [
                        {
                            "id": "comfyui-kjnodes",
                            "title": "ComfyUI-KJNodes",
                            "reference": "https://github.com/kijai/ComfyUI-KJNodes",
                            "description": "Utility nodes",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        (mgr / "model-list.json").write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "filename": "qwen_3_4b.safetensors",
                            "type": "text_encoder",
                            "save_path": "default",
                            "size": "4.0GB",
                            "url": "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/qwen_3_4b.safetensors",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

    def test_scan_dedups_nodes_and_respects_crossmap_and_installed(self) -> None:
        # Place qwen_3_4b in clip/ (cross-mapped with text_encoders/) -> should be detected as installed!
        (self.cfg.drive_root / "models" / "clip" / "qwen_3_4b.safetensors").write_bytes(b"clipdata")
        # Place rgthree-comfy already cloned
        rg_dir = self.cfg.drive_root / "custom_nodes" / "rgthree-comfy"
        (rg_dir / ".git").mkdir(parents=True)
        (rg_dir / ".git" / "config").write_text('[remote "origin"]\n\turl = https://github.com/rgthree/rgthree-comfy.git\n', encoding="utf-8")

        res = wsync.scan_workflow(self.cfg, SAMPLE_GRAPH, workflow_name="demo.json")
        nodes_by_name = {n["name"]: n for n in res["nodes"]}
        self.assertEqual(nodes_by_name["rgthree-comfy"]["status"], "installed")
        self.assertFalse(nodes_by_name["rgthree-comfy"]["selected"])
        self.assertEqual(nodes_by_name["ComfyUI-KJNodes"]["status"], "downloadable")
        self.assertEqual(sorted(nodes_by_name["ComfyUI-KJNodes"]["node_types"]), ["ColorMatch", "SetNode"])
        self.assertEqual(nodes_by_name["TotallyUnknownCustomNode"]["status"], "unresolved")
        # Core nodes and Note widget should not show up as custom nodes
        self.assertNotIn("UNETLoader", nodes_by_name)
        self.assertNotIn("Note", nodes_by_name)
        self.assertNotIn("ComfyUI", nodes_by_name)
        self.assertNotIn("shadow-pack", nodes_by_name)

        # Core node without cnr_id/aux_id (including ones discovered from comfyanonymous/ComfyUI) must not be hijacked
        core_only = {"nodes": [{"id": 1, "type": "KSampler", "properties": {}}, {"id": 2, "type": "NewOfficialCoreNode", "properties": {}}]}
        core_res = wsync.scan_workflow(self.cfg, core_only, workflow_name="core.json")
        self.assertEqual(core_res["nodes"], [])
        self.assertEqual(core_res["summary"]["core_nodes"], 2)

        models_by_name = {m["name"]: m for m in res["models"]}
        self.assertEqual(models_by_name["qwen_3_4b.safetensors"]["status"], "installed")
        self.assertEqual(models_by_name["z_image_turbo_bf16.safetensors"]["status"], "downloadable")
        self.assertTrue(models_by_name["z_image_turbo_bf16.safetensors"]["selected"])
        self.assertEqual(models_by_name["my_private_style.safetensors"]["status"], "unresolved")
        self.assertIn("extra_lora.safetensors", models_by_name)
        self.assertNotIn("hello.safetensors", models_by_name)

    def test_save_workflow_bundle_strips_secret_token_and_backfills_on_rescan(self) -> None:
        _, rel1 = wsync.save_workflow_to_drive(self.cfg.drive_root, SAMPLE_GRAPH, "demo.png")
        self.assertEqual(rel1, "demo.json")
        # Same content -> does not create demo-2.json
        _, rel_same = wsync.save_workflow_to_drive(self.cfg.drive_root, SAMPLE_GRAPH, "demo.json")
        self.assertEqual(rel_same, "demo.json")
        # Different content -> appends -2
        modified = json.loads(json.dumps(SAMPLE_GRAPH))
        modified["nodes"].append({"id": 99, "type": "SaveImage", "properties": {}, "widgets_values": ["out"]})
        _, rel2 = wsync.save_workflow_to_drive(self.cfg.drive_root, modified, "demo.json")
        self.assertEqual(rel2, "demo-2.json")

        listing_before = wsync.list_workflows_and_bundles(self.cfg)
        self.assertEqual(listing_before["new_count"], 2)

        bundle = wsync.save_workflow_bundle(
            self.cfg,
            SAMPLE_GRAPH,
            workflow_name="demo.json",
            workflow_rel_path="demo.json",
            scan_models=[
                {
                    "name": "my_private_style.safetensors",
                    "directory": "loras",
                    "url": "https://civitai.com/api/download/models/123?type=Model&token=SUPERSECRET",
                    "source": "manual",
                }
            ],
            include_packages_lock=False,
        )
        lock_text = (self.cfg.drive_root / bundle["bundle_rel_path"] / "env_lock.json").read_text(encoding="utf-8")
        self.assertNotIn("SUPERSECRET", lock_text)
        self.assertIn("type=Model", lock_text)

        svc = WorkflowService(self.cfg, runtime_mode="cpu_predownload")
        rescan = svc.scan({"bundle_slug": bundle["slug"]})
        priv = next(m for m in rescan["models"] if m["name"] == "my_private_style.safetensors")
        self.assertEqual(priv["status"], "downloadable")
        self.assertEqual(priv["source"], "bundle_lock")

    def test_install_job_cpu_mode_downloads_validates_and_skips_env_install(self) -> None:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeModelServerHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)

        svc = WorkflowService(self.cfg, runtime_mode="cpu_predownload", resolve_dns_for_downloads=False)

        def fake_git(cmd, **kwargs):
            if cmd[:2] == ["git", "clone"]:
                target = Path(cmd[-1])
                target.mkdir(parents=True, exist_ok=True)
                (target / "requirements.txt").write_text("numpy\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        # Bypass loopback URL rejection ONLY for the local unit-test HTTP server.
        with (
            mock.patch.object(wsvc, "validate_download_url", side_effect=lambda u, **kw: u),
            mock.patch.object(wsvc.shutil, "which", return_value=None),
            mock.patch.object(wsvc.subprocess, "run", side_effect=fake_git),
            mock.patch.object(wsvc, "install_requirements_incremental") as inc_install,
        ):
            started = svc.start_install_job(
                {
                    "workflow": SAMPLE_GRAPH,
                    "workflow_name": "new_art.png",
                    "nodes": [{"name": "ComfyUI-KJNodes", "repo_url": "https://github.com/kijai/ComfyUI-KJNodes"}],
                    "models": [
                        {"name": "good.safetensors", "directory": "loras", "url": f"http://127.0.0.1:{port}/good.safetensors"},
                        {"name": "login.safetensors", "directory": "loras", "url": f"http://127.0.0.1:{port}/login.safetensors"},
                    ],
                    "options": {
                        "install_requirements": True,
                        "save_workflow": True,
                        "save_bundle": True,
                        "auto_save_snapshot": True,
                    },
                }
            )
            jid = started["job_id"]
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                job = svc.get_job(jid)
                if job["status"] != "running":
                    break
                time.sleep(0.1)

        self.assertEqual(job["status"], "completed_with_errors")
        inc_install.assert_not_called()  # CPU pre-download mode must not install or pollute GPU venv
        self.assertFalse(job["snapshot_triggered"])
        self.assertTrue((self.cfg.drive_root / "custom_nodes" / "ComfyUI-KJNodes").is_dir())
        self.assertTrue((self.cfg.drive_root / "models" / "loras" / "good.safetensors").is_file())
        self.assertFalse((self.cfg.drive_root / "models" / "loras" / "login.safetensors").exists())
        self.assertEqual(job["models"][1]["status"], "error")
        self.assertIn("网页", job["models"][1]["detail"])
        self.assertTrue((self.cfg.drive_root / "user" / "default" / "workflows" / "new_art.json").is_file())
        self.assertTrue((self.cfg.drive_root / job["saved_bundle_rel_path"] / "env_lock.json").is_file())

    def test_install_job_comfyui_mode_triggers_incremental_reqs_and_autosave_only_on_change(self) -> None:
        py = env.venv_python_path(self.cfg.venv_dir)
        py.parent.mkdir(parents=True, exist_ok=True)
        py.write_text("fake-py", encoding="utf-8")
        self.cfg.environment.save_snapshot = True

        existing = self.cfg.drive_root / "custom_nodes" / "ComfyUI-KJNodes"
        existing.mkdir(parents=True)
        (existing / "requirements.txt").write_text("einops\n", encoding="utf-8")

        svc = WorkflowService(self.cfg, runtime_mode="comfyui")
        with (
            mock.patch.object(wsvc, "install_requirements_incremental") as inc,
            mock.patch.object(svc.snapshot_manager, "save_if_changed_async", return_value=True) as snap_async,
        ):
            inc.return_value = env.IncrementalInstallResult(True, ["ComfyUI-KJNodes"], [], [], {})
            started = svc.start_install_job(
                {
                    "workflow": SAMPLE_GRAPH,
                    "workflow_name": "gpu_wf.json",
                    "nodes": [{"name": "ComfyUI-KJNodes", "status": "reqs_pending"}],
                    "models": [],
                    "options": {"install_requirements": True, "auto_save_snapshot": True},
                }
            )
            while True:
                job = svc.get_job(started["job_id"])
                if job["status"] != "running":
                    break
                time.sleep(0.05)

            self.assertEqual(job["status"], "completed")
            inc.assert_called_once()
            self.assertEqual(inc.call_args.kwargs["only_nodes"], ["ComfyUI-KJNodes"])
            snap_async.assert_called_once()
            self.assertTrue(job["snapshot_triggered"])
            self.assertTrue(job["restart_recommended"])

            # Second run with no env change must NOT trigger snapshot save
            snap_async.reset_mock()
            inc.return_value = env.IncrementalInstallResult(False, [], ["ComfyUI-KJNodes"], [], {})
            started2 = svc.start_install_job(
                {
                    "workflow": SAMPLE_GRAPH,
                    "workflow_name": "gpu_wf.json",
                    "nodes": [{"name": "ComfyUI-KJNodes", "status": "reqs_pending"}],
                    "models": [],
                    "options": {"install_requirements": True, "auto_save_snapshot": True},
                }
            )
            while True:
                job2 = svc.get_job(started2["job_id"])
                if job2["status"] != "running":
                    break
                time.sleep(0.05)
            self.assertEqual(job2["status"], "completed")
            snap_async.assert_not_called()

    def test_install_job_preserves_registry_url_override_and_cancelled_job_has_no_saved_path(self) -> None:
        wf = {
            "nodes": [
                {
                    "id": 1,
                    "type": "CLIPLoader",
                    "properties": {"cnr_id": "comfy-core"},
                    "widgets_values": ["qwen_3_4b.safetensors", "lumina2"],
                }
            ]
        }
        svc = WorkflowService(self.cfg, runtime_mode="cpu_predownload")
        scan = svc.scan({"workflow": wf, "workflow_name": "override.json"})
        self.assertEqual(scan["models"][0]["source"], "manager_registry")

        edited = dict(scan["models"][0])
        edited["url"] = "https://huggingface.co/mirror/repo/resolve/main/qwen_3_4b.safetensors"
        edited["directory"] = "clip"
        # Intentionally leave source="manager_registry" to verify server-side diff marks it manual.
        with mock.patch.object(wsvc, "_resolve_authorized_url", side_effect=RuntimeError("mock stop")):
            started = svc.start_install_job(
                {
                    "workflow": wf,
                    "workflow_name": "override.json",
                    "nodes": [],
                    "models": [edited],
                    "all_nodes": [],
                    "all_models": [edited],
                    "options": {"save_workflow": True, "save_bundle": True},
                }
            )
            while True:
                job = svc.get_job(started["job_id"])
                if job["status"] != "running":
                    break
                time.sleep(0.02)

        self.assertEqual(job["saved_workflow_rel_path"], "override.json")
        rescan = svc.scan({"bundle_slug": Path(job["saved_bundle_rel_path"]).name})
        self.assertEqual(rescan["models"][0]["url"], edited["url"])
        self.assertEqual(rescan["models"][0]["directory"], "clip")
        self.assertEqual(rescan["models"][0]["source"], "bundle_lock")

        # Cancelled job starting from an already-saved workflow must not report saved_workflow_rel_path.
        def cancel_immediately(*args, **kwargs):
            svc.cancel_job(cancel_jid)
            raise wsvc._JobCancelled("cancelled")

        with mock.patch.object(wsvc, "_resolve_authorized_url", side_effect=cancel_immediately):
            started2 = svc.start_install_job(
                {
                    "workflow": wf,
                    "workflow_name": "override.json",
                    "workflow_rel_path": "override.json",
                    "nodes": [],
                    "models": [edited],
                    "options": {"save_workflow": True, "save_bundle": True},
                }
            )
            cancel_jid = started2["job_id"]
            while True:
                job2 = svc.get_job(cancel_jid)
                if job2["status"] != "running":
                    break
                time.sleep(0.02)
        self.assertEqual(job2["status"], "cancelled")
        self.assertEqual(job2["saved_workflow_rel_path"], "")
        self.assertEqual(job2["saved_bundle_rel_path"], "")

    def test_dispatch_csrf_and_extension_syntax(self) -> None:
        ast.parse(render_comfyui_extension_py(), filename="colab_comfyui_assistant/__init__.py")
        html = render_workflow_ui_html()
        self.assertIn("工作流依赖同步", html)
        js = render_comfyui_extension_js()
        self.assertIn("colab_comfyui.workflow_assistant", js)

        ext_dir = install_comfyui_assistant_extension(self.cfg)
        self.assertTrue((ext_dir / "__init__.py").is_file())
        self.assertTrue((ext_dir / "web" / "colab_comfyui_assistant.js").is_file())

        svc = WorkflowService(self.cfg, runtime_mode="standalone")
        st, _, _, _ = dispatch_request(svc, "POST", "/api/scan", b"{}", headers={})
        self.assertEqual(st, 403)
        st2, _, _, _ = dispatch_request(
            svc,
            "POST",
            "/api/scan",
            b"{}",
            headers={"X-Colab-ComfyUI-Request": "1", "Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(st2, 403)

        # Standalone HTTP server roundtrip
        server = create_workflow_http_server(svc, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/colab_comfyui/ui", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/html", resp.headers.get("Content-Type", ""))

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/colab_comfyui/api/status", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["runtime_mode"], "standalone")


if __name__ == "__main__":
    unittest.main()
