from __future__ import annotations

import base64
import http.server
import json
import tempfile
import threading
import unittest
from pathlib import Path

from colab_comfyui.auth_proxy import filter_forward_headers, verify_basic_auth_header
from colab_comfyui.config import load_config
from colab_comfyui.env_manager import GPUInfo
from colab_comfyui.local_bridge import parse_gdrive_mutate_id, probe_remote_comfyui
from colab_comfyui.runner import build_comfyui_command, write_session_state
from colab_comfyui.tunnel import extract_cloudflared_url, extract_ngrok_url


class _MockComfyHandler(http.server.BaseHTTPRequestHandler):
    mode = "ok"

    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/system_stats":
            self.send_response(404)
            self.end_headers()
            return
        if self.mode == "auth":
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="Colab ComfyUI"')
            self.end_headers()
            return
        if self.mode == "down":
            self.send_response(503)
            self.end_headers()
            return
        payload = json.dumps(
            {"devices": [{"name": "NVIDIA L4", "vram_total": 24 * (1024**3)}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return


class TestTunnelAuthAndSession(unittest.TestCase):
    def test_parse_gdrive_mutate_id(self) -> None:
        self.assertEqual(
            parse_gdrive_mutate_id("Created folder: Colab_ComfyUI (ID: 1ExampleFolderId_0000000000000001)"),
            "1ExampleFolderId_0000000000000001",
        )
        self.assertEqual(
            parse_gdrive_mutate_id("Uploaded: pyproject.toml (ID: 1ExampleFileId___0000000000000002)"),
            "1ExampleFileId___0000000000000002",
        )
        self.assertEqual(parse_gdrive_mutate_id('{"id": "abc_123"}'), "abc_123")
        self.assertIsNone(parse_gdrive_mutate_id("unexpected output"))

    def test_extract_tunnel_urls(self) -> None:
        cf_log = "2026-12-14 INF |  https://solar-prism-42.trycloudflare.com  |"
        self.assertEqual(extract_cloudflared_url(cf_log), "https://solar-prism-42.trycloudflare.com")
        self.assertIsNone(extract_cloudflared_url("no url yet"))

        ng_log = "t=2026 lvl=info msg='started tunnel' url=https://a1b2-34.ngrok-free.app"
        self.assertEqual(extract_ngrok_url(ng_log), "https://a1b2-34.ngrok-free.app")

    def test_filter_forward_headers_strips_content_length_when_streaming(self) -> None:
        headers = {
            "Host": "example.trycloudflare.com",
            "Authorization": "Basic abc",
            "Content-Type": "application/json",
            "Content-Length": "42",
        }
        streamed = filter_forward_headers(headers, stream_body=True)
        self.assertEqual(streamed, {"Content-Type": "application/json"})
        non_streamed = filter_forward_headers(headers, stream_body=False)
        self.assertEqual(non_streamed, {"Content-Type": "application/json", "Content-Length": "42"})

    def test_verify_basic_auth_header(self) -> None:
        token = base64.b64encode(b"comfy:s3cr3t").decode("ascii")
        self.assertTrue(verify_basic_auth_header(f"Basic {token}", "comfy", "s3cr3t"))
        self.assertFalse(verify_basic_auth_header(f"Basic {token}", "comfy", "wrong"))
        self.assertFalse(verify_basic_auth_header("Bearer xyz", "comfy", "s3cr3t"))
        self.assertFalse(verify_basic_auth_header(None, "comfy", "s3cr3t"))
        self.assertFalse(verify_basic_auth_header("Basic !!!notbase64!!!", "comfy", "s3cr3t"))

    def test_write_session_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            drive_root = Path(tmp) / "Colab_ComfyUI"
            session_file = write_session_state(
                drive_root,
                status="running",
                public_url="https://demo-node.trycloudflare.com",
                provider="cloudflared",
                port=8188,
                gpu=GPUInfo("NVIDIA A100-SXM4-40GB", 40.0, 39.2, True),
                auth_enabled=True,
                started_at="2026-12-14T22:15:00+08:00",
            )
            data = json.loads(session_file.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "running")
            self.assertEqual(data["url"], "https://demo-node.trycloudflare.com")
            self.assertEqual(data["vram_gb"], 40.0)
            self.assertTrue(data["auth_enabled"])

    def test_build_comfyui_command(self) -> None:
        cfg = load_config(
            overrides={
                "comfyui": {
                    "host": "127.0.0.1",
                    "port": 8188,
                    "vram_mode": "auto",
                    "preview_method": "auto",
                    "extra_args": ["--enable-cors-header"],
                }
            }
        )
        cmd = build_comfyui_command(Path("/venv/bin/python"), cfg, GPUInfo("Tesla T4", 15.0, 14.0, True))
        self.assertNotIn("--normalvram", cmd)
        self.assertIn("--preview-method", cmd)
        self.assertIn("--enable-cors-header", cmd)

    def test_probe_remote_comfyui_live_auth_and_down(self) -> None:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockComfyHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            _MockComfyHandler.mode = "ok"
            res_ok = probe_remote_comfyui(f"http://127.0.0.1:{port}")
            self.assertTrue(res_ok.online)
            self.assertFalse(res_ok.auth_required)
            self.assertIn("NVIDIA L4", res_ok.gpu_summary)

            _MockComfyHandler.mode = "auth"
            res_auth = probe_remote_comfyui(f"http://127.0.0.1:{port}")
            self.assertTrue(res_auth.online)
            self.assertTrue(res_auth.auth_required)

            _MockComfyHandler.mode = "down"
            res_down = probe_remote_comfyui(f"http://127.0.0.1:{port}")
            self.assertFalse(res_down.online)
            self.assertEqual(res_down.status_code, 503)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
