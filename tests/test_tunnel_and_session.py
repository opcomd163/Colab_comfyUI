from __future__ import annotations

import base64
import http.server
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from colab_comfyui.auth_proxy import filter_forward_headers, verify_basic_auth_header
from colab_comfyui.config import load_config
from colab_comfyui.env_manager import GPUInfo
from colab_comfyui.local_bridge import parse_gdrive_mutate_id, probe_remote_comfyui
from colab_comfyui.runner import build_comfyui_command, write_session_state
from colab_comfyui.tunnel import (
    TunnelManager,
    _probe_tunnel_ready,
    extract_cloudflared_url,
    extract_ngrok_url,
    is_cloudflared_registered,
)


class _MockComfyHandler(http.server.BaseHTTPRequestHandler):
    mode = "ok"

    def do_GET(self) -> None:  # noqa: N802
        if self.path not in ("/system_stats", "/"):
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

    def test_cloudflared_registered_and_default_protocol(self) -> None:
        self.assertFalse(is_cloudflared_registered("INF Requesting new quick Tunnel on trycloudflare.com..."))
        self.assertTrue(
            is_cloudflared_registered(
                "2026-12-15T11:44:19Z INF Registered tunnel connection connIndex=0 protocol=http2"
            )
        )
        cfg = load_config()
        self.assertEqual(cfg.tunnel.cloudflared_protocol, "http2")

    def test_cloudflared_waits_for_registration_and_falls_back_from_auto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "tunnel.log"
            fake_bin = Path(tmp) / "cloudflared"
            fake_bin.write_bytes(b"bin")
            seen_protocols: list[str] = []

            class _FakeProc:
                def __init__(self, fh: object, mode: str) -> None:
                    self._fh = fh
                    self._mode = mode
                    self._polls = 0
                    self._terminated = False

                def poll(self) -> int | None:
                    if self._terminated:
                        return 0
                    self._polls += 1
                    if self._polls == 1:
                        self._fh.write(b"INF https://pending-demo.trycloudflare.com\n")  # type: ignore[attr-defined]
                        self._fh.flush()  # type: ignore[attr-defined]
                    elif self._mode == "register" and self._polls == 3:
                        self._fh.write(  # type: ignore[attr-defined]
                            b"INF Registered tunnel connection connIndex=0 protocol=http2\n"
                        )
                        self._fh.flush()  # type: ignore[attr-defined]
                    return None

                def terminate(self) -> None:
                    self._terminated = True

                def wait(self, timeout: float | None = None) -> int:
                    return 0

            def _fake_popen(cmd: list[str], stdout: object, stderr: object) -> _FakeProc:
                proto = cmd[cmd.index("--protocol") + 1] if "--protocol" in cmd else "auto"
                seen_protocols.append(proto)
                return _FakeProc(stdout, "hang" if proto == "auto" else "register")

            mgr = TunnelManager(
                provider="cloudflared",
                local_port=8188,
                log_path=log_path,
                cloudflared_protocol="auto",
                verify_reachable=False,
                poll_interval_sec=0.05,
            )
            with (
                mock.patch("colab_comfyui.tunnel.ensure_cloudflared_binary", return_value=fake_bin),
                mock.patch("colab_comfyui.tunnel.subprocess.Popen", side_effect=_fake_popen),
            ):
                url = mgr.start(wait_timeout_sec=1)
                self.assertEqual(url, "https://pending-demo.trycloudflare.com")
                self.assertEqual(seen_protocols, ["auto", "http2"])
            mgr.stop()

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
            self.assertTrue(_probe_tunnel_ready(f"http://127.0.0.1:{port}"))

            _MockComfyHandler.mode = "auth"
            res_auth = probe_remote_comfyui(f"http://127.0.0.1:{port}")
            self.assertTrue(res_auth.online)
            self.assertTrue(res_auth.auth_required)
            self.assertTrue(_probe_tunnel_ready(f"http://127.0.0.1:{port}"))

            _MockComfyHandler.mode = "down"
            res_down = probe_remote_comfyui(f"http://127.0.0.1:{port}")
            self.assertFalse(res_down.online)
            self.assertEqual(res_down.status_code, 503)
            self.assertFalse(_probe_tunnel_ready(f"http://127.0.0.1:{port}"))
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
