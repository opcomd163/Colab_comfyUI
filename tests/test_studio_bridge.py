from __future__ import annotations

import json
import sys
import unittest
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from colab_comfyui.auth_proxy import verify_basic_auth_header
from scripts import studio_bridge


@contextmanager
def serving(server):
    with server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        worker.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            worker.join()


class MockComfy(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if not verify_basic_auth_header(self.headers.get("Authorization"), "comfy", "测试"):
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="Colab ComfyUI"')
            self.end_headers()
            return
        if self.path == "/queue":
            self.send_response(302)
            self.send_header("Location", "/view")
            self.end_headers()
            return
        if self.path.startswith("/view?"):
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.end_headers()
            self.wfile.write(b"image" * 20000)
            return
        data = {
            "/system_stats": {"system": {}, "devices": []},
            "/object_info/CheckpointLoaderSimple": {"checkpoint": "studio"},
            "/history/result": {"result": {"outputs": {}}},
        }.get(self.path)
        if self.command == "POST":
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    do_POST = do_GET


class BridgeTests(unittest.TestCase):
    def test_open_https_uses_http_proxy_tunnel_when_configured(self):
        with patch.object(studio_bridge, "getproxies", return_value={"https": "http://127.0.0.1:7890"}), \
                patch.object(studio_bridge, "proxy_bypass", return_value=False):
            conn = studio_bridge.open_https("demo.trycloudflare.com", timeout=7)
            self.assertEqual((conn.host, conn.port), ("127.0.0.1", 7890))
            self.assertEqual((conn._tunnel_host, conn._tunnel_port), ("demo.trycloudflare.com", 443))

            local = studio_bridge.open_https("127.0.0.1:8188", timeout=7)
            self.assertEqual(local._tunnel_host, None)

        with patch.object(studio_bridge, "getproxies", return_value={"https": "http://127.0.0.1:7890"}), \
                patch.object(studio_bridge, "proxy_bypass", return_value=True):
            bypassed = studio_bridge.open_https("demo.trycloudflare.com", timeout=7)
            self.assertEqual((bypassed.host, bypassed._tunnel_host), ("demo.trycloudflare.com", None))

    def test_requires_https_origin(self):
        self.assertEqual(studio_bridge.tunnel_host("https://demo.trycloudflare.com/"), "demo.trycloudflare.com")
        for url in ["http://demo", "https://u:p@demo", "https://demo:8080", "https://demo/a",
                    "https://demo?key=x", "https://demo#tab", "https://demo\\test"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                studio_bridge.tunnel_host(url)

    def test_authenticated_routes_and_boundaries(self):
        with serving(ThreadingHTTPServer(("127.0.0.1", 0), MockComfy)) as upstream, \
                patch.object(studio_bridge, "HTTPSConnection", HTTPConnection):
            host = f"127.0.0.1:{upstream}"
            studio_bridge.check_tunnel(host)
            with self.assertRaisesRegex(ValueError, "401"):
                studio_bridge.create_bridge(host, "comfy", "wrong", 0)
            with serving(studio_bridge.create_bridge(host, "comfy", "测试", 0)) as port:
                def request(url, headers=None, body=None):
                    conn = HTTPConnection("127.0.0.1", port, timeout=3)
                    try:
                        conn.request("GET" if body is None else "POST", url, body, headers or {})
                        with conn.getresponse() as response:
                            return response.status, response.read()
                    finally:
                        conn.close()

                stats = request("/system_stats", {"Sec-Fetch-Mode": "cors"})
                self.assertEqual(json.loads(stats[1]), {"system": {}, "devices": []})
                self.assertIn(b"studio", request("/object_info/CheckpointLoaderSimple")[1])
                graph = {"prompt": {"1": {"class_type": "CheckpointLoaderSimple"}}}
                response = request("/prompt", {"Content-Type": "application/json"}, json.dumps(graph))
                self.assertEqual(json.loads(response[1]), graph)
                self.assertIn(b"outputs", request("/history/result")[1])
                self.assertEqual(request("/view?filename=test.png"), (200, b"image" * 20000))
                self.assertEqual(request("/queue")[0], 502)
                for headers in [{"Origin": "https://demo"}, {"Host": "example.org"}, {"Sec-Fetch-Site": "cross-site"}]:
                    self.assertEqual(request("/system_stats", headers)[0], 403)
                for path in ["/interrupt", "/manager", "/object_info/%2e%2e", "/history", "/api/users"]:
                    self.assertEqual(request(path)[0], 404)
                self.assertEqual(request("/prompt", {"Content-Type": "text/plain"}, "{}")[0], 415)
                self.assertEqual(request("/queue", body="{}")[0], 404)
                # Invalid POST route should be rejected before checking or reading an oversized body
                self.assertEqual(request("/queue", {"Content-Type": "application/json", "Content-Length": "99999999"}, "")[0], 404)
