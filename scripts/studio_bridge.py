"""Local HTTP adapter for AI Image Studio's ComfyUI API calls. No third-party modules."""
from __future__ import annotations

import base64
import getpass
import json
import re
import sys
from http.client import HTTPException, HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

HOST = "127.0.0.1"
PORT = 18188
MAX_PROMPT = 8 * 1024 * 1024
READ_ROUTE = re.compile(r"/(?:system_stats|object_info(?:/[\w.%+-]+)?|history/[\w-]+|view|queue)", re.ASCII)
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_DEFAULT_HTTPS_CONNECTION = HTTPSConnection


def open_https(host: str, timeout: float) -> HTTPSConnection:
    """Open an HTTPS connection, tunneling via the configured HTTP proxy when needed."""
    hostname = urlsplit(f"https://{host}").hostname or host
    if HTTPSConnection is _DEFAULT_HTTPS_CONNECTION and hostname not in _LOOPBACK_HOSTS and not proxy_bypass(hostname):
        proxies = getproxies()
        raw_proxy = proxies.get("https") or proxies.get("http") or ""
        if raw_proxy:
            parsed = urlsplit(raw_proxy)
            if parsed.scheme == "http" and parsed.hostname and parsed.port and not parsed.username and not parsed.password:
                conn = HTTPSConnection(parsed.hostname, parsed.port, timeout=timeout)
                conn.set_tunnel(hostname, 443)
                return conn
    return HTTPSConnection(host, timeout=timeout)


def tunnel_host(url: str) -> str:
    target = urlsplit(url)
    if (target.scheme != "https" or target.path not in ("", "/") or target.query or target.fragment
            or not re.fullmatch(r"[a-zA-Z0-9.-]+(?::443)?", target.netloc) or not target.hostname):
        raise ValueError("请粘贴自己的 HTTPS 隧道根地址，不要包含密码、路径或参数。")
    return target.hostname


def check_tunnel(host: str, authorization: str = "") -> None:
    # Never follow redirects. Check for a Basic challenge before asking for a password.
    conn = open_https(host, timeout=10)
    try:
        headers = {"Authorization": authorization} if authorization else {}
        conn.request("GET", "/system_stats", headers=headers)
        with conn.getresponse() as response:
            if not authorization:
                if response.status != 401 or not response.getheader("WWW-Authenticate", "").lower().startswith("basic "):
                    raise ValueError(f"未检测到 Basic Auth（HTTP {response.status}），请核对隧道和密码保护状态。")
                return
            if response.status != 200:
                raise ValueError(f"验证失败（HTTP {response.status}），请核对用户名、密码和隧道状态。")
            try:
                stats = json.loads(response.read(256 * 1024 + 1))
            except ValueError:
                stats = None
            if not (isinstance(stats, dict) and isinstance(stats.get("system"), dict)
                    and isinstance(stats.get("devices"), list)):
                raise ValueError("未收到 ComfyUI 系统信息。请核对当前会话的隧道地址。")
    finally:
        conn.close()


def create_bridge(host: str, username: str, password: str, port: int = PORT) -> ThreadingHTTPServer:
    if not username or ":" in username or not password:
        raise ValueError("用户名或密码无效。")
    auth = "Basic " + base64.b64encode(f"{username}:{password}".encode()).decode()
    check_tunnel(host, auth)

    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, *args):
            pass  # Never log URLs, filenames, prompt data or credentials.

        def reject_post(self, status):
            # Windows may reset a connection closed with unread request bytes.
            # Drain only small, bounded bodies. Never forward rejected requests.
            length = self.headers.get("Content-Length", "")
            if ("Transfer-Encoding" not in self.headers and re.fullmatch(r"[0-9]{1,5}", length)
                    and 0 < int(length) <= 65536):
                self.connection.settimeout(0.5)
                try:
                    self.rfile.read(int(length))
                except OSError:
                    pass
                finally:
                    self.connection.settimeout(self.timeout)
            self.send_error(status)

        def forward_api(self):
            # Only local, non-browser API clients. Do not pass client headers upstream.
            if (self.headers.get_all("Host") != [f"{HOST}:{self.server.server_port}"]
                    or "Origin" in self.headers or "Sec-Fetch-Site" in self.headers
                    or self.headers.get("Sec-Fetch-Mode") == "navigate"):
                return self.send_error(403)
            path = self.path.partition("?")[0]
            headers = {"Authorization": auth}
            body = None
            if self.command == "POST":
                if self.path != "/prompt":
                    return self.reject_post(404)
                if self.headers.get_content_type() != "application/json":
                    return self.reject_post(415)
                length = self.headers.get("Content-Length", "")
                if ("Transfer-Encoding" in self.headers or not re.fullmatch(r"[0-9]{1,8}", length)
                        or not 0 < int(length) <= MAX_PROMPT):
                    return self.send_error(413)
                body = self.rfile.read(int(length))
                if len(body) != int(length):
                    return self.send_error(400)
                headers["Content-Type"] = "application/json"
            elif not READ_ROUTE.fullmatch(path) or re.search(r"%2[ef]|%5c|\.\.", path, re.I):
                return self.send_error(404)

            conn = open_https(host, timeout=60)
            sent = False
            try:
                conn.request(self.command, self.path, body, headers)
                with conn.getresponse() as remote:
                    if 300 <= remote.status < 400:
                        return self.send_error(502, "Unexpected tunnel redirect")
                    self.send_response(remote.status)
                    self.send_header("Content-Type", remote.headers.get_content_type())
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    if remote.length is not None:
                        self.send_header("Content-Length", str(remote.length))
                    self.end_headers()
                    sent = True
                    while chunk := remote.read(65536):
                        self.wfile.write(chunk)
            except (HTTPException, OSError, ValueError):
                if not sent:
                    self.send_error(502, "Tunnel unavailable")
            finally:
                conn.close()

        do_GET = do_POST = forward_api

    return ThreadingHTTPServer((HOST, port), Handler)


def main() -> int:
    try:
        if not sys.stdin.isatty():
            raise ValueError("请在交互终端运行，不要通过命令行或管道传递密码。")
        host = tunnel_host(input("粘贴当前 Colab 输出的 HTTPS 隧道地址：").strip())
        check_tunnel(host)
        username = input("Basic Auth 用户名 [comfy]：").strip() or "comfy"
        password = getpass.getpass("本次 Colab 的密码（不回显）：")
        with create_bridge(host, username, password) as server:
            print(f"连接已验证。AI Image Studio 的 base_url 填 http://{HOST}:{PORT}")
            print("仅限可信电脑。本机其他进程也可使用此连接。保持窗口开启，Ctrl+C 关闭。")
            server.serve_forever()
    except KeyboardInterrupt:
        print("\n连接已关闭。")
    except ValueError as exc:
        print(exc)
        return 1
    except (EOFError, HTTPException, OSError):
        print("连接失败。请检查隧道是否有效、网络是否通畅以及本机 18188 端口是否已占用。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
