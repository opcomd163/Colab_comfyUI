from __future__ import annotations

import logging
import os
import platform
import re
import shutil
import stat
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

TunnelProvider = Literal["cloudflared", "ngrok", "none"]

TRY_CLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
CLOUDFLARED_REGISTERED_RE = re.compile(r"Registered tunnel connection", re.IGNORECASE)
NGROK_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.ngrok(?:-free)?\.(?:app|io|dev)")


def extract_cloudflared_url(text: str) -> str | None:
    match = TRY_CLOUDFLARE_RE.search(text)
    return match.group(0) if match else None


def is_cloudflared_registered(text: str) -> bool:
    return bool(CLOUDFLARED_REGISTERED_RE.search(text))


def _probe_tunnel_ready(url: str, timeout_sec: float = 3.0) -> bool:
    """Return True once the public tunnel edge answers with any non-5xx HTTP status."""
    target = f"{url.rstrip('/')}/"
    req = urllib.request.Request(target, headers={"User-Agent": "colab-comfyui-probe/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=max(0.5, timeout_sec)) as resp:
            return int(resp.status) < 500
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        exc.close()
        return code < 500
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def extract_ngrok_url(text: str) -> str | None:
    match = NGROK_URL_RE.search(text)
    return match.group(0) if match else None


def ensure_cloudflared_binary(bin_dir: Path, drive_cache_dir: Path | None = None) -> Path:
    """Locate or download the Linux cloudflared binary, caching it on Google Drive."""
    existing = shutil.which("cloudflared")
    if existing:
        return Path(existing)

    local_bin = bin_dir / ("cloudflared.exe" if os.name == "nt" else "cloudflared")
    if local_bin.is_file() and local_bin.stat().st_size > 1_000_000:
        return local_bin

    bin_dir.mkdir(parents=True, exist_ok=True)

    # Restore from Drive cache if available (saves GitHub download time)
    if drive_cache_dir is not None:
        cached = drive_cache_dir / "bin" / local_bin.name
        if cached.is_file() and cached.stat().st_size > 1_000_000:
            shutil.copy2(cached, local_bin)
            if os.name != "nt":
                local_bin.chmod(local_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            logger.info("已从 Google Drive 缓存恢复 cloudflared: %s", local_bin)
            return local_bin

    machine = platform.machine().lower()
    if os.name == "nt":
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    elif machine in ("aarch64", "arm64"):
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64"
    else:
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"

    logger.info("正在下载 cloudflared: %s", url)
    tmp = local_bin.with_suffix(".download")
    urllib.request.urlretrieve(url, str(tmp))
    tmp.replace(local_bin)
    if os.name != "nt":
        local_bin.chmod(local_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    if drive_cache_dir is not None:
        try:
            cache_bin_dir = drive_cache_dir / "bin"
            cache_bin_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_bin, cache_bin_dir / local_bin.name)
        except OSError:
            pass

    return local_bin


class TunnelManager:
    """Manages Cloudflare Tunnel (Quick / Named) and optional ngrok tunnels."""

    def __init__(
        self,
        provider: TunnelProvider,
        local_port: int,
        log_path: Path,
        *,
        bin_dir: Path | None = None,
        drive_cache_dir: Path | None = None,
        cloudflared_protocol: str = "http2",
        cloudflared_token: str = "",
        cloudflared_domain: str = "",
        ngrok_authtoken: str = "",
        ngrok_domain: str = "",
        venv_python: Path | None = None,
        verify_reachable: bool = True,
        poll_interval_sec: float = 0.5,
    ) -> None:
        self.provider = provider
        self.local_port = local_port
        self.log_path = log_path
        self.bin_dir = bin_dir or (log_path.parent / "bin")
        self.drive_cache_dir = drive_cache_dir
        self.cloudflared_protocol = cloudflared_protocol or "http2"
        self.cloudflared_token = cloudflared_token.strip()
        self.cloudflared_domain = cloudflared_domain.strip()
        self.ngrok_authtoken = ngrok_authtoken.strip()
        self.ngrok_domain = ngrok_domain.strip()
        self.venv_python = venv_python
        self.verify_reachable = verify_reachable
        self.poll_interval_sec = max(0.05, float(poll_interval_sec))

        self.public_url: str | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fh = None
        self._pyngrok_tunnel = None

    def is_alive(self) -> bool:
        if self.provider == "none":
            return True
        if self._pyngrok_tunnel is not None:
            return True
        return self._proc is not None and self._proc.poll() is None

    def start(self, wait_timeout_sec: int = 45) -> str:
        if self.provider == "none":
            self.public_url = f"http://127.0.0.1:{self.local_port}"
            return self.public_url
        if self.provider == "cloudflared":
            return self._start_cloudflared(wait_timeout_sec)
        if self.provider == "ngrok":
            return self._start_ngrok(wait_timeout_sec)
        raise ValueError(f"不支持的隧道类型: {self.provider}")

    def _wait_for_cloudflared_reachable(self, url: str, timeout_sec: float) -> bool:
        """Briefly verify that Cloudflare edge DNS/routing resolves before printing the URL."""
        deadline = time.monotonic() + max(1.0, timeout_sec)
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                text = self.log_path.read_text(encoding="utf-8", errors="replace") if self.log_path.exists() else ""
                raise RuntimeError(f"cloudflared 在探测连通性期间异常退出:\n{text[-1500:]}")
            remaining = deadline - time.monotonic()
            if _probe_tunnel_ready(url, timeout_sec=min(3.0, remaining)):
                return True
            time.sleep(min(1.0, max(self.poll_interval_sec, 0.2)))
        logger.warning("cloudflared 隧道已注册，但边缘探测在 %.1fs 内尚未返回响应；仍继续输出链接: %s", timeout_sec, url)
        return False

    def _launch_cloudflared_once(self, binary: Path, protocol: str, wait_timeout_sec: int) -> str:
        self.stop()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.log_path.open("wb")

        if self.cloudflared_token:
            cmd = [str(binary), "tunnel", "--no-autoupdate"]
            if protocol and protocol != "auto":
                cmd.extend(["--protocol", protocol])
            cmd.extend(["run", "--token", self.cloudflared_token])
            self._proc = subprocess.Popen(cmd, stdout=self._log_fh, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + min(wait_timeout_sec, 15)
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    text = self.log_path.read_text(encoding="utf-8", errors="replace")
                    raise RuntimeError(f"Cloudflare Named Tunnel 启动失败:\n{text}")
                if self.log_path.exists():
                    text = self.log_path.read_text(encoding="utf-8", errors="replace")
                    if is_cloudflared_registered(text):
                        logger.info("Cloudflare Named Tunnel 已注册连接 (%s)", protocol)
                        break
                time.sleep(self.poll_interval_sec)
            if self._proc.poll() is not None:
                text = self.log_path.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"Cloudflare Named Tunnel 启动失败:\n{text}")
            if self.cloudflared_domain:
                domain = self.cloudflared_domain
                self.public_url = domain if domain.startswith("http") else f"https://{domain}"
            else:
                self.public_url = "(Cloudflare Named Tunnel 已启动，请访问绑定的自定义域名)"
            return self.public_url

        cmd = [str(binary), "tunnel", "--no-autoupdate"]
        if protocol and protocol != "auto":
            cmd.extend(["--protocol", protocol])
        cmd.extend(["--url", f"http://127.0.0.1:{self.local_port}"])

        self._proc = subprocess.Popen(cmd, stdout=self._log_fh, stderr=subprocess.STDOUT)

        deadline = time.monotonic() + wait_timeout_sec
        seen_url: str | None = None
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                text = self.log_path.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"cloudflared 异常退出:\n{text[-1500:]}")
            if self.log_path.exists():
                text = self.log_path.read_text(encoding="utf-8", errors="replace")
                if not seen_url:
                    url = extract_cloudflared_url(text)
                    if url:
                        seen_url = url
                        logger.info("已获取 cloudflared 临时地址，等待隧道连接注册: %s", seen_url)
                if seen_url and is_cloudflared_registered(text):
                    logger.info("cloudflared 隧道连接已注册 (%s): %s", protocol, seen_url)
                    if self.verify_reachable:
                        probe_budget = min(15.0, max(5.0, deadline - time.monotonic()))
                        self._wait_for_cloudflared_reachable(seen_url, probe_budget)
                    self.public_url = seen_url
                    return seen_url
            time.sleep(self.poll_interval_sec)

        tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1500:] if self.log_path.exists() else ""
        if seen_url:
            raise RuntimeError(f"cloudflared 在 {wait_timeout_sec}s 内未完成隧道连接注册 ({seen_url}):\n{tail}")
        raise RuntimeError(f"cloudflared 在 {wait_timeout_sec}s 内未返回公网地址:\n{tail}")

    def _start_cloudflared(self, wait_timeout_sec: int) -> str:
        binary = ensure_cloudflared_binary(self.bin_dir, self.drive_cache_dir)
        protocols = [self.cloudflared_protocol]
        if self.cloudflared_protocol == "auto":
            # Automatic fallback to http2 if QUIC UDP is blocked in the Colab VM
            protocols.append("http2")

        last_exc: Exception | None = None
        for idx, proto in enumerate(protocols):
            try:
                if idx > 0:
                    logger.warning("正在使用 --protocol %s 重试 cloudflared...", proto)
                return self._launch_cloudflared_once(binary, proto, wait_timeout_sec)
            except Exception as exc:
                last_exc = exc
                self.stop()
        assert last_exc is not None
        raise last_exc

    def _start_ngrok(self, wait_timeout_sec: int) -> str:
        token = self.ngrok_authtoken or os.environ.get("NGROK_AUTHTOKEN", "").strip()
        if not token:
            raise RuntimeError("使用 ngrok 隧道需要提供 NGROK_AUTHTOKEN（可在表单、本地配置或 Colab Secrets 中配置）。")

        # Try ngrok CLI first if installed, otherwise use pyngrok in current/venv Python
        ngrok_bin = shutil.which("ngrok")
        if ngrok_bin:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = self.log_path.open("wb")
            subprocess.run([ngrok_bin, "config", "add-authtoken", token], check=True)
            cmd = [ngrok_bin, "http", str(self.local_port), "--log=stdout"]
            if self.ngrok_domain:
                cmd.append(f"--domain={self.ngrok_domain}")
            self._proc = subprocess.Popen(cmd, stdout=self._log_fh, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + wait_timeout_sec
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    text = self.log_path.read_text(encoding="utf-8", errors="replace")
                    raise RuntimeError(f"ngrok 异常退出:\n{text[-1500:]}")
                text = self.log_path.read_text(encoding="utf-8", errors="replace")
                url = extract_ngrok_url(text)
                if url:
                    self.public_url = url
                    return url
                time.sleep(0.5)
            raise RuntimeError(f"ngrok 在 {wait_timeout_sec}s 内未返回公网地址")

        # Fallback to pyngrok subprocess (works cleanly even when installed inside ComfyUI venv)
        py_exe = str(self.venv_python) if (self.venv_python and self.venv_python.exists()) else "python3"
        script = (
            "import os, sys, time\n"
            "from pyngrok import conf, ngrok\n"
            "conf.get_default().auth_token = os.environ['NGROK_AUTHTOKEN']\n"
            "kwargs = {'addr': int(os.environ['NGROK_PORT']), 'proto': 'http'}\n"
            "if os.environ.get('NGROK_DOMAIN'):\n"
            "    kwargs['domain'] = os.environ['NGROK_DOMAIN']\n"
            "tunnel = ngrok.connect(**kwargs)\n"
            "print(tunnel.public_url, flush=True)\n"
            "while True:\n"
            "    time.sleep(5)\n"
        )
        env = os.environ.copy()
        env["NGROK_AUTHTOKEN"] = token
        env["NGROK_PORT"] = str(self.local_port)
        if self.ngrok_domain:
            env["NGROK_DOMAIN"] = self.ngrok_domain

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.log_path.open("wb")
        self._proc = subprocess.Popen([py_exe, "-c", script], stdout=self._log_fh, stderr=subprocess.STDOUT, env=env)
        deadline = time.monotonic() + wait_timeout_sec
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                text = self.log_path.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"pyngrok 启动失败:\n{text[-1500:]}")
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
            url = extract_ngrok_url(text)
            if url:
                self.public_url = url
                return url
            time.sleep(0.5)
        raise RuntimeError(f"pyngrok 在 {wait_timeout_sec}s 内未返回公网地址")

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        self._proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None
