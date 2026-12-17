"""Stateful workflow dependency installer, model downloader, and ComfyUI assistant service."""
from __future__ import annotations

import base64
import errno
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlencode, urljoin, urlsplit

from .config import MODEL_SUBDIRS, FrameworkConfig
from .drive_layout import ensure_drive_layout, sync_dir_to_local
from .env_manager import (
    _BUILTIN_ASSISTANT_NODE,
    SnapshotManager,
    _iso_now,
    compute_env_abi_tag,
    detect_gpu,
    install_requirements_incremental,
    venv_python_path,
)
from .workflow_sync import (
    MAX_UPLOAD_BYTES,
    RegistryIndex,
    extract_workflow_from_bytes,
    find_workflow_lock,
    is_api_workflow,
    is_graph_workflow,
    list_workflows_and_bundles,
    load_bundle_workflow,
    load_saved_workflow,
    normalize_model_directory,
    normalize_repo_url,
    repo_dir_name,
    sanitize_rel_model_path,
    save_workflow_bundle,
    save_workflow_to_drive,
    scan_workflow,
    validate_download_url,
)

logger = logging.getLogger(__name__)

_ARIA2_PCT_RE = re.compile(r"\((\d{1,3})%\)")
_ARIA2_SPEED_RE = re.compile(r"DL:([0-9.]+[A-Za-z]+)")
_ARIA2_SIZE_RE = re.compile(r"([0-9.]+[A-Za-z]*B)/([0-9.]+[A-Za-z]*B)")
_HTML_PREFIXES = (b"<!doctype html", b"<html", b"<?xml")
_MAX_JOB_LOGS = 400
_MAX_STORED_JOBS = 12


def _read_optional_colab_secret(name: str) -> str:
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        val = userdata.get(name)
        if val and str(val).strip():
            return str(val).strip()
    except Exception:
        pass
    return os.environ.get(name, "").strip()


def _redact_text(text: str, secrets: tuple[str, ...]) -> str:
    out = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            out = out.replace(secret, "***")
    return out


class _SafeNoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


def _is_host_match(hostname: str, suffix: str) -> bool:
    h = hostname.lower().rstrip(".")
    return h == suffix or h.endswith("." + suffix)


def _resolve_authorized_url(
    url: str,
    *,
    hf_token: str = "",
    civitai_api_key: str = "",
    max_redirects: int = 6,
    resolve_dns: bool = True,
) -> tuple[str, dict[str, str]]:
    """Resolve safe redirects so auth tokens are only sent to their matching origin host."""
    current = validate_download_url(url, resolve_dns=resolve_dns)
    parsed = urlsplit(current)

    if civitai_api_key and parsed.scheme == "https" and _is_host_match(parsed.hostname or "", "civitai.com"):
        if "token=" not in parsed.query.lower():
            sep = "&" if parsed.query else ""
            current = parsed._replace(query=f"{parsed.query}{sep}{urlencode({'token': civitai_api_key})}").geturl()
        return current, {}

    if not (hf_token and parsed.scheme == "https" and _is_host_match(parsed.hostname or "", "huggingface.co")):
        return current, {}

    opener = urllib.request.build_opener(_SafeNoRedirectHandler())
    headers = {"User-Agent": "colab-comfyui/0.2", "Authorization": f"Bearer {hf_token}"}
    for _ in range(max_redirects):
        req = urllib.request.Request(current, method="HEAD", headers=headers)
        try:
            with opener.open(req, timeout=20) as resp:
                if 200 <= resp.status < 300:
                    return current, {"Authorization": f"Bearer {hf_token}"}
                break
        except urllib.error.HTTPError as exc:
            code = exc.code
            loc = exc.headers.get("Location")
            exc.close()
            if code in (301, 302, 303, 307, 308) and loc:
                nxt = validate_download_url(urljoin(current, loc), resolve_dns=resolve_dns)
                if _is_host_match(urlsplit(nxt).hostname or "", "huggingface.co"):
                    current = nxt
                    continue
                # Redirected to signed CDN (e.g. cas-bridge.xethub.hf.co / S3): drop Authorization header.
                return nxt, {}
            break
        except (urllib.error.URLError, TimeoutError, OSError):
            break
    return current, {"Authorization": f"Bearer {hf_token}"}


def _validate_and_publish_model(
    tmp_file: Path,
    dest: Path,
    *,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[int | None, str], None] | None = None,
) -> int:
    if not tmp_file.is_file():
        raise IOError("下载后未找到临时文件")
    size = tmp_file.stat().st_size
    if size == 0:
        raise IOError("下载的文件为空，请检查链接或访问权限")
    with tmp_file.open("rb") as fh:
        head = fh.read(256).lstrip().lower()
    if head.startswith(_HTML_PREFIXES):
        raise IOError("下载结果是网页而非模型文件，请检查链接是否为直链，以及是否需要填写 HF Token / Civitai API Key")
    if dest.exists():
        raise FileExistsError(f"目标模型已存在，跳过覆盖: {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp_file.replace(dest)
        return size
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise

    # Cross-filesystem move (e.g. Colab local SSD -> Google Drive FUSE):
    # stream sequentially in large chunks into a sibling staging file, then atomically replace.
    staged = dest.parent / f".{dest.name}.part-{uuid.uuid4().hex[:8]}"
    copied = 0
    t0 = time.monotonic()
    last_report = 0.0
    try:
        with tmp_file.open("rb") as src_fh, staged.open("wb") as dst_fh:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise _JobCancelled("用户已取消写入云盘")
                buf = src_fh.read(8 * 1024 * 1024)
                if not buf:
                    break
                dst_fh.write(buf)
                copied += len(buf)
                now = time.monotonic()
                if progress_cb is not None and (now - last_report >= 0.5 or copied == size):
                    elapsed = max(0.05, now - t0)
                    speed_mb = copied / elapsed / (1024**2)
                    progress_cb(
                        99,
                        f"写入云盘 {copied / (1024**2):.0f} / {size / (1024**2):.0f} MB · {speed_mb:.1f} MB/s",
                    )
                    last_report = now
        if staged.stat().st_size != size:
            raise IOError(f"写入云盘大小不一致：预期 {size} 字节，实际 {staged.stat().st_size} 字节")
        if dest.exists():
            raise FileExistsError(f"目标模型已存在，跳过覆盖: {dest.name}")
        staged.replace(dest)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    tmp_file.unlink(missing_ok=True)
    return size


class _JobCancelled(Exception):
    pass


def _download_with_aria2(
    url: str,
    tmp_dir: Path,
    filename: str,
    *,
    headers: dict[str, str],
    cancel_event: threading.Event,
    progress_cb: Callable[[int | None, str], None],
    secrets: tuple[str, ...],
) -> Path:
    aria2 = shutil.which("aria2c")
    if not aria2:
        raise FileNotFoundError("aria2c not found")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        aria2,
        "-x",
        "16",
        "-s",
        "16",
        "-k",
        "8M",
        "-c",
        "--file-allocation=none",
        "--disk-cache=64M",
        "--auto-file-renaming=false",
        "--summary-interval=2",
        "--console-log-level=warn",
        "--download-result=hide",
        "--max-tries=4",
        "--retry-wait=3",
        "--connect-timeout=20",
        "--timeout=60",
        "--max-file-not-found=2",
        "-d",
        str(tmp_dir),
        "-i",
        "-",
    ]
    lines = [url, f"  out={filename}"]
    for k, v in headers.items():
        lines.append(f"  header={k}: {v}")
    job_input = "\n".join(lines) + "\n"

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        proc.stdin.write(job_input)
        proc.stdin.close()
    except OSError:
        pass

    # A silent aria2c can block readline indefinitely. Cancellation must not
    # depend on the next progress message arriving.
    finished = threading.Event()

    def stop_on_cancel() -> None:
        while not finished.wait(0.1):
            if cancel_event.is_set():
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                except ProcessLookupError:
                    pass
                return

    watcher = threading.Thread(target=stop_on_cancel, daemon=True)
    watcher.start()
    last_line = ""
    try:
        while True:
            if cancel_event.is_set():
                raise _JobCancelled("用户已取消下载")
            line = proc.stdout.readline()
            if not line:
                if proc.poll() is not None:
                    break
                time.sleep(0.2)
                continue
            clean = _redact_text(line.strip(), secrets)
            if not clean:
                continue
            last_line = clean
            pct_m = _ARIA2_PCT_RE.search(clean)
            if pct_m:
                pct = max(0, min(99, int(pct_m.group(1))))
                spd = _ARIA2_SPEED_RE.search(clean)
                sz = _ARIA2_SIZE_RE.search(clean)
                detail = ""
                if sz:
                    detail = f"{sz.group(1)} / {sz.group(2)}"
                if spd:
                    detail = f"{detail} · {spd.group(1)}/s".strip(" ·")
                progress_cb(pct, detail)
        code = proc.wait()
        if cancel_event.is_set():
            raise _JobCancelled("用户已取消下载")
        if code != 0:
            raise RuntimeError(f"aria2c 下载失败 (code={code}): {last_line[:240]}")
    finally:
        finished.set()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        watcher.join(timeout=1)
        proc.stdout.close()

    out_path = tmp_dir / filename
    if (tmp_dir / f"{filename}.aria2").exists() or not out_path.is_file():
        raise RuntimeError("aria2c 下载未完成，可重新运行以断点续传")
    return out_path


def _download_with_urllib(
    url: str,
    tmp_dir: Path,
    filename: str,
    *,
    headers: dict[str, str],
    cancel_event: threading.Event,
    progress_cb: Callable[[int | None, str], None],
    secrets: tuple[str, ...],
    resolve_dns: bool = True,
) -> Path:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_path = tmp_dir / filename
    # Only append to a verified, contiguous urllib prefix. aria2 uses sparse files.
    if (tmp_dir / f"{filename}.aria2").exists():
        raise RuntimeError("存在 aria2 分段下载，请恢复 aria2c 后继续或清理该临时分片")
    validator_path = tmp_dir / ".if-range"
    validator = validator_path.read_text(encoding="utf-8").strip() if validator_path.is_file() else ""
    existing = out_path.stat().st_size if validator and out_path.is_file() else 0

    current_url = url
    opener = urllib.request.build_opener(_SafeNoRedirectHandler())
    req_headers = {"User-Agent": "colab-comfyui/0.2", **headers}
    if existing > 0:
        req_headers["Range"] = f"bytes={existing}-"
        req_headers["If-Range"] = validator

    resp = None
    mode = "wb"
    downloaded = 0
    total: int | None = None

    for _ in range(8):
        if cancel_event.is_set():
            raise _JobCancelled("用户已取消下载")
        req = urllib.request.Request(current_url, headers=req_headers)
        try:
            resp = opener.open(req, timeout=45)
            try:
                cl = resp.headers.get("Content-Length")
                if cl is not None and not cl.isdigit():
                    raise RuntimeError("服务端返回无效的 Content-Length")
                length = int(cl) if cl else None
                etag = resp.headers.get("ETag", "")
                returned_validator = (etag if etag.startswith('"') else resp.headers.get("Last-Modified", ""))
                if resp.status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", resp.headers.get("Content-Range", ""), re.I)
                    if not existing or not match:
                        raise RuntimeError("续传响应缺少有效的 Content-Range")
                    start, end, total = map(int, match.groups())
                    if (start != existing or end != total - 1 or start > end
                            or (length is not None and length != total - start)
                            or (returned_validator and returned_validator != validator)):
                        raise RuntimeError("续传范围或文件版本不一致，已停止拼接")
                    mode, downloaded = "ab", existing
                elif resp.status == 200:
                    if length is None and not getattr(resp, "chunked", False):
                        raise RuntimeError("响应无长度或分块结束标志，无法确认模型完整性")
                    total = length
                else:
                    raise RuntimeError(f"不支持的下载响应 HTTP {resp.status}")
            except Exception:
                resp.close()
                raise
            break
        except urllib.error.HTTPError as exc:
            code = exc.code
            loc = exc.headers.get("Location")
            exc.close()
            if code == 416 and existing > 0:
                # Server says range is invalid; restart cleanly.
                existing = 0
                out_path.unlink(missing_ok=True)
                req_headers.pop("Range", None)
                req_headers.pop("If-Range", None)
                validator_path.unlink(missing_ok=True)
                continue
            if code in (301, 302, 303, 307, 308) and loc:
                nxt = validate_download_url(urljoin(current_url, loc), resolve_dns=resolve_dns)
                if (urlsplit(nxt).hostname or "").lower() != (urlsplit(current_url).hostname or "").lower():
                    req_headers.pop("Authorization", None)
                current_url = nxt
                continue
            raise RuntimeError(_redact_text(f"HTTP {code}: 下载失败，请检查链接与授权", secrets)) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(_redact_text(f"网络错误: {exc}", secrets)) from exc

    if resp is None:
        raise RuntimeError("重定向次数过多，无法下载模型")

    last_report = 0.0
    t0 = time.monotonic()
    try:
        with resp, out_path.open(mode) as fh:
            if mode == "wb":
                validator_path.unlink(missing_ok=True)
                if returned_validator:
                    validator_path.write_text(returned_validator, encoding="utf-8")
            while True:
                if cancel_event.is_set():
                    raise _JobCancelled("用户已取消下载")
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                now = time.monotonic()
                if now - last_report >= 0.4:
                    elapsed = max(0.05, now - t0)
                    speed_mb = (downloaded - (existing if mode == "ab" else 0)) / elapsed / (1024**2)
                    pct = min(99, int(downloaded * 100 / total)) if total and total > 0 else None
                    if total and total > 0:
                        detail = f"{downloaded / (1024**2):.1f} / {total / (1024**2):.1f} MB · {speed_mb:.1f} MB/s"
                    else:
                        detail = f"{downloaded / (1024**2):.1f} MB · {speed_mb:.1f} MB/s"
                    progress_cb(pct, detail)
                    last_report = now
    except _JobCancelled:
        raise
    except (OSError, urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(_redact_text(f"写入或下载中断: {exc}", secrets)) from exc

    if cancel_event.is_set():
        raise _JobCancelled("用户已取消下载")
    if total is not None and (downloaded != total or out_path.stat().st_size != total):
        raise RuntimeError(f"下载不完整：收到 {downloaded} 字节，预期 {total} 字节，已保留临时文件")
    validator_path.unlink(missing_ok=True)
    return out_path


class WorkflowService:
    """Shared backend powering both ComfyUI's embedded UI and the standalone CPU Web UI."""

    def __init__(
        self,
        config: FrameworkConfig,
        *,
        runtime_mode: str = "standalone",
        allow_env_install: bool | None = None,
        allow_snapshot_save: bool | None = None,
        allow_restart: bool | None = None,
        allow_colab_secrets: bool = False,
        live_nodes_provider: Callable[[], set[str]] | None = None,
        restart_flag_path: Path | None = None,
        resolve_dns_for_downloads: bool = True,
    ) -> None:
        self.config = config
        self.runtime_mode = runtime_mode
        self.allow_colab_secrets = allow_colab_secrets
        self.live_nodes_provider = live_nodes_provider
        self.restart_flag_path = restart_flag_path or (config.local_runtime_path / ".restart_comfyui")
        self.resolve_dns_for_downloads = resolve_dns_for_downloads

        is_cpu_only = runtime_mode == "cpu_predownload"
        venv_exists = venv_python_path(config.venv_dir).is_file()
        self.allow_env_install = (not is_cpu_only) if allow_env_install is None else allow_env_install
        self.allow_snapshot_save = (not is_cpu_only and config.environment.save_snapshot) if allow_snapshot_save is None else allow_snapshot_save
        self.allow_restart = (runtime_mode == "comfyui") if allow_restart is None else allow_restart
        if runtime_mode == "standalone" and allow_env_install is None and not venv_exists:
            self.allow_env_install = False
            self.allow_snapshot_save = False

        self.snapshot_manager = SnapshotManager(config)
        self.registry = RegistryIndex(config.drive_root, self._persistent_custom_nodes_dir())
        self._jobs_guard = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._job_cancels: dict[str, threading.Event] = {}
        self._active_job_id: str | None = None
        self._closed = False

    def _choose_download_tmp_dir(self, dl_key: str, size_bytes: Any = None) -> tuple[Path, bool]:
        """Prefer local SSD staging when it lives on a different filesystem from Drive with ample free space."""
        drive_tmp = self.config.drive_root / ".downloads" / dl_key
        try:
            if drive_tmp.is_dir() and any(drive_tmp.iterdir()):
                return drive_tmp, False
        except OSError:
            pass

        local_root = self.config.local_runtime_path
        probe_local = local_root if local_root.exists() else local_root.parent
        probe_drive = self.config.drive_root if self.config.drive_root.exists() else self.config.drive_root.parent
        try:
            if not probe_local.exists() or not probe_drive.exists():
                return drive_tmp, False
            if os.stat(probe_local).st_dev == os.stat(probe_drive).st_dev:
                return drive_tmp, False
            reserve_gb = max(0.0, float(self.config.storage.min_free_ssd_gb))
            needed_bytes = int(reserve_gb * (1024**3))
            if isinstance(size_bytes, (int, float)) and size_bytes > 0:
                needed_bytes += int(size_bytes) + 256 * 1024 * 1024
            else:
                needed_bytes += 16 * (1024**3)
            if shutil.disk_usage(probe_local).free < needed_bytes:
                return drive_tmp, False
            local_tmp = local_root / ".downloads" / dl_key
            local_tmp.mkdir(parents=True, exist_ok=True)
            return local_tmp, True
        except OSError:
            return drive_tmp, False

    def close_if_idle(self) -> None:
        """Retire a notebook service without orphaning a running download."""
        with self._jobs_guard:
            if self._active_job_id and self._jobs[self._active_job_id]["status"] == "running":
                raise RuntimeError("面板有正在执行的任务，请先等待任务完成或取消后再运行本格。")
            self._closed = True

    def _persistent_custom_nodes_dir(self) -> Path:
        return self.config.drive_root / "custom_nodes"

    def _live_node_types(self, extra: list[str] | None = None) -> set[str]:
        result: set[str] = set()
        if extra:
            result.update(str(x) for x in extra if isinstance(x, str))
        if self.live_nodes_provider is not None:
            try:
                result.update(self.live_nodes_provider() or set())
            except Exception:
                pass
        return result

    def _can_env_install_now(self) -> bool:
        return self.allow_env_install and venv_python_path(self.config.venv_dir).is_file()

    def get_status(self) -> dict[str, Any]:
        drive_root = self.config.drive_root
        drive_free_gb = None
        drive_total_gb = None
        if drive_root.exists():
            try:
                usage = shutil.disk_usage(drive_root)
                drive_free_gb = round(usage.free / (1024**3), 2)
                drive_total_gb = round(usage.total / (1024**3), 2)
            except OSError:
                pass

        self.registry.load(auto_fetch=False)
        active = self._get_active_job_summary()
        gpu = detect_gpu() if self.runtime_mode == "comfyui" else None
        return {
            "runtime_mode": self.runtime_mode,
            "drive_root": str(drive_root),
            "drive_free_gb": drive_free_gb,
            "drive_total_gb": drive_total_gb,
            "gpu": gpu.name if gpu else "",
            "gpu_available": bool(gpu and gpu.available),
            "abi_tag": compute_env_abi_tag(self.config.environment.mode),
            "capabilities": {
                "can_install_env": self._can_env_install_now(),
                "can_save_snapshot": self.allow_snapshot_save and venv_python_path(self.config.venv_dir).is_file(),
                "can_restart_comfyui": self.allow_restart,
                "has_aria2": bool(shutil.which("aria2c")),
                "uses_colab_secrets": self.allow_colab_secrets,
            },
            "snapshot": self.snapshot_manager.get_status(),
            "registry": self.registry.status(),
            "model_categories": list(MODEL_SUBDIRS),
            "active_job": active,
        }

    def list_workflows(self) -> dict[str, Any]:
        return list_workflows_and_bundles(self.config)

    def refresh_registry(self) -> dict[str, Any]:
        return self.registry.refresh()

    def scan(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Scan a workflow from rel_path, bundle_slug, inline JSON, or base64-encoded file."""
        auto_fetch = bool(payload.get("auto_fetch_registry", False))
        extra_nodes = payload.get("installed_node_types") if isinstance(payload.get("installed_node_types"), list) else None
        include_workflow = bool(payload.get("include_workflow", True))

        wf: dict[str, Any]
        wf_format: str
        source_kind = "json"
        wf_name = str(payload.get("workflow_name") or payload.get("filename") or "workflow.json")
        wf_rel_path = str(payload.get("workflow_rel_path") or "").strip()
        bundle_lock: dict[str, Any] | None = None

        if payload.get("content_base64"):
            b64 = str(payload["content_base64"]).strip()
            if len(b64) > (MAX_UPLOAD_BYTES * 4) // 3 + 16:
                raise ValueError(f"上传文件超出大小限制（{MAX_UPLOAD_BYTES // (1024 * 1024)} MB）")
            try:
                raw = base64.b64decode(b64, validate=True)
            except ValueError as exc:
                raise ValueError("文件内容 Base64 编码无效") from exc
            wf, wf_format, source_kind = extract_workflow_from_bytes(raw, wf_name)
        elif payload.get("bundle_slug"):
            wf, wf_format, bundle_lock = load_bundle_workflow(self.config, str(payload["bundle_slug"]))
            wf_name = str(bundle_lock.get("workflow_name") or wf_name)
            wf_rel_path = str(bundle_lock.get("workflow_rel_path") or wf_name)
            source_kind = "bundle"
        elif wf_rel_path and "workflow" not in payload:
            wf, wf_format, wf_rel_path = load_saved_workflow(self.config, wf_rel_path)
            wf_name = Path(wf_rel_path).name
            source_kind = "saved_workflow"
        elif isinstance(payload.get("workflow"), dict):
            wf = payload["workflow"]
            if is_graph_workflow(wf):
                wf_format = "graph"
            elif is_api_workflow(wf):
                wf_format = "api"
            else:
                raise ValueError("传入的工作流对象不是有效的 ComfyUI 工作流")
            source_kind = str(payload.get("source_kind") or "active_canvas")
        else:
            raise ValueError("请提供工作流文件、已保存工作流路径、清单标识或当前画布数据")

        if not bundle_lock and wf_rel_path:
            bundle_lock = find_workflow_lock(self.config.drive_root, wf_rel_path)
        result = scan_workflow(
            self.config,
            wf,
            workflow_name=wf_name,
            workflow_format=wf_format,
            source_kind=source_kind,
            workflow_rel_path=wf_rel_path,
            installed_node_types=self._live_node_types(extra_nodes),
            registry=self.registry,
            auto_fetch_registry=auto_fetch,
            bundle_lock=bundle_lock,
        )

        # Backfill previously saved manual URLs when re-scanning from a workflow bundle
        if bundle_lock:
            saved_nodes = {
                (n.get("id") or str(n.get("name") or "").lower()): n
                for n in (bundle_lock.get("custom_nodes") or [])
                if isinstance(n, dict)
            }
            for item in result["nodes"]:
                prev = saved_nodes.get(item["id"]) or saved_nodes.get(item["name"].lower())
                if not prev or item["status"] not in ("unresolved", "downloadable"):
                    continue
                if item["status"] == "downloadable" and prev.get("source") not in ("manual", "bundle_lock"):
                    continue
                norm = normalize_repo_url(str(prev.get("repo_url") or ""))
                if norm:
                    item["repo_url"] = norm
                    item["source"] = "bundle_lock"
                    item["status"] = "downloadable"
                    item["selected"] = True
            # Recompute summary counters after backfill
            result["summary"]["models_downloadable"] = sum(1 for m in result["models"] if m["status"] == "downloadable")
            result["summary"]["models_unresolved"] = sum(1 for m in result["models"] if m["status"] == "unresolved")
            result["summary"]["custom_nodes_downloadable"] = sum(1 for n in result["nodes"] if n["status"] == "downloadable")
            result["summary"]["custom_nodes_unresolved"] = sum(1 for n in result["nodes"] if n["status"] == "unresolved")
            result["summary"]["downloadable_total"] = (
                result["summary"]["models_downloadable"]
                + result["summary"]["custom_nodes_downloadable"]
                + result["summary"]["custom_nodes_reqs_pending"]
            )
            result["summary"]["missing_total"] = (
                sum(1 for n in result["nodes"] if n["status"] != "installed")
                + sum(1 for m in result["models"] if m["status"] != "installed")
            )

        if not include_workflow:
            result.pop("workflow_json", None)
        return result

    def _apply_bundle_edits(
        self,
        scan_res: dict[str, Any],
        *,
        all_nodes: list[dict[str, Any]] | None = None,
        all_models: list[dict[str, Any]] | None = None,
        plan_nodes: list[dict[str, Any]] | None = None,
        plan_models: list[dict[str, Any]] | None = None,
        strict: bool = True,
    ) -> None:
        """Apply user-edited repo URLs, model URLs, and directories only for graph dependencies."""
        for kind, field, raw_all, raw_plan in (
            ("nodes", "repo_url", all_nodes or [], plan_nodes or []),
            ("models", "url", all_models or [], plan_models or []),
        ):
            edits: dict[Any, dict[str, Any]] = {}
            for row in raw_all:
                if isinstance(row, dict) and row.get("id"):
                    edits[row["id"]] = dict(row)
            for row in raw_plan:
                if isinstance(row, dict) and row.get("id"):
                    merged = dict(edits.get(row["id"]) or {})
                    merged.update(row)
                    edits[row["id"]] = merged
            for item in scan_res[kind]:
                edit = edits.get(item["id"])
                if not edit:
                    continue
                if kind == "models" and "directory" in edit:
                    if edit["directory"] in MODEL_SUBDIRS:
                        item["directory"] = edit["directory"]
                    elif strict:
                        raise ValueError("模型目录无效")
                if field in edit:
                    value = str(edit[field] or "").strip()
                    if value:
                        try:
                            validated = validate_download_url(value) if kind == "models" else normalize_repo_url(value)
                        except ValueError:
                            if strict:
                                raise
                            continue
                        if not validated:
                            if strict:
                                raise ValueError("节点仓库地址无效")
                            continue
                        value = validated
                    if item[field] != value:
                        item["source"] = "manual"
                    item[field] = value

    def save_bundle_only(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Persist workflow JSON and its companion env_lock.json (+ optional snapshot save)."""
        ensure_drive_layout(self.config.drive_root, write_guides=False)
        scan_res = self.scan({**payload, "include_workflow": True})
        self._apply_bundle_edits(
            scan_res,
            all_nodes=payload.get("all_nodes") if isinstance(payload.get("all_nodes"), list) else [],
            all_models=payload.get("all_models") if isinstance(payload.get("all_models"), list) else [],
            strict=True,
        )
        wf = scan_res["workflow_json"]
        wf_name = str(payload.get("workflow_name") or scan_res["workflow_name"])
        wf_rel = str(payload.get("workflow_rel_path") or scan_res.get("workflow_rel_path") or "")
        save_wf = bool(payload.get("save_workflow", True))
        overwrite = bool(payload.get("overwrite_workflow", False))

        saved_rel = wf_rel
        if save_wf:
            _, saved_rel = save_workflow_to_drive(
                self.config.drive_root, wf, wf_name, workflow_rel_path=wf_rel, overwrite=overwrite
            )

        bundle = save_workflow_bundle(
            self.config,
            wf,
            workflow_name=Path(saved_rel or wf_name).name,
            workflow_rel_path=saved_rel or wf_name,
            scan_nodes=scan_res["nodes"],
            scan_models=scan_res["models"],
        )

        snapshot_triggered = False
        if bool(payload.get("auto_save_snapshot", False)) and self.allow_snapshot_save:
            snapshot_triggered = self.snapshot_manager.save_if_changed_async(
                force=False, reason="bundle_save", workflow_name=bundle["workflow_rel_path"]
            )

        return {
            "saved_workflow_rel_path": saved_rel,
            "bundle": bundle,
            "snapshot_triggered": snapshot_triggered,
            "snapshot": self.snapshot_manager.get_status(),
        }

    def trigger_save_env(self, *, force: bool = False, reason: str = "manual") -> dict[str, Any]:
        if not self.allow_snapshot_save:
            raise RuntimeError("当前运行模式不支持保存 GPU 环境快照（请先启动 GPU 运行时）。")
        started = self.snapshot_manager.save_if_changed_async(force=force, reason=reason)
        return {
            "started": started,
            "snapshot": self.snapshot_manager.get_status(),
        }

    def request_restart_comfyui(self) -> dict[str, Any]:
        if not self.allow_restart:
            raise RuntimeError("当前运行模式不支持重启 ComfyUI。")
        with self._jobs_guard:
            if self._active_job_id and self._jobs.get(self._active_job_id, {}).get("status") == "running":
                raise RuntimeError("当前有正在执行的下载或安装任务，请等待完成后再重启。")
        self.restart_flag_path.parent.mkdir(parents=True, exist_ok=True)
        self.restart_flag_path.write_text(_iso_now() + "\n", encoding="utf-8")
        return {"ok": True, "message": "已提交 ComfyUI 重启请求，隧道地址保持不变，请稍候 10-30 秒后刷新页面。"}

    def _get_active_job_summary(self) -> dict[str, Any] | None:
        with self._jobs_guard:
            if not self._active_job_id:
                return None
            job = self._jobs.get(self._active_job_id)
            if not job or job["status"] != "running":
                return None
            return {
                "id": job["id"],
                "status": job["status"],
                "workflow_name": job["workflow_name"],
                "phase": job["phase"],
                "progress_pct": job["progress_pct"],
            }

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._jobs_guard:
            job = self._jobs.get(job_id)
            if job is None:
                raise FileNotFoundError(f"未找到任务: {job_id}")
            return json.loads(json.dumps(job, ensure_ascii=False))

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._jobs_guard:
            ev = self._job_cancels.get(job_id)
            job = self._jobs.get(job_id)
            if ev is None or job is None:
                raise FileNotFoundError(f"未找到任务: {job_id}")
            ev.set()
            job["cancel_requested"] = True
            return {"ok": True, "job_id": job_id}

    def start_install_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate selections and launch a background install/download job."""
        # Extract secrets first so they are never stored in job state or serialized.
        hf_token = str(payload.get("hf_token") or "").strip()
        civitai_key = str(payload.get("civitai_api_key") or "").strip()
        if self.allow_colab_secrets:
            hf_token = hf_token or _read_optional_colab_secret("HF_TOKEN")
            civitai_key = civitai_key or _read_optional_colab_secret("CIVITAI_API_KEY")

        selected_nodes_raw = payload.get("nodes") if isinstance(payload.get("nodes"), list) else []
        selected_models_raw = payload.get("models") if isinstance(payload.get("models"), list) else []
        options = payload.get("options") if isinstance(payload.get("options"), dict) else {}

        install_reqs = bool(options.get("install_requirements", True)) and self._can_env_install_now()
        save_workflow = bool(options.get("save_workflow", True))
        overwrite_workflow = bool(options.get("overwrite_workflow", False))
        save_bundle = bool(options.get("save_bundle", True))
        auto_save_snapshot = bool(options.get("auto_save_snapshot", True)) and self.allow_snapshot_save

        workflow_obj = payload.get("workflow") if isinstance(payload.get("workflow"), dict) else None
        workflow_name = str(payload.get("workflow_name") or "workflow.json")
        workflow_rel_path = str(payload.get("workflow_rel_path") or "")
        all_scan_nodes = payload.get("all_nodes") if isinstance(payload.get("all_nodes"), list) else []
        all_scan_models = payload.get("all_models") if isinstance(payload.get("all_models"), list) else []

        # Validate selected nodes
        nodes_plan: list[dict[str, Any]] = []
        seen_node_dirs: set[str] = set()
        for raw in selected_nodes_raw:
            if not isinstance(raw, dict):
                continue
            status_hint = str(raw.get("status") or "")
            raw_url = str(raw.get("repo_url") or "").strip()
            name = str(raw.get("name") or "").strip()
            if status_hint == "reqs_pending" and name:
                if not re.fullmatch(r"[A-Za-z0-9._-]+", name) or name in (".", "..", _BUILTIN_ASSISTANT_NODE):
                    raise ValueError(f"非法的节点目录名: {name}")
                dir_name = name
                norm_url = normalize_repo_url(raw_url) if raw_url else ""
            else:
                norm_url = normalize_repo_url(raw_url)
                if not norm_url:
                    raise ValueError(f"节点「{raw.get('title') or name or raw_url}」缺少有效的 HTTPS 仓库链接（支持 GitHub/GitLab/HF 等）")
                dir_name = repo_dir_name(norm_url)
            if dir_name.lower() in seen_node_dirs:
                continue
            seen_node_dirs.add(dir_name.lower())
            nodes_plan.append(
                {
                    "id": str(raw.get("id") or f"node:{dir_name}"),
                    "name": dir_name,
                    "title": str(raw.get("title") or dir_name),
                    "repo_url": norm_url,
                    "node_types": list(raw.get("node_types") or []),
                    "status": "pending",
                    "detail": "",
                }
            )

        # Validate selected models
        models_plan: list[dict[str, Any]] = []
        seen_model_targets: set[str] = set()
        for raw in selected_models_raw:
            if not isinstance(raw, dict):
                continue
            raw_url = str(raw.get("url") or "").strip()
            clean_url = validate_download_url(raw_url, resolve_dns=False)
            raw_dir = str(raw.get("directory") or "custom").strip()
            canon_dir, _ = normalize_model_directory(raw_dir)
            if not canon_dir or canon_dir not in MODEL_SUBDIRS:
                canon_dir = "custom"
            rel_name = sanitize_rel_model_path(str(raw.get("rel_name") or raw.get("name") or ""))
            target_rel = f"{canon_dir}/{rel_name}"
            if target_rel in seen_model_targets:
                continue
            seen_model_targets.add(target_rel)
            models_plan.append(
                {
                    "id": str(raw.get("id") or f"model:{target_rel}"),
                    "name": rel_name.rsplit("/", 1)[-1],
                    "rel_name": rel_name,
                    "directory": canon_dir,
                    "target_rel_path": target_rel,
                    "url": clean_url,
                    "status": "pending",
                    "progress_pct": 0,
                    "detail": "",
                }
            )

        if not nodes_plan and not models_plan and not (workflow_obj and (save_workflow or save_bundle)):
            raise ValueError("请至少勾选一个节点或模型，或选择保存工作流。")

        with self._jobs_guard:
            if self._closed:
                raise RuntimeError("此面板已关闭，请使用新面板。")
            if self._active_job_id and self._jobs.get(self._active_job_id, {}).get("status") == "running":
                raise RuntimeError("已有任务正在执行，请等待当前任务完成或先取消。")

            job_id = uuid.uuid4().hex[:12]
            cancel_ev = threading.Event()
            job: dict[str, Any] = {
                "id": job_id,
                "status": "running",
                "phase": "initializing",
                "workflow_name": workflow_name,
                "workflow_rel_path": workflow_rel_path,
                "created_at": _iso_now(),
                "finished_at": None,
                "cancel_requested": False,
                "progress_pct": 0,
                "current_item": "",
                "nodes": [dict(n) for n in nodes_plan],
                "models": [dict(m) for m in models_plan],
                "env_install": {
                    "enabled": install_reqs,
                    "status": "pending" if (install_reqs and nodes_plan) else "skipped",
                    "installed": [],
                    "skipped": [],
                    "failed": [],
                    "env_changed": False,
                },
                "saved_workflow_rel_path": "",
                "saved_bundle_rel_path": "",
                "snapshot_triggered": False,
                "snapshot_message": "",
                "restart_recommended": False,
                "install_py_notices": [],
                "logs": [],
                "error": "",
            }
            self._jobs[job_id] = job
            self._job_cancels[job_id] = cancel_ev
            self._active_job_id = job_id

            # Prune old completed jobs
            if len(self._jobs) > _MAX_STORED_JOBS:
                oldest = [
                    jid
                    for jid, j in sorted(self._jobs.items(), key=lambda kv: kv[1]["created_at"])
                    if j["status"] != "running"
                ]
                for jid in oldest[: len(self._jobs) - _MAX_STORED_JOBS]:
                    self._jobs.pop(jid, None)
                    self._job_cancels.pop(jid, None)

        worker = threading.Thread(
            target=self._run_install_job,
            args=(
                job_id,
                cancel_ev,
                nodes_plan,
                models_plan,
                workflow_obj,
                workflow_name,
                workflow_rel_path,
                all_scan_nodes,
                all_scan_models,
                install_reqs,
                save_workflow,
                overwrite_workflow,
                save_bundle,
                auto_save_snapshot,
                hf_token,
                civitai_key,
            ),
            name=f"colab-comfyui-job-{job_id}",
            daemon=True,
        )
        worker.start()
        return {"job_id": job_id, "job": self.get_job(job_id)}

    def _log(self, job_id: str, message: str, secrets: tuple[str, ...] = ()) -> None:
        safe = _redact_text(message, secrets)
        ts = time.strftime("%H:%M:%S")
        with self._jobs_guard:
            job = self._jobs.get(job_id)
            if job is not None:
                job["logs"].append(f"[{ts}] {safe}")
                if len(job["logs"]) > _MAX_JOB_LOGS:
                    job["logs"] = job["logs"][-_MAX_JOB_LOGS:]

    def _run_install_job(
        self,
        job_id: str,
        cancel_ev: threading.Event,
        nodes_plan: list[dict[str, Any]],
        models_plan: list[dict[str, Any]],
        workflow_obj: dict[str, Any] | None,
        workflow_name: str,
        workflow_rel_path: str,
        all_scan_nodes: list[dict[str, Any]],
        all_scan_models: list[dict[str, Any]],
        install_reqs: bool,
        save_workflow: bool,
        overwrite_workflow: bool,
        save_bundle: bool,
        auto_save_snapshot: bool,
        hf_token: str,
        civitai_key: str,
    ) -> None:
        secrets = (hf_token, civitai_key)
        total_steps = len(nodes_plan) + (1 if (install_reqs and nodes_plan) else 0) + len(models_plan) + 1
        completed_steps = 0

        def _update_overall(phase: str, current: str = "", sub_pct: float = 0.0) -> None:
            pct = int(min(99, ((completed_steps + sub_pct) / max(1, total_steps)) * 100))
            with self._jobs_guard:
                job = self._jobs[job_id]
                job["phase"] = phase
                job["current_item"] = current
                job["progress_pct"] = pct

        try:
            ensure_drive_layout(self.config.drive_root, write_guides=False)
            cn_drive = self._persistent_custom_nodes_dir()
            cn_drive.mkdir(parents=True, exist_ok=True)
            cn_local = self.config.comfyui_dir / "custom_nodes"
            is_local_sync = self.config.storage.custom_nodes_mode == "local_sync"

            touched_nodes: list[str] = []
            cloned_any = False

            # 1. Clone selected custom nodes (skip existing!)
            for idx, node in enumerate(nodes_plan):
                if cancel_ev.is_set():
                    raise _JobCancelled("用户已取消任务")
                dir_name = node["name"]
                repo_url = node["repo_url"]
                target = cn_drive / dir_name
                _update_overall("nodes", f"节点: {dir_name}")

                with self._jobs_guard:
                    self._jobs[job_id]["nodes"][idx]["status"] = "running"

                try:
                    if target.exists():
                        detail = "目录已存在，跳过克隆"
                        self._log(job_id, f"[节点] {dir_name} 已存在，跳过重复克隆。")
                        touched_nodes.append(dir_name)
                        if (target / "install.py").is_file():
                            with self._jobs_guard:
                                self._jobs[job_id]["install_py_notices"].append(dir_name)
                        with self._jobs_guard:
                            self._jobs[job_id]["nodes"][idx]["status"] = "skipped"
                            self._jobs[job_id]["nodes"][idx]["detail"] = detail
                    else:
                        if not repo_url:
                            raise ValueError("缺少仓库链接")
                        self._log(job_id, f"[节点] 正在克隆 {dir_name} ({repo_url}) ...")
                        git_env = os.environ.copy()
                        git_env["GIT_TERMINAL_PROMPT"] = "0"
                        proc = subprocess.run(
                            ["git", "clone", "--depth", "1", repo_url, str(target)],
                            env=git_env,
                            capture_output=True,
                            text=True,
                            errors="replace",
                            timeout=300,
                        )
                        if proc.returncode != 0:
                            err = _redact_text((proc.stderr or proc.stdout).strip()[-300:], secrets)
                            raise RuntimeError(f"git clone 失败: {err}")
                        cloned_any = True
                        touched_nodes.append(dir_name)
                        if (target / "install.py").is_file():
                            with self._jobs_guard:
                                self._jobs[job_id]["install_py_notices"].append(dir_name)
                        if is_local_sync and cn_local.is_dir():
                            sync_dir_to_local(target, cn_local / dir_name)
                        self._log(job_id, f"[节点] {dir_name} 克隆完成。")
                        with self._jobs_guard:
                            self._jobs[job_id]["nodes"][idx]["status"] = "done"
                            self._jobs[job_id]["nodes"][idx]["detail"] = "已安装"
                except Exception as exc:
                    msg = _redact_text(str(exc), secrets)
                    self._log(job_id, f"[节点] {dir_name} 失败: {msg}")
                    with self._jobs_guard:
                        self._jobs[job_id]["nodes"][idx]["status"] = "error"
                        self._jobs[job_id]["nodes"][idx]["detail"] = msg
                finally:
                    completed_steps += 1

            # 2. Incrementally install ONLY the newly touched/selected node requirements
            env_changed = False
            env_failed: list[str] = []
            if install_reqs and touched_nodes:
                if cancel_ev.is_set():
                    raise _JobCancelled("用户已取消任务")
                _update_overall("requirements", "增量安装新节点 Python 依赖")
                with self._jobs_guard:
                    self._jobs[job_id]["env_install"]["status"] = "running"
                try:
                    res = install_requirements_incremental(
                        self.config,
                        only_nodes=touched_nodes,
                        log_cb=lambda m: self._log(job_id, f"[依赖] {m}", secrets),
                    )
                    env_changed = res.env_changed
                    env_failed = list(res.failed_nodes)
                    with self._jobs_guard:
                        ei = self._jobs[job_id]["env_install"]
                        ei["status"] = "partial" if res.failed_nodes else ("done" if res.installed_items else "skipped")
                        ei["installed"] = res.installed_items
                        ei["skipped"] = res.skipped_items
                        ei["failed"] = res.failed_nodes
                        ei["env_changed"] = res.env_changed
                except Exception as exc:
                    msg = _redact_text(str(exc), secrets)
                    self._log(job_id, f"[依赖] 增量安装出错: {msg}")
                    env_failed.append(msg)
                    with self._jobs_guard:
                        self._jobs[job_id]["env_install"]["status"] = "error"
                        self._jobs[job_id]["env_install"]["failed"] = [msg]
                finally:
                    completed_steps += 1
            elif install_reqs and nodes_plan:
                completed_steps += 1
            elif nodes_plan and not self._can_env_install_now():
                self._log(job_id, "[依赖] 当前为 CPU 预下载/无虚拟环境模式，已跳过 pip 安装；下次启动 GPU Notebook 时将自动增量安装新节点依赖。")

            # 3. Download selected models into Drive .downloads -> atomic rename into models/<category>/
            models_root = self.config.drive_root / "models"
            for idx, model in enumerate(models_plan):
                if cancel_ev.is_set():
                    raise _JobCancelled("用户已取消任务")
                name = model["name"]
                directory = model["directory"]
                rel_name = model["rel_name"]
                raw_url = model["url"]
                _update_overall("models", f"模型: {name}")

                with self._jobs_guard:
                    self._jobs[job_id]["models"][idx]["status"] = "running"

                try:
                    cat_root = (models_root / directory).resolve()
                    cat_root.mkdir(parents=True, exist_ok=True)
                    dest = (cat_root / rel_name).resolve()
                    if not dest.is_relative_to(cat_root):
                        raise ValueError("模型目标路径越界")
                    if dest.exists():
                        self._log(job_id, f"[模型] {directory}/{rel_name} 已存在，跳过下载。")
                        with self._jobs_guard:
                            self._jobs[job_id]["models"][idx]["status"] = "skipped"
                            self._jobs[job_id]["models"][idx]["progress_pct"] = 100
                            self._jobs[job_id]["models"][idx]["detail"] = "已存在，已跳过"
                        continue

                    dl_key = hashlib.sha256(f"{raw_url}|{directory}/{rel_name}".encode("utf-8")).hexdigest()[:24]
                    tmp_dir, using_local_ssd = self._choose_download_tmp_dir(dl_key, model.get("size_bytes"))
                    stage_note = "（经本地 SSD 缓冲）" if using_local_ssd else ""
                    self._log(job_id, f"[模型] 开始下载 {name} -> models/{directory}/{rel_name}{stage_note}")

                    resolved_url, auth_headers = _resolve_authorized_url(
                        raw_url,
                        hf_token=hf_token,
                        civitai_api_key=civitai_key,
                        resolve_dns=self.resolve_dns_for_downloads,
                    )

                    def _on_progress(pct: int | None, detail: str, _idx: int = idx, _name: str = name) -> None:
                        with self._jobs_guard:
                            m_state = self._jobs[job_id]["models"][_idx]
                            if pct is not None:
                                m_state["progress_pct"] = pct
                            if detail:
                                m_state["detail"] = detail
                        _update_overall("models", f"模型: {_name}", (pct or 0) / 100.0)

                    # Use urllib when Hugging Face header is still attached (no redirect) or aria2c absent;
                    # use aria2c for fast multi-connection downloads otherwise.
                    # Never mix aria2's segmented data with a sequential urllib file.
                    if shutil.which("aria2c") and not auth_headers and not (tmp_dir / ".if-range").exists():
                        try:
                            tmp_file = _download_with_aria2(
                                resolved_url,
                                tmp_dir,
                                dest.name,
                                headers={},
                                cancel_event=cancel_ev,
                                progress_cb=_on_progress,
                                secrets=secrets,
                            )
                        except FileNotFoundError:
                            tmp_file = _download_with_urllib(
                                resolved_url,
                                tmp_dir,
                                dest.name,
                                headers={},
                                cancel_event=cancel_ev,
                                progress_cb=_on_progress,
                                secrets=secrets,
                                resolve_dns=self.resolve_dns_for_downloads,
                            )
                    else:
                        tmp_file = _download_with_urllib(
                            resolved_url,
                            tmp_dir,
                            dest.name,
                            headers=auth_headers,
                            cancel_event=cancel_ev,
                            progress_cb=_on_progress,
                            secrets=secrets,
                            resolve_dns=self.resolve_dns_for_downloads,
                        )

                    if cancel_ev.is_set():
                        raise _JobCancelled("用户已取消下载")
                    size = _validate_and_publish_model(
                        tmp_file,
                        dest,
                        cancel_event=cancel_ev,
                        progress_cb=_on_progress,
                    )
                    try:
                        tmp_dir.rmdir()
                    except OSError:
                        pass
                    self._log(job_id, f"[模型] {name} 下载完成 ({size / (1024**2):.1f} MB)。")
                    with self._jobs_guard:
                        self._jobs[job_id]["models"][idx]["status"] = "done"
                        self._jobs[job_id]["models"][idx]["progress_pct"] = 100
                        self._jobs[job_id]["models"][idx]["detail"] = f"已完成 ({size / (1024**2):.1f} MB)"
                except _JobCancelled:
                    with self._jobs_guard:
                        self._jobs[job_id]["models"][idx]["status"] = "cancelled"
                        self._jobs[job_id]["models"][idx]["detail"] = "已取消（临时文件保留在 .downloads 可续传或清理）"
                    raise
                except Exception as exc:
                    msg = _redact_text(str(exc), secrets)
                    self._log(job_id, f"[模型] {name} 失败: {msg}")
                    with self._jobs_guard:
                        self._jobs[job_id]["models"][idx]["status"] = "error"
                        self._jobs[job_id]["models"][idx]["detail"] = msg
                finally:
                    completed_steps += 1

            # 4. Save workflow & companion environment bundle to Drive
            saved_rel = ""
            effective_rel = workflow_rel_path
            saved_bundle_rel = ""
            _update_overall("saving", "保存工作流与环境清单")
            if workflow_obj is not None:
                if save_workflow:
                    _, saved_rel = save_workflow_to_drive(
                        self.config.drive_root,
                        workflow_obj,
                        workflow_name,
                        workflow_rel_path=workflow_rel_path,
                        overwrite=overwrite_workflow,
                    )
                    effective_rel = saved_rel
                    self._log(job_id, f"[工作流] 已保存到 user/default/workflows/{saved_rel}")

                if save_bundle:
                    bundle_scan = self.scan(
                        {
                            "workflow": workflow_obj,
                            "workflow_name": Path(effective_rel or workflow_name).name,
                            "workflow_rel_path": effective_rel,
                            "auto_fetch_registry": False,
                            "include_workflow": False,
                        }
                    )
                    self._apply_bundle_edits(
                        bundle_scan,
                        all_nodes=all_scan_nodes,
                        all_models=all_scan_models,
                        plan_nodes=nodes_plan,
                        plan_models=models_plan,
                        strict=False,
                    )

                    bundle = save_workflow_bundle(
                        self.config,
                        workflow_obj,
                        workflow_name=Path(effective_rel or workflow_name).name,
                        workflow_rel_path=effective_rel or workflow_name,
                        scan_nodes=bundle_scan["nodes"],
                        scan_models=bundle_scan["models"],
                    )
                    saved_bundle_rel = bundle["bundle_rel_path"]
                    self._log(job_id, f"[清单] 已打包保存工作流与环境清单到 {saved_bundle_rel}")

            # 5. Trigger non-blocking incremental environment snapshot auto-save ONLY when env changed
            snapshot_triggered = False
            snapshot_msg = ""
            if auto_save_snapshot and env_changed and not env_failed:
                snapshot_triggered = self.snapshot_manager.save_if_changed_async(
                    force=False,
                    reason="workflow_install",
                    workflow_name=effective_rel or workflow_name,
                )
                snapshot_msg = "已触发后台自动保存增量环境快照到云盘" if snapshot_triggered else "已有环境快照保存任务在后台进行中"
                self._log(job_id, f"[快照] {snapshot_msg}")
            elif auto_save_snapshot and not env_changed:
                snapshot_msg = "虚拟环境未发生变化，无需重复打包快照"
                self._log(job_id, f"[快照] {snapshot_msg}")
            elif env_failed:
                snapshot_msg = "部分节点依赖安装失败，已保留原云盘快照不被覆盖"
                self._log(job_id, f"[快照] {snapshot_msg}")

            with self._jobs_guard:
                job = self._jobs[job_id]
                has_err = (
                    any(n["status"] == "error" for n in job["nodes"])
                    or any(m["status"] == "error" for m in job["models"])
                    or bool(env_failed)
                )
                job["status"] = "completed_with_errors" if has_err else "completed"
                job["phase"] = "done"
                job["current_item"] = ""
                job["progress_pct"] = 100
                job["finished_at"] = _iso_now()
                job["saved_workflow_rel_path"] = saved_rel
                job["saved_bundle_rel_path"] = saved_bundle_rel
                job["snapshot_triggered"] = snapshot_triggered
                job["snapshot_message"] = snapshot_msg
                job["restart_recommended"] = bool(cloned_any or env_changed) and self.allow_restart
            if job["install_py_notices"]:
                self._log(
                    job_id,
                    f"[提示] 以下节点包含 install.py，重启后若仍缺组件请通过 ComfyUI-Manager 检查: {', '.join(job['install_py_notices'])}",
                )
        except _JobCancelled as exc:
            self._log(job_id, f"[取消] {exc}")
            with self._jobs_guard:
                job = self._jobs[job_id]
                job["status"] = "cancelled"
                job["phase"] = "cancelled"
                job["finished_at"] = _iso_now()
        except Exception as exc:
            msg = _redact_text(str(exc), secrets)
            self._log(job_id, f"[错误] 任务异常中止: {msg}")
            with self._jobs_guard:
                job = self._jobs[job_id]
                job["status"] = "error"
                job["phase"] = "error"
                job["error"] = msg
                job["finished_at"] = _iso_now()


def install_comfyui_assistant_extension(config: FrameworkConfig) -> Path:
    """Write/update the thin ComfyUI extension adapter inside ComfyUI custom_nodes/."""
    from .workflow_ui_page import render_comfyui_extension_js, render_comfyui_extension_py

    cn_root = config.comfyui_dir / "custom_nodes"
    if not cn_root.exists():
        cn_root = config.drive_root / "custom_nodes"
    ext_dir = cn_root / _BUILTIN_ASSISTANT_NODE
    if not config.comfyui.enable_workflow_assistant:
        # Upgrade a persisted, generated adapter to respect the switch.
        init = ext_dir / "__init__.py"
        if not init.is_file() or "Auto-generated by colab-comfyui" not in init.read_text(encoding="utf-8")[:200]:
            return ext_dir
    web_dir = ext_dir / "web"
    web_dir.mkdir(parents=True, exist_ok=True)

    py_code = render_comfyui_extension_py()
    js_code = render_comfyui_extension_js()

    def _sync_text(path: Path, content: str) -> None:
        if path.is_file():
            try:
                if path.read_text(encoding="utf-8") == content:
                    return
            except OSError:
                pass
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    _sync_text(ext_dir / "__init__.py", py_code)
    if not config.comfyui.enable_workflow_assistant:
        return ext_dir
    _sync_text(web_dir / "colab_comfyui_assistant.js", js_code)
    logger.info("已就绪 ComfyUI 内嵌工作流同步扩展: %s", ext_dir)
    return ext_dir
