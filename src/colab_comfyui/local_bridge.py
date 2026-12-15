from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    DRIVE_SUBDIRS,
    FOLDER_GUIDE_TEXT,
    find_project_root,
    load_config,
    load_drive_manifest,
    save_drive_manifest,
)

logger = logging.getLogger(__name__)

COLAB_MIME_TYPE = "application/vnd.google.colaboratory"


@dataclass
class RemoteProbeResult:
    online: bool
    auth_required: bool = False
    status_code: int | None = None
    gpu_summary: str = ""
    error: str = ""


def probe_remote_comfyui(url: str, timeout_sec: float = 5.0) -> RemoteProbeResult:
    """Verify whether a remote tunneled ComfyUI URL is currently live."""
    clean = (url or "").strip().rstrip("/")
    if not clean.startswith(("http://", "https://")):
        return RemoteProbeResult(online=False, error="无效的 URL")

    endpoint = f"{clean}/system_stats"
    req = urllib.request.Request(endpoint, headers={"User-Agent": "colab-comfyui-bridge/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status == 200:
                try:
                    data = json.loads(resp.read(1024 * 1024).decode("utf-8"))
                except ValueError:
                    data = None
                devices = data.get("devices") if isinstance(data, dict) else None
                if not isinstance(devices, list) or (devices and not isinstance(devices[0], dict)):
                    return RemoteProbeResult(online=False, status_code=200, error="未收到 ComfyUI 系统信息")
                first = devices[0] if devices else {}
                name = str(first.get("name", ""))
                total = first.get("vram_total")
                vram_gb = total / (1024**3) if isinstance(total, (int, float)) else 0
                gpu_summary = f"{name} ({vram_gb:.1f} GB)" if vram_gb else name
                return RemoteProbeResult(online=True, status_code=200, gpu_summary=gpu_summary)
            return RemoteProbeResult(online=False, status_code=resp.status, error=f"HTTP {resp.status}")
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        if code == 401 and exc.headers.get("WWW-Authenticate", "").lower().startswith("basic "):
            return RemoteProbeResult(online=True, auth_required=True, status_code=401)
        return RemoteProbeResult(online=False, status_code=code, error=f"HTTP {code}")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return RemoteProbeResult(online=False, error=str(exc))


def find_local_gdrive_session(drive_root_name: str = "Colab_ComfyUI") -> Path | None:
    """Check if Google Drive for Desktop is mounted locally with runtime/session.json."""
    candidates: list[Path] = []
    if os.name == "nt":
        for letter in ("G", "H", "I", "F", "E", "D"):
            for my_drive_name in ("My Drive", "我的云端硬盘"):
                candidates.append(Path(f"{letter}:\\{my_drive_name}\\{drive_root_name}\\runtime\\session.json"))
    else:
        home = Path.home()
        candidates.extend(
            [
                Path("/content/drive/MyDrive") / drive_root_name / "runtime" / "session.json",
                home / "Google Drive" / "My Drive" / drive_root_name / "runtime" / "session.json",
            ]
        )

    for path in candidates:
        if path.is_file():
            return path
    return None


_GDRIVE_ID_RE = re.compile(r"\(ID:\s*([A-Za-z0-9_-]+)\)")


def _run_gdrive_raw(args: list[str], *, retries: int = 20) -> str:
    """Run a gdrive CLI command with polite backoff on transient 403 rate limits."""
    last_err = ""
    for attempt in range(retries):
        proc = subprocess.run(
            ["gdrive", *args],
            timeout=12 if args[0] == "readonly" else 120,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
        last_err = (proc.stderr or proc.stdout).strip()
        if "rateLimitExceeded" in last_err or "Quota exceeded" in last_err:
            wait = min(15, 3 + attempt * 2)
            logger.warning("Google Drive API 触发瞬时限流，%ds 后重试 (%d/%d)...", wait, attempt + 1, retries)
            time.sleep(wait)
            continue
        if "no credentials found" in last_err:
            raise RuntimeError(
                "本地 gdrive CLI 尚未登录（no credentials found）。\n"
                "解决方法：\n"
                "  1) 在本机终端执行 `gdrive auth login` 完成一次 Google 账号授权后重试；\n"
                "  2) 或直接通过浏览器将 D:\\Colab-comfyUI 中的变更上传到 Google Drive 的 MyDrive/Colab_ComfyUI/framework。"
            )
        raise RuntimeError(f"gdrive {' '.join(args)} 失败: {last_err}")
    raise RuntimeError(f"gdrive {' '.join(args)} 多次限流失败: {last_err}")


def _run_gdrive_json(args: list[str], retries: int = 8) -> Any:
    """Run a gdrive readonly command with --json."""
    out = _run_gdrive_raw([*args, "--json"], retries=retries)
    return json.loads(out) if out else {}


def parse_gdrive_mutate_id(output: str) -> str | None:
    """Extract Drive file/folder ID from gdrive mutate stdout (text or JSON)."""
    text = (output or "").strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            data = json.loads(text)
            return data.get("id") or (data.get("file") or {}).get("id")
        except ValueError:
            pass
    match = _GDRIVE_ID_RE.search(text)
    return match.group(1) if match else None


def fetch_session_via_gdrive_cli(manifest: dict[str, Any]) -> dict[str, Any] | None:
    """Fetch runtime/session.json from Google Drive via gdrive CLI if available."""
    if not shutil.which("gdrive"):
        return None
    runtime_folder_id = (manifest.get("folders") or {}).get("runtime")
    if not runtime_folder_id:
        return None

    try:
        items = _run_gdrive_json(["readonly", "ls", runtime_folder_id, "--max", "20"], retries=1)
        files = items if isinstance(items, list) else items.get("files", [])
        session_id = None
        for entry in files:
            if entry.get("name") == "session.json":
                session_id = entry.get("id")
                break
        if not session_id:
            return None

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "session.json"
            proc = subprocess.run(
                ["gdrive", "readonly", "download", session_id, "--out", str(out_file)],
                timeout=12,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode != 0 or not out_file.is_file():
                return None
            return json.loads(out_file.read_text(encoding="utf-8"))
    except Exception:
        return None


def local_session_cache_path(project_root: Path) -> Path:
    return project_root / "runtime" / "last_session.json"


def load_cached_local_session(project_root: Path) -> dict[str, Any] | None:
    path = local_session_cache_path(project_root)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_cached_local_session(project_root: Path, data: dict[str, Any]) -> Path:
    path = local_session_cache_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def discover_live_session(project_root: Path) -> tuple[dict[str, Any] | None, RemoteProbeResult | None]:
    """Try local Drive Desktop, local cache, and gdrive CLI to find a currently live remote ComfyUI."""
    cfg = load_config(project_root / "configs" / "comfyui.config.json")
    manifest = load_drive_manifest(project_root)

    def candidates():
        local_file = find_local_gdrive_session(cfg.drive_root_name)
        if local_file:
            try:
                yield json.loads(local_file.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                pass
        yield load_cached_local_session(project_root)
        # Avoid two Drive API calls on each successful local probe.
        yield fetch_session_via_gdrive_cli(manifest)

    seen_urls: set[str] = set()
    for session in candidates():
        if not isinstance(session, dict):
            continue
        url = str(session.get("url") or "").strip().rstrip("/")
        if not url or url in seen_urls:
            continue
        if session.get("status") == "stopped":
            seen_urls.add(url)
            continue
        if session.get("status") != "running" or session.get("tunnel") == "none":
            continue
        seen_urls.add(url)
        probe = probe_remote_comfyui(url)
        if probe.online:
            save_cached_local_session(project_root, session)
            return session, probe

    return None, None


def get_colab_notebook_url(project_root: Path) -> str:
    manifest = load_drive_manifest(project_root)
    nb_id = ((manifest.get("notebooks") or {}).get("colab_comfyui.ipynb") or {}).get("id")
    if nb_id:
        return f"https://colab.research.google.com/drive/{nb_id}"
    return "https://colab.research.google.com/"


def open_comfyui_interactive(
    project_root: Path | None = None,
    *,
    manual_url: str = "",
    watch: bool = False,
    open_browser: bool = True,
) -> int:
    """One-click Windows entry: connect straight to live ComfyUI or launch Colab Notebook."""
    root = project_root or find_project_root()

    if manual_url.strip():
        url = manual_url.strip()
        probe = probe_remote_comfyui(url)
        if not probe.online:
            print(f"[!] 无法连接到 {url}: {probe.error}")
            return 1
        save_cached_local_session(root, {"status": "running", "url": url, "gpu": probe.gpu_summary})
        print(f"[OK] 远程 ComfyUI 在线: {url}")
        if open_browser:
            webbrowser.open(url)
        return 0

    print("[*] 正在检测远程 Colab ComfyUI 在线会话...")
    session, probe = discover_live_session(root)
    if session and probe and probe.online:
        url = session["url"]
        gpu_label = probe.gpu_summary or session.get("gpu") or "Remote GPU"
        print("[OK] 检测到在线会话！")
        print(f"     地址: {url}")
        print(f"     GPU : {gpu_label}")
        if probe.auth_required:
            print("     提示: 已启用访问密码保护，请在浏览器弹窗输入用户名和密码。")
        if open_browser:
            webbrowser.open(url)
        return 0

    colab_url = get_colab_notebook_url(root)
    print("\n[!] 当前未检测到正在运行的远程 ComfyUI 实例。")
    print(f"[*] 正在本机浏览器打开 Colab 启动 Notebook: {colab_url}")
    print("    -> 请在 Colab 页面点击「代码执行程序 -> 全部运行 (Ctrl+F9)」一键启动。")
    if open_browser:
        webbrowser.open(colab_url)

    if not open_browser and not watch:
        return 1

    if watch:
        print("\n[*] 已开启自动监听模式，等待 Colab 写入新的隧道地址 (按 Ctrl+C 退出)...")
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            time.sleep(8)
            session, probe = discover_live_session(root)
            if session and probe and probe.online:
                url = session["url"]
                print(f"\n[OK] 远程 ComfyUI 已上线: {url}")
                if open_browser:
                    webbrowser.open(url)
                return 0
        print("[!] 监听超时，请稍后重试或直接粘贴隧道地址。")
        return 1

    print("\nColab 输出隧道链接（如 https://xxxx.trycloudflare.com）后，可粘贴到下方直接在本机浏览器打开，")
    print("或直接按回车退出：")
    try:
        pasted = input("> 隧道链接: ").strip()
    except EOFError:
        return 0
    if not pasted:
        return 0

    probe = probe_remote_comfyui(pasted)
    if probe.online:
        save_cached_local_session(root, {"status": "running", "url": pasted, "gpu": probe.gpu_summary})
        print(f"[OK] 连接验证成功，正在打开浏览器: {pasted}")
        if open_browser:
            webbrowser.open(pasted)
        return 0

    print(f"[!] 暂时无法访问 {pasted} ({probe.error})，请核对隧道地址并重试。")
    return 1


def _gdrive_list_children_cached(
    parent_id: str,
    dir_cache: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    if parent_id in dir_cache:
        return dir_cache[parent_id]
    data = _run_gdrive_json(["readonly", "ls", parent_id, "--max", "200"])
    items = data if isinstance(data, list) else data.get("files", [])
    dir_cache[parent_id] = items
    return items


def _gdrive_find_child(
    parent_id: str,
    name: str,
    *,
    is_folder: bool | None = None,
    dir_cache: dict[str, list[dict[str, Any]]] | None = None,
) -> str | None:
    if dir_cache is not None:
        items = _gdrive_list_children_cached(parent_id, dir_cache)
    else:
        data = _run_gdrive_json(["readonly", "ls", parent_id, "--max", "200"])
        items = data if isinstance(data, list) else data.get("files", [])
    for item in items:
        if item.get("name") != name:
            continue
        mime = item.get("mimeType", "") or item.get("type", "")
        item_is_folder = mime in ("application/vnd.google-apps.folder", "folder")
        if is_folder is True and not item_is_folder:
            continue
        if is_folder is False and item_is_folder:
            continue
        return item.get("id")
    return None


def _gdrive_ensure_folder(
    parent_id: str,
    name: str,
    cache: dict[str, str],
    cache_key: str,
    dir_cache: dict[str, list[dict[str, Any]]],
) -> str:
    if cache_key in cache and cache[cache_key]:
        return cache[cache_key]
    existing = _gdrive_find_child(parent_id, name, is_folder=True, dir_cache=dir_cache)
    if existing:
        cache[cache_key] = existing
        return existing
    out = _run_gdrive_raw(["mutate", "mkdir", name, "--parent", parent_id])
    folder_id = parse_gdrive_mutate_id(out)
    if not folder_id:
        raise RuntimeError(f"创建云盘文件夹失败: {name} -> {out}")
    cache[cache_key] = folder_id
    dir_cache.setdefault(parent_id, []).append(
        {"id": folder_id, "name": name, "mimeType": "application/vnd.google-apps.folder"}
    )
    # Newly created folder is known empty -> avoids an extra readonly ls API call
    dir_cache[folder_id] = []
    return folder_id


def _gdrive_upload_or_update(
    local_file: Path,
    parent_id: str,
    existing_id: str | None = None,
    *,
    mime_type: str | None = None,
    dir_cache: dict[str, list[dict[str, Any]]] | None = None,
) -> str:
    target_id = existing_id or _gdrive_find_child(
        parent_id, local_file.name, is_folder=False, dir_cache=dir_cache
    )
    if target_id:
        args = ["mutate", "update", target_id, str(local_file)]
        if mime_type:
            args.extend(["--mime-type", mime_type])
        _run_gdrive_raw(args)
        return target_id

    args = ["mutate", "upload", str(local_file), "--parent", parent_id]
    if mime_type:
        args.extend(["--mime-type", mime_type])
    out = _run_gdrive_raw(args)
    file_id = parse_gdrive_mutate_id(out)
    if not file_id:
        raise RuntimeError(f"上传文件失败: {local_file} -> {out}")
    if dir_cache is not None:
        dir_cache.setdefault(parent_id, []).append(
            {"id": file_id, "name": local_file.name, "mimeType": mime_type or "application/octet-stream"}
        )
    return file_id


def sync_framework_to_gdrive(project_root: Path | None = None) -> dict[str, Any]:
    """Create MyDrive/Colab_ComfyUI directory tree and upload framework + notebooks via gdrive CLI."""
    if not shutil.which("gdrive"):
        raise RuntimeError(
            "未找到 gdrive CLI。请将 src、configs、scripts 和 pyproject.toml 上传至云盘项目的 framework/，Notebook 上传至 notebooks/。"
        )

    root = project_root or find_project_root()
    cfg = load_config(root / "configs" / "comfyui.config.json")
    manifest = load_drive_manifest(root)
    if manifest.get("drive_root_name") != cfg.drive_root_name:
        # Cached IDs refer to the previous Drive root and must not be reused.
        manifest = {}
    folders: dict[str, str] = dict(manifest.get("folders") or {})
    files_map: dict[str, str] = dict(manifest.get("files") or {})
    notebooks_map: dict[str, dict[str, str]] = dict(manifest.get("notebooks") or {})
    dir_cache: dict[str, list[dict[str, Any]]] = {}

    def _checkpoint(root_id: str) -> dict[str, Any]:
        data = {
            "drive_root_name": cfg.drive_root_name,
            "drive_root_id": root_id,
            "drive_root_url": f"https://drive.google.com/drive/folders/{root_id}",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "folders": folders,
            "notebooks": notebooks_map,
            "files": files_map,
        }
        save_drive_manifest(data, root)
        return data

    # 1. Ensure root folder MyDrive/Colab_ComfyUI
    root_id = _gdrive_ensure_folder("root", cfg.drive_root_name, folders, "_root", dir_cache)
    _checkpoint(root_id)

    # 2. Ensure all DRIVE_SUBDIRS in topological depth order
    for rel in DRIVE_SUBDIRS:
        parts = rel.split("/")
        parent_key = "/".join(parts[:-1])
        parent_id = folders[parent_key] if parent_key else root_id
        _gdrive_ensure_folder(parent_id, parts[-1], folders, rel, dir_cache)
        _checkpoint(root_id)

    # 3. Upload helpful README.txt guides into root, models/, env/
    with tempfile.TemporaryDirectory() as tmpdir:
        for rel, content in FOLDER_GUIDE_TEXT.items():
            tmp_file = Path(tmpdir) / "README.txt"
            tmp_file.write_text(content, encoding="utf-8")
            parent_id = folders[rel] if rel else root_id
            file_key = f"{rel}/README.txt" if rel else "README.txt"
            files_map[file_key] = _gdrive_upload_or_update(
                tmp_file, parent_id, files_map.get(file_key), dir_cache=dir_cache
            )
            _checkpoint(root_id)

    # 4. Upload framework sub-structure into MyDrive/Colab_ComfyUI/framework/
    fw_root_id = folders["framework"]
    fw_subfolders = ("configs", "scripts", "src", "src/colab_comfyui")
    for rel in fw_subfolders:
        full_key = f"framework/{rel}"
        parts = rel.split("/")
        parent_rel = "/".join(parts[:-1])
        parent_id = folders[f"framework/{parent_rel}"] if parent_rel else fw_root_id
        _gdrive_ensure_folder(parent_id, parts[-1], folders, full_key, dir_cache)
        _checkpoint(root_id)

    framework_files: list[tuple[Path, str]] = [
        (root / "pyproject.toml", "framework"),
        (root / "README.md", "framework"),
        (root / "configs" / "comfyui.config.json", "framework/configs"),
        (root / "configs" / "comfyui.local.example.json", "framework/configs"),
        (root / "scripts" / "colab_bootstrap.sh", "framework/scripts"),
    ]
    local_override = root / "configs" / "comfyui.local.json"
    if local_override.is_file():
        framework_files.append((local_override, "framework/configs"))

    for py_file in sorted((root / "src" / "colab_comfyui").glob("*.py")):
        framework_files.append((py_file, "framework/src/colab_comfyui"))

    for local_path, folder_key in framework_files:
        if not local_path.is_file():
            continue
        file_key = f"{folder_key}/{local_path.name}"
        files_map[file_key] = _gdrive_upload_or_update(
            local_path, folders[folder_key], files_map.get(file_key), dir_cache=dir_cache
        )
        _checkpoint(root_id)

    # 5. Upload Colab notebooks as native Colab MIME type
    nb_parent_id = folders["notebooks"]
    for nb_name in ("colab_comfyui.ipynb", "download_models.ipynb"):
        nb_path = root / "notebooks" / nb_name
        if not nb_path.is_file():
            continue
        prev_id = (notebooks_map.get(nb_name) or {}).get("id")
        nb_id = _gdrive_upload_or_update(
            nb_path, nb_parent_id, prev_id, mime_type=COLAB_MIME_TYPE, dir_cache=dir_cache
        )
        files_map[f"notebooks/{nb_name}"] = nb_id
        notebooks_map[nb_name] = {
            "id": nb_id,
            "colab_url": f"https://colab.research.google.com/drive/{nb_id}",
            "drive_url": f"https://drive.google.com/file/d/{nb_id}/view",
        }
        _checkpoint(root_id)

    return _checkpoint(root_id)
