from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

from .config import FrameworkConfig

logger = logging.getLogger(__name__)

_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[str, threading.Lock] = {}
_PEP508_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_PEP503_NORM_RE = re.compile(r"[-_.]+")
_BUILTIN_ASSISTANT_NODE = "colab_comfyui_assistant"


def _iso_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_json_atomic(path: Path, payload: Any) -> Path:
    """Atomically write UTF-8 JSON to disk without leaving partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}-{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def read_json_dict(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


@contextlib.contextmanager
def file_lock(lock_path: Path) -> Iterator[None]:
    """Serialize work across threads and (on POSIX) across processes."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    key = str(lock_path.resolve())
    with _PROCESS_LOCKS_GUARD:
        tlock = _PROCESS_LOCKS.get(key)
        if tlock is None:
            tlock = threading.Lock()
            _PROCESS_LOCKS[key] = tlock

    with tlock:
        if fcntl is None:
            yield
            return
        with lock_path.open("a+b") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@dataclass
class GPUInfo:
    name: str
    total_vram_gb: float
    free_vram_gb: float
    available: bool = True


def detect_gpu() -> GPUInfo:
    """Query nvidia-smi for primary GPU name and memory."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return GPUInfo(name="CPU (No GPU detected)", total_vram_gb=0.0, free_vram_gb=0.0, available=False)

    try:
        out = subprocess.check_output(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        if not out:
            return GPUInfo(name="CPU (Empty nvidia-smi)", total_vram_gb=0.0, free_vram_gb=0.0, available=False)
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        name = parts[0]
        total_gb = round(float(parts[1]) / 1024.0, 2)
        free_gb = round(float(parts[2]) / 1024.0, 2)
        return GPUInfo(name=name, total_vram_gb=total_gb, free_vram_gb=free_gb, available=True)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        logger.warning("nvidia-smi 检测失败: %s", exc)
        return GPUInfo(name="Unknown GPU", total_vram_gb=0.0, free_vram_gb=0.0, available=False)


def choose_vram_args(vram_mode: str, gpu: GPUInfo) -> list[str]:
    """Select ComfyUI VRAM flags based on user preference or detected GPU."""
    mode = (vram_mode or "auto").strip().lower()
    if mode == "highvram":
        return ["--highvram"]
    if mode == "normalvram":
        # Newer ComfyUI versions removed --normalvram; omitting VRAM flags uses default smart/dynamic VRAM.
        return []
    if mode == "lowvram":
        return ["--lowvram"]
    if mode == "novram":
        return ["--novram"]
    if mode == "cpu":
        return ["--cpu"]

    # Auto mode
    if not gpu.available:
        return ["--cpu"]
    available = min(gpu.total_vram_gb, gpu.free_vram_gb)
    if available < 10.0:
        return ["--lowvram"]
    # >= 10GB (T4 15G / L4 24G / A100 40G/80G / H100): ComfyUI default smart/dynamic VRAM management
    return []


def compute_env_abi_tag(mode: str = "colab_overlay", python_exe: str | None = None) -> str:
    """Build a deterministic ABI tag (Python minor + system torch version) for venv snapshots."""
    py_ver = f"py{sys.version_info.major}{sys.version_info.minor}"
    torch_tag = "notorch"
    exe = python_exe or sys.executable
    try:
        out = subprocess.check_output(
            [exe, "-c", "import torch; print(torch.__version__.split('+')[0])"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).strip()
        if out:
            major_minor = ".".join(out.split(".")[:2]).replace(".", "")
            torch_tag = f"torch{major_minor}"
    except (OSError, subprocess.SubprocessError):
        pass
    arch = platform.machine().lower() or "x86_64"
    return f"{mode}_{py_ver}_{torch_tag}_{arch}"


def venv_python_path(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _find_site_packages_dirs(venv_dir: Path) -> list[Path]:
    dirs: list[Path] = []
    if not venv_dir.is_dir():
        return dirs
    win_sp = venv_dir / "Lib" / "site-packages"
    if win_sp.is_dir():
        dirs.append(win_sp)
    lib_dir = venv_dir / "lib"
    if lib_dir.is_dir():
        for child in sorted(lib_dir.glob("python*")):
            sp = child / "site-packages"
            if sp.is_dir():
                dirs.append(sp)
    return dirs


def compute_venv_packages_fingerprint(venv_dir: Path) -> str:
    """Fast fingerprint of installed distributions inside a virtual environment."""
    if not venv_dir.is_dir():
        return ""
    h = hashlib.sha256()
    found = 0
    for sp in _find_site_packages_dirs(venv_dir):
        try:
            entries = sorted(sp.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            if not (name.endswith(".dist-info") or name.endswith(".egg-info")):
                continue
            try:
                if entry.is_dir():
                    meta = entry / "METADATA"
                    if not meta.is_file():
                        meta = entry / "PKG-INFO"
                    st = meta.stat() if meta.is_file() else entry.stat()
                else:
                    st = entry.stat()
            except OSError:
                continue
            h.update(f"{name}:{st.st_size}:{st.st_mtime_ns}\0".encode("utf-8"))
            found += 1
    if found == 0:
        return "empty"
    return h.hexdigest()[:16]


def normalize_package_name(name: str) -> str:
    return _PEP503_NORM_RE.sub("-", name.strip()).lower()


def collect_installed_packages(venv_py: Path) -> dict[str, str]:
    """Return {normalized_name: version} visible to venv_py (best-effort)."""
    if not venv_py.is_file():
        return {}
    code = (
        "import importlib.metadata as m, json, re; "
        "norm = lambda s: re.sub(r'[-_.]+', '-', s).lower(); "
        "print(json.dumps({norm(d.metadata['Name']): d.version "
        "for d in m.distributions() if d.metadata and d.metadata.get('Name')}))"
    )
    try:
        out = subprocess.check_output(
            [str(venv_py), "-c", code],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=20,
        ).strip()
        data = json.loads(out) if out else {}
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


def parse_requirement_names(req_path: Path) -> list[str] | None:
    """Extract normalized PEP 508 package names if all entries are simple specs; else None."""
    if not req_path.is_file():
        return []
    names: list[str] = []
    try:
        lines = req_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith(("-", "git+", "http://", "https://", "file:", ".")):
            return None
        match = _PEP508_NAME_RE.match(line)
        if not match:
            return None
        names.append(normalize_package_name(match.group(1)))
    return names


def find_snapshot_archive(snapshot_dir: Path, abi_tag: str) -> Path | None:
    candidates = [snapshot_dir / f"{abi_tag}{ext}" for ext in (".tar.zst", ".tar.gz")]
    valid = (p for p in candidates if p.is_file() and p.stat().st_size > 64)
    return max(valid, key=lambda p: p.stat().st_mtime_ns, default=None)


_find_snapshot_archive = find_snapshot_archive


def _extract_snapshot(tf: tarfile.TarFile, target: Path, name: str) -> None:
    """Extract one virtual environment. Rebind absolute Python links only after extraction."""
    if not hasattr(tarfile, "data_filter"):
        raise RuntimeError("当前 Python 缺少 tarfile 安全解压支持")
    env_root = (target / name).resolve()
    python_links = []
    for item in tf:
        path = Path(item.name)
        if not path.parts or path.parts[0] != name or ".." in path.parts:
            raise ValueError("快照包含虚拟环境目录之外的文件")
        if item.issym() and Path(item.linkname).is_absolute():
            if path.parent != Path(name) / "bin" or path.name not in {
                "python",
                "python3",
                f"python{sys.version_info.major}.{sys.version_info.minor}",
            }:
                raise ValueError("快照中的绝对链接不受支持")
            python_links.append(target / path)
            continue
        if not (target / path).resolve().is_relative_to(env_root):
            raise ValueError("快照路径越界")
        if item.issym() or item.islnk():
            base = (target / path).parent if item.issym() else target
            if not (base / item.linkname).resolve().is_relative_to(env_root):
                raise ValueError("快照链接越界")
        tf.extract(item, path=target, filter="data")
    for link in python_links:
        link.symlink_to(sys.executable)


def restore_venv_snapshot(venv_dir: Path, snapshot_dir: Path, abi_tag: str) -> bool:
    """Verify a new environment before replacing the existing one."""
    archive = find_snapshot_archive(snapshot_dir, abi_tag)
    if not archive:
        return False
    t0 = time.monotonic()
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=venv_dir.parent, prefix=".restore-") as tmp:
            target = Path(tmp)
            if archive.name.endswith(".tar.zst"):
                with subprocess.Popen(["zstd", "-dc", str(archive)], stdout=subprocess.PIPE) as proc:
                    assert proc.stdout is not None
                    with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
                        _extract_snapshot(tf, target, venv_dir.name)
                    # Drain the tar padding before waiting for zstd to verify its checksum.
                    while proc.stdout.read(65536):
                        pass
                    if proc.wait() != 0:
                        raise ValueError("zstd 解压失败")
            else:
                with tarfile.open(archive, "r:gz") as tf:
                    _extract_snapshot(tf, target, venv_dir.name)

            candidate = target / venv_dir.name
            if not venv_python_path(candidate).is_file():
                raise ValueError("快照缺少 Python 可执行文件")
            old = target / "previous"
            if venv_dir.exists():
                venv_dir.rename(old)
            try:
                candidate.rename(venv_dir)
            except BaseException:
                if old.exists():
                    old.rename(venv_dir)
                raise
    except (OSError, EOFError, subprocess.SubprocessError, tarfile.TarError, ValueError, RuntimeError) as exc:
        logger.warning("环境快照恢复失败 (%s)，保留原环境并回退", exc)
        return False
    logger.info("环境快照恢复完成，耗时 %.1fs", time.monotonic() - t0)
    return True


def _tar_filter_pycache(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(info.name).parts
    if "__pycache__" in parts or info.name.endswith((".pyc", ".pyo")):
        return None
    return info


def save_venv_snapshot(
    venv_dir: Path, snapshot_dir: Path, abi_tag: str, *, expected_packages: str | None = None
) -> Path:
    """Compress local .venv into Google Drive env/venv_snapshots/ for fast cold starts."""
    if not venv_dir.is_dir():
        raise FileNotFoundError(f"虚拟环境不存在: {venv_dir}")

    snapshot_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    baseline = expected_packages if expected_packages is not None else compute_venv_packages_fingerprint(venv_dir)

    def publish(tmp: Path, dest: Path) -> None:
        if tmp.stat().st_size <= 64:
            raise OSError("快照文件为空或过小，保留原快照")
        if compute_venv_packages_fingerprint(venv_dir) != baseline:
            raise RuntimeError("打包期间 Python 包发生变化，保留原快照，请稍后重试")
        tmp.replace(dest)

    zstd_bin = shutil.which("zstd")
    tar_bin = shutil.which("tar")

    if zstd_bin and tar_bin:
        dest = snapshot_dir / f"{abi_tag}.tar.zst"
        tmp = snapshot_dir / f".{abi_tag}-{uuid.uuid4().hex}.tar.zst.tmp"
        try:
            proc = subprocess.run(
                [
                    tar_bin,
                    "--exclude=__pycache__",
                    "--exclude=*.pyc",
                    "--exclude=*.pyo",
                    "-I",
                    "zstd -T0 -3",
                    "-cf",
                    str(tmp),
                    "-C",
                    str(venv_dir.parent),
                    venv_dir.name,
                ],
                check=False,
                capture_output=True,
                text=True,
                errors="replace",
            )
            if proc.returncode != 0:
                raise subprocess.CalledProcessError(proc.returncode, proc.args, proc.stdout, proc.stderr)
            publish(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    else:
        dest = snapshot_dir / f"{abi_tag}.tar.gz"
        tmp = snapshot_dir / f".{abi_tag}-{uuid.uuid4().hex}.tar.gz.tmp"
        try:
            with tarfile.open(tmp, "w:gz", compresslevel=3) as tf:
                tf.add(venv_dir, arcname=venv_dir.name, filter=_tar_filter_pycache)
            publish(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)

    size_mb = dest.stat().st_size / (1024**2)
    logger.info("已保存环境快照: %s (%.1f MB，耗时 %.1fs)", dest.name, size_mb, time.monotonic() - t0)
    return dest


def ensure_system_tools() -> dict[str, str | None]:
    """Ensure uv, zstd, and aria2c are available on Colab Linux (best-effort)."""
    tools = {
        "uv": shutil.which("uv"),
        "zstd": shutil.which("zstd"),
        "aria2c": shutil.which("aria2c"),
    }
    if os.name == "nt":
        return tools

    if (not tools["zstd"] or not tools["aria2c"]) and shutil.which("apt-get"):
        try:
            subprocess.run(["apt-get", "update", "-qq"], check=False, stdout=subprocess.DEVNULL)
            subprocess.run(
                ["apt-get", "install", "-y", "-qq", "zstd", "aria2"],
                check=False,
                stdout=subprocess.DEVNULL,
            )
            tools["zstd"] = shutil.which("zstd")
            tools["aria2c"] = shutil.which("aria2c")
        except OSError:
            pass

    if not tools["uv"]:
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=False)
            tools["uv"] = shutil.which("uv")
        except OSError:
            pass

    return tools


def _pip_install(
    venv_py: Path,
    args: list[str],
    *,
    uv_bin: str | None = None,
    env: dict[str, str] | None = None,
) -> None:
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--python", str(venv_py), *args]
    else:
        cmd = [str(venv_py), "-m", "pip", "install", *args]
    subprocess.run(cmd, check=True, env=env)


def ensure_comfyui_repo(config: FrameworkConfig) -> Path:
    """Clone ComfyUI onto fast local SSD (or update if configured)."""
    comfy_dir = config.comfyui_dir
    comfy_dir.parent.mkdir(parents=True, exist_ok=True)
    if not (comfy_dir / "main.py").is_file():
        logger.info("正在克隆 ComfyUI 到本地 SSD: %s", comfy_dir)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                config.comfyui.branch,
                config.comfyui.repo_url,
                str(comfy_dir),
            ],
            check=True,
        )
    elif config.comfyui.update_on_start:
        logger.info("正在更新 ComfyUI 仓库...")
        subprocess.run(["git", "-C", str(comfy_dir), "pull", "--ff-only"], check=False)
    return comfy_dir


def ensure_custom_nodes(config: FrameworkConfig) -> list[Path]:
    """Install ComfyUI-Manager and configured preinstall custom nodes into Drive custom_nodes/."""
    custom_nodes_dir = config.comfyui_dir / "custom_nodes"
    custom_nodes_dir.mkdir(parents=True, exist_ok=True)

    repos: list[str] = []
    if config.comfyui.install_manager and config.comfyui.manager_repo_url:
        repos.append(config.comfyui.manager_repo_url)
    for url in config.preinstall_custom_nodes:
        clean = url.strip()
        if clean and clean not in repos:
            repos.append(clean)

    installed: list[Path] = []
    for repo_url in repos:
        repo_name = repo_url.rstrip("/").split("/")[-1]
        if repo_name.endswith(".git"):
            repo_name = repo_name[:-4]
        target = custom_nodes_dir / repo_name
        if not target.exists():
            logger.info("正在安装自定义节点: %s", repo_name)
            subprocess.run(["git", "clone", "--depth", "1", repo_url, str(target)], check=True)
        installed.append(target)
    return installed


def hash_requirements_files(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda item: item.as_posix()):
        if p.is_file():
            h.update(p.as_posix().encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def _hash_single_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _build_pip_env(config: FrameworkConfig) -> dict[str, str]:
    pip_env = os.environ.copy()
    if config.environment.use_drive_wheel_cache:
        # Keep uv's unpacked cache on fast local SSD to avoid Google Drive FUSE
        # locking/latency on thousands of tiny wheel files; venv snapshots persist on Drive.
        drive_env_dir = config.drive_root / "env"
        uv_cache = config.local_runtime_path / ".uv_cache"
        pip_cache = drive_env_dir / "wheels"
        uv_cache.mkdir(parents=True, exist_ok=True)
        pip_cache.mkdir(parents=True, exist_ok=True)
        pip_env["UV_CACHE_DIR"] = str(uv_cache)
        pip_env["UV_LINK_MODE"] = "copy"
        pip_env["PIP_CACHE_DIR"] = str(pip_cache)
    return pip_env


def _env_marker_path(venv_dir: Path) -> Path:
    return venv_dir / ".colab_comfyui_env_state.json"


def _drive_state_path(drive_root: Path, abi_tag: str) -> Path:
    return drive_root / "env" / "custom_nodes_reqs" / f"{abi_tag}_state.json"


def read_env_state(venv_dir: Path, drive_root: Path | None = None, abi_tag: str | None = None) -> dict[str, Any]:
    local_state = read_json_dict(_env_marker_path(venv_dir))
    if drive_root is not None and abi_tag:
        drive_state = read_json_dict(_drive_state_path(drive_root, abi_tag))
        if drive_state and drive_state.get("abi_tag") == abi_tag:
            merged = dict(drive_state)
            merged.update(local_state)
            # Keep the most recent snapshot record if another process saved a snapshot.
            if drive_state.get("last_saved_at") and drive_state["last_saved_at"] >= local_state.get("last_saved_at", ""):
                for key in (
                    "last_saved_at",
                    "last_saved_packages_fingerprint",
                    "last_saved_fingerprint",
                    "last_saved_file",
                ):
                    if key in drive_state:
                        merged[key] = drive_state[key]
            return merged
    return local_state


def _persist_env_state(venv_dir: Path, drive_root: Path, abi_tag: str, state: dict[str, Any]) -> None:
    if venv_dir.is_dir():
        write_json_atomic(_env_marker_path(venv_dir), state)
    drive_state = _drive_state_path(drive_root, abi_tag)
    write_json_atomic(drive_state, state)


def _custom_nodes_dir(config: FrameworkConfig) -> Path:
    cn_comfy = config.comfyui_dir / "custom_nodes"
    if cn_comfy.exists():
        return cn_comfy
    return config.drive_root / "custom_nodes"


def _collect_requirement_targets(config: FrameworkConfig) -> tuple[Path | None, list[Path], list[str], str]:
    req_files: list[Path] = []
    comfy_req = config.comfyui_dir / "requirements.txt"
    comfy_req_path = comfy_req if comfy_req.is_file() else None
    if comfy_req_path is not None:
        req_files.append(comfy_req_path)

    custom_node_reqs: list[Path] = []
    cn_dir = _custom_nodes_dir(config)
    if config.environment.install_custom_node_reqs and cn_dir.exists():
        for node_dir in sorted(cn_dir.iterdir()):
            if node_dir.is_dir() and node_dir.name != _BUILTIN_ASSISTANT_NODE:
                req = node_dir / "requirements.txt"
                if req.is_file():
                    custom_node_reqs.append(req)
                    req_files.append(req)

    extra_pkgs = sorted(p.strip() for p in config.environment.extra_pip_packages if p and p.strip())
    if config.tunnel.provider == "ngrok" and "pyngrok" not in extra_pkgs:
        extra_pkgs.append("pyngrok")
        extra_pkgs.sort()

    fingerprint_input = hash_requirements_files(req_files) + "|" + ",".join(extra_pkgs)
    fingerprint = hashlib.sha256(fingerprint_input.encode("utf-8")).hexdigest()[:16]
    return comfy_req_path, custom_node_reqs, extra_pkgs, fingerprint


def _seed_legacy_installed_reqs(
    previous: dict[str, Any],
    venv_py: Path,
    abi_tag: str,
    comfy_req: Path | None,
    custom_node_reqs: list[Path],
    extra_pkgs: list[str],
    extra_hash: str,
    full_fingerprint: str,
) -> dict[str, str]:
    """Migrate pre-incremental env state without reinstalling already-satisfied requirements."""
    if (
        previous.get("abi_tag") != abi_tag
        or previous.get("failed_nodes")
        or not previous.get("fingerprint")
        or isinstance(previous.get("installed_reqs"), dict)
    ):
        return {}

    seeded: dict[str, str] = {}
    if previous.get("fingerprint") == full_fingerprint:
        if comfy_req is not None:
            seeded["comfyui"] = _hash_single_file(comfy_req)
        for req in custom_node_reqs:
            seeded[f"node:{req.parent.name}"] = _hash_single_file(req)
        if extra_pkgs:
            seeded["extra_pkgs"] = extra_hash
        seeded["isolated_torch"] = "ok"
        return seeded

    installed_pkgs = collect_installed_packages(venv_py)
    if not installed_pkgs:
        return {}

    def _satisfied(path: Path) -> bool:
        names = parse_requirement_names(path)
        return names is not None and all(n in installed_pkgs for n in names)

    if comfy_req is not None and _satisfied(comfy_req):
        seeded["comfyui"] = _hash_single_file(comfy_req)
    prev_nodes = set(previous.get("custom_node_reqs") or [])
    for req in custom_node_reqs:
        if req.parent.name in prev_nodes and _satisfied(req):
            seeded[f"node:{req.parent.name}"] = _hash_single_file(req)
    if "torch" in installed_pkgs:
        seeded["isolated_torch"] = "ok"
    return seeded


@dataclass
class IncrementalInstallResult:
    env_changed: bool
    installed_items: list[str]
    skipped_items: list[str]
    failed_nodes: list[str]
    state: dict[str, Any]


def install_requirements_incremental(
    config: FrameworkConfig,
    *,
    only_nodes: list[str] | None = None,
    abi_tag: str | None = None,
    tools: dict[str, str | None] | None = None,
    fresh_venv: bool = False,
    log_cb: Callable[[str], None] | None = None,
) -> IncrementalInstallResult:
    """Install only new, changed, or previously failed requirements; skip existing ones."""
    def _emit(msg: str, level: int = logging.INFO) -> None:
        logger.log(level, "%s", msg)
        if log_cb is not None:
            log_cb(msg)

    venv_dir = config.venv_dir
    venv_py = venv_python_path(venv_dir)
    if not venv_py.is_file():
        raise FileNotFoundError(f"虚拟环境不存在: {venv_dir}")

    tag = abi_tag or compute_env_abi_tag(config.environment.mode)
    lock_path = config.local_runtime_path / ".env_install.lock"

    with file_lock(lock_path):
        comfy_req, custom_node_reqs, extra_pkgs, full_fingerprint = _collect_requirement_targets(config)
        extra_hash = hashlib.sha256(",".join(extra_pkgs).encode("utf-8")).hexdigest()[:16] if extra_pkgs else ""

        previous = {} if fresh_venv else read_env_state(venv_dir, config.drive_root, tag)
        if previous.get("abi_tag") != tag:
            previous = {}

        installed_reqs: dict[str, str] = {}
        raw_prev_reqs = previous.get("installed_reqs")
        if isinstance(raw_prev_reqs, dict):
            installed_reqs = {str(k): str(v) for k, v in raw_prev_reqs.items()}
        elif previous:
            installed_reqs = _seed_legacy_installed_reqs(
                previous, venv_py, tag, comfy_req, custom_node_reqs, extra_pkgs, extra_hash, full_fingerprint
            )

        prev_failed = {str(n) for n in (previous.get("failed_nodes") or [])}
        target_node_set = {n.strip() for n in only_nodes if n and n.strip()} if only_nodes is not None else None

        # Prune deleted custom node entries when doing a full pass (without marking env dirty).
        active_node_names = {req.parent.name for req in custom_node_reqs}
        if target_node_set is None:
            for key in list(installed_reqs):
                if key.startswith("node:") and key[5:] not in active_node_names:
                    installed_reqs.pop(key, None)

        work: list[tuple[str, str, list[str], str | None]] = []
        skipped: list[str] = []

        if target_node_set is None and config.environment.mode == "isolated":
            if installed_reqs.get("isolated_torch") != "ok":
                work.append(
                    (
                        "isolated_torch",
                        "ok",
                        [
                            "torch",
                            "torchvision",
                            "torchaudio",
                            "--index-url",
                            "https://download.pytorch.org/whl/cu124",
                        ],
                        None,
                    )
                )
            else:
                skipped.append("isolated_torch")

        if target_node_set is None and comfy_req is not None:
            c_hash = _hash_single_file(comfy_req)
            if installed_reqs.get("comfyui") != c_hash:
                work.append(("comfyui", c_hash, ["-r", str(comfy_req)], None))
            else:
                skipped.append("ComfyUI 核心依赖")

        for req in custom_node_reqs:
            node_name = req.parent.name
            if target_node_set is not None and node_name not in target_node_set:
                continue
            r_hash = _hash_single_file(req)
            key = f"node:{node_name}"
            if installed_reqs.get(key) != r_hash or node_name in prev_failed:
                work.append((key, r_hash, ["-r", str(req)], node_name))
            else:
                skipped.append(node_name)

        if target_node_set is None and extra_pkgs:
            if installed_reqs.get("extra_pkgs") != extra_hash:
                work.append(("extra_pkgs", extra_hash, extra_pkgs, None))
            else:
                skipped.append("附加包")

        def _make_state(fp: str, failed: list[str]) -> dict[str, Any]:
            state = dict(previous)
            state.update(
                {
                    "abi_tag": tag,
                    "fingerprint": fp,
                    "installed_reqs": dict(installed_reqs),
                    "failed_nodes": list(failed),
                    "packages_fingerprint": compute_venv_packages_fingerprint(venv_dir),
                    "updated_at": _iso_now(),
                    "custom_node_reqs": [p.parent.name for p in custom_node_reqs],
                }
            )
            return state

        if not work and not fresh_venv:
            remaining_failed = sorted(n for n in prev_failed if n in active_node_names)
            need_state_upgrade = (
                previous.get("abi_tag") != tag
                or "installed_reqs" not in previous
                or (target_node_set is None and previous.get("fingerprint") != full_fingerprint)
            )
            state = _make_state(
                full_fingerprint if (target_node_set is None and not remaining_failed) else str(previous.get("fingerprint", "")),
                remaining_failed,
            )
            if need_state_upgrade:
                _persist_env_state(venv_dir, config.drive_root, tag, state)
            if target_node_set is None:
                _emit(f"依赖指纹未变化 ({full_fingerprint})，跳过重复 pip 安装！")
            else:
                _emit("所选节点依赖已存在且未变化，跳过重复安装。")
            return IncrementalInstallResult(False, [], skipped, remaining_failed, state)

        if work:
            if tools is None:
                tools = ensure_system_tools()
            uv_bin = tools.get("uv")
            pip_env = _build_pip_env(config)
        else:
            uv_bin = None
            pip_env = {}

        # Invalidate overall fingerprint while preserving previously verified entries.
        if installed_reqs:
            _persist_env_state(venv_dir, config.drive_root, tag, _make_state("", sorted(prev_failed)))
        else:
            _env_marker_path(venv_dir).unlink(missing_ok=True)

        installed_items: list[str] = []
        failed_set = set(prev_failed)
        did_install = False

        for key, item_hash, pip_args, node_name in work:
            if key == "isolated_torch":
                _emit("独立环境模式：确保 PyTorch CUDA 已安装...")
            elif key == "comfyui":
                _emit("正在安装 ComfyUI 核心依赖...")
            elif key == "extra_pkgs":
                _emit(f"正在安装附加包: {', '.join(extra_pkgs)}")
            else:
                _emit(f"正在增量安装节点依赖: {node_name}")

            if node_name is not None:
                try:
                    _pip_install(venv_py, pip_args, uv_bin=uv_bin, env=pip_env)
                    installed_reqs[key] = item_hash
                    failed_set.discard(node_name)
                    installed_items.append(node_name)
                    did_install = True
                    _persist_env_state(venv_dir, config.drive_root, tag, _make_state("", sorted(failed_set)))
                except subprocess.CalledProcessError as exc:
                    failed_set.add(node_name)
                    installed_reqs.pop(key, None)
                    _emit(f"节点 {node_name} 依赖安装出现非零退出 ({exc})，已继续", logging.WARNING)
            else:
                _pip_install(venv_py, pip_args, uv_bin=uv_bin, env=pip_env)
                installed_reqs[key] = item_hash
                installed_items.append(key)
                did_install = True
                _persist_env_state(venv_dir, config.drive_root, tag, _make_state("", sorted(failed_set)))

        failed_nodes = sorted(n for n in failed_set if n in active_node_names)
        all_accounted = (
            not failed_nodes
            and (comfy_req is None or installed_reqs.get("comfyui") == _hash_single_file(comfy_req))
            and all(installed_reqs.get(f"node:{r.parent.name}") == _hash_single_file(r) for r in custom_node_reqs)
            and (not extra_pkgs or installed_reqs.get("extra_pkgs") == extra_hash)
            and (config.environment.mode != "isolated" or installed_reqs.get("isolated_torch") == "ok")
        )
        final_fp = full_fingerprint if all_accounted else ""
        state = _make_state(final_fp, failed_nodes)
        _persist_env_state(venv_dir, config.drive_root, tag, state)

        if skipped and installed_items:
            _emit(f"已跳过未变化的依赖 ({len(skipped)} 项)，仅安装了: {', '.join(installed_items)}")

        return IncrementalInstallResult(
            env_changed=fresh_venv or did_install,
            installed_items=installed_items,
            skipped_items=skipped,
            failed_nodes=failed_nodes,
            state=state,
        )


def prepare_environment(config: FrameworkConfig) -> tuple[Path, bool]:
    """Ensure venv exists (restored from Drive snapshot or created), install only missing/changed deps.

    Returns (venv_python_path, env_changed).
    """
    # A warm, matching environment needs neither apt-get nor pip.
    tools = None

    venv_dir = config.venv_dir
    drive_env_dir = config.drive_root / "env"
    snapshot_dir = drive_env_dir / "venv_snapshots"
    reqs_state_dir = drive_env_dir / "custom_nodes_reqs"
    reqs_state_dir.mkdir(parents=True, exist_ok=True)

    abi_tag = compute_env_abi_tag(config.environment.mode)
    fresh_venv = False
    marker_file = _env_marker_path(venv_dir)

    if venv_python_path(venv_dir).exists() and read_json_dict(marker_file).get("abi_tag") not in (None, abi_tag):
        old = venv_dir.with_name(f".venv-previous-{uuid.uuid4().hex}")
        logger.info("环境模式或 ABI 已变化，旧虚拟环境保留在 %s", old)
        venv_dir.rename(old)

    if not venv_python_path(venv_dir).exists() and config.environment.restore_snapshot:
        if (snapshot_dir / f"{abi_tag}.tar.zst").exists() and not shutil.which("zstd"):
            tools = ensure_system_tools()
        restore_venv_snapshot(venv_dir, snapshot_dir, abi_tag)

    if not venv_python_path(venv_dir).exists():
        logger.info("正在创建虚拟环境 (模式=%s): %s", config.environment.mode, venv_dir)
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        use_system = config.environment.mode == "colab_overlay"
        if tools is None:
            tools = ensure_system_tools()
        uv_bin = tools.get("uv")
        if uv_bin:
            cmd = [uv_bin, "venv", "--python", sys.executable, "--seed", str(venv_dir)]
            if use_system:
                cmd.append("--system-site-packages")
            subprocess.run(cmd, check=True)
        else:
            cmd = [sys.executable, "-m", "venv", str(venv_dir)]
            if use_system:
                cmd.append("--system-site-packages")
            subprocess.run(cmd, check=True)
        fresh_venv = True

    venv_py = venv_python_path(venv_dir)
    result = install_requirements_incremental(
        config,
        abi_tag=abi_tag,
        tools=tools,
        fresh_venv=fresh_venv,
    )

    if (result.env_changed or fresh_venv) and not result.failed_nodes and config.environment.save_snapshot:
        try:
            mgr = SnapshotManager(config, abi_tag=abi_tag)
            mgr.save_if_changed(force=True, reason="prepare")
        except Exception as exc:
            logger.warning("自动保存环境快照失败（不影响继续启动）: %s", exc)
    elif not result.failed_nodes and config.environment.save_snapshot:
        SnapshotManager(config, abi_tag=abi_tag).ensure_baseline()

    return venv_py, result.env_changed


class SnapshotManager:
    """Thread- and cross-process-safe coordinator for incremental .venv snapshot auto-saving."""

    def __init__(self, config: FrameworkConfig, *, abi_tag: str | None = None) -> None:
        self.config = config
        self._abi_tag = abi_tag
        self._thread_guard = threading.Lock()
        self._active_thread: threading.Thread | None = None

    @property
    def abi_tag(self) -> str:
        if self._abi_tag is None:
            venv_py = venv_python_path(self.config.venv_dir)
            marker_tag = read_json_dict(_env_marker_path(self.config.venv_dir)).get("abi_tag")
            if isinstance(marker_tag, str) and marker_tag.startswith(f"{self.config.environment.mode}_"):
                self._abi_tag = marker_tag
            else:
                exe = str(venv_py) if venv_py.is_file() else None
                self._abi_tag = compute_env_abi_tag(self.config.environment.mode, python_exe=exe)
        return self._abi_tag

    @property
    def snapshot_dir(self) -> Path:
        return self.config.drive_root / "env" / "venv_snapshots"

    @property
    def lock_path(self) -> Path:
        # The installer and the snapshot writer may run in different processes.
        return self.config.local_runtime_path / ".env_install.lock"

    @property
    def status_path(self) -> Path:
        return self.config.local_runtime_path / ".snapshot_status.json"

    def _write_status(self, payload: dict[str, Any]) -> dict[str, Any]:
        write_json_atomic(self.status_path, payload)
        return payload

    def is_dirty(self) -> tuple[bool, str]:
        venv_dir = self.config.venv_dir
        if not venv_python_path(venv_dir).is_file():
            return False, "虚拟环境不存在"
        tag = self.abi_tag
        state = read_env_state(venv_dir, self.config.drive_root, tag)
        if state.get("failed_nodes"):
            return False, f"存在失败的节点依赖 ({', '.join(state['failed_nodes'])})，暂不覆盖快照"
        archive = find_snapshot_archive(self.snapshot_dir, tag)
        current_pkg_fp = compute_venv_packages_fingerprint(venv_dir)
        last_pkg_fp = str(state.get("last_saved_packages_fingerprint", ""))
        if archive is None:
            return True, "云盘尚无当前 ABI 快照"
        status = read_json_dict(self.status_path)
        if status.get("abi_tag") == tag and status.get("status") in ("saving", "error"):
            return True, "上次保存尚未完成或失败，需重新检查并保存"
        if current_pkg_fp and last_pkg_fp and current_pkg_fp != last_pkg_fp:
            return True, "检测到已安装 Python 包发生变化"
        if not last_pkg_fp:
            current_req_fp = str(state.get("fingerprint", ""))
            last_req_fp = str(state.get("last_saved_fingerprint", ""))
            if current_req_fp and last_req_fp and current_req_fp != last_req_fp:
                return True, "检测到依赖清单发生变化"
            # Existing legacy snapshot already matches on disk; record baseline lazily on next save.
            return False, "已有快照未检测到变化"
        current_req_fp = str(state.get("fingerprint", ""))
        last_req_fp = str(state.get("last_saved_fingerprint", ""))
        if current_req_fp and last_req_fp and current_req_fp != last_req_fp:
            return True, "检测到依赖指纹发生变化"
        return False, "环境快照已是最新"

    def ensure_baseline(self) -> None:
        """Record current venv package fingerprint as baseline when a matching snapshot already exists."""
        venv_dir = self.config.venv_dir
        if not venv_python_path(venv_dir).is_file():
            return
        tag = self.abi_tag
        archive = find_snapshot_archive(self.snapshot_dir, tag)
        if archive is None:
            return
        state = read_env_state(venv_dir, self.config.drive_root, tag)
        if state.get("failed_nodes") or state.get("last_saved_packages_fingerprint"):
            return
        state["abi_tag"] = tag
        state["last_saved_packages_fingerprint"] = compute_venv_packages_fingerprint(venv_dir)
        state["last_saved_fingerprint"] = state.get("fingerprint", "")
        state["last_saved_file"] = archive.name
        _persist_env_state(venv_dir, self.config.drive_root, tag, state)

    def get_status(self) -> dict[str, Any]:
        raw = read_json_dict(self.status_path)
        tag = self.abi_tag
        archive = find_snapshot_archive(self.snapshot_dir, tag)
        dirty, reason = self.is_dirty()
        state = read_env_state(self.config.venv_dir, self.config.drive_root, tag)
        size_mb = round(archive.stat().st_size / (1024**2), 1) if archive else None
        saved_at = state.get("last_saved_at") or raw.get("saved_at") or (
            datetime.fromtimestamp(archive.stat().st_mtime, tz=timezone.utc).astimezone().isoformat(timespec="seconds")
            if archive
            else None
        )
        return {
            "status": raw.get("status", "idle"),
            "abi_tag": tag,
            "mode": self.config.environment.mode,
            "snapshot_file": archive.name if archive else None,
            "snapshot_rel_path": f"env/venv_snapshots/{archive.name}" if archive else None,
            "size_mb": size_mb,
            "saved_at": saved_at,
            "dirty": dirty,
            "dirty_reason": reason,
            "auto_save_on_change": bool(self.config.environment.save_snapshot and self.config.environment.auto_save_on_change),
            "auto_save_on_exit": bool(self.config.environment.save_snapshot and self.config.environment.auto_save_on_exit),
            "message": raw.get("message", reason),
            "reason": raw.get("reason", ""),
            "workflow": raw.get("workflow", ""),
            "updated_at": raw.get("updated_at") or saved_at,
        }

    def save_if_changed(
        self,
        *,
        force: bool = False,
        reason: str = "auto",
        workflow_name: str = "",
        log_cb: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Serialize snapshot saves and skip when .venv has not changed."""
        def _emit(msg: str, level: int = logging.INFO) -> None:
            logger.log(level, "%s", msg)
            if log_cb is not None:
                log_cb(msg)

        with file_lock(self.lock_path):
            venv_dir = self.config.venv_dir
            tag = self.abi_tag
            if not venv_python_path(venv_dir).is_file():
                msg = f"虚拟环境不存在，跳过保存: {venv_dir}"
                return self._write_status(
                    {
                        "status": "skipped",
                        "abi_tag": tag,
                        "message": msg,
                        "reason": reason,
                        "workflow": workflow_name,
                        "updated_at": _iso_now(),
                    }
                )

            dirty, dirty_reason = self.is_dirty()
            if not force and not dirty:
                # Stamp baseline package fingerprint onto legacy state if an archive already exists.
                archive = find_snapshot_archive(self.snapshot_dir, tag)
                state = read_env_state(venv_dir, self.config.drive_root, tag)
                if archive is not None and not state.get("last_saved_packages_fingerprint") and not state.get("failed_nodes"):
                    state["abi_tag"] = tag
                    state["last_saved_packages_fingerprint"] = compute_venv_packages_fingerprint(venv_dir)
                    state["last_saved_fingerprint"] = state.get("fingerprint", "")
                    state["last_saved_file"] = archive.name
                    _persist_env_state(venv_dir, self.config.drive_root, tag, state)
                return {
                    "status": "skipped",
                    "abi_tag": tag,
                    "message": dirty_reason,
                    "snapshot_file": archive.name if archive else None,
                    "reason": reason,
                    "workflow": workflow_name,
                    "updated_at": _iso_now(),
                }

            self._write_status(
                {
                    "status": "saving",
                    "abi_tag": tag,
                    "message": f"正在打包环境快照到云盘 ({reason})...",
                    "reason": reason,
                    "workflow": workflow_name,
                    "updated_at": _iso_now(),
                }
            )
            _emit(f"正在自动保存环境快照 ({tag}, 原因: {dirty_reason if not force else reason})...")

            prev_state = read_env_state(venv_dir, self.config.drive_root, tag)
            pkg_fp = compute_venv_packages_fingerprint(venv_dir)
            req_fp = str(prev_state.get("fingerprint", ""))
            now = _iso_now()
            next_state = dict(prev_state)
            next_state.update(
                {
                    "abi_tag": tag,
                    "packages_fingerprint": pkg_fp,
                    "last_saved_packages_fingerprint": pkg_fp,
                    "last_saved_fingerprint": req_fp,
                    "last_saved_at": now,
                }
            )
            try:
                # Only commit saved fingerprints after the archive has been published.
                dest = save_venv_snapshot(venv_dir, self.snapshot_dir, tag, expected_packages=pkg_fp)
                next_state["last_saved_file"] = dest.name
                size_mb = round(dest.stat().st_size / (1024**2), 1)
                _persist_env_state(venv_dir, self.config.drive_root, tag, next_state)
                msg = (
                    f"环境快照已保存: {next_state['last_saved_file']} ({size_mb} MB)"
                    if size_mb is not None
                    else f"环境快照已保存: {next_state['last_saved_file']}"
                )
                _emit(msg)
                return self._write_status(
                    {
                        "status": "saved",
                        "abi_tag": tag,
                        "snapshot_file": next_state["last_saved_file"],
                        "size_mb": size_mb,
                        "saved_at": now,
                        "message": msg,
                        "reason": reason,
                        "workflow": workflow_name,
                        "updated_at": _iso_now(),
                    }
                )
            except (Exception, KeyboardInterrupt) as exc:
                msg = f"环境快照保存失败: {str(exc) or type(exc).__name__}"
                _emit(msg, logging.WARNING)
                self._write_status(
                    {
                        "status": "error",
                        "abi_tag": tag,
                        "message": msg,
                        "reason": reason,
                        "workflow": workflow_name,
                        "updated_at": _iso_now(),
                    }
                )
                raise

    def save_if_changed_async(
        self,
        *,
        force: bool = False,
        reason: str = "auto",
        workflow_name: str = "",
    ) -> bool:
        with self._thread_guard:
            if self._active_thread is not None and self._active_thread.is_alive():
                return False

            def _run() -> None:
                try:
                    self.save_if_changed(force=force, reason=reason, workflow_name=workflow_name)
                except Exception:
                    pass

            thread = threading.Thread(target=_run, name="colab-comfyui-snapshot", daemon=False)
            self._active_thread = thread
            thread.start()
            return True

    def is_saving_async(self) -> bool:
        with self._thread_guard:
            return self._active_thread is not None and self._active_thread.is_alive()

    def wait_for_pending(self, timeout: float | None = None) -> None:
        with self._thread_guard:
            thread = self._active_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
