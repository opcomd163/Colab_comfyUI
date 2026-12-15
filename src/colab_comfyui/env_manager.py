from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from .config import FrameworkConfig

logger = logging.getLogger(__name__)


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


def _find_snapshot_archive(snapshot_dir: Path, abi_tag: str) -> Path | None:
    candidates = [snapshot_dir / f"{abi_tag}{ext}" for ext in (".tar.zst", ".tar.gz")]
    valid = (p for p in candidates if p.is_file() and p.stat().st_size > 64)
    return max(valid, key=lambda p: p.stat().st_mtime_ns, default=None)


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
    archive = _find_snapshot_archive(snapshot_dir, abi_tag)
    if not archive:
        return False
    t0 = time.monotonic()
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=venv_dir.parent, prefix=".restore-") as tmp:
            target = Path(tmp)
            if archive.name.endswith(".tar.zst"):
                with subprocess.Popen(["zstd", "-dc", str(archive)], stdout=subprocess.PIPE) as proc:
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


def save_venv_snapshot(venv_dir: Path, snapshot_dir: Path, abi_tag: str) -> Path:
    """Compress local .venv into Google Drive env/venv_snapshots/ for fast cold starts."""
    if not venv_dir.is_dir():
        raise FileNotFoundError(f"虚拟环境不存在: {venv_dir}")

    snapshot_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    zstd_bin = shutil.which("zstd")
    tar_bin = shutil.which("tar")

    if zstd_bin and tar_bin:
        dest = snapshot_dir / f"{abi_tag}.tar.zst"
        tmp = snapshot_dir / f".{abi_tag}.tar.zst.tmp"
        if tmp.exists():
            tmp.unlink()
        subprocess.run(
            [
                tar_bin,
                "-I",
                "zstd -T0 -3",
                "-cf",
                str(tmp),
                "-C",
                str(venv_dir.parent),
                venv_dir.name,
            ],
            check=True,
        )
        tmp.replace(dest)
    else:
        dest = snapshot_dir / f"{abi_tag}.tar.gz"
        tmp = snapshot_dir / f".{abi_tag}.tar.gz.tmp"
        if tmp.exists():
            tmp.unlink()
        with tarfile.open(tmp, "w:gz", compresslevel=3) as tf:
            tf.add(venv_dir, arcname=venv_dir.name)
        tmp.replace(dest)

    size_mb = dest.stat().st_size / (1024**2)
    logger.info("已保存环境快照: %s (%.1f MB，耗时 %.1fs)", dest.name, size_mb, time.monotonic() - t0)
    return dest


def ensure_system_tools() -> dict[str, str | None]:
    """Ensure uv and zstd are available on Colab Linux (best-effort)."""
    tools = {"uv": shutil.which("uv"), "zstd": shutil.which("zstd")}
    if os.name == "nt":
        return tools

    if not tools["zstd"] and shutil.which("apt-get"):
        try:
            subprocess.run(["apt-get", "update", "-qq"], check=False, stdout=subprocess.DEVNULL)
            subprocess.run(
                ["apt-get", "install", "-y", "-qq", "zstd", "aria2"],
                check=False,
                stdout=subprocess.DEVNULL,
            )
            tools["zstd"] = shutil.which("zstd")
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


def prepare_environment(config: FrameworkConfig) -> tuple[Path, bool]:
    """Ensure venv exists (restored from Drive snapshot or created), install deps.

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
    env_changed = False
    marker_file = venv_dir / ".colab_comfyui_env_state.json"

    def read_state() -> dict:
        try:
            value = json.loads(marker_file.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError):
            return {}

    if venv_python_path(venv_dir).exists() and read_state().get("abi_tag") not in (None, abi_tag):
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
        env_changed = True

    venv_py = venv_python_path(venv_dir)
    pip_env = os.environ.copy()
    if config.environment.use_drive_wheel_cache:
        # Keep uv's unpacked cache on fast local SSD to avoid Google Drive FUSE
        # locking/latency on thousands of tiny wheel files; venv snapshots persist on Drive.
        uv_cache = config.local_runtime_path / ".uv_cache"
        pip_cache = drive_env_dir / "wheels"
        uv_cache.mkdir(parents=True, exist_ok=True)
        pip_cache.mkdir(parents=True, exist_ok=True)
        pip_env["UV_CACHE_DIR"] = str(uv_cache)
        pip_env["UV_LINK_MODE"] = "copy"
        pip_env["PIP_CACHE_DIR"] = str(pip_cache)

    # Compute hash of ComfyUI + custom nodes requirements to avoid redundant pip runs
    req_files: list[Path] = []
    comfy_req = config.comfyui_dir / "requirements.txt"
    if comfy_req.is_file():
        req_files.append(comfy_req)

    custom_node_reqs: list[Path] = []
    cn_dir = config.comfyui_dir / "custom_nodes"
    if config.environment.install_custom_node_reqs and cn_dir.exists():
        for node_dir in sorted(cn_dir.iterdir()):
            if node_dir.is_dir():
                req = node_dir / "requirements.txt"
                if req.is_file():
                    custom_node_reqs.append(req)
                    req_files.append(req)

    extra_pkgs = list(config.environment.extra_pip_packages)
    if config.tunnel.provider == "ngrok":
        extra_pkgs.append("pyngrok")

    fingerprint_input = hash_requirements_files(req_files) + "|" + ",".join(sorted(extra_pkgs))
    fingerprint = hashlib.sha256(fingerprint_input.encode("utf-8")).hexdigest()[:16]
    previous = read_state()
    failed_nodes = []
    if (
        env_changed
        or previous.get("abi_tag") != abi_tag
        or previous.get("fingerprint") != fingerprint
        or previous.get("failed_nodes")
    ):
        # Failed or interrupted installs should never certify a partially changed venv.
        if tools is None:
            tools = ensure_system_tools()
        uv_bin = tools.get("uv")
        marker_file.unlink(missing_ok=True)
        if config.environment.mode == "isolated":
            logger.info("独立环境模式：确保 PyTorch CUDA 已安装...")
            _pip_install(
                venv_py,
                [
                    "torch",
                    "torchvision",
                    "torchaudio",
                    "--index-url",
                    "https://download.pytorch.org/whl/cu124",
                ],
                uv_bin=uv_bin,
                env=pip_env,
            )

        if comfy_req.is_file():
            logger.info("正在安装 ComfyUI 核心依赖...")
            _pip_install(venv_py, ["-r", str(comfy_req)], uv_bin=uv_bin, env=pip_env)

        for req in custom_node_reqs:
            logger.info("正在安装节点依赖: %s", req.parent.name)
            try:
                _pip_install(venv_py, ["-r", str(req)], uv_bin=uv_bin, env=pip_env)
            except subprocess.CalledProcessError as exc:
                failed_nodes.append(req.parent.name)
                logger.warning("节点 %s 依赖安装出现非零退出 (%s)，已继续", req.parent.name, exc)

        if extra_pkgs:
            logger.info("正在安装附加包: %s", ", ".join(extra_pkgs))
            _pip_install(venv_py, extra_pkgs, uv_bin=uv_bin, env=pip_env)

        state = {
            "abi_tag": abi_tag,
            "fingerprint": fingerprint,
            "failed_nodes": failed_nodes,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "custom_node_reqs": [p.parent.name for p in custom_node_reqs],
        }
        marker_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        (reqs_state_dir / f"{abi_tag}_state.json").write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        env_changed = True
    else:
        logger.info("依赖指纹未变化 (%s)，跳过重复 pip 安装！", fingerprint)

    if env_changed and not failed_nodes and config.environment.save_snapshot:
        try:
            save_venv_snapshot(venv_dir, snapshot_dir, abi_tag)
        except Exception as exc:
            logger.warning("自动保存环境快照失败（不影响继续启动）: %s", exc)

    return venv_py, env_changed
