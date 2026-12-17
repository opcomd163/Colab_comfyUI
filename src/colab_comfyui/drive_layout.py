from __future__ import annotations

import filecmp
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from .config import DRIVE_SUBDIRS, FOLDER_GUIDE_TEXT, MODEL_SUBDIRS, FrameworkConfig

logger = logging.getLogger(__name__)
_STAGE_COPY_CHUNK_BYTES = 8 * 1024 * 1024
_HTML_HEAD_PREFIXES = (b"<!doctype html", b"<html", b"<head", b"<body")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


def _copy_file_fast(src: Path, dst: Path) -> None:
    """Copy a file sequentially in large chunks to minimize FUSE read overhead, preserving metadata."""
    with src.open("rb") as src_fh, dst.open("wb") as dst_fh:
        shutil.copyfileobj(src_fh, dst_fh, length=_STAGE_COPY_CHUNK_BYTES)
    shutil.copystat(src, dst)


def collect_bundle_model_urls(drive_root: Path) -> dict[str, str]:
    """Collect public HTTPS model URLs recorded in Drive workflow bundles (env/workflow_bundles/*/env_lock.json)."""
    bundles_dir = drive_root / "env" / "workflow_bundles"
    if not bundles_dir.is_dir():
        return {}

    entries: list[tuple[str, dict[str, object]]] = []
    try:
        children = sorted(bundles_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return {}

    for child in children:
        if not child.is_dir() or child.name.startswith("."):
            continue
        lock_file = child / "env_lock.json"
        if not lock_file.is_file():
            continue
        try:
            data = json.loads(lock_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            entries.append((str(data.get("saved_at") or ""), data))

    entries.sort(key=lambda item: item[0])
    urls: dict[str, str] = {}
    for _, data in entries:
        models = data.get("models")
        if not isinstance(models, list):
            continue
        for item in models:
            if not isinstance(item, dict):
                continue
            rel_path = str(item.get("rel_path") or "").strip().replace("\\", "/")
            if not rel_path:
                directory = str(item.get("directory") or "").strip().strip("/")
                rel_name = str(item.get("rel_name") or item.get("name") or "").strip().lstrip("/")
                if directory and rel_name:
                    rel_path = f"{directory}/{rel_name}"
            raw_url = str(item.get("url") or "").strip()
            if rel_path and raw_url.lower().startswith("https://"):
                urls[rel_path] = raw_url
    return urls


def _resolve_verified_direct_url(raw_url: str, expected_size: int) -> str | None:
    """Resolve HTTPS redirects safely and confirm Content-Length matches the Drive model byte-for-byte."""
    if expected_size <= 65536:
        return None
    from .workflow_sync import validate_download_url

    try:
        current = validate_download_url(raw_url, resolve_dns=True)
    except ValueError:
        return None
    if urlsplit(current).scheme != "https":
        return None

    opener = urllib.request.build_opener(_NoRedirectHandler())
    headers = {"User-Agent": "colab-comfyui-stage/0.2"}
    for _ in range(6):
        req = urllib.request.Request(current, method="HEAD", headers=headers)
        try:
            with opener.open(req, timeout=10) as resp:
                if resp.status != 200:
                    return None
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype:
                    return None
                cl_raw = resp.headers.get("Content-Length")
                if not cl_raw or not cl_raw.strip().isdigit():
                    return None
                if int(cl_raw.strip()) != expected_size:
                    return None
                return current
        except urllib.error.HTTPError as exc:
            code = exc.code
            loc = exc.headers.get("Location")
            exc.close()
            if code in (301, 302, 303, 307, 308) and loc:
                try:
                    nxt = validate_download_url(urljoin(current, loc), resolve_dns=True)
                except ValueError:
                    return None
                if urlsplit(nxt).scheme != "https":
                    return None
                current = nxt
                continue
            return None
        except (urllib.error.URLError, TimeoutError, OSError):
            return None
    return None


def _download_model_fast_to_ssd(raw_url: str, tmp: Path, expected_size: int, st: os.stat_result) -> bool:
    """Best-effort high-speed direct HTTPS download to local SSD via aria2c, verified against Drive size."""
    aria2 = shutil.which("aria2c")
    if not aria2:
        return False

    resolved = _resolve_verified_direct_url(raw_url, expected_size)
    if not resolved:
        return False

    cmd = [
        aria2,
        "-x",
        "16",
        "-s",
        "16",
        "-k",
        "8M",
        "--file-allocation=none",
        "--disk-cache=64M",
        "--allow-overwrite=true",
        "--auto-file-renaming=false",
        "--console-log-level=error",
        "--summary-interval=0",
        "--download-result=hide",
        "--max-tries=2",
        "--retry-wait=2",
        "--connect-timeout=15",
        "--timeout=30",
        "-d",
        str(tmp.parent),
        "-i",
        "-",
    ]
    job_input = f"{resolved}\n  out={tmp.name}\n"
    aria2_ctl = tmp.parent / f"{tmp.name}.aria2"
    try:
        proc = subprocess.run(
            cmd,
            input=job_input,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if proc.returncode != 0 or aria2_ctl.exists() or not tmp.is_file():
            return False
        if tmp.stat().st_size != expected_size:
            return False
        with tmp.open("rb") as fh:
            head = fh.read(256).lstrip().lower()
        if head.startswith(_HTML_HEAD_PREFIXES):
            return False
        os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
        return True
    except OSError:
        return False
    finally:
        aria2_ctl.unlink(missing_ok=True)


@dataclass
class LinkReport:
    created_dirs: list[Path] = field(default_factory=list)
    linked_paths: dict[str, str] = field(default_factory=dict)
    extra_model_paths_file: Path | None = None
    staged_files: list[Path] = field(default_factory=list)
    skipped_stage_reasons: list[str] = field(default_factory=list)


def ensure_drive_layout(drive_root: Path, write_guides: bool = True) -> list[Path]:
    """Create the complete Google Drive storage hierarchy idempotently."""
    created: list[Path] = []
    if not drive_root.exists():
        drive_root.mkdir(parents=True, exist_ok=True)
        created.append(drive_root)

    for rel in DRIVE_SUBDIRS:
        target = drive_root / rel
        if not target.exists():
            target.mkdir(parents=True, exist_ok=True)
            created.append(target)

    if write_guides:
        for rel, content in FOLDER_GUIDE_TEXT.items():
            guide_path = (drive_root / rel / "README.txt") if rel else (drive_root / "README.txt")
            if not guide_path.exists():
                guide_path.write_text(content, encoding="utf-8")

    return created


def _safe_replace_with_symlink(link_path: Path, target_path: Path) -> None:
    """Replace a ComfyUI directory with a symlink pointing to persistent Google Drive storage."""
    target_path = target_path.resolve()
    target_path.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() and link_path.resolve() == target_path:
        return
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.is_relative_to(link_path.parent.resolve() / link_path.name):
        raise ValueError(f"持久化目录不能位于待替换目录中: {target_path}")

    # Never discard an existing tree, even if a Drive file has the same name.
    # Copy only missing files, retaining collisions separately on Drive.
    backup = None
    if link_path.exists() and not link_path.is_symlink():
        if not link_path.is_dir():
            raise FileExistsError(f"目标位置存在普通文件，已保留: {link_path}")
        conflict_dir = target_path / (".migration-" + uuid.uuid4().hex)
        for item in link_path.rglob("*"):
            if item.is_symlink() or not item.is_file() or item.name == ".gitkeep":
                continue
            if item.name.startswith("put_") and item.stat().st_size == 0:
                continue
            rel = item.relative_to(link_path)
            dest = target_path / rel
            if dest.exists() or dest.is_symlink():
                if dest.is_file() and item.stat().st_size == dest.stat().st_size:
                    if filecmp.cmp(item, dest, shallow=False):
                        continue
                dest = conflict_dir / rel
                logger.warning("云盘已有不同的同名文件，本地版本另存至 %s", dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Do not leave a truncated file at the final path if Drive disconnects.
            with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as handle:
                tmp = Path(handle.name)
            try:
                shutil.copyfile(item, tmp)
                if tmp.stat().st_size != item.stat().st_size:
                    raise OSError(f"迁移文件长度不一致: {item}")
                if dest.exists():
                    raise FileExistsError(dest)
                tmp.rename(dest)
            finally:
                tmp.unlink(missing_ok=True)

    if link_path.exists() or link_path.is_symlink():
        backup = link_path.with_name(f".{link_path.name}.before-drive-{uuid.uuid4().hex}")
        link_path.rename(backup)
    try:
        os.symlink(str(target_path), str(link_path), target_is_directory=True)
    except BaseException:
        if backup is not None:
            backup.rename(link_path)
        raise
    if backup is not None and backup.is_symlink():
        backup.unlink()
    elif backup is not None:
        logger.debug("原始本地目录已保留在 %s", backup)


def sync_dir_to_local(src_dir: Path, dst_dir: Path) -> None:
    """Mirror a Google Drive directory onto local SSD (for local_sync custom_nodes mode)."""
    src_dir.mkdir(parents=True, exist_ok=True)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        target = dst_dir / item.name
        if item.is_dir():
            shutil.copytree(
                item,
                target,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        else:
            shutil.copy2(item, target)


def render_extra_model_paths_yaml(
    drive_models_dir: Path,
    *,
    include_drive_models: bool,
    staged_models_dir: Path | None = None,
    extra_roots: list[str] | None = None,
) -> str:
    """Render ComfyUI extra_model_paths.yaml without duplicating Drive FUSE scans."""
    sections: list[str] = []

    if staged_models_dir is not None and staged_models_dir.exists():
        staged_lines = [
            "colab_ssd_staged:",
            f"    base_path: {json.dumps(staged_models_dir.as_posix(), ensure_ascii=False)}",
            "    is_default: true",
        ]
        for sub in MODEL_SUBDIRS:
            if sub in {"configs", "custom"}:
                continue
            staged_lines.append(f"    {sub}: {sub}/")
        sections.append("\n".join(staged_lines))

    if include_drive_models:
        drive_lines = [
            "google_drive_comfyui:",
            f"    base_path: {json.dumps(drive_models_dir.as_posix(), ensure_ascii=False)}",
            "    is_default: false",
            "    checkpoints: checkpoints/",
            "    diffusion_models: |",
            "        diffusion_models/",
            "        unet/",
            "    unet: |",
            "        unet/",
            "        diffusion_models/",
            "    loras: loras/",
            "    vae: vae/",
            "    clip: |",
            "        clip/",
            "        text_encoders/",
            "    text_encoders: |",
            "        text_encoders/",
            "        clip/",
            "    clip_vision: clip_vision/",
            "    controlnet: controlnet/",
            "    embeddings: embeddings/",
            "    upscale_models: upscale_models/",
            "    ipadapter: ipadapter/",
            "    style_models: style_models/",
            "    hypernetworks: hypernetworks/",
            "    configs: configs/",
        ]
        sections.append("\n".join(drive_lines))
    else:
        # Even in symlink mode, cross-map diffusion_models <-> unet and text_encoders <-> clip
        # so models dropped in either conventional folder are always visible.
        cross_lines = [
            "google_drive_crossmap:",
            f"    base_path: {json.dumps(drive_models_dir.as_posix(), ensure_ascii=False)}",
            "    diffusion_models: unet/",
            "    unet: diffusion_models/",
            "    text_encoders: clip/",
            "    clip: text_encoders/",
        ]
        sections.append("\n".join(cross_lines))

    for idx, raw_root in enumerate(extra_roots or [], start=1):
        clean = raw_root.strip()
        if not clean:
            continue
        sections.append(
            "\n".join(
                [
                    f"extra_drive_root_{idx}:",
                    f"    base_path: {json.dumps(clean, ensure_ascii=False)}",
                    "    checkpoints: checkpoints/",
                    "    diffusion_models: diffusion_models/",
                    "    loras: loras/",
                    "    vae: vae/",
                    "    controlnet: controlnet/",
                ]
            )
        )

    header = "# Auto-generated by colab-comfyui. Do not hand-edit inside ephemeral runtime.\n"
    return header + "\n\n".join(sections) + "\n"


def stage_hot_models_to_ssd(
    drive_models_dir: Path,
    staged_models_dir: Path,
    relative_entries: list[str],
    min_free_ssd_gb: float = 10.0,
    *,
    max_workers: int = 3,
    fast_source_urls: dict[str, str] | None = None,
) -> tuple[list[Path], list[str]]:
    """Copy selected large models from Google Drive to fast local SSD with free-space guard."""
    staged: list[Path] = []
    skipped: list[str] = []

    if not relative_entries:
        return staged, skipped

    staged_models_dir.mkdir(parents=True, exist_ok=True)
    min_free_bytes = int(max(0.0, min_free_ssd_gb) * (1024**3))

    source_root = drive_models_dir.resolve()
    cache = staged_models_dir.resolve()
    if cache.is_relative_to(source_root) or source_root.is_relative_to(cache):
        raise ValueError("SSD 缓存和云盘模型目录不能重叠")

    seen: set[Path] = set()
    planned_free: int | None = None
    # Preserve original discovery order when merging cached hits and parallel copy results.
    ordered_slots: list[Path | None] = []
    pending: list[tuple[int, Path, Path, Path, os.stat_result]] = []

    for rel in relative_entries:
        relative = Path(rel.strip().replace(chr(92), "/"))
        if not relative.parts or relative.anchor or ".." in relative.parts:
            skipped.append(f"{rel}: 需要 models 下的相对路径")
            continue
        src = source_root / relative
        if not src.resolve().is_relative_to(source_root) or not src.exists():
            skipped.append(f"{rel}: 云盘中不存在或超出模型目录")
            continue

        for fpath in src.rglob("*") if src.is_dir() else [src]:
            rel_file = fpath.relative_to(source_root)
            dst = cache / rel_file
            if (
                dst in seen
                or ".cache" in rel_file.parts
                or fpath.name.endswith((".part", ".incomplete", ".aria2"))
            ):
                continue
            seen.add(dst)
            try:
                if not fpath.is_file() or not fpath.resolve().is_relative_to(source_root):
                    continue
                if dst.resolve() != dst or dst.is_symlink():
                    skipped.append(f"{rel_file}: SSD 路径含链接，跳过")
                    continue
                st = fpath.stat()
                if dst.is_file():
                    old = dst.stat()
                    if (old.st_size, old.st_mtime_ns) == (st.st_size, st.st_mtime_ns):
                        if st.st_size > 65536 or dst.read_bytes() == fpath.read_bytes():
                            ordered_slots.append(dst)
                            continue
                if planned_free is None:
                    planned_free = shutil.disk_usage(cache).free
                if planned_free - st.st_size < min_free_bytes:
                    skipped.append(f"{rel_file}: 本地 SSD 剩余空间不足，需保留 {min_free_ssd_gb:.1f} GB")
                    continue
                planned_free -= st.st_size
                slot_idx = len(ordered_slots)
                ordered_slots.append(None)
                pending.append((slot_idx, rel_file, fpath, dst, st))
            except OSError as exc:
                skipped.append(f"{rel_file}: 暂存失败，改用云盘文件 ({exc})")

    if pending:
        workers = max(1, min(int(max_workers), len(pending)))
        total_bytes = sum(item[4].st_size for item in pending)
        t_all = time.monotonic()
        logger.info(
            "开始预热 %d 个模型到本地 SSD (共 %.2f GB, 并发=%d)...",
            len(pending),
            total_bytes / (1024**3),
            workers,
        )

        url_map = {k.strip().replace("\\", "/"): v for k, v in (fast_source_urls or {}).items() if v}

        def _copy_one(item: tuple[int, Path, Path, Path, os.stat_result]) -> tuple[int, Path | None, str | None, int]:
            slot_idx, rel_file, fpath, dst, st = item
            tmp: Path | None = None
            t0 = time.monotonic()
            rel_key = rel_file.as_posix()
            direct_url = url_map.get(rel_key)
            via_label = "DriveFS"
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=dst.parent, suffix=".part", delete=False) as handle:
                    tmp = Path(handle.name)
                used_direct = False
                if direct_url:
                    used_direct = _download_model_fast_to_ssd(direct_url, tmp, st.st_size, st)
                    if used_direct:
                        via_label = "高速直链"
                    else:
                        logger.info("模型 %s 直链校验/拉取未命中，回退 DriveFS 复制...", rel_key)
                if not used_direct:
                    _copy_file_fast(fpath, tmp)
                after = fpath.stat()
                if (after.st_size, after.st_mtime_ns) != (
                    st.st_size,
                    st.st_mtime_ns,
                ) or tmp.stat().st_size != st.st_size:
                    raise OSError("复制过程中源文件已变化或副本不完整")
                tmp.replace(dst)
                elapsed = max(0.05, time.monotonic() - t0)
                logger.info(
                    "模型预热完成 [%s]: %s (%.1f MB, %.1fs, %.1f MB/s)",
                    via_label,
                    rel_key,
                    st.st_size / (1024**2),
                    elapsed,
                    st.st_size / elapsed / (1024**2),
                )
                return slot_idx, dst, None, st.st_size
            except OSError as exc:
                return slot_idx, None, f"{rel_file}: 暂存失败，改用云盘文件 ({exc})", 0
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)

        if workers == 1:
            results = [_copy_one(item) for item in pending]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_copy_one, pending))

        copied_ok = 0
        copied_bytes = 0
        for slot_idx, dst, err, nbytes in results:
            if dst is not None:
                ordered_slots[slot_idx] = dst
                copied_ok += 1
                copied_bytes += nbytes
            elif err is not None:
                skipped.append(err)

        elapsed_all = max(0.05, time.monotonic() - t_all)
        logger.info(
            "模型 SSD 预热汇总: %d/%d 成功 (%.2f GB, 总耗时 %.1fs, 均速 %.1f MB/s)",
            copied_ok,
            len(pending),
            copied_bytes / (1024**3),
            elapsed_all,
            copied_bytes / elapsed_all / (1024**2),
        )

    staged = [p for p in ordered_slots if p is not None]
    return staged, skipped


def attach_staged_models_to_comfyui(
    config: FrameworkConfig,
    report: LinkReport,
    staged_files: list[Path],
    skipped: list[str],
) -> Path:
    """Expose staged SSD models at highest priority in ComfyUI's extra_model_paths.yaml."""
    drive_models = config.drive_root / "models"
    include_drive_in_yaml = config.storage.model_link_mode != "symlink"

    report.staged_files = list(staged_files)
    report.skipped_stage_reasons = list(skipped)
    for reason in skipped:
        logger.warning("模型预热跳过 %s", reason)

    staged_dir: Path | None = None
    if staged_files:
        # Expose only this run's successful selections. Never give stale cache files priority.
        view = Path(tempfile.mkdtemp(prefix="model-view-", dir=config.local_runtime_path))
        try:
            for cached in staged_files:
                link = view / cached.relative_to(config.staged_models_dir.resolve())
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(cached)
            staged_dir = view
        except OSError as exc:
            logger.warning("创建 SSD 模型链接失败，使用云盘模型: %s", exc)

    extra_yaml_path = config.comfyui_dir / "extra_model_paths.yaml"
    yaml_content = render_extra_model_paths_yaml(
        drive_models_dir=drive_models,
        include_drive_models=include_drive_in_yaml,
        staged_models_dir=staged_dir,
        extra_roots=config.storage.extra_drive_model_roots,
    )
    extra_yaml_path.write_text(yaml_content, encoding="utf-8")
    report.extra_model_paths_file = extra_yaml_path
    return extra_yaml_path


def bind_comfyui_to_drive(config: FrameworkConfig, *, run_stage_models: bool = True) -> LinkReport:
    """Link ComfyUI runtime directories to persistent Google Drive storage."""
    report = LinkReport()
    drive_root = config.drive_root
    comfy_dir = config.comfyui_dir

    report.created_dirs = ensure_drive_layout(drive_root, write_guides=True)

    if not comfy_dir.exists():
        raise FileNotFoundError(f"ComfyUI 目录不存在: {comfy_dir}")

    # Always symlink output, input, user so results & workflows persist immediately
    for persistent_name in ("output", "input", "user"):
        link_path = comfy_dir / persistent_name
        target_path = drive_root / persistent_name
        _safe_replace_with_symlink(link_path, target_path)
        report.linked_paths[str(link_path)] = str(target_path)

    # Custom nodes persistence strategy
    cn_drive = drive_root / "custom_nodes"
    cn_local = comfy_dir / "custom_nodes"
    if config.storage.custom_nodes_mode == "local_sync":
        if cn_local.is_symlink():
            cn_local.unlink()
        sync_dir_to_local(cn_drive, cn_local)
        report.linked_paths[str(cn_local)] = f"synced<-{cn_drive}"
    else:
        _safe_replace_with_symlink(cn_local, cn_drive)
        report.linked_paths[str(cn_local)] = str(cn_drive)

    # Models strategy: symlink each standard subdirectory OR pure extra_model_paths.yaml
    drive_models = drive_root / "models"
    local_models = comfy_dir / "models"
    local_models.mkdir(parents=True, exist_ok=True)

    include_drive_in_yaml = config.storage.model_link_mode != "symlink"
    if include_drive_in_yaml:
        for sub in MODEL_SUBDIRS:
            old = local_models / sub
            if old.is_symlink() and old.resolve() == (drive_models / sub).resolve():
                old.unlink()
    else:
        for sub in MODEL_SUBDIRS:
            link_path = local_models / sub
            target_path = drive_models / sub
            _safe_replace_with_symlink(link_path, target_path)
            report.linked_paths[str(link_path)] = str(target_path)

    # Optional SSD staging for selected huge models
    staged_files: list[Path] = []
    skipped: list[str] = []
    if run_stage_models and config.storage.stage_models:
        staged_files, skipped = stage_hot_models_to_ssd(
            drive_models_dir=drive_models,
            staged_models_dir=config.staged_models_dir,
            relative_entries=config.storage.stage_models,
            min_free_ssd_gb=config.storage.min_free_ssd_gb,
            fast_source_urls=collect_bundle_model_urls(drive_root),
        )

    attach_staged_models_to_comfyui(config, report, staged_files, skipped)
    logger.info("已绑定 Google Drive 目录: %s (模式=%s)", drive_root, config.storage.model_link_mode)
    return report
