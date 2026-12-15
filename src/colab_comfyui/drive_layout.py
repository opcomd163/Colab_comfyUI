from __future__ import annotations

import filecmp
import json
import logging
import tempfile
import uuid
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .config import DRIVE_SUBDIRS, FOLDER_GUIDE_TEXT, MODEL_SUBDIRS, FrameworkConfig

logger = logging.getLogger(__name__)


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
            tmp = None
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
                            staged.append(dst)
                            continue
                usage = shutil.disk_usage(cache)
                if usage.free - st.st_size < min_free_bytes:
                    skipped.append(f"{rel_file}: 本地 SSD 剩余空间不足，需保留 {min_free_ssd_gb:.1f} GB")
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=dst.parent, suffix=".part", delete=False) as handle:
                    tmp = Path(handle.name)
                shutil.copy2(fpath, tmp)
                after = fpath.stat()
                if (after.st_size, after.st_mtime_ns) != (
                    st.st_size,
                    st.st_mtime_ns,
                ) or tmp.stat().st_size != st.st_size:
                    raise OSError("复制过程中源文件已变化或副本不完整")
                tmp.replace(dst)
                staged.append(dst)
            except OSError as exc:
                skipped.append(f"{rel_file}: 暂存失败，改用云盘文件 ({exc})")
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)

    return staged, skipped


def bind_comfyui_to_drive(config: FrameworkConfig) -> LinkReport:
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
    staged_dir: Path | None = None
    if config.storage.stage_models:
        staged_files, skipped = stage_hot_models_to_ssd(
            drive_models_dir=drive_models,
            staged_models_dir=config.staged_models_dir,
            relative_entries=config.storage.stage_models,
            min_free_ssd_gb=config.storage.min_free_ssd_gb,
        )
        report.staged_files = staged_files
        report.skipped_stage_reasons = skipped
        for reason in skipped:
            logger.warning("模型预热跳过 %s", reason)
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

    extra_yaml_path = comfy_dir / "extra_model_paths.yaml"
    yaml_content = render_extra_model_paths_yaml(
        drive_models_dir=drive_models,
        include_drive_models=include_drive_in_yaml,
        staged_models_dir=staged_dir,
        extra_roots=config.storage.extra_drive_model_roots,
    )
    extra_yaml_path.write_text(yaml_content, encoding="utf-8")
    report.extra_model_paths_file = extra_yaml_path
    logger.info("已绑定 Google Drive 目录: %s (模式=%s)", drive_root, config.storage.model_link_mode)
    return report
