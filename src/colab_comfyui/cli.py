from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from .config import find_project_root, load_config
from .drive_layout import ensure_drive_layout
from .env_manager import detect_gpu
from .local_bridge import discover_live_session, open_comfyui_interactive, sync_framework_to_gdrive
from .runner import ComfyUIRunner


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def _build_overrides_from_args(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if getattr(args, "drive_root", None):
        overrides["drive_root_name"] = args.drive_root
    if getattr(args, "drive_mount", None):
        overrides["drive_mount_point"] = args.drive_mount
    if getattr(args, "runtime_root", None):
        overrides["local_runtime_root"] = args.runtime_root

    comfy_ov: dict[str, Any] = {}
    if getattr(args, "vram_mode", None):
        comfy_ov["vram_mode"] = args.vram_mode
    if getattr(args, "port", None):
        comfy_ov["port"] = args.port
    if getattr(args, "update_comfyui", False):
        comfy_ov["update_on_start"] = True
    if getattr(args, "extra_args", None):
        comfy_ov["extra_args"] = list(args.extra_args)
    if comfy_ov:
        overrides["comfyui"] = comfy_ov

    tunnel_ov: dict[str, Any] = {}
    if getattr(args, "tunnel", None):
        tunnel_ov["provider"] = args.tunnel
    if getattr(args, "auth_password", None):
        tunnel_ov["auth_password"] = args.auth_password
    if tunnel_ov:
        overrides["tunnel"] = tunnel_ov

    env_ov: dict[str, Any] = {}
    if getattr(args, "env_mode", None):
        env_ov["mode"] = args.env_mode
    if getattr(args, "no_restore_snapshot", False):
        env_ov["restore_snapshot"] = False
    if getattr(args, "no_save_snapshot", False):
        env_ov["save_snapshot"] = False
    if env_ov:
        overrides["environment"] = env_ov

    return overrides


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="colab-comfyui",
        description="Google Colab ComfyUI 一键启动、云盘持久化与隧道穿透工具",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    parser.add_argument("--config", type=Path, default=None, help="主配置文件路径")
    parser.add_argument("--local-config", type=Path, default=None, help="本地覆盖配置路径")

    sub = parser.add_subparsers(dest="command", required=True)

    # init-drive
    p_init = sub.add_parser("init-drive", help="在挂载的 Google Drive 中初始化全部目录结构")
    p_init.add_argument("--drive-root", default=None)
    p_init.add_argument("--drive-mount", default=None)

    # prepare
    p_prep = sub.add_parser("prepare", help="仅执行准备阶段（目录链接、ComfyUI 克隆、环境恢复/安装）")
    p_prep.add_argument("--drive-root", default=None)
    p_prep.add_argument("--drive-mount", default=None)
    p_prep.add_argument("--runtime-root", default=None)
    p_prep.add_argument("--env-mode", choices=["colab_overlay", "isolated"], default=None)
    p_prep.add_argument("--update-comfyui", action="store_true")
    p_prep.add_argument("--no-restore-snapshot", action="store_true")
    p_prep.add_argument("--no-save-snapshot", action="store_true")

    # serve
    p_serve = sub.add_parser("serve", help="一键准备并启动 ComfyUI + 远程隧道")
    p_serve.add_argument("--drive-root", default=None)
    p_serve.add_argument("--drive-mount", default=None)
    p_serve.add_argument("--runtime-root", default=None)
    p_serve.add_argument("--tunnel", choices=["cloudflared", "ngrok", "none"], default=None)
    p_serve.add_argument("--vram-mode", choices=["auto", "highvram", "normalvram", "lowvram", "novram", "cpu"], default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--env-mode", choices=["colab_overlay", "isolated"], default=None)
    p_serve.add_argument("--auth-password", default=None)
    p_serve.add_argument("--update-comfyui", action="store_true")
    p_serve.add_argument("--no-restore-snapshot", action="store_true")
    p_serve.add_argument("--no-save-snapshot", action="store_true")
    p_serve.add_argument("--skip-prepare", action="store_true")
    p_serve.add_argument("--extra-arg", dest="extra_args", action="append", default=None)

    # save-env
    p_save = sub.add_parser("save-env", help="手动将当前虚拟环境打包保存到 Google Drive 快照区")
    p_save.add_argument("--drive-root", default=None)
    p_save.add_argument("--drive-mount", default=None)
    p_save.add_argument("--runtime-root", default=None)
    p_save.add_argument("--env-mode", choices=["colab_overlay", "isolated"], default=None)

    # status
    sub.add_parser("status", help="查看本机/远程状态与 GPU 信息")

    # open (local Windows bridge)
    p_open = sub.add_parser("open", help="在本机浏览器中一键打开远程 ComfyUI（离线时自动打开 Colab Notebook）")
    p_open.add_argument("--url", default="", help="手动指定隧道 URL")
    p_open.add_argument("--watch", action="store_true", help="离线时持续监听直到远程启动并自动打开浏览器")
    p_open.add_argument("--no-browser", action="store_true", help="仅检测不自动打开浏览器")

    # sync (local -> Google Drive)
    sub.add_parser("sync", help="将本机框架与 Notebook 同步到 Google Drive，并补齐目录结构")

    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    project_root = find_project_root()

    if args.command == "open":
        return open_comfyui_interactive(
            project_root,
            manual_url=args.url,
            watch=args.watch,
            open_browser=not args.no_browser,
        )

    if args.command == "sync":
        manifest = sync_framework_to_gdrive(project_root)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    if args.command == "status":
        gpu = detect_gpu()
        session, probe = discover_live_session(project_root)
        payload = {
            "project_root": str(project_root),
            "local_gpu": gpu.__dict__,
            "remote_session": session,
            "remote_online": bool(probe and probe.online),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    cfg = load_config(args.config, args.local_config, overrides=_build_overrides_from_args(args))

    if args.command == "init-drive":
        created = ensure_drive_layout(cfg.drive_root, write_guides=True)
        print(f"Google Drive 目录就绪: {cfg.drive_root} (本次新建 {len(created)} 个目录)")
        return 0

    runner = ComfyUIRunner(cfg)
    if args.command == "prepare":
        runner.prepare()
        return 0

    if args.command == "save-env":
        dest = runner.save_environment_snapshot()
        print(f"环境快照已保存: {dest}")
        return 0

    if args.command == "serve":
        runner.serve(skip_prepare=args.skip_prepare)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
