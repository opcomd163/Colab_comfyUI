from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import subprocess
import time
import uuid
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import FrameworkConfig
from .drive_layout import (
    LinkReport,
    attach_staged_models_to_comfyui,
    bind_comfyui_to_drive,
    collect_bundle_model_urls,
    ensure_drive_layout,
    stage_hot_models_to_ssd,
    sync_dir_to_local,
)
from .env_manager import (
    GPUInfo,
    SnapshotManager,
    choose_vram_args,
    compute_env_abi_tag,
    compute_venv_packages_fingerprint,
    detect_gpu,
    ensure_comfyui_repo,
    ensure_custom_nodes,
    ensure_system_tools,
    prepare_environment,
    save_venv_snapshot,
    venv_python_path,
    write_json_atomic,
)
from .tunnel import TunnelManager
from .workflow_service import install_comfyui_assistant_extension

logger = logging.getLogger(__name__)


def utc_iso_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def check_comfyui_health(url: str, timeout_sec: float = 3.0) -> dict[str, Any] | None:
    """Poll ComfyUI /system_stats to verify the server is ready."""
    endpoint = f"{url.rstrip('/')}/system_stats"
    req = urllib.request.Request(endpoint, headers={"User-Agent": "colab-comfyui/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return data if isinstance(data, dict) and isinstance(data.get("devices"), list) else None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    return None


def check_comfyui_queue_idle(url: str, timeout_sec: float = 2.0) -> bool:
    """Return True if ComfyUI reports no running queue items (or on best-effort check)."""
    endpoint = f"{url.rstrip('/')}/queue"
    req = urllib.request.Request(endpoint, headers={"User-Agent": "colab-comfyui/0.2"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status == 200:
                data = json.loads(resp.read(256 * 1024).decode("utf-8"))
                if isinstance(data, dict):
                    return not bool(data.get("queue_running"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False
    return True


def _write_sanitized_runtime_config(config: FrameworkConfig, path: Path) -> Path:
    """Write active non-secret config so the ComfyUI assistant extension reads exact runtime paths."""
    data = config.to_dict()
    tunnel = dict(data.get("tunnel") or {})
    for secret_key in ("auth_password", "cloudflared_token", "ngrok_authtoken"):
        tunnel[secret_key] = ""
    data["tunnel"] = tunnel
    return write_json_atomic(path, data)


def wait_for_comfyui(
    host: str,
    port: int,
    proc: subprocess.Popen[bytes] | None = None,
    timeout_sec: int = 180,
    log_path: Path | None = None,
    cancelled=None,
) -> dict[str, Any]:
    """Block until local ComfyUI responds on /system_stats or fails."""
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    base_url = f"http://{probe_host}:{port}"
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if cancelled and cancelled():
            raise KeyboardInterrupt
        if proc is not None and proc.poll() is not None:
            tail = ""
            if log_path and log_path.exists():
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"ComfyUI 进程提前退出 (code={proc.returncode}):\n{tail}")
        stats = check_comfyui_health(base_url, timeout_sec=2.5)
        if stats is not None:
            return stats
        time.sleep(1.5)
    raise TimeoutError(f"等待 ComfyUI ({base_url}) 就绪超时 ({timeout_sec}s)")


def write_session_state(
    drive_root: Path,
    *,
    status: str,
    public_url: str,
    provider: str,
    port: int,
    gpu: GPUInfo,
    auth_enabled: bool,
    started_at: str,
) -> Path:
    """Persist runtime/session.json onto Google Drive for local browser auto-connect."""
    runtime_dir = drive_root / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    session_file = runtime_dir / "session.json"
    payload = {
        "status": status,
        "url": public_url,
        "tunnel": provider,
        "port": port,
        "gpu": gpu.name,
        "vram_gb": gpu.total_vram_gb,
        "auth_enabled": auth_enabled,
        "started_at": started_at,
        "heartbeat_at": utc_iso_now(),
    }
    tmp = runtime_dir / f".session-{uuid.uuid4().hex}.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(session_file)
    return session_file


def _render_banner(public_url: str, gpu: GPUInfo, auth_enabled: bool, auth_user: str, drive_root: Path) -> None:
    line = "=" * 72
    print(f"\n{line}")
    print("  ComfyUI 远程创作工作台已就绪 (Colab -> 本机浏览器)")
    print(line)
    print(f"  公网访问地址 : {public_url}")
    print(f"  当前 GPU     : {gpu.name} ({gpu.total_vram_gb:.1f} GB VRAM)")
    print(f"  云盘持久化   : {drive_root}")
    if auth_enabled:
        print(f"  访问密码保护 : 已启用 (用户名: {auth_user})")
    else:
        print("  访问密码保护 : 未启用 (直接点击链接即可进入)")
    print("  本机直连方式 : 双击 D:\\Colab-comfyUI\\一键启动_ComfyUI.bat 或直接打开上方链接")
    print(f"{line}\n", flush=True)

    # Render a clickable card when running inside Google Colab / IPython
    try:
        from IPython.display import HTML, display

        if public_url.startswith("http"):
            auth_badge = (
                f"<span style='background:#b45309;color:#fff;padding:2px 8px;border-radius:4px;font-size:12px;'>Basic Auth ({auth_user})</span>"
                if auth_enabled
                else "<span style='background:#047857;color:#fff;padding:2px 8px;border-radius:4px;font-size:12px;'>直连免密</span>"
            )
            html = (
                "<div style='border:1px solid #334155;border-radius:12px;padding:16px 20px;"
                "background:linear-gradient(135deg,#0f172a,#1e293b);color:#f8fafc;font-family:system-ui,sans-serif;'>"
                "<div style='display:flex;align-items:center;gap:10px;margin-bottom:10px;'>"
                "<strong style='font-size:18px;'>ComfyUI 已启动</strong>"
                f"{auth_badge}"
                f"<span style='color:#94a3b8;font-size:13px;'>GPU: {gpu.name} ({gpu.total_vram_gb:.1f} GB)</span>"
                "</div>"
                f"<div style='margin:10px 0;'><a href='{public_url}' target='_blank' "
                "style='display:inline-block;background:#2563eb;color:#fff;text-decoration:none;"
                "padding:10px 18px;border-radius:8px;font-weight:600;'>在本机浏览器打开 ComfyUI →</a>"
                f"<code style='margin-left:12px;color:#93c5fd;font-size:13px;'>{public_url}</code></div>"
                "<div style='color:#cbd5e1;font-size:12px;'>"
                "会话地址已写入 Google Drive <code>runtime/session.json</code>，双击本机 <code>一键启动_ComfyUI.bat</code> 也可自动打开。"
                "</div></div>"
            )
            display(HTML(html))
    except Exception:
        pass


def build_comfyui_command(venv_py: Path, config: FrameworkConfig, gpu: GPUInfo) -> list[str]:
    cmd = [
        str(venv_py),
        str(config.comfyui_dir / "main.py"),
        "--listen",
        config.comfyui.host,
        "--port",
        str(config.comfyui.port),
    ]
    cmd.extend(choose_vram_args(config.comfyui.vram_mode, gpu))
    if config.comfyui.preview_method and config.comfyui.preview_method != "none":
        cmd.extend(["--preview-method", config.comfyui.preview_method])
    for arg in config.comfyui.extra_args:
        if arg and arg.strip():
            cmd.append(arg.strip())
    return cmd


class ComfyUIRunner:
    """End-to-end orchestrator for one-click Colab ComfyUI launch."""

    def __init__(self, config: FrameworkConfig) -> None:
        self.config = config
        self.gpu: GPUInfo = detect_gpu()
        self.venv_py: Path | None = None
        self.link_report: LinkReport | None = None

    def prepare(self) -> tuple[Path, LinkReport]:
        """Step 1-4: check GPU, ensure Drive layout, clone ComfyUI, bind Drive, prepare venv."""
        t0 = time.monotonic()
        logger.info(
            "GPU 检测: %s (总显存 %.1f GB, 可用 %.1f GB)",
            self.gpu.name,
            self.gpu.total_vram_gb,
            self.gpu.free_vram_gb,
        )

        ensure_drive_layout(self.config.drive_root, write_guides=True)

        stage_pool: ThreadPoolExecutor | None = None
        stage_future = None
        if self.config.storage.stage_models:
            fast_urls = collect_bundle_model_urls(self.config.drive_root)
            if os.name != "nt" and (not shutil.which("zstd") or (fast_urls and not shutil.which("aria2c"))):
                ensure_system_tools()
            stage_pool = ThreadPoolExecutor(max_workers=1)
            stage_future = stage_pool.submit(
                stage_hot_models_to_ssd,
                drive_models_dir=self.config.drive_root / "models",
                staged_models_dir=self.config.staged_models_dir,
                relative_entries=self.config.storage.stage_models,
                min_free_ssd_gb=self.config.storage.min_free_ssd_gb,
                fast_source_urls=fast_urls,
            )

        try:
            ensure_comfyui_repo(self.config)
            self.link_report = bind_comfyui_to_drive(
                self.config,
                run_stage_models=(stage_future is None),
            )
            ensure_custom_nodes(self.config)
            install_comfyui_assistant_extension(self.config)
            self.venv_py, _ = prepare_environment(self.config)
            if stage_future is not None:
                staged_files, skipped = stage_future.result()
                attach_staged_models_to_comfyui(self.config, self.link_report, staged_files, skipped)
        finally:
            if stage_pool is not None:
                stage_pool.shutdown(wait=True)

        logger.info("准备阶段完成，总耗时 %.1fs", time.monotonic() - t0)
        return self.venv_py, self.link_report

    def save_environment_snapshot(self, *, force: bool = True, reason: str = "manual") -> Path:
        mgr = SnapshotManager(self.config)
        mgr.save_if_changed(force=force, reason=reason)
        archive = mgr.snapshot_dir / (mgr.get_status().get("snapshot_file") or f"{mgr.abi_tag}.tar.zst")
        if archive.is_file():
            return archive
        return save_venv_snapshot(self.config.venv_dir, mgr.snapshot_dir, mgr.abi_tag)

    def serve(self, *, skip_prepare: bool = False) -> None:
        """Prepare (unless skipped), launch ComfyUI, optional auth proxy, and remote tunnel."""
        if skip_prepare:
            self.venv_py = self.venv_py or venv_python_path(self.config.venv_dir)
            for path in (self.venv_py, self.config.comfyui_dir / "main.py"):
                if not path.is_file():
                    raise FileNotFoundError(f"--skip-prepare 缺少 {path}，请先运行 prepare")
        else:
            self.prepare()
        assert self.venv_py is not None

        logs_dir = self.config.drive_root / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        comfy_log_path = logs_dir / "comfyui.log"
        tunnel_log_path = logs_dir / f"tunnel_{self.config.tunnel.provider}.log"
        proxy_log_path = logs_dir / "auth_proxy.log"

        install_comfyui_assistant_extension(self.config)

        src_root = str(Path(__file__).resolve().parent.parent)
        runtime_cfg_path = self.config.local_runtime_path / ".active_runtime_config.json"
        restart_flag_path = self.config.local_runtime_path / ".restart_comfyui"
        restart_flag_path.unlink(missing_ok=True)
        _write_sanitized_runtime_config(self.config, runtime_cfg_path)

        snapshot_mgr = SnapshotManager(self.config)
        comfy_cmd = build_comfyui_command(self.venv_py, self.config, self.gpu)
        logger.info("启动 ComfyUI: %s", " ".join(comfy_cmd))

        comfy_env = os.environ.copy()
        comfy_env["PYTHONUNBUFFERED"] = "1"
        comfy_env["PYTHONPATH"] = (
            src_root + os.pathsep + comfy_env["PYTHONPATH"] if comfy_env.get("PYTHONPATH") else src_root
        )
        comfy_env["COLAB_COMFYUI_SRC"] = src_root
        comfy_env["COLAB_COMFYUI_RUNTIME_CONFIG"] = str(runtime_cfg_path)
        comfy_env["COLAB_COMFYUI_RESTART_FLAG"] = str(restart_flag_path)
        for key in (
            "COMFY_AUTH_PASSWORD",
            "CLOUDFLARED_TOKEN",
            "NGROK_AUTHTOKEN",
            "HF_TOKEN",
            "CIVITAI_API_KEY",
        ):
            comfy_env.pop(key, None)

        def _spawn_comfyui(append_log: bool = False) -> tuple[subprocess.Popen[bytes], Any]:
            fh = comfy_log_path.open("ab" if append_log else "wb")
            try:
                proc = subprocess.Popen(
                    comfy_cmd,
                    cwd=str(self.config.comfyui_dir),
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    env=comfy_env,
                )
            except BaseException:
                fh.close()
                raise
            return proc, fh

        comfy_proc, comfy_log_fh = _spawn_comfyui(append_log=False)

        auth_proc: subprocess.Popen[bytes] | None = None
        auth_log_fh = None
        tunnel: TunnelManager | None = None
        started_at = utc_iso_now()
        auth_enabled = bool(self.config.tunnel.auth_password.strip())
        stop_requested = False

        def _handle_signal(_signum: int, _frame: Any) -> None:
            nonlocal stop_requested
            stop_requested = True

        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        try:
            signal.signal(signal.SIGINT, _handle_signal)
            signal.signal(signal.SIGTERM, _handle_signal)
        except ValueError:
            pass

        try:
            logger.info("等待 ComfyUI (127.0.0.1:%d) 启动就绪...", self.config.comfyui.port)
            wait_for_comfyui(
                self.config.comfyui.host,
                self.config.comfyui.port,
                proc=comfy_proc,
                timeout_sec=240,
                log_path=comfy_log_path,
                cancelled=lambda: stop_requested,
            )

            tunnel_target_port = self.config.comfyui.port
            if auth_enabled:
                tunnel_target_port = self.config.tunnel.auth_proxy_port
                auth_log_fh = proxy_log_path.open("wb")
                proxy_env = comfy_env.copy()
                proxy_env["COMFY_AUTH_PASSWORD"] = self.config.tunnel.auth_password
                src_root = str(Path(__file__).resolve().parent.parent)
                proxy_env["PYTHONPATH"] = (
                    src_root + os.pathsep + proxy_env["PYTHONPATH"] if proxy_env.get("PYTHONPATH") else src_root
                )
                auth_cmd = [
                    str(self.venv_py),
                    "-m",
                    "colab_comfyui.auth_proxy",
                    "--listen-host",
                    "127.0.0.1",
                    "--listen-port",
                    str(tunnel_target_port),
                    "--target-url",
                    f"http://127.0.0.1:{self.config.comfyui.port}",
                    "--username",
                    self.config.tunnel.auth_username,
                ]
                logger.info(
                    "启动 Basic Auth 反向代理 (127.0.0.1:%d -> :%d)...",
                    tunnel_target_port,
                    self.config.comfyui.port,
                )
                auth_proc = subprocess.Popen(
                    auth_cmd, stdout=auth_log_fh, stderr=subprocess.STDOUT, env=proxy_env
                )
                deadline = time.monotonic() + 20
                while auth_proc.poll() is None and time.monotonic() < deadline:
                    if stop_requested:
                        return
                    try:
                        with urllib.request.urlopen(
                            f"http://127.0.0.1:{tunnel_target_port}/system_stats", timeout=1
                        ):
                            raise RuntimeError("密码代理端口未要求认证，已停止启动")
                    except urllib.error.HTTPError as exc:
                        exc.close()
                        if exc.code == 401:
                            break
                    except OSError:
                        pass
                    time.sleep(0.2)
                else:
                    err = proxy_log_path.read_text(encoding="utf-8", errors="replace")
                    raise RuntimeError(f"Basic Auth 代理启动失败:\n{err}")

            tunnel = TunnelManager(
                provider=self.config.tunnel.provider,  # type: ignore[arg-type]
                local_port=tunnel_target_port,
                log_path=tunnel_log_path,
                bin_dir=self.config.bin_dir,
                drive_cache_dir=self.config.drive_root / "env" / "wheels",
                cloudflared_protocol=self.config.tunnel.cloudflared_protocol,
                cloudflared_token=self.config.tunnel.cloudflared_token,
                cloudflared_domain=self.config.tunnel.cloudflared_domain,
                ngrok_authtoken=self.config.tunnel.ngrok_authtoken,
                ngrok_domain=self.config.tunnel.ngrok_domain,
                venv_python=self.venv_py,
            )

            public_url = tunnel.start(wait_timeout_sec=self.config.tunnel.startup_timeout_sec)
            write_session_state(
                self.config.drive_root,
                status="running",
                public_url=public_url,
                provider=self.config.tunnel.provider,
                port=self.config.comfyui.port,
                gpu=self.gpu,
                auth_enabled=auth_enabled,
                started_at=started_at,
            )
            _render_banner(
                public_url,
                self.gpu,
                auth_enabled,
                self.config.tunnel.auth_username,
                self.config.drive_root,
            )

            last_heartbeat = time.monotonic()
            heartbeat_interval = max(30, int(self.config.tunnel.heartbeat_interval_sec))
            last_env_check = time.monotonic()
            observed_pkg_fp = compute_venv_packages_fingerprint(self.config.venv_dir)
            pkg_changed_since: float | None = None
            debounce_sec = max(10, int(self.config.environment.auto_save_debounce_sec))
            probe_host = "127.0.0.1" if self.config.comfyui.host in ("0.0.0.0", "", "::") else self.config.comfyui.host
            local_comfy_url = f"http://{probe_host}:{self.config.comfyui.port}"

            while not stop_requested:
                # Handle graceful ComfyUI restart requested by the Workflow Sync GUI (keeps tunnel alive!)
                if restart_flag_path.is_file():
                    restart_flag_path.unlink(missing_ok=True)
                    logger.info("收到工作流助手重启 ComfyUI 请求（隧道地址将保持不变）...")
                    if comfy_proc.poll() is None:
                        try:
                            comfy_proc.terminate()
                            comfy_proc.wait(timeout=12)
                        except (OSError, subprocess.TimeoutExpired):
                            comfy_proc.kill()
                            comfy_proc.wait(timeout=5)
                    try:
                        comfy_log_fh.close()
                    except OSError:
                        pass
                    if self.config.storage.custom_nodes_mode == "local_sync":
                        sync_dir_to_local(self.config.drive_root / "custom_nodes", self.config.comfyui_dir / "custom_nodes")
                    install_comfyui_assistant_extension(self.config)
                    comfy_proc, comfy_log_fh = _spawn_comfyui(append_log=True)
                    wait_for_comfyui(
                        self.config.comfyui.host,
                        self.config.comfyui.port,
                        proc=comfy_proc,
                        timeout_sec=240,
                        log_path=comfy_log_path,
                        cancelled=lambda: stop_requested,
                    )
                    logger.info("ComfyUI 重启完成，访问地址仍为: %s", public_url)
                    continue

                if comfy_proc.poll() is not None:
                    tail = comfy_log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                    raise RuntimeError(f"ComfyUI 意外退出 (code={comfy_proc.returncode}):\n{tail}")

                if auth_proc is not None and auth_proc.poll() is not None:
                    raise RuntimeError("Basic Auth 代理意外退出，请检查 logs/auth_proxy.log")

                if not tunnel.is_alive():
                    if self.config.tunnel.auto_restart_tunnel:
                        logger.warning("检测到隧道断开，正在自动重启...")
                        public_url = tunnel.start(wait_timeout_sec=self.config.tunnel.startup_timeout_sec)
                        write_session_state(
                            self.config.drive_root,
                            status="running",
                            public_url=public_url,
                            provider=self.config.tunnel.provider,
                            port=self.config.comfyui.port,
                            gpu=self.gpu,
                            auth_enabled=auth_enabled,
                            started_at=started_at,
                        )
                        _render_banner(
                            public_url,
                            self.gpu,
                            auth_enabled,
                            self.config.tunnel.auth_username,
                            self.config.drive_root,
                        )
                    else:
                        raise RuntimeError("远程隧道进程已断开")

                if time.monotonic() - last_heartbeat >= heartbeat_interval:
                    write_session_state(
                        self.config.drive_root,
                        status="running",
                        public_url=public_url,
                        provider=self.config.tunnel.provider,
                        port=self.config.comfyui.port,
                        gpu=self.gpu,
                        auth_enabled=auth_enabled,
                        started_at=started_at,
                    )
                    last_heartbeat = time.monotonic()

                if (
                    self.config.environment.save_snapshot
                    and self.config.environment.auto_save_on_change
                    and time.monotonic() - last_env_check >= 10.0
                ):
                    now_m = time.monotonic()
                    last_env_check = now_m
                    current_pkg_fp = compute_venv_packages_fingerprint(self.config.venv_dir)
                    if current_pkg_fp != observed_pkg_fp:
                        observed_pkg_fp = current_pkg_fp
                        pkg_changed_since = now_m
                    if pkg_changed_since is not None and not snapshot_mgr.is_saving_async():
                        dirty, _ = snapshot_mgr.is_dirty()
                        if not dirty:
                            pkg_changed_since = None
                        elif (now_m - pkg_changed_since) >= debounce_sec and (
                            check_comfyui_queue_idle(local_comfy_url) or (now_m - pkg_changed_since) >= 300
                        ):
                            logger.info("检测到虚拟环境包发生变更且已稳定，触发后台自动保存云盘快照...")
                            snapshot_mgr.save_if_changed_async(force=False, reason="runtime_change")
                            pkg_changed_since = None

                time.sleep(2.0)

        except KeyboardInterrupt:
            logger.info("收到停止信号，正在安全关闭 ComfyUI 与隧道...")
        finally:
            try:
                write_session_state(
                    self.config.drive_root,
                    status="stopped",
                    public_url=tunnel.public_url if (tunnel and tunnel.public_url) else "",
                    provider=self.config.tunnel.provider,
                    port=self.config.comfyui.port,
                    gpu=self.gpu,
                    auth_enabled=auth_enabled,
                    started_at=started_at,
                )
            except OSError:
                pass

            if tunnel is not None:
                tunnel.stop()
            for proc in (auth_proc, comfy_proc):
                if proc is not None and proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=8)
                    except (OSError, subprocess.TimeoutExpired):
                        try:
                            proc.kill()
                            proc.wait(timeout=5)
                        except (OSError, subprocess.TimeoutExpired):
                            pass
            for fh in (auth_log_fh, comfy_log_fh):
                if fh is not None:
                    try:
                        fh.close()
                    except OSError:
                        pass

            # Restore default signal handlers so a second Stop click can abort a slow Drive snapshot.
            try:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
            except ValueError:
                pass

            # Wait for any in-flight snapshot save and persist dirty changes on graceful exit.
            try:
                snapshot_mgr.wait_for_pending(timeout=300)
                if (
                    self.config.environment.save_snapshot
                    and self.config.environment.auto_save_on_exit
                    and venv_python_path(self.config.venv_dir).is_file()
                ):
                    dirty, reason = snapshot_mgr.is_dirty()
                    if dirty:
                        logger.info("退出前检测到未保存的环境变更 (%s)，正在补存云盘快照（请勿立即断开运行时）...", reason)
                        snapshot_mgr.save_if_changed(force=False, reason="exit")
            except (KeyboardInterrupt, Exception) as exc:
                logger.warning("退出前补存环境快照已中止或失败: %s", exc)
            finally:
                restart_flag_path.unlink(missing_ok=True)
                runtime_cfg_path.unlink(missing_ok=True)
