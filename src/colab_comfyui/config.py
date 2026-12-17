from __future__ import annotations

import copy
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Standard ComfyUI model categories persisted on Google Drive.
MODEL_SUBDIRS: tuple[str, ...] = (
    "checkpoints",
    "diffusion_models",
    "unet",
    "loras",
    "vae",
    "clip",
    "text_encoders",
    "clip_vision",
    "controlnet",
    "embeddings",
    "upscale_models",
    "ipadapter",
    "style_models",
    "hypernetworks",
    "configs",
    "custom",
)

# Complete Google Drive directory layout under MyDrive/<drive_root_name>/
DRIVE_SUBDIRS: tuple[str, ...] = (
    "framework",
    "notebooks",
    "env",
    "env/wheels",
    "env/uv_cache",
    "env/venv_snapshots",
    "env/custom_nodes_reqs",
    "env/workflow_bundles",
    "env/registry_cache",
    "models",
    *(f"models/{sub}" for sub in MODEL_SUBDIRS),
    "custom_nodes",
    "user",
    "user/default",
    "user/default/workflows",
    "input",
    "output",
    "runtime",
    "logs",
)

FOLDER_GUIDE_TEXT: dict[str, str] = {
    "": (
        "# Colab_ComfyUI Google Drive 存储根目录\n\n"
        "- `framework/`: 从本机 D:\\Colab-comfyUI 同步的启动框架与配置\n"
        "- `notebooks/`: Colab 一键启动 Notebook 与模型下载 Notebook\n"
        "- `env/`: 持久化环境缓存（wheels、uv 缓存、venv 快照，二次启动极速恢复）\n"
        "- `models/`: 全部大模型、LoRA、VAE、ControlNet、CLIP 等资产\n"
        "- `custom_nodes/`: 持久化自定义节点（含 ComfyUI-Manager）\n"
        "- `user/default/workflows/`: 自动持久化保存的工作流 JSON\n"
        "- `input/`: 参考图、遮罩、视频等输入素材\n"
        "- `output/`: ComfyUI 生成的图像/视频输出目录\n"
        "- `runtime/`: 当前在线会话信息（session.json，供本机一键直连浏览器）\n"
        "- `logs/`: ComfyUI 与隧道运行日志\n"
    ),
    "models": (
        "# ComfyUI 模型存放指南\n\n"
        "- `checkpoints/`: SD1.5 / SDXL / Pony / Illustrious 等完整大模型 (.safetensors / .ckpt)\n"
        "- `diffusion_models/` 或 `unet/`: Flux / Wan / SD3.5 / Hunyuan / Qwen-Image 等独立主干权重\n"
        "- `loras/`: LoRA / LyCORIS / DoRA 风格与角色微调权重\n"
        "- `vae/`: VAE 模型（如 ae.safetensors / sdxl_vae.safetensors）\n"
        "- `text_encoders/` 与 `clip/`: T5-XXL / CLIP-L / CLIP-G / Qwen 文本编码器\n"
        "- `clip_vision/`: IP-Adapter / 图生视频视觉编码器\n"
        "- `controlnet/`: ControlNet / Union / Depth / Canny 控制模型\n"
        "- `embeddings/`: Textual Inversion / 负向词嵌入\n"
        "- `upscale_models/`: RealESRGAN / 4x-UltraSharp / SUPIR 等高清放大模型\n"
        "- `ipadapter/`: IP-Adapter 权重\n"
        "- `style_models/`: Flux Redux / Style 模型\n"
        "- `configs/`: 模型 YAML 配置\n"
        "- `custom/`: 其他插件专用模型（如 insightface、sam2、pulid 等）\n"
    ),
    "env": (
        "# 持久化运行环境目录\n\n"
        "- `venv_snapshots/`: 按 Python 与 PyTorch 版本打包的虚拟环境增量快照 (.tar.zst / .tar.gz)\n"
        "- `wheels/`: 缓存的 wheel 安装包与 cloudflared 二进制文件\n"
        "- `uv_cache/`: uv 包管理器下载缓存\n"
        "- `custom_nodes_reqs/`: 自定义节点依赖哈希记录，用于跳过重复安装\n"
        "- `workflow_bundles/`: 按工作流归档的工作流 JSON、节点/模型清单与 `requirements.lock.txt`\n"
        "- `registry_cache/`: 缓存的 ComfyUI-Manager 节点与模型索引，用于自动解析下载地址\n"
    ),
}

DEFAULT_CONFIG: dict[str, Any] = {
    "drive_root_name": "Colab_ComfyUI",
    "drive_mount_point": "/content/drive",
    "local_runtime_root": "/content/comfyui_runtime",
    "comfyui": {
        "repo_url": "https://github.com/comfyanonymous/ComfyUI.git",
        "branch": "master",
        "host": "127.0.0.1",
        "port": 8188,
        "vram_mode": "auto",
        "preview_method": "auto",
        "extra_args": [],
        "update_on_start": False,
        "install_manager": True,
        "manager_repo_url": "https://github.com/Comfy-Org/ComfyUI-Manager.git",
        "enable_workflow_assistant": True,
    },
    "storage": {
        "model_link_mode": "symlink",
        "custom_nodes_mode": "symlink",
        "min_free_ssd_gb": 10.0,
        "stage_models": [],
        "extra_drive_model_roots": [],
    },
    "environment": {
        "mode": "colab_overlay",
        "restore_snapshot": True,
        "save_snapshot": True,
        "auto_save_on_change": True,
        "auto_save_on_exit": True,
        "auto_save_debounce_sec": 45,
        "use_drive_wheel_cache": True,
        "install_custom_node_reqs": True,
        "extra_pip_packages": [],
    },
    "tunnel": {
        "provider": "cloudflared",
        "cloudflared_protocol": "http2",
        "cloudflared_token": "",
        "cloudflared_domain": "",
        "ngrok_authtoken": "",
        "ngrok_domain": "",
        "auth_username": "comfy",
        "auth_password": "",
        "auth_proxy_port": 8189,
        "startup_timeout_sec": 60,
        "heartbeat_interval_sec": 90,
        "auto_restart_tunnel": True,
    },
    "preinstall_custom_nodes": [],
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


@dataclass
class ComfyUISettings:
    repo_url: str = "https://github.com/comfyanonymous/ComfyUI.git"
    branch: str = "master"
    host: str = "127.0.0.1"
    port: int = 8188
    vram_mode: str = "auto"
    preview_method: str = "auto"
    extra_args: list[str] = field(default_factory=list)
    update_on_start: bool = False
    install_manager: bool = True
    manager_repo_url: str = "https://github.com/Comfy-Org/ComfyUI-Manager.git"
    enable_workflow_assistant: bool = True


@dataclass
class StorageSettings:
    model_link_mode: str = "symlink"
    custom_nodes_mode: str = "symlink"
    min_free_ssd_gb: float = 10.0
    stage_models: list[str] = field(default_factory=list)
    extra_drive_model_roots: list[str] = field(default_factory=list)


@dataclass
class EnvironmentSettings:
    mode: str = "colab_overlay"
    restore_snapshot: bool = True
    save_snapshot: bool = True
    auto_save_on_change: bool = True
    auto_save_on_exit: bool = True
    auto_save_debounce_sec: int = 45
    use_drive_wheel_cache: bool = True
    install_custom_node_reqs: bool = True
    extra_pip_packages: list[str] = field(default_factory=list)


@dataclass
class TunnelSettings:
    provider: str = "cloudflared"
    cloudflared_protocol: str = "http2"
    cloudflared_token: str = ""
    cloudflared_domain: str = ""
    ngrok_authtoken: str = ""
    ngrok_domain: str = ""
    auth_username: str = "comfy"
    auth_password: str = ""
    auth_proxy_port: int = 8189
    startup_timeout_sec: int = 60
    heartbeat_interval_sec: int = 90
    auto_restart_tunnel: bool = True


@dataclass
class FrameworkConfig:
    drive_root_name: str = "Colab_ComfyUI"
    drive_mount_point: str = "/content/drive"
    local_runtime_root: str = "/content/comfyui_runtime"
    comfyui: ComfyUISettings = field(default_factory=ComfyUISettings)
    storage: StorageSettings = field(default_factory=StorageSettings)
    environment: EnvironmentSettings = field(default_factory=EnvironmentSettings)
    tunnel: TunnelSettings = field(default_factory=TunnelSettings)
    preinstall_custom_nodes: list[str] = field(default_factory=list)

    @property
    def drive_root(self) -> Path:
        mount = Path(self.drive_mount_point)
        # Support passing either "/content/drive" (standard Colab mount) or direct root override
        my_drive = mount / "MyDrive"
        if mount.name == "MyDrive":
            return mount / self.drive_root_name
        if my_drive.exists() or str(mount).startswith("/content/drive"):
            return my_drive / self.drive_root_name
        return mount / self.drive_root_name

    @property
    def local_runtime_path(self) -> Path:
        return Path(self.local_runtime_root)

    @property
    def comfyui_dir(self) -> Path:
        return self.local_runtime_path / "ComfyUI"

    @property
    def venv_dir(self) -> Path:
        return self.local_runtime_path / ".venv"

    @property
    def staged_models_dir(self) -> Path:
        return self.local_runtime_path / "staged_models"

    @property
    def bin_dir(self) -> Path:
        return self.local_runtime_path / "bin"

    def to_dict(self) -> dict[str, Any]:
        return {
            "drive_root_name": self.drive_root_name,
            "drive_mount_point": self.drive_mount_point,
            "local_runtime_root": self.local_runtime_root,
            "comfyui": self.comfyui.__dict__.copy(),
            "storage": self.storage.__dict__.copy(),
            "environment": self.environment.__dict__.copy(),
            "tunnel": self.tunnel.__dict__.copy(),
            "preinstall_custom_nodes": list(self.preinstall_custom_nodes),
        }


def find_project_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__).resolve()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "configs" / "comfyui.config.json").is_file() or (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd()


def _load_json_if_exists(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_config(
    config_path: Path | str | None = None,
    local_override_path: Path | str | None = None,
    overrides: dict[str, Any] | None = None,
) -> FrameworkConfig:
    project_root = find_project_root()
    base_path = Path(config_path) if config_path else project_root / "configs" / "comfyui.config.json"
    local_path = (
        Path(local_override_path)
        if local_override_path
        else base_path.parent / "comfyui.local.json"
    )

    merged = deep_merge(DEFAULT_CONFIG, _load_json_if_exists(base_path))
    merged = deep_merge(merged, _load_json_if_exists(local_path))

    # Environment variable overrides (convenient for Colab Secrets & CI)
    env_overrides: dict[str, Any] = {"tunnel": {}}
    if os.environ.get("COMFY_DRIVE_ROOT"):
        env_overrides["drive_root_name"] = os.environ["COMFY_DRIVE_ROOT"].strip()
    if os.environ.get("COMFY_DRIVE_MOUNT"):
        env_overrides["drive_mount_point"] = os.environ["COMFY_DRIVE_MOUNT"].strip()
    if os.environ.get("CLOUDFLARED_TOKEN"):
        env_overrides["tunnel"]["cloudflared_token"] = os.environ["CLOUDFLARED_TOKEN"].strip()
    if os.environ.get("CLOUDFLARED_DOMAIN"):
        env_overrides["tunnel"]["cloudflared_domain"] = os.environ["CLOUDFLARED_DOMAIN"].strip()
    if os.environ.get("NGROK_AUTHTOKEN"):
        env_overrides["tunnel"]["ngrok_authtoken"] = os.environ["NGROK_AUTHTOKEN"].strip()
    if os.environ.get("NGROK_DOMAIN"):
        env_overrides["tunnel"]["ngrok_domain"] = os.environ["NGROK_DOMAIN"].strip()
    if os.environ.get("COMFY_AUTH_PASSWORD"):
        env_overrides["tunnel"]["auth_password"] = os.environ["COMFY_AUTH_PASSWORD"].strip()

    if not env_overrides["tunnel"]:
        env_overrides.pop("tunnel")
    merged = deep_merge(merged, env_overrides)

    if overrides:
        merged = deep_merge(merged, overrides)

    drive_name = str(merged["drive_root_name"]).strip()
    rel = Path(drive_name.replace(chr(92), "/"))
    if not rel.parts or rel.anchor or ".." in rel.parts:
        raise ValueError("drive_root_name 必须是 MyDrive 下的相对目录")
    if merged["environment"]["mode"] not in ("isolated", "colab_overlay"):
        raise ValueError("环境模式必须是 colab_overlay 或 isolated")
    if (merged["tunnel"]["auth_password"] and
            merged["tunnel"]["auth_proxy_port"] == merged["comfyui"]["port"]):
        raise ValueError("密码代理端口不能与 ComfyUI 端口相同")
    return FrameworkConfig(
        drive_root_name=drive_name,
        drive_mount_point=str(merged["drive_mount_point"]),
        local_runtime_root=str(merged["local_runtime_root"]),
        comfyui=ComfyUISettings(**merged["comfyui"]),
        storage=StorageSettings(**merged["storage"]),
        environment=EnvironmentSettings(**merged["environment"]),
        tunnel=TunnelSettings(**merged["tunnel"]),
        preinstall_custom_nodes=list(merged.get("preinstall_custom_nodes", [])),
    )


def load_drive_manifest(project_root: Path | None = None) -> dict[str, Any]:
    root = project_root or find_project_root()
    manifest_path = root / "configs" / "drive_manifest.json"
    if not manifest_path.is_file():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8-sig"))


def save_drive_manifest(data: dict[str, Any], project_root: Path | None = None) -> Path:
    root = project_root or find_project_root()
    manifest_path = root / "configs" / "drive_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=manifest_path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(manifest_path)
    finally:
        tmp.unlink(missing_ok=True)
    return manifest_path
