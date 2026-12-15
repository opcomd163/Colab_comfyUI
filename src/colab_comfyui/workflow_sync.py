"""Workflow parsing, dependency scanning, registry resolution, and bundle persistence.

Pure Python 3.10+ standard library so it works identically on Colab and Windows.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import os
import re
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

from .config import MODEL_SUBDIRS, FrameworkConfig
from .env_manager import (
    _BUILTIN_ASSISTANT_NODE,
    _iso_now,
    collect_installed_packages,
    compute_env_abi_tag,
    compute_venv_packages_fingerprint,
    find_snapshot_archive,
    read_env_state,
    read_json_dict,
    venv_python_path,
    write_json_atomic,
)

logger = logging.getLogger(__name__)

MAX_WORKFLOW_BYTES = 16 * 1024 * 1024
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
REGISTRY_TTL_SEC = 24 * 3600

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MODEL_EXTENSIONS = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft", ".onnx")
IGNORED_MODEL_FILENAMES = {"readme.txt", ".gitkeep", "none", "null", "false", "true"}
IGNORED_MODEL_SUFFIXES = (".part", ".incomplete", ".aria2", ".tmp", ".txt", ".json", ".yaml", ".yml", ".md")
IGNORED_INPUT_KEYS = {
    "text",
    "text_g",
    "text_l",
    "prompt",
    "positive",
    "negative",
    "filename_prefix",
    "image",
    "mask",
    "video",
    "audio",
    "file",
    "string",
    "value",
    "title",
    "notes",
    "url",
}

ALLOWED_GIT_HOSTS = frozenset(
    {
        "github.com",
        "gitlab.com",
        "huggingface.co",
        "codeberg.org",
        "bitbucket.org",
        "gitee.com",
    }
)
BLOCKED_DOWNLOAD_HOSTS = frozenset(
    {
        "localhost",
        "metadata.google.internal",
        "metadata",
        "instance-data",
    }
)
CORE_REPO_KEYS = frozenset(
    {
        "github.com/comfyanonymous/comfyui",
        "github.com/comfy-org/comfyui",
    }
)

REGISTRY_FILES = ("extension-node-map.json", "custom-node-list.json", "model-list.json")
REGISTRY_BASE_URLS = (
    "https://raw.githubusercontent.com/Comfy-Org/ComfyUI-Manager/main",
    "https://raw.githubusercontent.com/ltdrdata/ComfyUI-Manager/main",
)

CROSSMAP_DIRS: dict[str, tuple[str, ...]] = {
    "diffusion_models": ("diffusion_models", "unet"),
    "unet": ("unet", "diffusion_models"),
    "text_encoders": ("text_encoders", "clip"),
    "clip": ("clip", "text_encoders"),
}

DIRECTORY_ALIASES: dict[str, str] = {
    "checkpoint": "checkpoints",
    "checkpoints": "checkpoints",
    "diffusion_model": "diffusion_models",
    "diffusion_models": "diffusion_models",
    "unet": "unet",
    "unets": "unet",
    "lora": "loras",
    "loras": "loras",
    "lycoris": "loras",
    "vae": "vae",
    "clip": "clip",
    "text_encoder": "text_encoders",
    "text_encoders": "text_encoders",
    "clip_vision": "clip_vision",
    "controlnet": "controlnet",
    "t2i_adapter": "controlnet",
    "diff_controlnet": "controlnet",
    "embedding": "embeddings",
    "embeddings": "embeddings",
    "upscale": "upscale_models",
    "upscale_model": "upscale_models",
    "upscale_models": "upscale_models",
    "esrgan": "upscale_models",
    "ipadapter": "ipadapter",
    "style_model": "style_models",
    "style_models": "style_models",
    "hypernetwork": "hypernetworks",
    "hypernetworks": "hypernetworks",
    "config": "configs",
    "configs": "configs",
    "custom": "custom",
}

MANAGER_TYPE_TO_DIR: dict[str, str] = {
    "checkpoint": "checkpoints",
    "checkpoints": "checkpoints",
    "unet": "diffusion_models",
    "diffusion_model": "diffusion_models",
    "diffusion_models": "diffusion_models",
    "lora": "loras",
    "loras": "loras",
    "vae": "vae",
    "vae-approx": "vae",
    "clip": "text_encoders",
    "text_encoder": "text_encoders",
    "text_encoders": "text_encoders",
    "clip_vision": "clip_vision",
    "controlnet": "controlnet",
    "t2i-adapter": "controlnet",
    "t2i-style": "style_models",
    "style_model": "style_models",
    "embedding": "embeddings",
    "embeddings": "embeddings",
    "upscale": "upscale_models",
    "upscale_models": "upscale_models",
    "ipadapter": "ipadapter",
    "hypernetwork": "hypernetworks",
}

# Standard ComfyUI loader nodes: (default_directory, widget_indices_to_check)
KNOWN_MODEL_LOADERS: dict[str, tuple[str, tuple[int, ...]]] = {
    "CheckpointLoaderSimple": ("checkpoints", (0,)),
    "CheckpointLoader": ("checkpoints", (1,)),
    "CheckpointLoaderNF4": ("checkpoints", (0,)),
    "unCLIPCheckpointLoader": ("checkpoints", (0,)),
    "ImageOnlyCheckpointLoader": ("checkpoints", (0,)),
    "UNETLoader": ("diffusion_models", (0,)),
    "DiffusionModelLoader": ("diffusion_models", (0,)),
    "UnetLoaderGGUF": ("diffusion_models", (0,)),
    "UnetLoaderGGUFAdvanced": ("diffusion_models", (0,)),
    "LoraLoader": ("loras", (0,)),
    "LoraLoaderModelOnly": ("loras", (0,)),
    "VAELoader": ("vae", (0,)),
    "CLIPLoader": ("text_encoders", (0,)),
    "CLIPLoaderGGUF": ("text_encoders", (0,)),
    "DualCLIPLoader": ("text_encoders", (0, 1)),
    "DualCLIPLoaderGGUF": ("text_encoders", (0, 1)),
    "TripleCLIPLoader": ("text_encoders", (0, 1, 2)),
    "QuadrupleCLIPLoader": ("text_encoders", (0, 1, 2, 3)),
    "CLIPVisionLoader": ("clip_vision", (0,)),
    "ControlNetLoader": ("controlnet", (0,)),
    "DiffControlNetLoader": ("controlnet", (0,)),
    "UpscaleModelLoader": ("upscale_models", (0,)),
    "StyleModelLoader": ("style_models", (0,)),
    "HypernetworkLoader": ("hypernetworks", (0,)),
    "IPAdapterModelLoader": ("ipadapter", (0,)),
    "GLIGENLoader": ("custom", (0,)),
    "PhotoMakerLoader": ("custom", (0,)),
}

INPUT_KEY_TO_DIR: dict[str, str] = {
    "ckpt_name": "checkpoints",
    "checkpoint": "checkpoints",
    "unet_name": "diffusion_models",
    "model_name": "diffusion_models",
    "lora_name": "loras",
    "vae_name": "vae",
    "clip_name": "text_encoders",
    "clip_name1": "text_encoders",
    "clip_name2": "text_encoders",
    "clip_name3": "text_encoders",
    "clip_name4": "text_encoders",
    "control_net_name": "controlnet",
    "style_model_name": "style_models",
    "hypernetwork_name": "hypernetworks",
    "ipadapter_file": "ipadapter",
    "upscale_model": "upscale_models",
}

VIRTUAL_NODE_TYPES = frozenset(
    {
        "Note",
        "MarkdownNote",
        "PrimitiveNode",
        "Reroute",
    }
)

# Fallback core node set used when ComfyUI isn't running (e.g. free CPU pre-download mode).
CORE_BUILTIN_NODES = frozenset(
    {
        *VIRTUAL_NODE_TYPES,
        "KSampler",
        "KSamplerAdvanced",
        "SamplerCustom",
        "SamplerCustomAdvanced",
        "BasicScheduler",
        "KarrasScheduler",
        "BetaSamplingScheduler",
        "SDTurboScheduler",
        "BasicGuider",
        "CFGGuider",
        "DualCFGGuider",
        "RandomNoise",
        "DisableNoise",
        "KSamplerSelect",
        "SplitSigmas",
        "FlipSigmas",
        "CheckpointLoaderSimple",
        "CheckpointLoader",
        "unCLIPCheckpointLoader",
        "ImageOnlyCheckpointLoader",
        "UNETLoader",
        "DiffusionModelLoader",
        "LoraLoader",
        "LoraLoaderModelOnly",
        "VAELoader",
        "VAEDecode",
        "VAEDecodeTiled",
        "VAEEncode",
        "VAEEncodeTiled",
        "VAEEncodeForInpaint",
        "CLIPLoader",
        "DualCLIPLoader",
        "TripleCLIPLoader",
        "QuadrupleCLIPLoader",
        "CLIPTextEncode",
        "CLIPTextEncodeSDXL",
        "CLIPTextEncodeSDXLRefiner",
        "CLIPTextEncodeFlux",
        "CLIPSetLastLayer",
        "CLIPVisionLoader",
        "CLIPVisionEncode",
        "ControlNetLoader",
        "DiffControlNetLoader",
        "ControlNetApply",
        "ControlNetApplyAdvanced",
        "StyleModelLoader",
        "StyleModelApply",
        "UpscaleModelLoader",
        "ImageUpscaleWithModel",
        "HypernetworkLoader",
        "GLIGENLoader",
        "GLIGENTextBoxApply",
        "PhotoMakerLoader",
        "EmptyLatentImage",
        "EmptySD3LatentImage",
        "EmptyHunyuanLatentVideo",
        "EmptyMochiLatentVideo",
        "EmptyLTXVLatentVideo",
        "EmptyFlux2LatentImage",
        "LatentUpscale",
        "LatentUpscaleBy",
        "LatentFromBatch",
        "RepeatLatentBatch",
        "LatentComposite",
        "LatentBlend",
        "LatentCrop",
        "LatentFlip",
        "LatentRotate",
        "SetLatentNoiseMask",
        "ConditioningCombine",
        "ConditioningAverage",
        "ConditioningConcat",
        "ConditioningSetArea",
        "ConditioningSetMask",
        "ConditioningZeroOut",
        "ConditioningSetTimestepRange",
        "FluxGuidance",
        "ReferenceLatent",
        "ModelSamplingDiscrete",
        "ModelSamplingContinuousEDM",
        "ModelSamplingContinuousV",
        "ModelSamplingAuraFlow",
        "ModelSamplingSD3",
        "ModelSamplingFlux",
        "ModelSamplingLTXV",
        "DifferentialDiffusion",
        "FreeU",
        "FreeU_V2",
        "ModelMergeSimple",
        "ModelMergeBlocks",
        "CLIPMergeSimple",
        "LoadImage",
        "LoadImageMask",
        "LoadImageOutput",
        "SaveImage",
        "PreviewImage",
        "ImageInvert",
        "ImageBatch",
        "ImageBlend",
        "ImageBlur",
        "ImageQuantize",
        "ImageSharpen",
        "ImageScale",
        "ImageScaleBy",
        "ImageScaleToTotalPixels",
        "ImageCrop",
        "ImagePadForOutpaint",
        "RepeatImageBatch",
        "RebatchImages",
        "ImageCompositeMasked",
        "MaskToImage",
        "ImageToMask",
        "InvertMask",
        "CropMask",
        "MaskComposite",
        "FeatherMask",
        "GrowMask",
        "SolidMask",
        "SaveAnimatedWEBP",
        "SaveAnimatedPNG",
        "SaveWEBM",
        "SaveVideo",
        "LoadVideo",
        "CreateVideo",
        "GetVideoComponents",
        "LoadAudio",
        "SaveAudio",
        "SaveAudioMP3",
        "PreviewAudio",
        "PrimitiveString",
        "PrimitiveStringMultiline",
        "PrimitiveInt",
        "PrimitiveFloat",
        "PrimitiveBoolean",
    }
)

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
_OWNER_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_HF_SHORTHAND_RE = re.compile(r"^hf:([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/(.+)$")
_SLUG_BAD_RE = re.compile(r"[^\w\-]+", re.UNICODE)
_NODE_MAPPING_KEY_RE = re.compile(r"""["']([A-Za-z0-9_ .:/()-]{2,80})["']\s*:""")
_NODE_ID_ASSIGN_RE = re.compile(r"""\bnode_id\s*=\s*["']([A-Za-z0-9_ .:/()-]{2,80})["']""")


def _decompress_limited(data: bytes, max_bytes: int = MAX_WORKFLOW_BYTES) -> bytes:
    dobj = zlib.decompressobj()
    out = dobj.decompress(data, max_bytes + 1)
    if len(out) > max_bytes or dobj.unconsumed_tail:
        raise ValueError("压缩的工作流元数据超出大小限制")
    return out


def _extract_png_text_chunks(raw: bytes) -> dict[str, str]:
    if not raw.startswith(PNG_SIGNATURE):
        return {}
    chunks: dict[str, str] = {}
    pos = len(PNG_SIGNATURE)
    total = len(raw)
    while pos + 12 <= total:
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > total:
            break
        data = raw[data_start:data_end]
        pos = data_end + 4

        try:
            if ctype == b"tEXt":
                sep = data.find(b"\x00")
                if sep > 0:
                    key = data[:sep].decode("latin-1", errors="ignore").strip()
                    if key in ("workflow", "prompt") and length <= MAX_WORKFLOW_BYTES:
                        chunks[key] = data[sep + 1 :].decode("utf-8", errors="replace")
            elif ctype == b"zTXt":
                sep = data.find(b"\x00")
                if sep > 0 and sep + 2 <= len(data) and data[sep + 1] == 0:
                    key = data[:sep].decode("latin-1", errors="ignore").strip()
                    if key in ("workflow", "prompt"):
                        chunks[key] = _decompress_limited(data[sep + 2 :]).decode("utf-8", errors="replace")
            elif ctype == b"iTXt":
                sep = data.find(b"\x00")
                if sep > 0 and sep + 3 <= len(data):
                    key = data[:sep].decode("utf-8", errors="ignore").strip()
                    if key not in ("workflow", "prompt"):
                        continue
                    comp_flag = data[sep + 1]
                    comp_method = data[sep + 2]
                    rest = data[sep + 3 :]
                    lang_end = rest.find(b"\x00")
                    if lang_end < 0:
                        continue
                    rest = rest[lang_end + 1 :]
                    trans_end = rest.find(b"\x00")
                    if trans_end < 0:
                        continue
                    text_bytes = rest[trans_end + 1 :]
                    if comp_flag == 1 and comp_method == 0:
                        text_bytes = _decompress_limited(text_bytes)
                    elif len(text_bytes) > MAX_WORKFLOW_BYTES:
                        raise ValueError("工作流元数据超出大小限制")
                    chunks[key] = text_bytes.decode("utf-8", errors="replace")
        except (ValueError, zlib.error):
            continue
        if ctype == b"IEND":
            break
    return chunks


def _scan_embedded_json_object(text: str, start_idx: int) -> dict[str, Any] | None:
    brace = text.find("{", start_idx)
    if brace < 0 or brace - start_idx > 16:
        return None
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(text, brace)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def _extract_webp_metadata(raw: bytes) -> dict[str, str]:
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WEBP":
        return {}
    found: dict[str, str] = {}
    pos = 12
    total = len(raw)
    while pos + 8 <= total:
        fourcc = raw[pos : pos + 4]
        size = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        data_start = pos + 8
        data_end = data_start + size
        if data_end > total:
            break
        if fourcc in (b"EXIF", b"XMP ") and size <= MAX_WORKFLOW_BYTES:
            blob = raw[data_start:data_end]
            # Try UTF-8 and UTF-16LE/BE (some EXIF writers use UTF-16).
            for encoding in ("utf-8", "latin-1"):
                text = blob.decode(encoding, errors="ignore")
                for key, marker in (("workflow", "Workflow:"), ("workflow", "workflow:"), ("prompt", "Prompt:"), ("prompt", "prompt:")):
                    if key in found:
                        continue
                    idx = text.find(marker)
                    if idx >= 0:
                        obj = _scan_embedded_json_object(text, idx + len(marker))
                        if obj is not None:
                            found[key] = json.dumps(obj, ensure_ascii=False)
                if "workflow" in found and "prompt" in found:
                    break
        pos = data_end + (size % 2)
    return found


def is_graph_workflow(data: Any) -> bool:
    return isinstance(data, dict) and isinstance(data.get("nodes"), list)


def is_api_workflow(data: Any) -> bool:
    if not isinstance(data, dict) or not data:
        return False
    if "nodes" in data and isinstance(data["nodes"], list):
        return False
    return any(isinstance(v, dict) and isinstance(v.get("class_type"), str) for v in data.values())


def extract_workflow_from_bytes(raw: bytes, filename: str = "workflow.json") -> tuple[dict[str, Any], str, str]:
    """Extract ComfyUI workflow JSON from .json, .png, or .webp bytes.

    Returns (workflow_dict, workflow_format, source_kind).
    workflow_format is 'graph' or 'api'; source_kind is 'json', 'png_workflow', 'png_prompt',
    'webp_workflow', or 'webp_prompt'.
    """
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"文件过大（上限 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB）")
    ext = Path(filename).suffix.lower()

    if raw.startswith(PNG_SIGNATURE) or ext == ".png":
        chunks = _extract_png_text_chunks(raw)
        for key in ("workflow", "prompt"):
            if key in chunks:
                parsed = json.loads(chunks[key])
                if isinstance(parsed, str):
                    parsed = json.loads(parsed)
                if is_graph_workflow(parsed):
                    return parsed, "graph", f"png_{key}"
                if is_api_workflow(parsed):
                    return parsed, "api", f"png_{key}"
        raise ValueError("该 PNG 图片未包含 ComfyUI 工作流元数据（可能被截图、压缩或原图未写入元数据）。")

    if (len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP") or ext == ".webp":
        chunks = _extract_webp_metadata(raw)
        for key in ("workflow", "prompt"):
            if key in chunks:
                parsed = json.loads(chunks[key])
                if is_graph_workflow(parsed):
                    return parsed, "graph", f"webp_{key}"
                if is_api_workflow(parsed):
                    return parsed, "api", f"webp_{key}"
        raise ValueError("该 WebP 图片未包含 ComfyUI 工作流元数据。")

    if len(raw) > MAX_WORKFLOW_BYTES:
        raise ValueError(f"JSON 文件过大（上限 {MAX_WORKFLOW_BYTES // (1024 * 1024)} MB）")
    try:
        parsed = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"无法解析工作流 JSON: {exc}") from exc

    if is_graph_workflow(parsed):
        return parsed, "graph", "json"
    if is_api_workflow(parsed):
        return parsed, "api", "json"
    raise ValueError("JSON 不是有效的 ComfyUI 工作流格式（缺少 nodes 列表或 class_type 节点映射）。")


def canonical_workflow_json(workflow: dict[str, Any]) -> str:
    return json.dumps(workflow, ensure_ascii=False, indent=2) + "\n"


def workflow_sha256(workflow: dict[str, Any]) -> str:
    canonical = json.dumps(workflow, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_model_directory(raw_dir: str | None) -> tuple[str, str]:
    """Normalize a model directory into MODEL_SUBDIRS so it maps to persistent Drive storage.

    Returns (canonical_dir, original_dir).
    """
    orig = (raw_dir or "").strip().replace("\\", "/").strip("/")
    if not orig:
        return "custom", ""
    # Handle paths like "models/loras" or "loras/flux"
    parts = [p for p in orig.split("/") if p and p != "."]
    if parts and parts[0].lower() == "models" and len(parts) > 1:
        parts = parts[1:]
    first = parts[0].lower() if parts else ""
    if first in DIRECTORY_ALIASES:
        return DIRECTORY_ALIASES[first], orig
    if first in MODEL_SUBDIRS:
        return first, orig
    # ComfyUI-Manager "save_path": "default" means derive from model type.
    if first == "default":
        return "", orig
    return "custom", orig


def expand_model_url_shorthand(raw_url: str) -> str:
    clean = (raw_url or "").strip()
    match = _HF_SHORTHAND_RE.match(clean)
    if match:
        repo = match.group(1)
        filepath = quote(match.group(2).lstrip("/"), safe="/")
        return f"https://huggingface.co/{repo}/resolve/main/{filepath}"
    return clean


def _is_forbidden_ip_or_host(hostname: str) -> bool:
    host = hostname.strip().lower().rstrip(".")
    if not host or host in BLOCKED_DOWNLOAD_HOSTS or host.endswith(".local") or host.endswith(".internal"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    except ValueError:
        return False


def _uses_http_proxy(scheme: str, hostname: str) -> bool:
    try:
        if urllib.request.proxy_bypass(hostname):
            return False
        proxies = urllib.request.getproxies()
    except OSError:
        return False
    return bool(proxies.get(scheme) or proxies.get("https") or proxies.get("http") or proxies.get("all"))


def validate_download_url(raw_url: str, *, resolve_dns: bool = False) -> str:
    """Validate an external HTTP(S) model download URL against SSRF and malformed inputs."""
    url = expand_model_url_shorthand(raw_url)
    if not url or any(ch.isspace() for ch in url):
        raise ValueError("下载链接为空或包含空白字符")
    parsed = urlsplit(url)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError("仅支持有效的 HTTP(S) 下载链接")
    if parsed.username or parsed.password:
        raise ValueError("请勿在 URL 中嵌入用户名或密码")
    if _is_forbidden_ip_or_host(parsed.hostname):
        raise ValueError(f"不允许从内网或保留地址下载: {parsed.hostname}")
    # When an explicit HTTP proxy is active (e.g. Windows local proxy with Fake-IP DNS 198.18.0.0/15),
    # DNS resolution is performed by the proxy rather than local getaddrinfo.
    if resolve_dns and not _uses_http_proxy(parsed.scheme, parsed.hostname):
        try:
            infos = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            for info in infos:
                addr = info[4][0]
                if _is_forbidden_ip_or_host(str(addr)):
                    raise ValueError(f"目标域名解析到不允许的内网地址: {parsed.hostname}")
        except socket.gaierror as exc:
            raise ValueError(f"无法解析域名 {parsed.hostname}: {exc}") from exc
    return url


def normalize_repo_url(raw_url: str) -> str:
    clean = (raw_url or "").strip().rstrip("/")
    if not clean:
        return ""
    if _OWNER_REPO_RE.match(clean):
        clean = f"https://github.com/{clean}"
    parsed = urlsplit(clean)
    if parsed.scheme != "https" or not parsed.hostname:
        return ""
    host = parsed.hostname.lower()
    if host not in ALLOWED_GIT_HOSTS or parsed.username or parsed.password or parsed.query or parsed.fragment:
        return ""
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        return ""
    owner, repo = parts[0], parts[1]
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not (_REPO_NAME_RE.match(owner) and _REPO_NAME_RE.match(repo)) or owner in (".", "..") or repo in (".", ".."):
        return ""
    return f"https://{host}/{owner}/{repo}"


def repo_key(repo_url: str) -> str:
    norm = normalize_repo_url(repo_url)
    if not norm:
        return ""
    parsed = urlsplit(norm)
    return f"{parsed.hostname}{parsed.path}".lower()


def repo_dir_name(repo_url: str) -> str:
    norm = normalize_repo_url(repo_url)
    if not norm:
        raise ValueError(f"不支持的节点仓库地址: {repo_url}")
    if repo_key(norm) in CORE_REPO_KEYS:
        raise ValueError("ComfyUI 主仓库无需作为自定义节点安装")
    name = norm.rsplit("/", 1)[-1]
    if not _REPO_NAME_RE.match(name) or name in (".", "..", _BUILTIN_ASSISTANT_NODE):
        raise ValueError(f"非法的节点目录名: {name}")
    return name


def sanitize_rel_model_path(raw_name: str) -> str:
    cleaned = (raw_name or "").strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or ":" in cleaned.split("/", 1)[0]:
        raise ValueError(f"无效的模型相对路径: {raw_name}")
    rel = Path(cleaned)
    parts = [p for p in rel.parts if p not in ("", ".")]
    if not parts or rel.is_absolute() or rel.anchor or ".." in parts:
        raise ValueError(f"无效的模型相对路径: {raw_name}")
    if any(p.startswith(".") for p in parts):
        raise ValueError(f"不允许隐藏文件名: {raw_name}")
    return "/".join(parts)


def safe_workflow_filename(raw_name: str) -> str:
    base = Path((raw_name or "workflow").strip().replace("\\", "/")).name
    if not base or base in (".", ".."):
        base = "workflow"
    stem = Path(base).stem if Path(base).suffix.lower() in (".json", ".png", ".webp") else base
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", stem).strip(" .")
    if not stem:
        stem = "workflow"
    return f"{stem[:120]}.json"


def workflow_slug(name: str) -> str:
    stem = Path(safe_workflow_filename(name)).stem
    slug = _SLUG_BAD_RE.sub("-", stem).strip("-_").lower()
    if not slug:
        slug = "workflow"
    # Preserve existing names for root workflows. Nested paths need their own identity.
    rel = Path(name.replace("\\", "/")).as_posix()
    identity = rel if "/" in rel else stem
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12 if "/" in rel else 6]
    return f"{slug[:64]}-{digest}"


def _format_size(size_bytes: int | None) -> str:
    if not size_bytes or size_bytes <= 0:
        return ""
    if size_bytes >= 1024**3:
        return f"{size_bytes / (1024**3):.2f} GB"
    if size_bytes >= 1024**2:
        return f"{size_bytes / (1024**2):.1f} MB"
    return f"{size_bytes / 1024:.0f} KB"


def _parse_human_size(raw: Any) -> int | None:
    if isinstance(raw, (int, float)) and raw > 0:
        return int(raw)
    if not isinstance(raw, str):
        return None
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(B|KB|KIB|MB|MIB|GB|GIB|TB|TIB)\s*$", raw, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).upper()
    mult = {
        "B": 1,
        "KB": 1024,
        "KIB": 1024,
        "MB": 1024**2,
        "MIB": 1024**2,
        "GB": 1024**3,
        "GIB": 1024**3,
        "TB": 1024**4,
        "TIB": 1024**4,
    }[unit]
    return int(val * mult)


class RegistryIndex:
    """Lookup layer backed by ComfyUI-Manager's local files or Drive registry cache."""

    def __init__(self, drive_root: Path, custom_nodes_dir: Path | None = None) -> None:
        self.drive_root = drive_root
        self.custom_nodes_dir = custom_nodes_dir or (drive_root / "custom_nodes")
        self.cache_dir = drive_root / "env" / "registry_cache"
        self.node_to_repos: dict[str, list[dict[str, Any]]] = {}
        self.core_node_types: set[str] = set()
        self.cnr_id_to_repo: dict[str, dict[str, Any]] = {}
        self.repo_meta: dict[str, dict[str, Any]] = {}
        self.models_by_name: dict[str, list[dict[str, Any]]] = {}
        self.loaded_sources: list[str] = []
        self.loaded = False

    def _candidate_paths(self, filename: str) -> list[Path]:
        paths = [self.cache_dir / filename]
        mgr_dir = self.custom_nodes_dir / "ComfyUI-Manager"
        paths.append(mgr_dir / filename)
        drive_mgr = self.drive_root / "custom_nodes" / "ComfyUI-Manager"
        if drive_mgr != mgr_dir:
            paths.append(drive_mgr / filename)
        return paths

    def _is_cache_fresh(self) -> bool:
        now = time.time()
        for fname in REGISTRY_FILES:
            p = self.cache_dir / fname
            if not p.is_file() or (now - p.stat().st_mtime) > REGISTRY_TTL_SEC:
                return False
        return True

    def refresh(self, *, timeout_sec: float = 20.0) -> dict[str, Any]:
        """Download fresh ComfyUI-Manager registries into Drive env/registry_cache/."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        updated: list[str] = []
        errors: list[str] = []
        for fname in REGISTRY_FILES:
            ok = False
            last_err = ""
            for base in REGISTRY_BASE_URLS:
                url = f"{base}/{fname}"
                req = urllib.request.Request(url, headers={"User-Agent": "colab-comfyui/0.2"})
                try:
                    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                        raw = resp.read(20 * 1024 * 1024 + 1)
                        if len(raw) > 20 * 1024 * 1024:
                            raise ValueError("索引文件超出 20 MB 限制")
                        parsed = json.loads(raw.decode("utf-8"))
                        write_json_atomic(self.cache_dir / fname, parsed)
                        updated.append(fname)
                        ok = True
                        break
                except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                    last_err = str(exc)
            if not ok:
                errors.append(f"{fname}: {last_err}")
        self.loaded = False
        self.load(auto_fetch=False)
        return {
            "updated": updated,
            "errors": errors,
            "status": self.status(),
        }

    def status(self) -> dict[str, Any]:
        newest_mtime = 0.0
        available: list[str] = []
        for fname in REGISTRY_FILES:
            for p in self._candidate_paths(fname):
                if p.is_file():
                    available.append(fname)
                    newest_mtime = max(newest_mtime, p.stat().st_mtime)
                    break
        return {
            "available_files": available,
            "complete": len(available) == len(REGISTRY_FILES),
            "node_mappings": len(self.node_to_repos),
            "model_entries": sum(len(v) for v in self.models_by_name.values()),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(newest_mtime)) if newest_mtime else None,
        }

    def load(self, *, auto_fetch: bool = False) -> None:
        if self.loaded:
            return
        self.node_to_repos.clear()
        self.core_node_types.clear()
        self.cnr_id_to_repo.clear()
        self.repo_meta.clear()
        self.models_by_name.clear()
        self.loaded_sources.clear()

        def _read_first(fname: str) -> dict[str, Any]:
            for p in self._candidate_paths(fname):
                if p.is_file():
                    data = read_json_dict(p)
                    if data:
                        self.loaded_sources.append(str(p))
                        return data
            return {}

        node_list_data = _read_first("custom-node-list.json")
        node_map_data = _read_first("extension-node-map.json")
        model_list_data = _read_first("model-list.json")

        if auto_fetch and (not node_map_data or not model_list_data) and not self._is_cache_fresh():
            self.refresh()
            return

        # 1. custom-node-list.json
        for entry in node_list_data.get("custom_nodes", []) if isinstance(node_list_data.get("custom_nodes"), list) else []:
            if not isinstance(entry, dict):
                continue
            ref = normalize_repo_url(str(entry.get("reference") or ""))
            files = entry.get("files") if isinstance(entry.get("files"), list) else []
            if not ref:
                for item in files:
                    ref = normalize_repo_url(str(item))
                    if ref:
                        break
            if not ref:
                continue
            rk = repo_key(ref)
            if rk in CORE_REPO_KEYS:
                continue
            meta = {
                "repo_url": ref,
                "title": str(entry.get("title") or repo_dir_name(ref)),
                "author": str(entry.get("author") or ""),
                "description": str(entry.get("description") or "")[:240],
                "cnr_id": str(entry.get("id") or "").strip(),
                "in_node_list": True,
            }
            self.repo_meta[rk] = meta
            if meta["cnr_id"]:
                self.cnr_id_to_repo[meta["cnr_id"].lower()] = meta
            for item in files:
                fk = repo_key(str(item))
                if fk and fk not in self.repo_meta:
                    self.repo_meta[fk] = meta

        # 2. extension-node-map.json
        for raw_url, value in node_map_data.items():
            ref = normalize_repo_url(str(raw_url))
            if not ref or not isinstance(value, list) or not value or not isinstance(value[0], list):
                continue
            rk = repo_key(ref)
            if rk in CORE_REPO_KEYS:
                for node_type in value[0]:
                    if isinstance(node_type, str) and node_type:
                        self.core_node_types.add(node_type)
                continue
            extra = value[1] if len(value) > 1 and isinstance(value[1], dict) else {}
            meta = self.repo_meta.get(rk) or {
                "repo_url": ref,
                "title": str(extra.get("title_aux") or extra.get("title") or ref.rsplit("/", 1)[-1]),
                "author": "",
                "description": "",
                "cnr_id": "",
                "in_node_list": False,
            }
            self.repo_meta.setdefault(rk, meta)
            for node_type in value[0]:
                if isinstance(node_type, str) and node_type:
                    bucket = self.node_to_repos.setdefault(node_type, [])
                    if not any(repo_key(b["repo_url"]) == rk for b in bucket):
                        bucket.append(meta)

        # 3. model-list.json
        for entry in model_list_data.get("models", []) if isinstance(model_list_data.get("models"), list) else []:
            if not isinstance(entry, dict):
                continue
            filename = str(entry.get("filename") or "").strip()
            url = str(entry.get("url") or "").strip()
            if not filename or not url:
                continue
            try:
                clean_url = validate_download_url(url)
            except ValueError:
                continue
            save_path = str(entry.get("save_path") or "").strip()
            norm_dir, _ = normalize_model_directory(save_path)
            if not norm_dir:
                mtype = str(entry.get("type") or "").strip().lower()
                norm_dir = MANAGER_TYPE_TO_DIR.get(mtype, "custom")
            rec = {
                "filename": Path(filename.replace("\\", "/")).name,
                "url": clean_url,
                "directory": norm_dir,
                "save_path": save_path,
                "size_bytes": _parse_human_size(entry.get("size")),
                "size_label": str(entry.get("size") or ""),
                "name": str(entry.get("name") or ""),
                "base": str(entry.get("base") or ""),
                "reference": str(entry.get("reference") or ""),
                "description": str(entry.get("description") or "")[:200],
            }
            self.models_by_name.setdefault(rec["filename"].lower(), []).append(rec)

        self.loaded = True


def _read_git_origin_url(repo_dir: Path) -> str:
    git_cfg = repo_dir / ".git" / "config"
    if not git_cfg.is_file():
        return ""
    try:
        text = git_cfg.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    in_origin = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_origin = stripped.lower() == '[remote "origin"]'
            continue
        if in_origin and stripped.lower().startswith("url"):
            _, _, val = stripped.partition("=")
            return normalize_repo_url(val.strip()) or val.strip()
    return ""


def _read_git_head_commit(repo_dir: Path) -> str:
    if not (repo_dir / ".git").exists():
        return ""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short=12", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        return out
    except (OSError, subprocess.SubprocessError):
        return ""


def _read_pyproject_name(repo_dir: Path) -> str:
    pyproject = repo_dir / "pyproject.toml"
    if not pyproject.is_file():
        return ""
    try:
        text = pyproject.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    in_project = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_project = stripped.lower() == "[project]"
            continue
        if in_project and stripped.startswith("name"):
            m = re.match(r'^name\s*=\s*["\']([^"\']+)["\']', stripped)
            if m:
                return m.group(1).strip().lower()
    return ""


def index_installed_custom_nodes(custom_nodes_dir: Path) -> dict[str, Any]:
    by_dir: dict[str, dict[str, Any]] = {}
    by_repo_key: dict[str, dict[str, Any]] = {}
    by_cnr_id: dict[str, dict[str, Any]] = {}
    if not custom_nodes_dir.is_dir():
        return {"by_dir": by_dir, "by_repo_key": by_repo_key, "by_cnr_id": by_cnr_id}
    for entry in sorted(custom_nodes_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name.startswith(".") or entry.name in ("__pycache__", _BUILTIN_ASSISTANT_NODE):
            continue
        origin = _read_git_origin_url(entry)
        cnr = _read_pyproject_name(entry)
        req_file = entry / "requirements.txt"
        info = {
            "name": entry.name,
            "path": entry,
            "repo_url": normalize_repo_url(origin) if origin else "",
            "raw_origin": origin,
            "cnr_id": cnr,
            "has_requirements": req_file.is_file(),
            "has_install_py": (entry / "install.py").is_file(),
        }
        by_dir[entry.name.lower()] = info
        rk = repo_key(info["repo_url"])
        if rk:
            by_repo_key[rk] = info
        if cnr:
            by_cnr_id[cnr] = info
    return {"by_dir": by_dir, "by_repo_key": by_repo_key, "by_cnr_id": by_cnr_id}


def discover_comfyui_core_nodes(comfyui_dir: Path) -> set[str]:
    """Best-effort static scan of local ComfyUI core node mappings (used when server isn't live)."""
    names = set(CORE_BUILTIN_NODES)
    if not comfyui_dir.is_dir():
        return names
    files: list[Path] = []
    nodes_py = comfyui_dir / "nodes.py"
    if nodes_py.is_file():
        files.append(nodes_py)
    extras = comfyui_dir / "comfy_extras"
    if extras.is_dir():
        files.extend(sorted(extras.glob("nodes_*.py")))
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for match in _NODE_ID_ASSIGN_RE.finditer(text):
            names.add(match.group(1))
        idx = text.find("NODE_CLASS_MAPPINGS")
        if idx >= 0:
            brace_start = text.find("{", idx)
            brace_end = text.find("}", brace_start) if brace_start >= 0 else -1
            if brace_start >= 0 and brace_end > brace_start:
                for match in _NODE_MAPPING_KEY_RE.finditer(text[brace_start:brace_end]):
                    names.add(match.group(1))
    return names


def index_drive_models(models_root: Path) -> dict[str, Any]:
    """Index existing model files under MyDrive/Colab_ComfyUI/models/."""
    by_rel: dict[str, Path] = {}
    by_basename: dict[str, list[Path]] = {}
    if not models_root.is_dir():
        return {"by_rel": by_rel, "by_basename": by_basename}

    for root, dirs, files in os.walk(models_root):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != ".cache"]
        root_path = Path(root)
        for fname in files:
            low = fname.lower()
            if fname.startswith(".") or low in IGNORED_MODEL_FILENAMES or low.endswith(IGNORED_MODEL_SUFFIXES):
                continue
            fpath = root_path / fname
            try:
                rel = fpath.relative_to(models_root).as_posix()
            except ValueError:
                continue
            by_rel[rel] = fpath
            by_basename.setdefault(low, []).append(fpath)
    return {"by_rel": by_rel, "by_basename": by_basename}


def _find_existing_model(model_index: dict[str, Any], models_root: Path, directory: str, rel_name: str) -> tuple[str, str | None, int | None]:
    """Return (match_status, rel_path_on_drive, size_bytes).

    match_status is 'installed', 'installed_elsewhere', or 'missing'.
    """
    clean_rel = rel_name.replace("\\", "/").lstrip("/")
    basename = clean_rel.rsplit("/", 1)[-1].lower()
    search_dirs = CROSSMAP_DIRS.get(directory, (directory,))

    for d in search_dirs:
        hit = model_index["by_rel"].get(f"{d}/{clean_rel}")
        if hit is not None:
            size = hit.stat().st_size if hit.is_file() else None
            return "installed", hit.relative_to(models_root).as_posix(), size

    any_hits = model_index["by_basename"].get(basename) or []
    if any_hits:
        hit = any_hits[0]
        size = hit.stat().st_size if hit.is_file() else None
        return "installed_elsewhere", hit.relative_to(models_root).as_posix(), size

    return "missing", None, None


def _iter_workflow_nodes(workflow: dict[str, Any], wf_format: str) -> tuple[list[dict[str, Any]], set[str]]:
    """Flatten graph/subgraph or API nodes into a uniform list of dicts."""
    items: list[dict[str, Any]] = []
    subgraph_ids: set[str] = set()

    if wf_format == "graph":
        defs = workflow.get("definitions")
        subgraphs = defs.get("subgraphs") if isinstance(defs, dict) else None
        if isinstance(subgraphs, list):
            for sg in subgraphs:
                if isinstance(sg, dict) and isinstance(sg.get("id"), str):
                    subgraph_ids.add(sg["id"].lower())

        def _collect(node_list: Any) -> None:
            if not isinstance(node_list, list):
                return
            for node in node_list:
                if not isinstance(node, dict):
                    continue
                ntype = node.get("type")
                if not isinstance(ntype, str) or not ntype.strip():
                    continue
                items.append(
                    {
                        "id": str(node.get("id", "")),
                        "type": ntype.strip(),
                        "title": str(node.get("title") or ""),
                        "mode": node.get("mode", 0),
                        "properties": node.get("properties") if isinstance(node.get("properties"), dict) else {},
                        "widgets_values": node.get("widgets_values"),
                        "inputs": node.get("inputs"),
                    }
                )

        _collect(workflow.get("nodes"))
        if isinstance(subgraphs, list):
            for sg in subgraphs:
                if isinstance(sg, dict):
                    _collect(sg.get("nodes"))
    else:
        for node_id, node in workflow.items():
            if not isinstance(node, dict) or not isinstance(node.get("class_type"), str):
                continue
            meta = node.get("_meta") if isinstance(node.get("_meta"), dict) else {}
            props = node.get("properties") if isinstance(node.get("properties"), dict) else {}
            if not props and isinstance(meta.get("models"), list):
                props = {"models": meta["models"]}
            items.append(
                {
                    "id": str(node_id),
                    "type": node["class_type"].strip(),
                    "title": str(meta.get("title") or ""),
                    "mode": 0,
                    "properties": props,
                    "widgets_values": None,
                    "inputs": node.get("inputs") if isinstance(node.get("inputs"), dict) else {},
                }
            )
    return items, subgraph_ids


def _looks_like_model_filename(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    clean = val.strip()
    if not clean or len(clean) > 260 or "\n" in clean or "://" in clean:
        return None
    low = clean.lower()
    if low in IGNORED_MODEL_FILENAMES or not low.endswith(MODEL_EXTENSIONS):
        return None
    return clean.replace("\\", "/")


def _infer_dir_from_node(node_type: str, input_key: str = "") -> str:
    k = input_key.lower()
    if k in INPUT_KEY_TO_DIR:
        return INPUT_KEY_TO_DIR[k]
    if node_type in KNOWN_MODEL_LOADERS:
        return KNOWN_MODEL_LOADERS[node_type][0]
    low = f"{node_type} {input_key}".lower()
    if "lora" in low:
        return "loras"
    if "controlnet" in low or "control_net" in low:
        return "controlnet"
    if "upscale" in low or "esrgan" in low:
        return "upscale_models"
    if "clip_vision" in low or "clipvision" in low:
        return "clip_vision"
    if "text_encoder" in low or "clip" in low or "t5" in low:
        return "text_encoders"
    if "vae" in low:
        return "vae"
    if "unet" in low or "diffusion" in low or "gguf" in low:
        return "diffusion_models"
    if "checkpoint" in low or "ckpt" in low:
        return "checkpoints"
    if "ipadapter" in low or "ip_adapter" in low:
        return "ipadapter"
    if "style" in low:
        return "style_models"
    if "embedding" in low:
        return "embeddings"
    return "custom"


def _extract_model_references(
    workflow: dict[str, Any],
    nodes: list[dict[str, Any]],
    wf_format: str,
) -> list[dict[str, Any]]:
    refs: dict[tuple[str, str], dict[str, Any]] = {}

    def _add(
        raw_name: str,
        raw_dir: str,
        *,
        node_type: str,
        url: str = "",
        size_bytes: int | None = None,
        source: str = "heuristic",
        priority: int = 1,
        explicit_dir: bool = False,
    ) -> None:
        try:
            rel_name = sanitize_rel_model_path(raw_name)
        except ValueError:
            return
        canon_dir, orig_dir = normalize_model_directory(raw_dir)
        if not canon_dir:
            canon_dir = _infer_dir_from_node(node_type)
        # Merge cross-mapped directories under the preferred directory when matching same basename/rel_name
        key = (canon_dir, rel_name)
        for alias_dir in CROSSMAP_DIRS.get(canon_dir, (canon_dir,)):
            if (alias_dir, rel_name) in refs:
                key = (alias_dir, rel_name)
                break
        clean_url = ""
        if url:
            try:
                clean_url = validate_download_url(url)
            except ValueError:
                clean_url = ""
        existing = refs.get(key)
        if existing is None:
            refs[key] = {
                "name": rel_name.rsplit("/", 1)[-1],
                "rel_name": rel_name,
                "directory": canon_dir,
                "original_directory": orig_dir if orig_dir and orig_dir != canon_dir else "",
                "explicit_dir": explicit_dir,
                "url": clean_url,
                "size_bytes": size_bytes,
                "source": source if clean_url else "unresolved",
                "priority": priority,
                "used_by_nodes": [node_type] if node_type else [],
            }
        else:
            if node_type and node_type not in existing["used_by_nodes"]:
                existing["used_by_nodes"].append(node_type)
            if clean_url and (not existing["url"] or priority > existing["priority"]):
                existing["url"] = clean_url
                existing["source"] = source
                existing["priority"] = priority
            if size_bytes and not existing["size_bytes"]:
                existing["size_bytes"] = size_bytes
            if explicit_dir and not existing["explicit_dir"] and canon_dir != "custom":
                existing["directory"] = canon_dir
                existing["explicit_dir"] = True

    # 1. Embedded extra.models (workflow-level metadata)
    extra = workflow.get("extra") if isinstance(workflow.get("extra"), dict) else {}
    for entry in extra.get("models", []) if isinstance(extra.get("models"), list) else []:
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            _add(
                entry["name"],
                str(entry.get("directory") or entry.get("folder") or ""),
                node_type="",
                url=str(entry.get("url") or ""),
                size_bytes=_parse_human_size(entry.get("size")),
                source="workflow_metadata",
                priority=10,
                explicit_dir=bool(entry.get("directory")),
            )

    # 2. Node-level properties.models (modern ComfyUI templates & exported graphs)
    for node in nodes:
        ntype = node["type"]
        if ntype in VIRTUAL_NODE_TYPES:
            continue
        props = node["properties"]
        prop_models = props.get("models") if isinstance(props.get("models"), list) else []
        for entry in prop_models:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                _add(
                    entry["name"],
                    str(entry.get("directory") or entry.get("folder") or ""),
                    node_type=ntype,
                    url=str(entry.get("url") or ""),
                    size_bytes=_parse_human_size(entry.get("size")),
                    source="workflow_metadata",
                    priority=10,
                    explicit_dir=bool(entry.get("directory")),
                )

        # 3. Node inputs (API format dict)
        if wf_format == "api" and isinstance(node["inputs"], dict):
            for key, val in node["inputs"].items():
                if key.lower() in IGNORED_INPUT_KEYS:
                    continue
                fname = _looks_like_model_filename(val)
                if fname:
                    _add(
                        fname,
                        _infer_dir_from_node(ntype, key),
                        node_type=ntype,
                        source="node_input",
                        priority=2,
                        explicit_dir=key.lower() in INPUT_KEY_TO_DIR or ntype in KNOWN_MODEL_LOADERS,
                    )

        # 4. Node widgets_values (graph format)
        wv = node["widgets_values"]
        if isinstance(wv, list):
            loader_spec = KNOWN_MODEL_LOADERS.get(ntype)
            checked_indices: set[int] = set()
            if loader_spec is not None:
                default_dir, indices = loader_spec
                for idx in indices:
                    if idx < len(wv):
                        checked_indices.add(idx)
                        fname = _looks_like_model_filename(wv[idx])
                        if fname:
                            _add(
                                fname,
                                default_dir,
                                node_type=ntype,
                                source="node_widget",
                                priority=3,
                                explicit_dir=True,
                            )
            # Support rgthree Power Lora Loader entries & general fallback strings
            for idx, val in enumerate(wv):
                if idx in checked_indices:
                    continue
                if isinstance(val, dict) and isinstance(val.get("lora"), str):
                    if val.get("on", True) is False:
                        continue
                    fname = _looks_like_model_filename(val["lora"])
                    if fname:
                        _add(fname, "loras", node_type=ntype, source="node_widget", priority=3, explicit_dir=True)
                else:
                    fname = _looks_like_model_filename(val)
                    if fname:
                        _add(
                            fname,
                            _infer_dir_from_node(ntype),
                            node_type=ntype,
                            source="node_widget",
                            priority=1,
                            explicit_dir=False,
                        )
        elif isinstance(wv, dict):
            for key, val in wv.items():
                if key.lower() in IGNORED_INPUT_KEYS:
                    continue
                fname = _looks_like_model_filename(val)
                if fname:
                    _add(
                        fname,
                        _infer_dir_from_node(ntype, key),
                        node_type=ntype,
                        source="node_widget",
                        priority=2,
                        explicit_dir=key.lower() in INPUT_KEY_TO_DIR,
                    )

    return list(refs.values())


def scan_workflow(
    config: FrameworkConfig,
    workflow: dict[str, Any],
    *,
    workflow_name: str = "workflow.json",
    workflow_format: str | None = None,
    source_kind: str = "json",
    workflow_rel_path: str = "",
    installed_node_types: set[str] | None = None,
    registry: RegistryIndex | None = None,
    auto_fetch_registry: bool = False,
    bundle_lock: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Scan a ComfyUI workflow for missing/installed custom nodes and models."""
    wf_format = workflow_format or ("graph" if is_graph_workflow(workflow) else "api")
    if wf_format not in ("graph", "api"):
        raise ValueError("不支持的工作流格式")

    drive_root = config.drive_root
    models_root = drive_root / "models"
    custom_nodes_dir = drive_root / "custom_nodes"
    if not custom_nodes_dir.is_dir() and (config.comfyui_dir / "custom_nodes").is_dir():
        custom_nodes_dir = config.comfyui_dir / "custom_nodes"

    reg = registry or RegistryIndex(drive_root, custom_nodes_dir)
    reg.load(auto_fetch=auto_fetch_registry)

    installed_cn = index_installed_custom_nodes(custom_nodes_dir)
    model_index = index_drive_models(models_root)
    known_core = discover_comfyui_core_nodes(config.comfyui_dir) | reg.core_node_types
    live_nodes = set(installed_node_types or ())
    has_live_nodes = bool(live_nodes)

    flat_nodes, subgraph_ids = _iter_workflow_nodes(workflow, wf_format)
    warnings: list[str] = []
    if not has_live_nodes:
        warnings.append("当前未连接运行中的 ComfyUI 节点注册表，已基于内置核心节点列表、已安装目录与 ComfyUI-Manager 索引进行静态识别。")

    # Collect per-node-type hints
    node_hints: dict[str, dict[str, Any]] = {}
    for node in flat_nodes:
        ntype = node["type"]
        if ntype in VIRTUAL_NODE_TYPES:
            continue
        if _UUID_RE.match(ntype) or ntype.lower() in subgraph_ids:
            continue
        props = node["properties"]
        cnr_id = str(props.get("cnr_id") or "").strip()
        aux_id = str(props.get("aux_id") or "").strip()
        ver = str(props.get("ver") or "").strip()
        hint = node_hints.setdefault(
            ntype,
            {"node_type": ntype, "cnr_id": "", "aux_id": "", "ver": "", "count": 0},
        )
        hint["count"] += 1
        if cnr_id and not hint["cnr_id"]:
            hint["cnr_id"] = cnr_id
        if aux_id and not hint["aux_id"]:
            hint["aux_id"] = aux_id
        if ver and not hint["ver"]:
            hint["ver"] = ver

    # Resolve each non-core node type into a repo pack (or unresolved item)
    repo_groups: dict[str, dict[str, Any]] = {}
    unresolved_nodes: list[dict[str, Any]] = []
    core_count = 0

    def _is_repo_installed(repo_url: str, cnr: str = "") -> dict[str, Any] | None:
        rk = repo_key(repo_url)
        dname = repo_url.rsplit("/", 1)[-1]
        return (
            installed_cn["by_repo_key"].get(rk)
            or installed_cn["by_dir"].get(dname.lower())
            or (installed_cn["by_cnr_id"].get(cnr.lower()) if cnr else None)
        )

    for ntype, hint in sorted(node_hints.items()):
        cnr_id = hint["cnr_id"]
        aux_id = hint["aux_id"]
        if cnr_id.lower() == "comfy-core":
            core_count += 1
            continue

        is_in_live = has_live_nodes and ntype in live_nodes
        is_in_core = ntype in known_core
        has_explicit_pkg = bool(aux_id or cnr_id)

        # Do not let third-party repos shadowing built-in names hijack ComfyUI core nodes
        # when the workflow did not declare an explicit aux_id/cnr_id for the node.
        if is_in_core and not has_explicit_pkg:
            core_count += 1
            continue

        # Resolve candidate repo via aux_id -> cnr_id -> extension-node-map
        resolved_meta: dict[str, Any] | None = None
        resolve_source = ""

        if aux_id and _OWNER_REPO_RE.match(aux_id):
            ref = normalize_repo_url(aux_id)
            if ref and repo_key(ref) not in CORE_REPO_KEYS:
                resolved_meta = reg.repo_meta.get(repo_key(ref)) or {
                    "repo_url": ref,
                    "title": ref.rsplit("/", 1)[-1],
                    "author": aux_id.split("/", 1)[0],
                    "description": "",
                    "cnr_id": cnr_id,
                }
                resolve_source = "workflow_aux_id"

        if resolved_meta is None and cnr_id:
            meta = reg.cnr_id_to_repo.get(cnr_id.lower())
            if meta:
                resolved_meta = meta
                resolve_source = "workflow_cnr_id"

        if resolved_meta is None:
            candidates = reg.node_to_repos.get(ntype) or []
            if candidates:
                installed_match = next(
                    (c for c in candidates if _is_repo_installed(c["repo_url"], cnr_id) is not None),
                    None,
                )
                if installed_match is not None:
                    resolved_meta = installed_match
                    resolve_source = "manager_registry"
                elif not is_in_live:
                    # Prefer official custom-node-list entries when multiple repos declare the same node name.
                    listed_match = next((c for c in candidates if c.get("in_node_list")), None)
                    resolved_meta = listed_match or candidates[0]
                    resolve_source = "manager_registry"

        if resolved_meta is not None:
            ref = resolved_meta["repo_url"]
            rk = repo_key(ref)
            dname = ref.rsplit("/", 1)[-1]
            local_info = (
                installed_cn["by_repo_key"].get(rk)
                or installed_cn["by_dir"].get(dname.lower())
                or (installed_cn["by_cnr_id"].get(cnr_id.lower()) if cnr_id else None)
            )
            group = repo_groups.get(rk)
            if group is None:
                group = {
                    "id": f"node:{rk}",
                    "name": local_info["name"] if local_info else dname,
                    "title": resolved_meta.get("title") or dname,
                    "repo_url": ref,
                    "cnr_id": cnr_id or resolved_meta.get("cnr_id", ""),
                    "description": resolved_meta.get("description", ""),
                    "source": resolve_source,
                    "node_types": [],
                    "installed": bool(local_info),
                    "loaded_in_comfyui": bool(is_in_live),
                    "has_requirements": bool(local_info and local_info["has_requirements"]),
                    "has_install_py": bool(local_info and local_info["has_install_py"]),
                    "status": "installed" if local_info else "downloadable",
                    "selected": not bool(local_info),
                }
                repo_groups[rk] = group
            group["node_types"].append(ntype)
            if is_in_live:
                group["loaded_in_comfyui"] = True
        elif is_in_live or is_in_core:
            core_count += 1
        elif cnr_id and cnr_id.lower() in installed_cn["by_cnr_id"]:
            local_info = installed_cn["by_cnr_id"][cnr_id.lower()]
            key = f"local:{local_info['name'].lower()}"
            group = repo_groups.setdefault(
                key,
                {
                    "id": f"node:{key}",
                    "name": local_info["name"],
                    "title": local_info["name"],
                    "repo_url": local_info["repo_url"],
                    "cnr_id": cnr_id,
                    "description": "",
                    "source": "installed_local",
                    "node_types": [],
                    "installed": True,
                    "loaded_in_comfyui": bool(is_in_live),
                    "has_requirements": local_info["has_requirements"],
                    "has_install_py": local_info["has_install_py"],
                    "status": "installed",
                    "selected": False,
                },
            )
            group["node_types"].append(ntype)
        else:
            unresolved_nodes.append(
                {
                    "id": f"node:unresolved:{ntype}",
                    "name": cnr_id or ntype,
                    "title": ntype,
                    "repo_url": "",
                    "cnr_id": cnr_id,
                    "description": "未在索引中找到对应仓库，可手动填写 GitHub/GitLab 仓库链接，或在 ComfyUI-Manager 中搜索。",
                    "source": "unresolved",
                    "node_types": [ntype],
                    "installed": False,
                    "loaded_in_comfyui": False,
                    "has_requirements": False,
                    "has_install_py": False,
                    "status": "unresolved",
                    "selected": False,
                }
            )

    # Read env state so we know whether an already-cloned node still has uninstalled requirements
    abi_tag = compute_env_abi_tag(config.environment.mode)
    env_state = read_env_state(config.venv_dir, drive_root, abi_tag)
    installed_reqs = env_state.get("installed_reqs") if isinstance(env_state.get("installed_reqs"), dict) else {}
    failed_nodes = set(env_state.get("failed_nodes") or [])

    node_items: list[dict[str, Any]] = []
    for group in sorted(repo_groups.values(), key=lambda g: (g["installed"], g["name"].lower())):
        reqs_pending = False
        if group["installed"] and group["has_requirements"]:
            req_path = custom_nodes_dir / group["name"] / "requirements.txt"
            if req_path.is_file() and installed_reqs:
                rhash = hashlib.sha256(req_path.read_bytes()).hexdigest()[:16]
                if installed_reqs.get(f"node:{group['name']}") != rhash or group["name"] in failed_nodes:
                    reqs_pending = True
        group["requirements_pending"] = reqs_pending
        if reqs_pending and group["status"] == "installed":
            group["status"] = "reqs_pending"
            group["selected"] = True
        node_items.append(group)
    node_items.extend(unresolved_nodes)

    # Scan & resolve models
    saved_models = {}
    for record in (bundle_lock or {}).get("models") or []:
        if isinstance(record, dict):
            target = str(record.get("rel_name") or record.get("name") or "")
            key = record.get("id") or f"model:{record.get('directory')}/{target}"
            saved_models[key] = record

    raw_models = _extract_model_references(workflow, flat_nodes, wf_format)
    model_items: list[dict[str, Any]] = []
    for ref in sorted(raw_models, key=lambda m: (m["directory"], m["name"].lower())):
        name = ref["name"]
        rel_name = ref["rel_name"]
        directory = ref["directory"]
        url = ref["url"]
        size_bytes = ref["size_bytes"]
        source = ref["source"]
        description = ""
        size_label = _format_size(size_bytes)

        # Look up in model-list.json if URL missing (or to enrich directory/size)
        # A bare registry filename cannot identify a particular nested model.
        reg_hits = reg.models_by_name.get(name.lower()) if "/" not in rel_name else None
        if reg_hits:
            best = next((h for h in reg_hits if h["directory"] == directory), reg_hits[0])
            if not url:
                url = best["url"]
                source = "manager_registry"
            if not size_bytes and best["size_bytes"]:
                size_bytes = best["size_bytes"]
                size_label = best["size_label"] or _format_size(size_bytes)
            if not ref["explicit_dir"] and directory == "custom" and best["directory"] != "custom":
                directory = best["directory"]
            description = best.get("description", "")

        model_id = f"model:{directory}/{rel_name}"
        previous = saved_models.get(model_id)
        if previous and (previous.get("rel_name") or previous.get("name")) == rel_name:
            if previous.get("directory") in MODEL_SUBDIRS:
                directory = previous["directory"]
            if previous.get("url") and (not url or previous.get("source") in ("manual", "bundle_lock")):
                try:
                    url = validate_download_url(str(previous["url"]))
                    source = "bundle_lock"
                except ValueError:
                    pass
        match_status, existing_rel, existing_size = _find_existing_model(model_index, models_root, directory, rel_name)
        if match_status == "installed":
            status = "installed"
            selected = False
        elif match_status == "installed_elsewhere":
            status = "installed_elsewhere"
            selected = False
            warnings.append(f"模型 {name} 在 {existing_rel} 有同名文件，仍缺少 models/{directory}/{rel_name}，请核对。")
        elif url:
            status = "downloadable"
            selected = True
        else:
            status = "unresolved"
            selected = False

        host = urlsplit(url).hostname if url else ""
        model_items.append(
            {
                "id": model_id,
                "name": name,
                "rel_name": rel_name,
                "directory": directory,
                "original_directory": ref["original_directory"],
                "target_rel_path": f"{directory}/{rel_name}",
                "url": url,
                "host": host or "",
                "size_bytes": existing_size if status == "installed" else size_bytes,
                "size_label": _format_size(existing_size) if status == "installed" else size_label,
                "source": source if url else "unresolved",
                "description": description,
                "used_by_nodes": ref["used_by_nodes"],
                "status": status,
                "existing_rel_path": existing_rel,
                "selected": selected,
            }
        )

    clean_name = safe_workflow_filename(workflow_name)
    slug = (bundle_lock or {}).get("slug") or workflow_slug(workflow_rel_path or clean_name)
    summary = {
        "total_nodes": len(flat_nodes),
        "core_nodes": core_count,
        "custom_nodes_installed": sum(1 for n in node_items if n["status"] == "installed"),
        "custom_nodes_reqs_pending": sum(1 for n in node_items if n["status"] == "reqs_pending"),
        "custom_nodes_downloadable": sum(1 for n in node_items if n["status"] == "downloadable"),
        "custom_nodes_unresolved": sum(1 for n in node_items if n["status"] == "unresolved"),
        "models_installed": sum(1 for m in model_items if m["status"] == "installed"),
        "models_elsewhere": sum(1 for m in model_items if m["status"] == "installed_elsewhere"),
        "models_downloadable": sum(1 for m in model_items if m["status"] == "downloadable"),
        "models_unresolved": sum(1 for m in model_items if m["status"] == "unresolved"),
        "missing_total": sum(1 for n in node_items if n["status"] != "installed")
        + sum(1 for m in model_items if m["status"] != "installed"),
        "downloadable_total": sum(1 for n in node_items if n["status"] in ("downloadable", "reqs_pending"))
        + sum(1 for m in model_items if m["status"] == "downloadable"),
    }

    return {
        "workflow_name": clean_name,
        "workflow_rel_path": workflow_rel_path,
        "bundle_slug": slug,
        "workflow_format": wf_format,
        "source_kind": source_kind,
        "workflow_sha256": workflow_sha256(workflow),
        "nodes": node_items,
        "models": model_items,
        "model_categories": list(MODEL_SUBDIRS),
        "summary": summary,
        "warnings": warnings,
        "registry": reg.status(),
        "workflow_json": workflow,
    }


def _safe_workflow_rel_path(workflows_dir: Path, rel_path: str) -> Path:
    clean = (rel_path or "").strip().replace("\\", "/")
    if not clean or clean.startswith("/") or ":" in clean.split("/", 1)[0]:
        raise ValueError("无效的工作流相对路径")
    rel = Path(clean)
    if rel.is_absolute() or rel.anchor or ".." in rel.parts or any(p.startswith(".") for p in rel.parts):
        raise ValueError("无效的工作流相对路径")
    root = workflows_dir.resolve()
    target = (root / rel).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError("工作流路径越界")
    return target


_PRIVATE_QUERY_KEYS = {
    "token", "api_key", "apikey", "api-key", "access_token", "authorization",
    "password", "secret", "signature", "sig", "key-pair-id", "policy",
}


def _public_url(raw: str) -> str:
    """Remove credentials from links persisted to shared storage."""
    try:
        parts = urlsplit(expand_model_url_shorthand(raw))
        if parts.scheme not in ("http", "https") or not parts.hostname:
            return ""
        pairs = parse_qsl(parts.query, keep_blank_values=True)
        kept = [(k, v) for k, v in pairs if k.lower() not in _PRIVATE_QUERY_KEYS
                and not k.lower().startswith(("x-amz-", "x-goog-"))]
        query = parts.query if len(kept) == len(pairs) else urlencode(kept)
        return parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1], query=query, fragment="").geturl()
    except ValueError:
        return ""


def _workflow_for_drive(value: Any) -> Any:
    # Work on a copy so in-memory links for the current download still work.
    if isinstance(value, list):
        return [_workflow_for_drive(v) for v in value]
    if isinstance(value, dict):
        result = {}
        for key, v in value.items():
            if (key.lower() in {"url", "download_url", "repo_url", "model_url"}
                    and isinstance(v, str) and v.strip().lower().startswith(("http://", "https://"))):
                result[key] = _public_url(v.strip())
            else:
                result[key] = _workflow_for_drive(v)
        return result
    return value


def save_workflow_to_drive(
    drive_root: Path,
    workflow: dict[str, Any],
    workflow_name: str,
    *,
    workflow_rel_path: str = "",
    overwrite: bool = False,
) -> tuple[Path, str]:
    """Save workflow JSON into MyDrive/Colab_ComfyUI/user/default/workflows/ safely."""
    workflow = _workflow_for_drive(workflow)
    wf_dir = drive_root / "user" / "default" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)

    if workflow_rel_path.strip():
        target = _safe_workflow_rel_path(wf_dir, workflow_rel_path)
    else:
        target = wf_dir / safe_workflow_filename(workflow_name)

    if target.is_file() and not overwrite:
        try:
            existing_data = json.loads(target.read_text(encoding="utf-8-sig"))
            if isinstance(existing_data, dict) and workflow_sha256(existing_data) == workflow_sha256(workflow):
                return target, target.relative_to(wf_dir).as_posix()
        except (OSError, ValueError):
            pass
        stem = target.stem
        suffix = target.suffix or ".json"
        for idx in range(2, 1000):
            candidate = target.with_name(f"{stem}-{idx}{suffix}")
            if not candidate.exists():
                target = candidate
                break
        else:
            raise FileExistsError("工作流同名副本过多，请另存为其他名称")

    target.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(target, workflow)
    return target, target.relative_to(wf_dir).as_posix()


def _refresh_bundles_index(bundles_dir: Path) -> None:
    entries: list[dict[str, Any]] = []
    if bundles_dir.is_dir():
        for child in sorted(bundles_dir.iterdir(), key=lambda p: p.name):
            if not child.is_dir() or child.name.startswith("."):
                continue
            lock = read_json_dict(child / "env_lock.json")
            if not lock:
                continue
            entries.append(
                {
                    "slug": child.name,
                    "workflow_name": lock.get("workflow_name", ""),
                    "workflow_rel_path": lock.get("workflow_rel_path", ""),
                    "workflow_sha256": lock.get("workflow_sha256", ""),
                    "saved_at": lock.get("saved_at", ""),
                    "abi_tag": (lock.get("environment") or {}).get("abi_tag", ""),
                    "snapshot_file": (lock.get("environment") or {}).get("snapshot_file", ""),
                    "custom_node_count": len(lock.get("custom_nodes") or []),
                    "model_count": len(lock.get("models") or []),
                }
            )
    entries.sort(key=lambda e: e.get("saved_at", ""), reverse=True)
    write_json_atomic(bundles_dir / "index.json", {"updated_at": _iso_now(), "bundles": entries})


def _bundle_slugs(rel: str) -> list[str]:
    # A legacy nested bundle may already occupy the root-level slug.
    slug = workflow_slug(rel)
    legacy = workflow_slug(Path(rel).name)
    suffix = hashlib.sha256(rel.encode()).hexdigest()[:12]
    return [slug, legacy] if slug != legacy else [slug, f"{slug}-{suffix}"]


def find_workflow_lock(drive_root: Path, rel: str) -> dict[str, Any]:
    rel = Path(rel.replace("\\", "/")).as_posix()
    for slug in _bundle_slugs(rel):
        lock = read_json_dict(drive_root / "env" / "workflow_bundles" / slug / "env_lock.json")
        if lock.get("workflow_rel_path") == rel:
            return lock
    return {}


def save_workflow_bundle(
    config: FrameworkConfig,
    workflow: dict[str, Any],
    *,
    workflow_name: str,
    workflow_rel_path: str = "",
    scan_nodes: list[dict[str, Any]] | None = None,
    scan_models: list[dict[str, Any]] | None = None,
    include_packages_lock: bool = True,
) -> dict[str, Any]:
    """Archive workflow JSON together with its environment lock & requirements.lock.txt on Drive."""
    drive_root = config.drive_root
    bundles_dir = drive_root / "env" / "workflow_bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)

    clean_name = safe_workflow_filename(workflow_name)
    workflow = _workflow_for_drive(workflow)
    workflow_rel_path = Path((workflow_rel_path or clean_name).replace("\\", "/")).as_posix()
    slugs = _bundle_slugs(workflow_rel_path)
    old = find_workflow_lock(drive_root, workflow_rel_path)
    slug = old.get("slug") if old.get("slug") in slugs else slugs[0]
    bundle_dir = bundles_dir / slug
    previous_rel = read_json_dict(bundle_dir / "env_lock.json").get("workflow_rel_path")
    if previous_rel and previous_rel != workflow_rel_path:
        if "/" in workflow_rel_path or slug != slugs[0]:
            raise FileExistsError("已有清单属于另一工作流，未覆盖")
        slug = slugs[1]
        bundle_dir = bundles_dir / slug
        if bundle_dir.exists():
            raise FileExistsError("已有清单属于另一工作流，未覆盖")
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # Save workflow copy inside the bundle directory (keeping the folder self-contained).
    wf_copy = bundle_dir / "workflow.json"
    write_json_atomic(wf_copy, workflow)

    custom_nodes_dir = drive_root / "custom_nodes"
    installed_cn = index_installed_custom_nodes(custom_nodes_dir)
    node_records: list[dict[str, Any]] = []
    for item in scan_nodes or []:
        name = str(item.get("name") or "").strip()
        local_info = installed_cn["by_dir"].get(name.lower()) if name else None
        req_sha = ""
        commit = ""
        if local_info is not None:
            p = local_info["path"]
            commit = _read_git_head_commit(p)
            req_file = p / "requirements.txt"
            if req_file.is_file():
                req_sha = hashlib.sha256(req_file.read_bytes()).hexdigest()[:16]
        node_records.append(
            {
                "id": item.get("id", ""),
                "name": name,
                "title": str(item.get("title") or name),
                "repo_url": normalize_repo_url(str(item.get("repo_url") or "")),
                "source": str(item.get("source") or ""),
                "cnr_id": str(item.get("cnr_id") or ""),
                "commit": commit,
                "installed": bool(local_info),
                "has_requirements": bool(local_info and local_info["has_requirements"]),
                "requirements_sha256": req_sha,
                "has_install_py": bool(local_info and local_info["has_install_py"]),
                "node_types": list(item.get("node_types") or []),
            }
        )

    model_index = index_drive_models(drive_root / "models")
    model_records: list[dict[str, Any]] = []
    for item in scan_models or []:
        directory = str(item.get("directory") or "custom")
        rel_name = str(item.get("rel_name") or item.get("name") or "")
        if not rel_name:
            continue
        match_status, existing_rel, existing_size = _find_existing_model(
            model_index, drive_root / "models", directory, rel_name
        )
        # Never persist secrets in bundle URLs (strip query string for civitai token safety).
        raw_url = str(item.get("url") or "")
        safe_url = _public_url(raw_url) if raw_url else ""
        model_records.append(
            {
                "id": item.get("id") or f"model:{directory}/{rel_name}",
                "name": rel_name.rsplit("/", 1)[-1],
                "rel_name": rel_name,
                "directory": directory,
                "rel_path": existing_rel if match_status == "installed" else f"{directory}/{rel_name}",
                "url": safe_url,
                "size_bytes": existing_size or item.get("size_bytes"),
                "installed": match_status == "installed",
                "source": str(item.get("source") or ""),
            }
        )

    venv_py = venv_python_path(config.venv_dir)
    abi_tag = compute_env_abi_tag(config.environment.mode)
    state = read_env_state(config.venv_dir, drive_root, abi_tag)
    archive = find_snapshot_archive(drive_root / "env" / "venv_snapshots", abi_tag)

    lock_lines_written = False
    if include_packages_lock and venv_py.is_file():
        pkgs = collect_installed_packages(venv_py)
        if pkgs:
            lock_txt = "".join(f"{name}=={ver}\n" for name, ver in sorted(pkgs.items()))
            tmp = bundle_dir / ".requirements.lock.txt.tmp"
            try:
                tmp.write_text(lock_txt, encoding="utf-8")
                tmp.replace(bundle_dir / "requirements.lock.txt")
                lock_lines_written = True
            finally:
                tmp.unlink(missing_ok=True)

    env_lock = {
        "schema_version": 1,
        "slug": slug,
        "workflow_name": clean_name,
        "workflow_rel_path": workflow_rel_path or clean_name,
        "workflow_sha256": workflow_sha256(workflow),
        "saved_at": _iso_now(),
        "environment": {
            "mode": config.environment.mode,
            "abi_tag": abi_tag,
            "snapshot_file": archive.name if archive else None,
            "snapshot_rel_path": f"env/venv_snapshots/{archive.name}" if archive else None,
            "packages_fingerprint": compute_venv_packages_fingerprint(config.venv_dir),
            "requirements_fingerprint": state.get("fingerprint", ""),
            "comfyui_commit": _read_git_head_commit(config.comfyui_dir),
            "venv_present": venv_py.is_file(),
            "requirements_lock_file": "requirements.lock.txt" if lock_lines_written else None,
        },
        "custom_nodes": node_records,
        "models": model_records,
    }
    write_json_atomic(bundle_dir / "env_lock.json", env_lock)
    _refresh_bundles_index(bundles_dir)
    return {
        "slug": slug,
        "bundle_rel_path": f"env/workflow_bundles/{slug}",
        "workflow_rel_path": env_lock["workflow_rel_path"],
        "env_lock": env_lock,
    }


def list_workflows_and_bundles(config: FrameworkConfig) -> dict[str, Any]:
    """List saved workflows in user/default/workflows/ and archived bundles in env/workflow_bundles/."""
    drive_root = config.drive_root
    wf_dir = drive_root / "user" / "default" / "workflows"
    bundles_dir = drive_root / "env" / "workflow_bundles"

    bundles_by_rel: dict[str, dict[str, Any]] = {}
    bundles_by_slug: dict[str, dict[str, Any]] = {}
    bundles_list: list[dict[str, Any]] = []
    if bundles_dir.is_dir():
        for child in sorted(bundles_dir.iterdir(), key=lambda p: p.name):
            if not child.is_dir() or child.name.startswith("."):
                continue
            lock = read_json_dict(child / "env_lock.json")
            if not lock:
                continue
            summary = {
                "slug": child.name,
                "bundle_rel_path": f"env/workflow_bundles/{child.name}",
                "workflow_name": lock.get("workflow_name", ""),
                "workflow_rel_path": lock.get("workflow_rel_path", ""),
                "workflow_sha256": lock.get("workflow_sha256", ""),
                "saved_at": lock.get("saved_at", ""),
                "abi_tag": (lock.get("environment") or {}).get("abi_tag", ""),
                "snapshot_file": (lock.get("environment") or {}).get("snapshot_file", ""),
                "has_requirements_lock": bool((lock.get("environment") or {}).get("requirements_lock_file")),
                "custom_node_count": len(lock.get("custom_nodes") or []),
                "model_count": len(lock.get("models") or []),
            }
            bundles_list.append(summary)
            if not summary["workflow_rel_path"]:
                bundles_by_slug[child.name] = summary
            if summary["workflow_rel_path"]:
                bundles_by_rel[summary["workflow_rel_path"]] = summary

    workflows: list[dict[str, Any]] = []
    if wf_dir.is_dir():
        for fpath in sorted(wf_dir.rglob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                rel = fpath.relative_to(wf_dir).as_posix()
            except ValueError:
                continue
            if any(part.startswith(".") for part in Path(rel).parts):
                continue
            try:
                st = fpath.stat()
                if st.st_size > MAX_WORKFLOW_BYTES:
                    continue
                data = json.loads(fpath.read_text(encoding="utf-8-sig"))
                if not (is_graph_workflow(data) or is_api_workflow(data)):
                    continue
                sha = workflow_sha256(data)
            except (OSError, ValueError):
                continue
            bundle = bundles_by_rel.get(rel) or bundles_by_slug.get(workflow_slug(rel))
            is_new = bundle is None
            is_modified = bool(bundle is not None and bundle.get("workflow_sha256") != sha)
            workflows.append(
                {
                    "name": fpath.name,
                    "rel_path": rel,
                    "size_bytes": st.st_size,
                    "modified_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(st.st_mtime)),
                    "sha256": sha,
                    "is_new": is_new,
                    "is_modified": is_modified,
                    "bundle_slug": bundle["slug"] if bundle else None,
                    "bundle_saved_at": bundle["saved_at"] if bundle else None,
                }
            )

    bundles_list.sort(key=lambda b: b.get("saved_at", ""), reverse=True)
    return {
        "workflows": workflows,
        "bundles": bundles_list,
        "new_count": sum(1 for w in workflows if w["is_new"]),
        "modified_count": sum(1 for w in workflows if w["is_modified"]),
    }


def load_saved_workflow(config: FrameworkConfig, rel_path: str) -> tuple[dict[str, Any], str, str]:
    wf_dir = config.drive_root / "user" / "default" / "workflows"
    target = _safe_workflow_rel_path(wf_dir, rel_path)
    if not target.is_file():
        raise FileNotFoundError(f"工作流不存在: {rel_path}")
    wf, fmt, _ = extract_workflow_from_bytes(target.read_bytes(), target.name)
    return wf, fmt, target.relative_to(wf_dir).as_posix()


def load_bundle_workflow(config: FrameworkConfig, slug: str) -> tuple[dict[str, Any], str, dict[str, Any]]:
    clean_slug = (slug or "").strip()
    if not clean_slug or "/" in clean_slug or "\\" in clean_slug or ".." in clean_slug or clean_slug.startswith("."):
        raise ValueError("无效的工作流清单标识")
    bundle_dir = (config.drive_root / "env" / "workflow_bundles" / clean_slug).resolve()
    root = (config.drive_root / "env" / "workflow_bundles").resolve()
    if not bundle_dir.is_relative_to(root) or not bundle_dir.is_dir():
        raise FileNotFoundError(f"未找到工作流清单包: {clean_slug}")
    lock = read_json_dict(bundle_dir / "env_lock.json")
    wf_path = bundle_dir / "workflow.json"
    if not wf_path.is_file():
        raise FileNotFoundError(f"清单包缺少 workflow.json: {clean_slug}")
    wf, fmt, _ = extract_workflow_from_bytes(wf_path.read_bytes(), lock.get("workflow_name") or "workflow.json")
    return wf, fmt, lock
