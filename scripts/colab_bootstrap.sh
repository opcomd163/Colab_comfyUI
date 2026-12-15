#!/usr/bin/env bash
set -euo pipefail

# Google Colab / Linux one-click ComfyUI launcher wrapper
DRIVE_MOUNT="${COMFY_DRIVE_MOUNT:-/content/drive}"
DRIVE_ROOT_NAME="${COMFY_DRIVE_ROOT:-Colab_ComfyUI}"
RUNTIME_ROOT="${COMFY_RUNTIME_ROOT:-/content/comfyui_runtime}"

if [[ -d "${DRIVE_MOUNT}/MyDrive/${DRIVE_ROOT_NAME}/framework" ]]; then
  SRC_FRAMEWORK="${DRIVE_MOUNT}/MyDrive/${DRIVE_ROOT_NAME}/framework"
elif [[ -d "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/src/colab_comfyui" ]]; then
  SRC_FRAMEWORK="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
else
  echo "[ERROR] 未找到框架目录。请先运行本地 一键同步到云盘.bat 将框架同步至 MyDrive/${DRIVE_ROOT_NAME}/framework" >&2
  exit 1
fi

LOCAL_FRAMEWORK="${RUNTIME_ROOT}/framework"
mkdir -p "${LOCAL_FRAMEWORK}"
if [[ "${SRC_FRAMEWORK}" != "${LOCAL_FRAMEWORK}" ]]; then
  cp -ru "${SRC_FRAMEWORK}/." "${LOCAL_FRAMEWORK}/"
fi

export PYTHONPATH="${LOCAL_FRAMEWORK}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec python3 -m colab_comfyui.cli \
  --config "${LOCAL_FRAMEWORK}/configs/comfyui.config.json" \
  serve \
  --drive-mount "${DRIVE_MOUNT}" \
  --drive-root "${DRIVE_ROOT_NAME}" \
  --runtime-root "${RUNTIME_ROOT}" \
  "$@"
