# Third-Party Open Source Notices / 第三方开源项目声明

本项目除原创代码外，在仓库内集成了一个 MIT 协议的开源项目，并在 Google Colab 运行时按需下载或调用了若干开源软件。本仓库**不包含、不分发**任何 ComfyUI / ComfyUI-Manager 源码或 `.safetensors` / `.ckpt` 模型权重。

---

## 1. 仓库内集成与改编的项目（Vendored & Adapted）

### AI Image Studio (`burnerous/ai-image-studio`)

- **仓库地址**：https://github.com/burnerous/ai-image-studio
- **作者 / 版权**：Copyright (c) 2026 burnerous
- **版本**：`0.2.0`
- **许可证**：MIT License（完整许可证副本保留在 [integrations/ai-image-studio/LICENSE](integrations/ai-image-studio/LICENSE)）
- **存放路径**：`integrations/ai-image-studio/`
- **集成方式与主要改动**（相较上游 `0.2.0`）：
  1. `packages/server/build.mjs` & `packages/server/src/defaults.ts`：构建时从本机 `configs/drive_manifest.json` 注入 `colab_tunnel.launch_url`（避免在源码中硬编码个人 Google Drive 链接），并将默认说明对齐本项目的 `colab_comfyui.ipynb` 与 `Studio_Bridge.bat`。
  2. `packages/server/src/probe.ts`：对 `http_comfy` 后端改为流式读取 `/system_stats`（上限 256 KB）并校验 `system` 对象与 `devices` 数组，防止 HTTP 200 登录/错误页误判在线；遇到 `HTTP 401` 时提示通过 `Studio_Bridge.bat` 连接。
  3. `packages/ui/src/components/Onboarding.tsx`、`BackendControls.tsx`、`packages/ui/src/tabs/CreateTab.tsx`：移除强制引导导入 Krea-2 预设包与旧 4 格启动清单，与本项目「单格启动、不自动下载模型」的行为一致。
  4. `plugin-bundle/skills/ai-image-studio/SKILL.md`、`README.md`、`docs/colab-guide.md`、`docs/getting-started.md`：更新 Colab 接入指引、`COMFY_AUTH_PASSWORD` 与 `Studio_Bridge.bat` 认证流程及安全文件名归档要求。
  5. `packages/server/test/` & `packages/ui/test/`：同步更新并新增上述改动的自动化回归测试。

#### 原项目 MIT 许可证全文

```text
MIT License

Copyright (c) 2026 burnerous

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. 运行时动态拉取 / 调用的开源项目（Not Vendored）

以下项目**未打包进本仓库**，仅在用户运行 Google Colab Notebook 或本机执行 `npm ci` 时由对应官方源按需安装或调用，其版权与许可证均归各自原作者所有：

| 项目 | 仓库 / 官网 | 许可证 | 在本项目中的用途 |
| :--- | :--- | :--- | :--- |
| **ComfyUI** | https://github.com/Comfy-Org/ComfyUI | GPL-3.0 | 核心节点式生成引擎（在 Colab 运行时 `git clone`） |
| **ComfyUI-Manager** | https://github.com/Comfy-Org/ComfyUI-Manager | GPL-3.0 | 可选自定义节点与模型管理器（按需克隆至 Google Drive `custom_nodes/`） |
| **cloudflared** | https://github.com/cloudflare/cloudflared | Apache-2.0 | 默认 HTTPS / WebSocket 远程隧道客户端（Quick / Named Tunnel） |
| **pyngrok / ngrok** | https://github.com/alexdlaird/pyngrok | MIT（Python 封装） | 可选备选隧道客户端（仅当 `TUNNEL=ngrok` 时安装） |
| **uv** | https://github.com/astral-sh/uv | Apache-2.0 / MIT | Colab 端高速 Python 虚拟环境与依赖安装工具 |
| **zstd** | https://github.com/facebook/zstd | BSD-3-Clause / GPL-2.0 | 虚拟环境快照 `.tar.zst` 压缩与解压 |
| **aria2** | https://github.com/aria2/aria2 | GPL-2.0 | `download_models.ipynb` 多线程直链/Civitai 下载 |
| **huggingface_hub** | https://github.com/huggingface/huggingface_hub | Apache-2.0 | `download_models.ipynb` 从 Hugging Face 拉取模型 |
| **aiohttp** | https://github.com/aio-libs/aiohttp | Apache-2.0 | `auth_proxy.py` 复用 ComfyUI 环境内的 `aiohttp` 提供可选 HTTP/WS Basic Auth 反向代理 |
