# Colab_comfyUI

面向 **AI Agent 与个人创作者** 的 **Google Colab ComfyUI 一键部署与远程穿透框架**：在 Colab GPU 上运行 ComfyUI，将环境快照、模型、LoRA、自定义节点、工作流与成品持久化在 **Google Drive**，并通过加密隧道（Cloudflare Tunnel / 可选 ngrok）接入**本机浏览器**或 **Antigravity 原生插件 [AI Image Studio](https://github.com/burnerous/ai-image-studio)**。

> [!IMPORTANT]
> - **本仓库不包含、不分发**任何 ComfyUI / ComfyUI-Manager 源码及 `.safetensors` / `.ckpt` 模型权重。
> - **合规提醒**：依据 Google Colab 官方 FAQ，**免费档（无正向计算单元余额）禁止**绕过 Notebook 通过外部 Web UI / 隧道交互；请务必在 **Colab Pro / Pro+ / Pay-As-You-Go 且保持计算单元余额 > 0** 的前提下仅限个人交互式创作使用，禁止对外公开托管、Deepfake、多账号绕限或挖矿。

---

## 架构总览

```mermaid
flowchart LR
    GD["Google Drive<br/>MyDrive/Colab_ComfyUI<br/>(env 快照 / models / nodes / workflows / output)"]
    COLAB["Google Colab GPU<br/>ComfyUI (:8188) + 增量 .venv (本地 SSD)"]
    AUTH["可选 Basic Auth 代理<br/>auth_proxy.py (:8189)<br/>HTTP + WebSocket"]
    TUN["Cloudflare Tunnel / ngrok<br/>https://*.trycloudflare.com"]
    BRIDGE["本机可选桥接<br/>Studio_Bridge.bat (:18188)<br/>自动附加 Basic Auth & 走系统代理"]
    WEB["本机浏览器<br/>ComfyUI 原生画布"]
    AGY["Antigravity 插件<br/>AI Image Studio (MCP App)<br/>画风选卡 / 提示词润色 / 画廊"]

    GD <-->|"symlink / 快照恢复 & 回存"| COLAB
    COLAB <--> AUTH
    AUTH <--> TUN
    TUN <-->|"直接访问 (弹窗输入密码)"| WEB
    TUN <-->|"HTTPS (端到端 TLS)"| BRIDGE
    BRIDGE <-->|"http://127.0.0.1:18188"| AGY
```

---

## 核心特性

1. **双侧一键启动**：
   - **Colab 侧**：打开 `MyDrive/Colab_ComfyUI/notebooks/colab_comfyui.ipynb`，选择 GPU 后运行第 1 格（`Ctrl + F9`），自动完成挂盘 → 验卡 → 目录绑定 → 环境快照恢复 → 启动 ComfyUI → 健康检查 → 建立隧道 → 写入 `runtime/session.json` 并展示直达卡片。
   - **Windows 本机侧**：双击 `一键启动_ComfyUI.bat`，在线时直接打开本机浏览器，离线时自动打开 Colab Notebook 并支持监听或粘贴新隧道链接。
2. **增量虚拟环境快照与自动保存机制**：
   - 默认 `colab_overlay`（`--system-site-packages`）模式，按 `Python 次版本 + PyTorch 版本 + 架构` 生成 ABI 标签并打包 `.tar.zst` 快照至 `env/venv_snapshots/`。
   - **按来源逐项哈希增量安装**：新增自定义节点时只安装新节点/发生变化的 `requirements.txt`，跳过 ComfyUI 核心与已有节点的依赖，**绝不重装已有环境**；`uv` 解包缓存留在 Colab 本地 SSD，避免 Drive FUSE 锁争用；损坏/越界快照自动隔离回退，安装失败不污染云盘快照。
   - **变更自动保存与工作流归档**：通过工作流同步面板安装新依赖后会后台自动更新共享快照；若在 `ComfyUI-Manager` 中安装了新包，守护循环会在变更静默后（以及停止运行时退出前）自动补存快照（无变化直接跳过）。每个工作流还会把自身 JSON、`env_lock.json` 与 `requirements.lock.txt` 归档在 `env/workflow_bundles/<工作流>/`。
3. **工作流依赖自动扫描与图形化按需下载**：
   - 内嵌于 ComfyUI 网页顶栏（**「工作流同步」**按钮，直接访问 `/colab_comfyui/ui`）并与 `download_models.ipynb` 第 3 格（**免费 CPU 预下载模式**）共用同一套图形界面。
   - 支持直接读取当前 ComfyUI 画布、云盘 `user/default/workflows/` 中新增/修改的工作流，以及拖入 `.json` 或带 ComfyUI 元数据的原图 `.png/.webp`。
   - 自动匹配工作流内嵌元数据与 `ComfyUI-Manager` 索引，**跳过已安装节点与云盘已有模型**（含 `diffusion_models ↔ unet`、`text_encoders ↔ clip` 双向映射），所有可下载节点与模型均提供**复选框自由勾选**；无自动链接的项支持手动填写直链或 `hf:作者/仓库/文件`。
   - 面板按模型类别和完整相对路径匹配。若提示「同名文件待核对」，请核对目标子目录。仅保存清单时也会保存手填链接和分类。工作流按相对路径分开归档，旧包仅在路径匹配时复用。建议使用稳定的模型链接，密钥使用专用输入框。新写入的工作流链接会移除常见令牌和签名参数，原有文件不会批量改写。
   - 面板使用 urllib 下载时会核对响应长度和续传范围。缺少可用的版本标识时将从头下载。失败或取消的文件留在 `.downloads/`。如果之前就有损坏的正式模型，先将其移出 `models/` 再重新扫描。重跑 CPU 面板前请等待正在执行的任务完成或先取消。
4. **Google Drive 全资产持久化**：
   - 自动初始化 39 个目录（含 16 类标准模型子目录、`custom_nodes/`、`user/default/workflows/`、`env/workflow_bundles/`、`env/registry_cache/`、`input/`、`output/` 等）。
   - `models/*` 默认采用软链接 + `extra_model_paths.yaml` 双向映射（`diffusion_models ↔ unet`、`text_encoders ↔ clip`），避免重复扫描 Drive FUSE；迁移时同名冲突文件自动保留到 `.migration-*`。
   - 支持可选 `STAGE_MODELS` 将热模型预拷贝到 Colab 本地 SSD，并内置剩余空间保护（默认保留 10 GB）与路径穿越拦截。
5. **隧道高可用与零侵入 Basic Auth 保护**：
   - 默认 `cloudflared`（默认 `http2` 协议并等待隧道注册与边缘探测就绪，亦支持 `auto → http2` 降级、Named Tunnel 自有域名、自动重连守护），可选 `ngrok`。
   - 设置 `COMFY_AUTH_PASSWORD`（推荐存于 Colab Secrets）后启用内置异步 HTTP + WebSocket Basic Auth 反向代理（流式转发自动剔除 `Content-Length`，敏感环境变量不透传给 ComfyUI 子进程）。
   - 配套纯标准库本机桥接 `Studio_Bridge.bat` / `scripts/studio_bridge.py`：先校验 `401 Basic` 再用 `getpass`（强制 TTY、不回显）输入密码，仅白名单转发必要 API 路由，防浏览器 CSRF/重定向，并自动通过 Windows 系统代理（HTTP `CONNECT`）建立端到端 TLS 隧道。
6. **可选集成 Antigravity 原生出图面板（`AI Image Studio`）**：
   - 在 `integrations/ai-image-studio/` 中集成了 [burnerous/ai-image-studio](https://github.com/burnerous/ai-image-studio)（MIT License），并与本底座无缝对接（构建时注入个人 Colab 链接、强化 `/system_stats` JSON 探活、对齐单格启动清单）。
7. **核心零第三方依赖**：本机桥接、CLI、工作流扫描/下载服务、独立面板与同步脚本全部基于 Python 3.10+ 标准库编写，开箱即用。

---

## 目录结构

### 1. 本机仓库结构

```text
Colab_comfyUI/
├── README.md                              # 本文档
├── LICENSE                                # MIT License（本项目原创部分）
├── THIRD_PARTY_NOTICES.md                 # 第三方开源项目声明与原许可证全文
├── pyproject.toml                         # Python 项目元数据与 CLI 入口 (colab-comfyui)
├── 一键启动_ComfyUI.bat                    # Windows：在线直开浏览器，离线打开 Colab Notebook
├── 一键同步到云盘.bat                      # Windows：将本机框架与 Notebook 同步至 Google Drive
├── Studio_Bridge.bat                      # Windows：为启用 Basic Auth 的隧道提供本机 HTTP 桥接 (:18188)
├── configs/
│   ├── comfyui.config.json                # 默认主配置
│   ├── comfyui.local.example.json         # 个人覆盖配置模板（复制为 comfyui.local.json，已 gitignore）
│   └── drive_manifest.example.json        # 云盘目录与 Notebook ID 映射模板（实际文件已 gitignore）
├── notebooks/
│   ├── colab_comfyui.ipynb                # Colab 主入口：一键部署、恢复快照并启动隧道
│   └── download_models.ipynb              # Colab 模型下载器：HF / Civitai / 直链直存云盘（CPU 即可）
├── scripts/
│   ├── colab_bootstrap.sh                 # Colab / Linux 命令行启动入口
│   ├── open_comfyui.ps1                   # PowerShell 启动/监听/状态/同步脚本
│   └── studio_bridge.py                   # 本机 Basic Auth API 桥接服务（纯标准库）
├── src/colab_comfyui/                     # 核心 Python 框架
│   ├── config.py                          # 配置加载、覆盖合并与云盘目录清单定义
│   ├── drive_layout.py                    # 云盘初始化、安全软链接、extra_model_paths.yaml 与 SSD 预热
│   ├── env_manager.py                     # GPU 检测、显存参数选择、按项增量安装与 venv 快照自动保存
│   ├── workflow_sync.py                   # 工作流解析 (.json/.png/.webp)、节点/模型扫描与清单包归档
│   ├── workflow_service.py                # 后台下载/安装任务、URL 安全校验与 ComfyUI 扩展安装器
│   ├── workflow_server.py                 # 共享 HTTP 路由分发、CSRF 校验与免费 CPU 独立面板服务
│   ├── workflow_ui_page.py                # 共用深色 Web 图形界面与 ComfyUI 前端嵌入脚本
│   ├── tunnel.py                          # cloudflared / ngrok 隧道管理与断线重连
│   ├── auth_proxy.py                      # 可选 HTTP + WebSocket Basic Auth 反向代理
│   ├── runner.py                          # 主编排器（健康检查、保隧道重启、变更/退出自动保存快照）
│   ├── local_bridge.py                    # 本机会话发现、远端探活与 Google Drive 同步
│   └── cli.py                             # 统一 CLI (init-drive / prepare / serve / save-env / workflow-ui / scan-workflow / status / open / sync)
├── tests/                                 # Python 自动化单元测试与回归测试
└── integrations/
    └── ai-image-studio/                   # 集成自 burnerous/ai-image-studio (MIT) 的 Antigravity 插件源码
```

### 2. Google Drive 持久化目录（`MyDrive/Colab_ComfyUI/`）

```text
MyDrive/Colab_ComfyUI/
├── framework/                             # 同步自本机仓库的运行代码与配置 (src / configs / scripts / pyproject.toml)
├── notebooks/                             # Colab 原生格式 Notebook (colab_comfyui.ipynb / download_models.ipynb)
├── env/
│   ├── venv_snapshots/                    # 按 ABI 打包的虚拟环境快照 (.tar.zst / .tar.gz)
│   ├── wheels/                            # pip wheel 与 cloudflared 二进制缓存
│   ├── uv_cache/                          # 预留缓存目录（运行时 uv 缓存默认走本地 SSD）
│   ├── custom_nodes_reqs/                 # 节点依赖逐项哈希与快照同步状态记录
│   ├── workflow_bundles/                  # 按工作流归档的 workflow.json + env_lock.json + requirements.lock.txt
│   └── registry_cache/                    # 缓存的 ComfyUI-Manager 节点与模型索引
├── models/                                # 16 类标准模型目录（附 README.txt 存放指引）
│   ├── checkpoints/                       # SD1.5 / SDXL / Pony / Illustrious 等大模型
│   ├── diffusion_models/                  # Flux / Wan / SD3.5 / Hunyuan / Qwen-Image 等主干
│   ├── unet/                              # 独立 UNet（与 diffusion_models 自动双向映射）
│   ├── loras/                             # LoRA / LyCORIS / DoRA
│   ├── vae/                               # VAE
│   ├── text_encoders/                     # T5-XXL / CLIP / Qwen 文本编码器
│   ├── clip/                              # CLIP（与 text_encoders 自动双向映射）
│   ├── clip_vision/                       # IP-Adapter / I2V 视觉编码器
│   ├── controlnet/                        # ControlNet / Union / InstantID
│   ├── embeddings/                        # Textual Inversion / 词嵌入
│   ├── upscale_models/                    # RealESRGAN / 4x-UltraSharp / SUPIR 等超分模型
│   ├── ipadapter/                         # IP-Adapter 权重
│   ├── style_models/                      # Redux / Style 模型
│   ├── hypernetworks/                     # Hypernetworks
│   ├── configs/                           # 模型 YAML 配置
│   └── custom/                            # 扩展插件专用模型（insightface / sam2 / pulid 等）
├── custom_nodes/                          # 持久化自定义节点（默认自动安装 ComfyUI-Manager）
├── user/default/workflows/                # 持久化保存的 ComfyUI 工作流 JSON 与设置
├── input/                                 # 参考图、遮罩、视频等输入素材
├── output/                                # 原生 ComfyUI 网页画布生成成品
├── runtime/                               # 当前在线会话状态 (session.json)
└── logs/                                  # ComfyUI、代理与隧道日志
```

---

## 给 AI Agent 的自动化部署清单（Agent Quickstart）

如果你是正在替用户部署本项目的 AI Coding Agent（例如 Antigravity），请严格按以下顺序与约束执行：

1. **前置检查**：
   - 确认本机已有 `python`（`>= 3.10`）；如需安装 `AI Image Studio` 插件，确认 `node`（`22.15+`、`24.x` 或 `>= 26`）与 `npm`（`>= 10`）。
   - 向用户确认本机工作区路径（示例：`D:\Colab-comfyUI`）及 Google Drive 根目录名（默认 `MyDrive/Colab_ComfyUI`）。
   - 确认用户使用的是 **Google Colab 付费计算单元（余额 > 0）**。
2. **初始化 Google Drive 目录并上传框架**：
   - 若环境提供 `gdrive` 插件 CLI（支持 `readonly` / `mutate`）：**直接在 Shell 顶层调用 `gdrive`**（不要包在 Python 子进程中，否则可能丢失托管凭据），创建 `MyDrive/Colab_ComfyUI` 及 `DRIVE_SUBDIRS`（见 `src/colab_comfyui/config.py`）。
   - 上传 `pyproject.toml`、`README.md`、`configs/comfyui.config.json`、`configs/comfyui.local.example.json`、`scripts/colab_bootstrap.sh`、`src/colab_comfyui/*.py` 到 `framework/` 对应子目录。
   - 上传 `notebooks/colab_comfyui.ipynb` 与 `notebooks/download_models.ipynb` 到 `notebooks/`，**必须指定 `--mime-type application/vnd.google.colaboratory`**，否则无法直接以 Colab 笔记本打开。后续更新使用 `gdrive mutate update <ID>` 原位覆盖以保留 URL。
   - 遇到 Drive API `403 rateLimitExceeded` 瞬时限流时做指数/递增退避重试，并在本地 `configs/drive_manifest.json` 逐项落盘记录已创建的 ID（防重复创建）。
   - 若无 `gdrive` CLI，请指导用户手动上传并将 Notebook ID 按 `configs/drive_manifest.example.json` 写入本地 `configs/drive_manifest.json`。
3. **运行本机 Python 单元测试**：
   ```powershell
   Set-Location <工作区目录>
   $env:PYTHONPATH = "$PWD\src"
   python -X utf8 -m unittest discover -s tests -v
   ```
4. **（可选）构建并部署 Antigravity 插件**：
   - 在 `configs/drive_manifest.json` 生成**之后**再构建（`packages/server/build.mjs` 会在打包时注入 `colab_comfyui.ipynb` 的 `launch_url`）：
   ```powershell
   Set-Location <工作区目录>\integrations\ai-image-studio
   npm.cmd ci --no-audit --no-fund
   npm.cmd run typecheck
   npm.cmd test
   npm.cmd run setup -- --skip-build
   ```
   - 如需更改插件默认本地画廊保存路径（例如 `D:\Colab-comfyUI\output`），通过插件自身 `studio_update_settings` 与 `studio_ensure_output_dir` 更新 `~/.gemini/antigravity/plugin_data/ai-image-studio/studio_registry.json`。
   - **切勿**提交或分发 `configs/drive_manifest.json`、`configs/comfyui.local.json`、`runtime/` 或 `integrations/ai-image-studio/**/dist/`（均可能含个人链接或运行状态）。
5. **在 Colab 首次实机验证**：
   - 引导用户在 Colab Secrets 设置 `COMFY_AUTH_PASSWORD`（可选但推荐），选择 GPU 运行时并运行 `colab_comfyui.ipynb` 第 1 格。
   - 首次挂盘如弹出 Google Drive 授权框，交由用户确认授权。
   - 确认就绪输出与 `runtime/session.json`，切勿索取、记录或公开用户的真实密码与隧道 URL；验证完成后**先中断第 1 格，再执行「断开连接并删除运行时」**释放计算单元。

---

## 完整部署与使用流程（手动 / 新用户）

### 环境要求

- **Google 账号**：Colab Pro / Pro+ / Pay-As-You-Go（需有正向计算单元余额）+ 足够空间的 Google Drive（建议预留 ≥ 30 GB 用于环境快照与模型）。
- **本机电脑**：Windows 10/11（推荐，含 `.bat` 与 PowerShell 入口；macOS/Linux 可直接用 Python CLI），**Python 3.10+**。
- **可选（使用 Antigravity 插件时）**：[Antigravity](https://antigravity.google/) 客户端 + **Node.js `22.15+` / `24.x` / `26+`** 与 **npm `10+`**。

### 第 1 步：克隆仓库

```powershell
git clone https://github.com/opcomd163/Colab_comfyUI.git D:\Colab-comfyUI
Set-Location D:\Colab-comfyUI
```

### 第 2 步：在 Google Drive 准备目录并上传框架

任选一种方式：

- **方式 A（有已登录的 `gdrive` CLI）**：直接双击 `一键同步到云盘.bat`（或运行 `python -m colab_comfyui.cli sync`），会自动建好 `MyDrive/Colab_ComfyUI` 全部目录、上传框架与 Notebook，并生成本地 `configs/drive_manifest.json`。
- **方式 B（手动上传）**：
  1. 在 Google Drive 根目录新建 `Colab_ComfyUI`，在其中新建 `framework/` 和 `notebooks/`（其余 `env/`、`models/`、`output/` 等目录在 Colab 首次运行时会自动补全）。
  2. 将本机的 `pyproject.toml`、`configs/comfyui.config.json`、`scripts/colab_bootstrap.sh`、`src/` 上传到 `MyDrive/Colab_ComfyUI/framework/`。
  3. 将 `notebooks/colab_comfyui.ipynb` 与 `notebooks/download_models.ipynb` 上传到 `MyDrive/Colab_ComfyUI/notebooks/`，并在浏览器中用 **Google Colaboratory** 打开 `colab_comfyui.ipynb`，记下地址栏中的文件 ID。
  4. 复制 `configs/drive_manifest.example.json` 为 `configs/drive_manifest.json`，填入你的 `colab_comfyui.ipynb` ID（这样本机一键脚本和插件都能直达该笔记本）。

### 第 3 步：准备模型（无需 GPU）

- **推荐（图形界面批量预下载）**：在 Colab 打开 `MyDrive/Colab_ComfyUI/notebooks/download_models.ipynb`，选择**免费 CPU 运行时**，运行第 1 格和第 3 格打开**工作流依赖同步图形面板**；拖入 `.json` 或带元数据的 `.png/.webp`（或选择云盘已有工作流），自由勾选缺失节点与模型高速下载到 Drive（CPU 模式不会安装或污染 GPU 虚拟环境快照，下次启动 GPU 时自动增量补装新节点依赖）。
- **单文件下载**：也可运行 `download_models.ipynb` 的第 2A / 2B 格，填入 Hugging Face 仓库或 Civitai/直链直接下载到 `models/<分类>/`。
- **或手动拖放**：将本机 `.safetensors` 拖入 Google Drive `MyDrive/Colab_ComfyUI/models/` 对应子目录（`checkpoints/`、`loras/`、`diffusion_models/`、`vae/`、`text_encoders/` 等）。

### 第 4 步：一键启动云端 ComfyUI

1. 双击本机 `一键启动_ComfyUI.bat`（或在浏览器打开云盘里的 `colab_comfyui.ipynb`）。
2. **（推荐）配置访问密码**：点 Colab 左侧钥匙图标 **「密钥 (Secrets)」**，新建 `COMFY_AUTH_PASSWORD` 并开启「笔记本访问权限」。
3. 右上角选择 **GPU 运行时**（推荐 **L4 / A100**，轻模型可用 **T4**）。
4. 按 **`Ctrl + F9`**（或点第 1 格运行按钮），首次授权挂载 Google Drive。等待出现蓝色 **「在本机浏览器打开 ComfyUI →」** 卡片与 `https://xxxx.trycloudflare.com` 链接。
   > ⚠️ **请勿公开分享临时隧道链接**，并保持第 1 格运行。

### 第 5 步：连接并创作

- **原生 ComfyUI 网页画布**：直接点击蓝色按钮（或复制链接到本机浏览器）。启用了密码时输入用户名 `comfy` 和你的密码。
  - 支持直接拖曳 `.json` 工作流（按 `Ctrl+S` 存入云盘 `user/default/workflows/`）与参考图/短视频（存入 `input/`；Cloudflare 免费隧道单次上传上限约 **100 MB**，超大素材请直接拖进 Google Drive `input/`）。
  - 模型权重不支持拖进画布；传完新模型到云盘后在网页按 **`R`** 键即可刷新识别。
  - 使用 **`SaveImage`** 节点生成的图片自动保存在云盘 `MyDrive/Colab_ComfyUI/output/`（`PreviewImage` 仅预览不落盘）。
  - **按工作流一键补齐依赖**：加载或拖入新工作流后，若缺少节点或模型，右上角 **「工作流同步」** 按钮会出现数字提示；点击打开图形面板即可勾选需要下载的节点与模型、可选增量安装依赖、将工作流与环境清单一起保存到 `env/workflow_bundles/`，并在安装新节点后一键**保留原隧道地址重启 ComfyUI**。
- **Antigravity 插件面板（`AI Image Studio`）**：见下方「Antigravity 插件整合」章节。

### 第 6 步：用完关机（释放 GPU 计算单元）

1. 出图结束后稍等 **10~20 秒**，待 Google Drive 挂载缓存同步完成。
2. 如开启了 `Studio_Bridge.bat`，按 `Ctrl + C` 关闭。
3. 回到 Colab 停止第 1 格，点菜单 **「代码执行程序 → 断开连接并删除运行时」**。

---

## Antigravity 插件整合（AI Image Studio · 方案 A）

本仓库在 `integrations/ai-image-studio/` 集成了 [AI Image Studio](https://github.com/burnerous/ai-image-studio)（MIT License）。Antigravity 面板负责选画风、下单和浏览画廊，Agent 负责润色提示词、调用 ComfyUI API 和保存作品。原生画布与插件共用同一套 Colab 模型和 GPU。

### 安装与构建

请先完成上文「第 2 步」（生成本地 `configs/drive_manifest.json`），再执行：

```powershell
Set-Location D:\Colab-comfyUI\integrations\ai-image-studio
npm.cmd ci --no-audit --no-fund
npm.cmd run typecheck
npm.cmd test
npm.cmd run setup -- --skip-build
```

部署完成后插件位于 `~/.gemini/config/plugins/ai-image-studio`（数据目录默认位于 `~/.gemini/antigravity/plugin_data/ai-image-studio`）。重载或重启 Antigravity 并在插件管理页确认启用即可。

### 第一次连接

1. 在 Antigravity 中说 **「打开 AI Image Studio 工作台」**。默认手动模式只生成提示词；要出图，在顶部选择 **Colab ComfyUI（Cloudflare 隧道）**，点击 **打开启动页**。
2. 在 `colab_comfyui.ipynb` 选择 GPU，运行第一格并保持运行。建议在 Colab Secrets 设置 `COMFY_AUTH_PASSWORD` 并授权该笔记本读取（表单 `AUTH_PASSWORD` 留空时仍会尝试读取 Secret，以启动输出中的认证状态为准）。
3. 在 **管理 → 后端与路径** 设置 `colab_tunnel` 的服务地址 `base_url`：

| 认证状态 | 操作 | 插件服务地址 (`base_url`) |
| :--- | :--- | :--- |
| **启用密码（推荐）** | 双击 `Studio_Bridge.bat`，粘贴本次的 HTTPS 隧道根地址，按提示输入用户名（默认 `comfy`）和密码（不回显）。保持窗口打开。 | `http://127.0.0.1:18188` |
| **确认无密码** | 直接使用当前会话的 HTTPS 隧道根地址。持有链接的人也能使用服务，切勿公开。 | 本次的 `https://…trycloudflare.com` 或自有 HTTPS 域名 |

4. 保存后按面板提示创建或修改本机输出目录（例如设为 `D:\Colab-comfyUI\output`；默认 `%USERPROFILE%\Pictures\AI-Image-Studio`），点击 **在线探测**。探测会校验 `/system_stats` 的 JSON 结构；每次重启隧道后重新探测。
5. 先核对模型和工作流。底座不自动下载权重。示例工作流需要 `checkpoints/v1-5-pruned-emaonly.safetensors`；使用其他模型时，在管理页导入匹配的 ComfyUI **API 格式**工作流。Krea-2 预设可选且不含权重。

### 边界与注意事项

- **原生画布**：继续在浏览器打开原 HTTPS 隧道地址并按提示登录。`Studio_Bridge.bat` 仅转发 `/system_stats`、`/object_info`、`/queue`、`POST /prompt`、`/history/<id>` 和 `/view`，不提供画布、WebSocket、上传或 Manager 接口。
- **系统代理**：`Studio_Bridge.bat` 会自动读取 Windows 系统 HTTP 代理（如 `127.0.0.1:7890`）并通过 `CONNECT` 建立端到端 TLS 隧道，代理本身无法看到 Basic Auth 凭据。
- **画廊归档**：插件下单生成的 PNG 与同名 `<文件名>_meta.json` 保存在面板设置的 `output_dir`；原生画布在云盘 `output/` 里的历史作品不会自动导入。
- **安全与分发**：构建产物 `dist/` 可能内嵌个人 `colab_comfyui.ipynb` 链接，请勿公开分发。重新部署会保留已有的 `plugin_data` 后端与路径设置。

### 排查与维护

- **HTTP 401**：核对启动输出、用户名和密码。插件本身不发送 Basic Auth，请通过 `Studio_Bridge.bat` 连接。请勿把凭据写进 URL、聊天或插件配置。桥接运行时其他本机进程也可提交任务，仅在可信电脑上使用。
- **未收到系统信息**：检查隧道是否失效或返回了中间登录页。`base_url` 不要填写 Colab 笔记本链接，也不要附加 `/system_stats`。若 18188 端口被占用，检查是否已有桥接窗口。
- **修改插件源码后重部署**（已安装依赖时可跳过 `npm.cmd ci`）：
  ```powershell
  Set-Location D:\Colab-comfyUI\integrations\ai-image-studio
  npm.cmd run typecheck
  npm.cmd test
  npm.cmd run setup -- --skip-build
  ```

---

## 常用本机命令与测试

```powershell
# 查看远程状态
powershell -ExecutionPolicy Bypass -File scripts\open_comfyui.ps1 -Status

# 监听模式（离线打开 Colab 后持续等待上线并自动弹出本机浏览器）
powershell -ExecutionPolicy Bypass -File scripts\open_comfyui.ps1 -Watch

# 直接指定隧道地址打开
powershell -ExecutionPolicy Bypass -File scripts\open_comfyui.ps1 -Url https://xxxx.trycloudflare.com

# 同步本机框架与 Notebook 到 Google Drive
.\一键同步到云盘.bat

# 运行 Python 单元测试（安装 aiohttp>=3.10 后会同时运行 auth_proxy HTTP/WS 集成测试）
Set-Location D:\Colab-comfyUI
$env:PYTHONPATH = "$PWD\src"
python -X utf8 -m unittest discover -s tests -v
```

---

## 可选高级配置

- **固定自定义域名（Cloudflare Named Tunnel）**：在 Colab Secrets 或表单中配置 `CLOUDFLARED_TOKEN` 与 `CLOUDFLARED_DOMAIN`。
- **切换 ngrok**：表单中将 `TUNNEL` 改为 `ngrok`，并配置 `NGROK_AUTHTOKEN`（可选 `NGROK_DOMAIN`）。
- **本地 SSD 模型预热**：在表单 `STAGE_MODELS` 填写相对 `models/` 的路径（逗号分隔，如 `checkpoints/sdxl.safetensors`），自动拷贝到 Colab 本地 SSD 加速加载（内置 10 GB 剩余空间保护，失败自动回退云盘）。
- **本机覆盖配置**：复制 `configs/comfyui.local.example.json` 为 `configs/comfyui.local.json`（已被 `.gitignore` 忽略），配置额外启动参数或 `preinstall_custom_nodes`。
- **更新环境快照**：在网页 **Manager** 装完新节点后，停止 Colab 第 1 格，勾选第 2 格 `RUN_SAVE_ENV` 运行一次即可把新依赖固化回云盘快照。

---

## 致谢与第三方开源项目

本项目特别感谢并明确致谢以下开源项目（完整许可证全文与改动明细见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）：

### 仓库内集成与改编

- **[burnerous/ai-image-studio](https://github.com/burnerous/ai-image-studio)**（MIT License，Copyright © 2026 `burnerous`，原版 `v0.2.0`）
  - 存放于 `integrations/ai-image-studio/`，完整保留原仓库 [LICENSE](integrations/ai-image-studio/LICENSE)。
  - **本项目的适配改动**：构建时从 `configs/drive_manifest.json` 注入个人 `colab_tunnel.launch_url`；增强 `probe.ts` 校验 ComfyUI `/system_stats` JSON 与 `401` 桥接提示；移除 UI 中强制引导 Krea-2 预设包与旧 4 格清单的提示；同步更新 `SKILL.md`、文档与回归测试。

### 运行时按需拉取 / 调用的开源组件（未打包进本仓库）

| 项目 | 许可证 | 用途 |
| :--- | :--- | :--- |
| [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) | GPL-3.0 | 核心节点式生成引擎 |
| [Comfy-Org/ComfyUI-Manager](https://github.com/Comfy-Org/ComfyUI-Manager) | GPL-3.0 | 可选自定义节点与模型管理器 |
| [cloudflare/cloudflared](https://github.com/cloudflare/cloudflared) | Apache-2.0 | 默认 HTTPS / WebSocket 隧道客户端 |
| [alexdlaird/pyngrok](https://github.com/alexdlaird/pyngrok) | MIT | 可选 ngrok 隧道封装 |
| [astral-sh/uv](https://github.com/astral-sh/uv) | Apache-2.0 / MIT | 高速 Python 虚拟环境与依赖安装 |
| [facebook/zstd](https://github.com/facebook/zstd) | BSD-3-Clause / GPL-2.0 | 环境快照 `.tar.zst` 压缩/解压 |
| [aria2/aria2](https://github.com/aria2/aria2) | GPL-2.0 | 多线程模型直链下载 |
| [huggingface/huggingface_hub](https://github.com/huggingface/huggingface_hub) | Apache-2.0 | Hugging Face 模型拉取 |
| [aio-libs/aiohttp](https://github.com/aio-libs/aiohttp) | Apache-2.0 | 可选 Basic Auth HTTP/WebSocket 反向代理 |

---

## 开源协议

本项目原创代码基于 [MIT License](LICENSE) 开源；`integrations/ai-image-studio/` 目录继续遵循其原作者 [burnerous](https://github.com/burnerous/ai-image-studio) 的 [MIT License](integrations/ai-image-studio/LICENSE)；运行时动态拉取的第三方项目（如 GPL-3.0 的 ComfyUI）与用户自行下载的模型权重请分别遵循各自原始许可协议。
