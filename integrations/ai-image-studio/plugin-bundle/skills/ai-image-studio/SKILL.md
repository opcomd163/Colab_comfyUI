---
name: ai-image-studio
description: 打开 AI Image Studio 工作台，处理 studio_order_v1 下单、studio_backend_action_v1 后端指引，以及提示词配方、ComfyUI API 工作流和可选 Krea-2 进阶画风。
---

# AI Image Studio

用户要求打开工作台时调用 `open_studio`。面板负责选配、管理和检索，Agent 负责润色提示词、执行用户选定的后端并检查成品。

## 执行边界

- 绝不擅自启停或修改用户未在 `backends` 中显式配置的本机 ComfyUI 实例。只向用户已启用并选定的端点发请求，不自动切换后端。
- 所有作品保存至 `settings.output_dir`。仅在确实需要写入时创建该目录；本地 LoRA 或 K2 插件路径留空表示不扫描、不调用。
- 本机运行 Python 脚本用 `python -X utf8`，读写 JSON 用 UTF-8。不要把未经核实的 GPU 状态、燃耗、下载或图片生成报告为成功。

## 订单与提示词

1. 收到 `studio_order_v1` 或用户直接指定画风时，先调用 `get_studio_config`，核对后端、引擎、工作流和画风。若工作流 ID 在 `omitted_workflow_ids` 中，调用 `studio_get_workflow` 传入该 ID 取回完整记录。遇到 `inline_image` 时，请用户改用文件引用后重新导入，不猜测节点映射。
2. 仅当 `pre_gen_ask` 为真时，询问 2–3 个简短的造型、光影或构图问题。结合用户要求、`style.prompt_guide`、角色触发词和工作流，按主体 → 镜头 → 光线 → 背景 → 色调 → 风格写英文；多角色按左右位置分别描述发色、瞳色、服装和动作。未要求时不加字、签名或水印。逆光可用柔和面部补光；海报标题尽量用明确的短词。
3. `workers/k2_prompt_cli.py` 是可选词库工具，仅当 `settings.k2_plugin_dir` 非空且目录存在时才调用，传入 `--plugin-dir`。未配置或工具不可用时直接按画风指南润色。
4. **manual（默认）**：只交付可复制的英文正向/负向提示词、画幅尺寸、种子、采样和 LoRA 配方；不探活、不提交图片任务、不创建虚假图片条目。第三方权重只列需求。交付后用 1 句话简短提示用户：可将提示词直接复制到即梦、Midjourney、网页 ComfyUI 等外部生图工具使用；若想在本工作台直接出图，可在面板顶部切换本地 ComfyUI 或 Google Colab 后端。

## ComfyUI 与 Colab

- **通用 HTTP**：启用并选择一个 `http_comfy` 后端。用 `/object_info/CheckpointLoaderSimple` 检查通用示例所选 checkpoint；若服务器没有示例文件，使用用户确认的兼容文生图 checkpoint，或在管理页编辑/导入该服务器的 API 工作流。六个入门风格都可使用同一个零 LoRA 示例。
- **Colab HTTP**：`colab_tunnel` 指向本项目的 `colab_comfyui.ipynb`。用户选择 GPU 并运行第一格。根据启动输出确认是否启用密码，表单留空时仍可能读取 `COMFY_AUTH_PASSWORD`。启用密码时由用户在本机运行 `D:\Colab-comfyUI\Studio_Bridge.bat` 并在终端输入凭据，服务地址填 `http://127.0.0.1:18188`。只通过该地址访问下述接口，不要索取密码、在 URL 中嵌入凭据或将密码写入配置、日志或作品。若明确使用无密码直连，使用当前会话的 HTTPS 隧道根地址。每次下单重新核对当前会话的模型列表。不要分享隧道链接或用本地旧缓存替换地址。重启后更新直连地址或重启桥接。原生画布使用原 HTTPS 地址。
- 本项目不自动下载模型。先核对 `/object_info` 的实际节点和文件。只有用户明确选用 Krea-2 时才使用相应预设。在线探测通过仅说明接口可用。结束后关闭桥接并在 Colab 断开和删除运行时。
- **旧版 `colab_drive`**：保留读取旧注册表的兼容性，不尝试自动挂盘、上传或操作运行时。请用户手动运行上述笔记本并切到 `http_comfy`，或使用其已配置的独立后端。
- **`studio_backend_action_v1`**：调用 `get_studio_config` 核对目标仍是当前已启用后端；不一致就请用户刷新。HTTP 状态用只读探活，不把 HTTP 不通等同于 GPU 已停机。启动、停止和燃耗由用户在对应宿主机或 Colab 页面处理；仅对确认的状态调用 `update_backend_status`。
- **`cloud_api`**：仅按已配置服务的文档和凭据方式调用，不把本地密钥写进配方或画廊元数据。

## HTTP 提交流程

1. 对 Krea-2，先用「Krea 2 Turbo 标准 API（无 LoRA）」快速验证底模。模板 `raw` 指零风格 LoRA 档，不是另一个 RAW 权重；仍使用该包的 Turbo 引擎。白垩光与先锋海报按模板的 `enable_trigger` 添加触发词，极光旧梦优先描述暖金逆光、柔光晕与胶片颗粒。
2. 提交前用各节点的 `/object_info/<节点名>` 核实服务端允许的文件名：`UNETLoader.unet_name`、`CLIPLoader.clip_name`、`VAELoader.vae_name`、`CheckpointLoaderSimple.ckpt_name` 和 `LoraLoader.lora_name`。比较时统一斜杠，但匹配后必须将返回的原始文件名（包含 Windows 反斜杠等确切分隔符）写入 API 图，再提交 `POST /prompt`；不要提交比较用的规范化字符串，也不要用同名文件盲替。
3. 解析实际使用的 LoRA（画风覆盖或工作流默认，加上用户选择的角色 LoRA）。没找到时列出缺失文件，征得用户同意后改用 `raw` 或零 LoRA 标准 API；明确说明哪些角色或风格效果不再保留。安装预设包不会安装权重，不自动上传本地 LoRA。
4. `comfy_api` 按 `node_mapping` 修改提示词、画幅、种子（遵循 `seed_field`）与保存前缀。Krea-2 模板按注册表字段组装 API 图，内置默认模板可在本机使用 `workers/colab_krea2_worker.py` 的 `build_api_prompt` 构图（只用构图函数，不调用旧版远程启动或生成函数）。先验证模型路径、节点、LoRA 链和采样参数；显存不足时先关闭二段放大或降低分辨率，不把 4K 作为默认保证。
5. 向所选后端以 `Content-Type: application/json` 发送 `POST /prompt`，提交 `{"prompt": graph}`，轮询 `/history/{prompt_id}`，按返回的文件名、子目录和类型通过 `/view` 拉取成品。报告实际完成数量和失败原因，不因提交成功就认定已生成。

## 成品归档

仅使用本机生成的安全文件名，在 `settings.output_dir` 顶层保存 PNG 和同名 `<stem>_meta.json`，记录实际 `workflow_id`、`engine_id`、`style_id`、`preset`、`aspect`、宽高、种子、`loras`、`core_models`、`full_prompt` 和耗时。目视核对人物、构图与文字，再交付文件路径；用户可在作品画廊刷新并复用配方。
