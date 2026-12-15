"""Shared HTTP route dispatcher and standalone stdlib server for the workflow sync GUI."""
from __future__ import annotations

import json
import logging
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from .config import FrameworkConfig
from .workflow_service import WorkflowService
from .workflow_sync import MAX_UPLOAD_BYTES
from .workflow_ui_page import render_workflow_ui_html

logger = logging.getLogger(__name__)

MAX_API_BODY_BYTES = (MAX_UPLOAD_BYTES * 4) // 3 + 256 * 1024
_JOB_ID_RE = re.compile(r"^[a-f0-9]{12}$")


def _json_response(status: int, payload: Any) -> tuple[int, str, bytes, dict[str, str]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return (
        status,
        "application/json; charset=utf-8",
        body,
        {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


def _check_csrf(headers: dict[str, str], host: str) -> str | None:
    """Require custom header on state-changing POST routes and reject cross-site requests."""
    if headers.get("x-colab-comfyui-request") != "1":
        return "缺少必需的请求校验头"
    sec_fetch_site = headers.get("sec-fetch-site", "").lower()
    if sec_fetch_site == "cross-site":
        return "拒绝跨站请求"
    origin = headers.get("origin", "").strip()
    if origin and origin.lower() != "null" and sec_fetch_site != "same-origin":
        origin_netloc = urlsplit(origin).netloc.lower()
        req_host = (headers.get("x-forwarded-host") or host or "").split(",", 1)[0].strip().lower()
        if req_host and origin_netloc != req_host:
            return "拒绝来源不匹配的请求"
    return None


def dispatch_request(
    service: WorkflowService,
    method: str,
    subpath: str,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
    host: str = "",
) -> tuple[int, str, bytes, dict[str, str]]:
    """Framework-agnostic router for /colab_comfyui/* endpoints.

    Returns (status_code, content_type, body_bytes, extra_headers).
    """
    norm_headers = {k.lower(): str(v) for k, v in (headers or {}).items()}
    path = "/" + subpath.strip("/") if subpath.strip("/") else "/"
    verb = method.upper()

    if verb == "GET" and path in ("/", "/ui", "/index.html"):
        html = render_workflow_ui_html().encode("utf-8")
        return (
            200,
            "text/html; charset=utf-8",
            html,
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "SAMEORIGIN",
                "Referrer-Policy": "no-referrer",
            },
        )

    if verb == "POST":
        csrf_err = _check_csrf(norm_headers, host)
        if csrf_err:
            return _json_response(403, {"error": csrf_err})

    def _parse_json_body() -> dict[str, Any]:
        if not body:
            return {}
        if len(body) > MAX_API_BODY_BYTES:
            raise ValueError("请求体超出大小限制")
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"请求 JSON 格式无效: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    try:
        if verb == "GET" and path == "/api/status":
            return _json_response(200, service.get_status())

        if verb == "GET" and path == "/api/workflows":
            return _json_response(200, service.list_workflows())

        if verb == "POST" and path == "/api/refresh-registry":
            return _json_response(200, service.refresh_registry())

        if verb == "POST" and path == "/api/scan":
            return _json_response(200, service.scan(_parse_json_body()))

        if verb == "POST" and path == "/api/save-bundle":
            return _json_response(200, service.save_bundle_only(_parse_json_body()))

        if verb == "POST" and path == "/api/install":
            return _json_response(202, service.start_install_job(_parse_json_body()))

        if verb == "POST" and path == "/api/save-env":
            data = _parse_json_body()
            return _json_response(
                200,
                service.trigger_save_env(
                    force=bool(data.get("force", False)),
                    reason=str(data.get("reason") or "manual"),
                ),
            )

        if verb == "POST" and path == "/api/restart-comfyui":
            return _json_response(200, service.request_restart_comfyui())

        if path.startswith("/api/jobs/"):
            rest = path[len("/api/jobs/") :]
            if verb == "GET" and _JOB_ID_RE.fullmatch(rest):
                return _json_response(200, service.get_job(rest))
            if verb == "POST" and rest.endswith("/cancel"):
                jid = rest[: -len("/cancel")]
                if _JOB_ID_RE.fullmatch(jid):
                    return _json_response(200, service.cancel_job(jid))

        return _json_response(404, {"error": f"未找到接口: {verb} {path}"})
    except ValueError as exc:
        return _json_response(400, {"error": str(exc)})
    except FileNotFoundError as exc:
        return _json_response(404, {"error": str(exc)})
    except RuntimeError as exc:
        return _json_response(409, {"error": str(exc)})
    except Exception as exc:
        logger.exception("工作流服务处理异常: %s %s", verb, path)
        return _json_response(500, {"error": f"服务器内部错误: {exc}"})


def create_workflow_http_server(
    service: WorkflowService,
    *,
    host: str = "127.0.0.1",
    port: int = 18189,
    allow_iframe_from_colab: bool = False,
) -> ThreadingHTTPServer:
    """Create a stdlib ThreadingHTTPServer serving the workflow sync GUI & API."""

    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _handle(self) -> None:
            raw_path = urlsplit(self.path).path
            if raw_path in ("/", "/index.html"):
                subpath = "/ui"
            elif raw_path.startswith("/colab_comfyui"):
                subpath = raw_path[len("/colab_comfyui") :] or "/ui"
            else:
                self.send_error(404)
                return

            body = b""
            if self.command == "POST":
                cl_str = self.headers.get("Content-Length", "0")
                if not cl_str.isdigit():
                    self.send_error(411)
                    return
                cl = int(cl_str)
                if cl > MAX_API_BODY_BYTES:
                    self.send_error(413)
                    return
                body = self.rfile.read(cl) if cl > 0 else b""
                if len(body) != cl:
                    self.send_error(400)
                    return

            hdrs = {k: v for k, v in self.headers.items()}
            status, content_type, resp_body, extra = dispatch_request(
                service,
                self.command,
                subpath,
                body=body,
                headers=hdrs,
                host=self.headers.get("Host", ""),
            )
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(resp_body)))
            for k, v in extra.items():
                if allow_iframe_from_colab and k.lower() == "x-frame-options":
                    continue
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(resp_body)

        do_GET = do_POST = _handle

    return ThreadingHTTPServer((host, port), Handler)


_COLAB_SERVER_LOCK = threading.RLock()
_COLAB_ACTIVE_SERVER: tuple[ThreadingHTTPServer, WorkflowService] | None = None


def stop_workflow_ui_in_colab() -> None:
    """Stop the listener before notebook code reloads the framework modules."""
    global _COLAB_ACTIVE_SERVER
    with _COLAB_SERVER_LOCK:
        if _COLAB_ACTIVE_SERVER is None:
            return
        server, service = _COLAB_ACTIVE_SERVER
        service.close_if_idle()
        server.shutdown()
        server.server_close()
        _COLAB_ACTIVE_SERVER = None


def serve_workflow_ui_in_colab(
    config: FrameworkConfig,
    *,
    port: int = 18189,
    height: int = 840,
    runtime_mode: str = "cpu_predownload",
) -> tuple[ThreadingHTTPServer, int]:
    """Start (or reuse) the standalone workflow GUI server inside a Colab cell."""
    global _COLAB_ACTIVE_SERVER
    with _COLAB_SERVER_LOCK:
        stop_workflow_ui_in_colab()

        service = WorkflowService(
            config,
            runtime_mode=runtime_mode,
            allow_colab_secrets=True,
        )
        try:
            server = create_workflow_http_server(
                service,
                host="127.0.0.1",
                port=port,
                allow_iframe_from_colab=True,
            )
        except OSError:
            server = create_workflow_http_server(
                service,
                host="127.0.0.1",
                port=0,
                allow_iframe_from_colab=True,
            )
        bound_port = int(server.server_address[1])
        thread = threading.Thread(target=server.serve_forever, name="colab-comfyui-workflow-ui", daemon=True)
        thread.start()
        _COLAB_ACTIVE_SERVER = (server, service)

    try:
        from IPython.display import HTML, display  # type: ignore[import-not-found]
        from google.colab import output  # type: ignore[import-not-found]

        display(
            HTML(
                "<div style='font-family:system-ui,sans-serif;padding:8px 12px;margin-bottom:8px;"
                "border-radius:8px;background:#0f172a;color:#e2e8f0;border:1px solid #334155;'>"
                "<strong>工作流依赖与模型同步面板已启动（免费 CPU 预下载模式）</strong> — "
                "可直接拖入 ComfyUI 工作流 <code>.json</code> 或原图 <code>.png/.webp</code>，"
                "勾选需要下载的模型与节点；完成后将自动保存到 Google Drive。"
                "</div>"
            )
        )
        output.serve_kernel_port_as_window(
            bound_port,
            path="/colab_comfyui/ui",
            anchor_text="在新浏览器标签页打开全屏面板 →",
        )
        output.serve_kernel_port_as_iframe(bound_port, path="/colab_comfyui/ui", height=str(height))
    except ImportError:
        print(f"Workflow Sync UI listening on http://127.0.0.1:{bound_port}/colab_comfyui/ui")
    return server, bound_port
