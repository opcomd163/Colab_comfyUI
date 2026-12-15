from __future__ import annotations

import argparse
import asyncio
import base64
import hmac
import logging
import os
import sys
from typing import Any

logger = logging.getLogger(__name__)

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
}


def filter_forward_headers(headers: Any, *, stream_body: bool = False) -> dict[str, str]:
    """Strip hop-by-hop, Authorization, and (when streaming chunked) Content-Length headers."""
    skip = HOP_BY_HOP_HEADERS | {"authorization"}
    if stream_body:
        skip = skip | {"content-length"}
    return {k: v for k, v in headers.items() if k.lower() not in skip}


def verify_basic_auth_header(header_value: str | None, username: str, password: str) -> bool:
    """Validate an HTTP Authorization: Basic ... header using constant-time comparison."""
    if not header_value or header_value[:6].lower() != "basic ":
        return False
    try:
        decoded = base64.b64decode(header_value[6:].strip(), validate=True)
    except ValueError:
        return False
    return hmac.compare_digest(decoded, f"{username}:{password}".encode("utf-8"))


def create_auth_proxy_app(target_url: str, username: str, password: str) -> Any:
    """Build an aiohttp.web.Application that proxies HTTP & WebSocket behind Basic Auth."""
    import aiohttp
    from aiohttp import web

    target_base = target_url.rstrip("/")
    client_key = web.AppKey("client", aiohttp.ClientSession)
    max_upload = 256 * 1024 * 1024

    async def on_startup(app: web.Application) -> None:
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=15)
        app[client_key] = aiohttp.ClientSession(
            timeout=timeout, auto_decompress=False, cookie_jar=aiohttp.DummyCookieJar()
        )

    async def on_cleanup(app: web.Application) -> None:
        await app[client_key].close()

    async def handle_all(request: web.Request) -> web.StreamResponse:
        if not verify_basic_auth_header(request.headers.get("Authorization"), username, password):
            return web.Response(
                status=401,
                text="ComfyUI Authentication Required",
                headers={"WWW-Authenticate": 'Basic realm="Colab ComfyUI", charset="UTF-8"'},
            )

        client: aiohttp.ClientSession = request.app[client_key]
        dest_url = f"{target_base}{request.rel_url}"

        # WebSocket upgrade forwarding (used by ComfyUI /ws for progress & binary previews)
        if request.headers.get("Upgrade", "").lower() == "websocket":
            ws_headers = {
                k: v
                for k, v in request.headers.items()
                if k.lower() not in HOP_BY_HOP_HEADERS | {"authorization"}
                and not k.lower().startswith("sec-websocket-")
            }
            try:
                ws_upstream = await client.ws_connect(
                    dest_url, headers=ws_headers, max_msg_size=64 * 1024 * 1024
                )
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                raise web.HTTPBadGateway(text="ComfyUI WebSocket unavailable") from exc
            async with ws_upstream:
                ws_server = web.WebSocketResponse(max_msg_size=64 * 1024 * 1024)
                await ws_server.prepare(request)

                async def client_to_upstream() -> None:
                    async for msg in ws_server:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            await ws_upstream.send_str(msg.data)
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            await ws_upstream.send_bytes(msg.data)
                        elif msg.type == aiohttp.WSMsgType.CLOSE:
                            await ws_upstream.close()
                            break

                async def upstream_to_client() -> None:
                    async for msg in ws_upstream:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            await ws_server.send_str(msg.data)
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            await ws_server.send_bytes(msg.data)
                        elif msg.type == aiohttp.WSMsgType.CLOSE:
                            await ws_server.close()
                            break

                tasks = [
                    asyncio.create_task(client_to_upstream()),
                    asyncio.create_task(upstream_to_client()),
                ]
                try:
                    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        task.result()
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
            return ws_server

        # Standard HTTP request forwarding
        stream_body = request.can_read_body
        fwd_headers = filter_forward_headers(request.headers, stream_body=stream_body)
        if request.content_length and request.content_length > max_upload:
            raise web.HTTPRequestEntityTooLarge(max_size=max_upload, actual_size=request.content_length)

        async def body():
            received = 0
            async for chunk in request.content.iter_chunked(65536):
                received += len(chunk)
                if received > max_upload:
                    raise web.HTTPRequestEntityTooLarge(max_size=max_upload, actual_size=received)
                yield chunk

        async with client.request(
            request.method,
            dest_url,
            headers=fwd_headers,
            data=body() if stream_body else None,
            allow_redirects=False,
        ) as resp:
            resp_headers = {k: v for k, v in resp.headers.items() if k.lower() not in HOP_BY_HOP_HEADERS}
            stream_resp = web.StreamResponse(status=resp.status, headers=resp_headers)
            await stream_resp.prepare(request)
            async for chunk in resp.content.iter_chunked(65536):
                await stream_resp.write(chunk)
            await stream_resp.write_eof()
            return stream_resp

    @web.middleware
    async def handle_errors(request, handler):
        try:
            return await handler(request)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise web.HTTPBadGateway(text="ComfyUI unavailable") from exc

    app = web.Application(client_max_size=max_upload, middlewares=[handle_errors])
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{tail:.*}", handle_all)
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Basic Auth HTTP/WS reverse proxy for ComfyUI")
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=8189)
    parser.add_argument("--target-url", default="http://127.0.0.1:8188")
    parser.add_argument("--username", default="comfy")
    parser.add_argument("--password", default=os.environ.pop("COMFY_AUTH_PASSWORD", ""))
    args = parser.parse_args(argv)
    if not args.password.strip():
        parser.error("缺少 COMFY_AUTH_PASSWORD")

    from aiohttp import web

    app = create_auth_proxy_app(args.target_url, args.username, args.password)
    web.run_app(app, host=args.listen_host, port=args.listen_port, print=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
