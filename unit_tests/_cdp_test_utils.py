"""Shared Headless Chrome DevTools Protocol (CDP) helpers for browser E2E tests."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shutil
import socket
import time
import urllib.request

try:
    from tornado.websocket import websocket_connect
except ImportError:  # pragma: no cover - minimal runtime-only pip environments
    websocket_connect = None

__all__ = [
    "_CDPClient",
    "_find_chrome_binary",
    "_find_free_port",
    "_wait_http_ok",
    "websocket_connect",
]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _find_chrome_binary() -> str | None:
    env_bin = os.environ.get("CHROME_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for cmd in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
    ):
        found = shutil.which(cmd)
        if found:
            return found
    mac_candidates = (
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
    )
    for cand in mac_candidates:
        if cand.is_file():
            return str(cand)
    return None


def _wait_http_ok(url: str, timeout: float = 35.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:  # nosec B310
                if resp.status == 200:
                    return
        except OSError:
            time.sleep(0.3)
    raise TimeoutError(f"Timed out waiting for {url}")


class _CDPClient:
    """Minimal Chrome DevTools Protocol client over tornado WebSocket."""

    def __init__(self, ws) -> None:
        self._ws = ws
        self._id = 0

    async def call(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        req_id = self._id
        await self._ws.write_message(
            json.dumps({"id": req_id, "method": method, "params": params or {}})
        )
        while True:
            raw = await self._ws.read_message()
            if raw is None:
                raise RuntimeError("CDP WebSocket closed unexpectedly")
            msg = json.loads(raw)
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP error: {msg['error']}")
                return msg.get("result", {})

    async def eval_js(self, expression: str):
        res = await self.call(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": True,
            },
        )
        return res.get("result", {}).get("value")

    async def mouse_click(self, x: float, y: float) -> None:
        await self.call(
            "Input.dispatchMouseEvent",
            {"type": "mouseMoved", "x": x, "y": y, "button": "none"},
        )
        await self.call(
            "Input.dispatchMouseEvent",
            {
                "type": "mousePressed",
                "x": x,
                "y": y,
                "button": "left",
                "clickCount": 1,
            },
        )
        await self.call(
            "Input.dispatchMouseEvent",
            {
                "type": "mouseReleased",
                "x": x,
                "y": y,
                "button": "left",
                "clickCount": 1,
            },
        )

    async def save_png(self, out_path: Path) -> None:
        res = await self.call("Page.captureScreenshot", {"format": "png"})
        out_path.write_bytes(base64.b64decode(res["data"]))
