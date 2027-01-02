# @contract: docs/design/client-contract.md (§5.1 CAP-AGENTOS-02) & protocol/client-contract/parity_matrix.json — keep Brain/macOS/Windows symmetric
"""StarDive-managed loopback MCP Streamable-HTTP bridge for Codex slow-brain desktop execution.

Architecture ("慢脑想、StarDive 动手"):
- Codex `app-server` stays stripped of all external/user MCP servers and built-in computer_use.
- StarDive hosts an ephemeral per-run loopback-only (`127.0.0.1:0`) Streamable-HTTP MCP server
  named `stardive_desktop`, authenticated with a per-run 256-bit Bearer token passed strictly
  via child process environment (`STARDIVE_CODEX_MCP_TOKEN`, never on CLI argv or logs).
- Exposes exactly three audited tools:
  1. `observe_screen`: fails closed on revoked run / active frame_hold / user takeover; mints a
     fresh non-reusable `observation_id` registered in `ConversationCoordinator` bound to the
     exact captured frame and foreground window identity.
  2. `act_desktop`: validates an allowlisted single desktop DSL command, converts 0-1000 coords
     against the observed frame dimensions, and routes 100% through `ObservedDesktopToolGate`
     (replay fence + observation freshness + single-writer lease + `payment_only` safety gate +
     live confirmation + client Gate 1-4).
  3. `report_progress`: forwards a short, sanitized user-facing progress note to the island UI.
"""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import hmac
import inspect
import json
import logging
import re
import secrets
from typing import Any

from freefall.act.keys import MODIFIERS, normalize_key, parse_combo
from freefall.commands import MUTATING, Command, quote
from freefall.redact import redact
from freefall.safety.gate import Verdict
from freefall.stardive.agent_os.models import EvidenceState
from freefall.stardive.dsl import ActionCommand, parse_dsl_line
from freefall.stardive.engines.base import ObservedDesktopToolGate, ProgressCallback

_log = logging.getLogger(__name__)

DESKTOP_MCP_DEFAULT_SERVER_NAME = "stardive_desktop"
DESKTOP_MCP_TOKEN_ENV_VAR = "STARDIVE_CODEX_MCP_TOKEN"
DESKTOP_MCP_PATH = "/mcp"
DESKTOP_MCP_URL_RE = re.compile(r"^http://127\.0\.0\.1:([1-9][0-9]{0,4})/mcp$")
DESKTOP_MCP_ENV_VAR_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
DESKTOP_MCP_SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_MAX_HTTP_HEADER_BYTES = 16 * 1024
_MAX_HTTP_BODY_BYTES = 256 * 1024
_HTTP_READ_TIMEOUT_S = 10.0
_MAX_CACHED_OBSERVATIONS = 8
_MAX_DSL_LINE_CHARS = 2200
_MAX_ACTION_KEY_CHARS = 128
_MAX_PROGRESS_SUMMARY_CHARS = 64

# Explicit allowlist of single desktop actions Codex may invoke through `act_desktop`.
# Meta/control/memory/overlay/self-quit/combo verbs are intentionally excluded.
ALLOWED_DESKTOP_DSL_VERBS: frozenset[str] = frozenset(
    {
        "click",
        "double_click",
        "right_click",
        "move",
        "drag",
        "scroll",
        "type",
        "key",
        "hold_key",
        "release_key",
        "timed_keys",
        "open",
        "copy",
        "wait",
    }
)


@dataclass(frozen=True)
class DesktopObservation:
    """Single-screen snapshot captured by StarDive for a Codex slow-brain `observe_screen` call."""

    ok: bool
    frame_seq: int = 0
    width: int = 0
    height: int = 0
    window_identity: str = ""
    frontmost_app: str = ""
    window_title: str = ""
    mode: str = "drive"
    can_act: bool = True
    jpeg_bytes: bytes = b""
    ax_summary: str = ""
    platform: str | None = None
    error: str = ""
    frame_ref: Any = None
    frame_ts: float = 0.0


@dataclass(frozen=True)
class DesktopActionResult:
    """Sanitized outcome returned by StarDive's live executor for a single `act_desktop` call."""

    ok: bool
    receipt: str
    via: str = ""
    posted: str = ""
    error: str = ""
    window_identity: str = ""
    frame_seq: int = 0


ObserveDesktopCallback = Callable[[bool, bool], Awaitable[DesktopObservation]]
ExecuteDesktopCallback = Callable[[ActionCommand, str, DesktopObservation], Awaitable[DesktopActionResult]]
ConfirmDesktopCallback = Callable[[Command, Verdict], Awaitable[bool]]
WindowIdentityCallback = Callable[[], str | None]
FrameHoldCheckCallback = Callable[[], str | None]


def translate_desktop_dsl_to_wire(
    cmd: ActionCommand,
    width: int,
    height: int,
    *,
    platform: str | None = None,
) -> str | None:
    """Translate a normalized 0-1000 StarDive DSL command into a canonical `freefall.commands` wire line."""
    if cmd.verb not in ALLOWED_DESKTOP_DSL_VERBS:
        return None
    w = max(1, int(width))
    h = max(1, int(height))

    def px(x_norm: float) -> int:
        nx = max(0.0, min(1000.0, float(x_norm))) / 1000.0
        return max(0, min(w - 1, round(nx * w)))

    def py(y_norm: float) -> int:
        ny = max(0.0, min(1000.0, float(y_norm))) / 1000.0
        return max(0, min(h - 1, round(ny * h)))

    v = cmd.verb
    if v == "click":
        return f"click {px(int(cmd.args['x']))} {py(int(cmd.args['y']))}"
    if v == "double_click":
        return f"double {px(int(cmd.args['x']))} {py(int(cmd.args['y']))}"
    if v == "right_click":
        return f"click {px(int(cmd.args['x']))} {py(int(cmd.args['y']))} right"
    if v == "move":
        return f"move {px(int(cmd.args['x']))} {py(int(cmd.args['y']))}"
    if v == "drag":
        pts = cmd.args.get("points")
        if isinstance(pts, list) and len(pts) > 2:
            flat = " ".join(f"{px(int(p[0]))} {py(int(p[1]))}" for p in pts)
            return f"drag {flat}"
        return (
            f"drag {px(int(cmd.args['x1']))} {py(int(cmd.args['y1']))} "
            f"{px(int(cmd.args['x2']))} {py(int(cmd.args['y2']))}"
        )
    if v == "scroll":
        return f"scroll {px(int(cmd.args['x']))} {py(int(cmd.args['y']))} {int(cmd.args['dx'])} {int(cmd.args['dy'])}"
    if v in ("type", "open"):
        text = str(cmd.args.get("text", ""))
        return f"{v} {quote(text)}"
    if v == "key":
        raw = str(cmd.args.get("combo", "")).strip()
        if not raw:
            return None
        compact = "".join(raw.split())
        if compact.lower() in ("+", "plus"):
            return 'type "+"'
        parsed_keys = parse_combo(compact)
        if parsed_keys:
            return "press " + "+".join(parsed_keys)
        if len(raw) == 1 and raw.isprintable() and not raw.isspace():
            return f"type {quote(raw)}"
        return None
    if v in ("hold_key", "release_key"):
        raw = str(cmd.args.get("key", "")).strip()
        norm = normalize_key(raw)
        if not norm or norm not in MODIFIERS:
            return None
        return ("hold " if v == "hold_key" else "release ") + norm
    if v == "timed_keys":
        segments = cmd.args.get("segments")
        if not isinstance(segments, (list, tuple)) or not segments:
            return None
        parts: list[str] = []
        for seg in segments:
            if not isinstance(seg, (list, tuple)) or len(seg) != 3:
                return None
            k, start_ms, dur_ms = seg
            parts.append(f"{k}:{int(start_ms)}:{int(dur_ms)}")
        return "timed_keys " + " ".join(parts)
    if v == "copy":
        if w < 8 or h < 8:
            return None
        x = max(0, min(w - 8, round((max(0.0, min(1000.0, float(cmd.args["x"]))) / 1000.0) * w)))
        y = max(0, min(h - 8, round((max(0.0, min(1000.0, float(cmd.args["y"]))) / 1000.0) * h)))
        cw = max(8, min(w - x, round((max(0.0, min(1000.0, float(cmd.args["w"]))) / 1000.0) * w)))
        ch = max(8, min(h - y, round((max(0.0, min(1000.0, float(cmd.args["h"]))) / 1000.0) * h)))
        return f"copy {x} {y} {cw} {ch}"
    if v == "wait":
        ms = max(0, min(10_000, int(cmd.args.get("ms", 300))))
        return f"wait {ms}"
    _ = platform
    return None


def _tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "observe_screen",
            "description": (
                "Observe the current StarDive shared display and mint a fresh, one-shot observation_id. "
                "Always call observe_screen before act_desktop."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "include_ax": {
                        "type": "boolean",
                        "description": "Optional: include a bounded sanitized local accessibility controls summary.",
                    },
                    "include_image": {
                        "type": "boolean",
                        "description": "Default true: attach the current shared screen image for visual grounding.",
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "act_desktop",
            "description": (
                "Execute a single desktop action through StarDive's ObservedDesktopToolGate and client safety gates. "
                "Requires a fresh observation_id from observe_screen and normalized 0-1000 coordinates."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "observation_id": {
                        "type": "string",
                        "description": "Fresh observation_id returned by observe_screen.",
                    },
                    "dsl_line": {
                        "type": "string",
                        "description": (
                            "One StarDive DSL command with 0-1000 normalized coords, e.g. "
                            "'click 500 320', 'double_click 500 320', 'right_click 500 320', 'move 500 320', "
                            "'drag 200 300 600 300', 'scroll 500 500 down 3', 'type \"hello\"', "
                            "'key enter', 'hotkey cmd+l', 'open Safari', 'wait 500'."
                        ),
                    },
                    "action_key": {
                        "type": "string",
                        "description": "Stable idempotency/replay key for this logical step, e.g. 'open_mail'.",
                    },
                    "idempotent": {
                        "type": "boolean",
                        "description": "True only when repeating this action cannot cause duplicate side effects.",
                    },
                },
                "required": ["observation_id", "dsl_line", "action_key"],
                "additionalProperties": False,
            },
        },
        {
            "name": "report_progress",
            "description": "Report a short plain-language progress line (<=60 chars, no jargon) to the user.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Concise user-facing progress message.",
                    },
                },
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    ]


@dataclass(frozen=True)
class DesktopBridgeHooks:
    """Live StarDive session callbacks supplied to `CodexSlowBrainEngine` for one task run."""

    observe: ObserveDesktopCallback
    execute: ExecuteDesktopCallback
    confirm: ConfirmDesktopCallback | None = None
    current_window_identity: WindowIdentityCallback | None = None
    frame_hold_reason: FrameHoldCheckCallback | None = None
    translate_dsl: Callable[[ActionCommand, int, int, str | None], str | None] | None = None


class DesktopMcpBridge:
    """Ephemeral loopback-only MCP Streamable-HTTP server bound to a single Codex slow-brain run."""

    def __init__(
        self,
        *,
        tool_gate: ObservedDesktopToolGate,
        task_id: str,
        run_id: str,
        target_id: str = "screen:main",
        hooks: DesktopBridgeHooks,
        progress_callback: ProgressCallback | None = None,
        server_name: str = DESKTOP_MCP_DEFAULT_SERVER_NAME,
    ) -> None:
        if not DESKTOP_MCP_SERVER_NAME_RE.fullmatch(server_name):
            raise ValueError("invalid desktop MCP server name")
        self.tool_gate = tool_gate
        self.task_id = task_id
        self.run_id = run_id
        self.target_id = target_id or "screen:main"
        self.hooks = hooks
        self.progress_callback = progress_callback
        self.server_name = server_name
        self.token_env_var = DESKTOP_MCP_TOKEN_ENV_VAR
        self._token = secrets.token_urlsafe(32)
        self._server: asyncio.AbstractServer | None = None
        self._port: int = 0
        self._revoked: bool = False
        self._closed: bool = False
        self._desktop_used: bool = False
        self._observations: OrderedDict[str, DesktopObservation] = OrderedDict()
        self._active_handlers: set[asyncio.Task[Any]] = set()
        self._tool_call_count: int = 0

    @property
    def port(self) -> int:
        return self._port

    @property
    def url(self) -> str:
        if self._port <= 0:
            raise RuntimeError("DesktopMcpBridge not started")
        return f"http://127.0.0.1:{self._port}{DESKTOP_MCP_PATH}"

    @property
    def token(self) -> str:
        return self._token

    @property
    def desktop_used(self) -> bool:
        return self._desktop_used

    @property
    def tool_call_count(self) -> int:
        return self._tool_call_count

    def child_env_overrides(self) -> dict[str, str]:
        return {self.token_env_var: self._token}

    def revoke(self) -> None:
        """Immediately revoke desktop tool authority for this run (Step 0 of hard stop)."""
        self._revoked = True
        self.tool_gate.revoke_run(self.run_id)
        self._observations.clear()

    async def start(self) -> str:
        if self._server is not None:
            return self.url
        self._server = await asyncio.start_server(
            self._handle_connection,
            host="127.0.0.1",
            port=0,
        )
        sockets = self._server.sockets or ()
        if not sockets:
            await self.aclose()
            raise RuntimeError("DesktopMcpBridge failed to bind loopback socket")
        self._port = int(sockets[0].getsockname()[1])
        return self.url

    async def aclose(self) -> None:
        self._closed = True
        self.revoke()
        srv = self._server
        self._server = None
        if srv is not None:
            srv.close()
            try:
                await srv.wait_closed()
            except Exception:
                pass
        for task in list(self._active_handlers):
            if not task.done():
                task.cancel()
        if self._active_handlers:
            await asyncio.gather(*list(self._active_handlers), return_exceptions=True)
            self._active_handlers.clear()

    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        cur = asyncio.current_task()
        if cur is not None:
            self._active_handlers.add(cur)
        try:
            while not self._closed:
                req = await self._read_http_request(reader)
                if req is None:
                    break
                method, raw_path, headers, body, keep_alive = req
                status, reason, resp_headers, resp_body = await self._dispatch_http(
                    method=method,
                    raw_path=raw_path,
                    headers=headers,
                    body=body,
                )
                if not keep_alive or self._closed:
                    resp_headers["Connection"] = "close"
                else:
                    resp_headers["Connection"] = "keep-alive"
                resp_headers["Content-Length"] = str(len(resp_body))
                head = f"HTTP/1.1 {status} {reason}\r\n" + "".join(
                    f"{k}: {v}\r\n" for k, v in resp_headers.items()
                ) + "\r\n"
                writer.write(head.encode("latin1") + resp_body)
                await writer.drain()
                if not keep_alive:
                    break
        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError, TimeoutError):
            pass
        except Exception as exc:
            _log.debug("desktop_mcp_conn_err err=%s", type(exc).__name__)
        finally:
            if cur is not None:
                self._active_handlers.discard(cur)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _read_http_request(
        self,
        reader: asyncio.StreamReader,
    ) -> tuple[str, str, dict[str, str], bytes, bool] | None:
        try:
            async with asyncio.timeout(_HTTP_READ_TIMEOUT_S):
                req_line = await reader.readline()
                if not req_line:
                    return None
                if len(req_line) > 4096:
                    return ("INVALID", "/", {}, b"", False)
                parts = req_line.decode("latin1", errors="replace").strip().split(" ", 2)
                if len(parts) != 3:
                    return ("INVALID", "/", {}, b"", False)
                method, raw_path, version = parts
                headers: dict[str, str] = {}
                header_bytes = len(req_line)
                while True:
                    line = await reader.readline()
                    if not line:
                        return None
                    header_bytes += len(line)
                    if header_bytes > _MAX_HTTP_HEADER_BYTES:
                        return ("TOO_LARGE", raw_path, headers, b"", False)
                    if line == b"\r\n" or line == b"\n":
                        break
                    decoded = line.decode("latin1", errors="replace")
                    if ":" not in decoded:
                        return ("INVALID", raw_path, headers, b"", False)
                    k, v = decoded.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

                te = headers.get("transfer-encoding", "").lower()
                if "chunked" in te:
                    chunks: list[bytes] = []
                    total = 0
                    while True:
                        size_line = await reader.readline()
                        if not size_line:
                            return None
                        size_tok = size_line.decode("latin1", errors="replace").split(";", 1)[0].strip()
                        try:
                            chunk_len = int(size_tok, 16)
                        except ValueError:
                            return ("INVALID", raw_path, headers, b"", False)
                        if chunk_len < 0 or total + chunk_len > _MAX_HTTP_BODY_BYTES:
                            return ("TOO_LARGE", raw_path, headers, b"", False)
                        if chunk_len == 0:
                            # Consume trailing CRLF after final zero chunk.
                            await reader.readline()
                            break
                        data = await reader.readexactly(chunk_len)
                        await reader.readexactly(2)  # CRLF
                        chunks.append(data)
                        total += chunk_len
                    body = b"".join(chunks)
                else:
                    cl_raw = headers.get("content-length", "0").strip()
                    try:
                        cl = int(cl_raw)
                    except ValueError:
                        return ("INVALID", raw_path, headers, b"", False)
                    if cl < 0 or cl > _MAX_HTTP_BODY_BYTES:
                        return ("TOO_LARGE", raw_path, headers, b"", False)
                    body = await reader.readexactly(cl) if cl > 0 else b""
                conn_hdr = headers.get("connection", "").lower()
                keep_alive = (version.upper() == "HTTP/1.1" and conn_hdr != "close") or conn_hdr == "keep-alive"
                return method.upper(), raw_path, headers, body, keep_alive
        except (asyncio.IncompleteReadError, TimeoutError):
            return None

    async def _dispatch_http(
        self,
        *,
        method: str,
        raw_path: str,
        headers: dict[str, str],
        body: bytes,
    ) -> tuple[int, str, dict[str, str], bytes]:
        if method == "INVALID":
            return 400, "Bad Request", {"Content-Type": "application/json"}, b'{"error":"bad_request"}'
        if method == "TOO_LARGE":
            return 413, "Payload Too Large", {"Content-Type": "application/json"}, b'{"error":"payload_too_large"}'

        # DNS-rebinding & browser CSRF defense: exact loopback Host and no Origin allowed.
        expected_host = f"127.0.0.1:{self._port}"
        req_host = headers.get("host", "").strip().lower()
        if req_host != expected_host:
            return 403, "Forbidden", {"Content-Type": "application/json"}, b'{"error":"invalid_host"}'
        if "origin" in headers:
            return 403, "Forbidden", {"Content-Type": "application/json"}, b'{"error":"origin_forbidden"}'

        # Constant-time Bearer authentication.
        auth = headers.get("authorization", "")
        expected_auth = f"Bearer {self._token}"
        if not auth or not hmac.compare_digest(auth.encode("utf-8"), expected_auth.encode("utf-8")):
            return 401, "Unauthorized", {"Content-Type": "application/json"}, b'{"error":"unauthorized"}'

        path = raw_path.split("?", 1)[0]
        if path != DESKTOP_MCP_PATH:
            return 404, "Not Found", {"Content-Type": "application/json"}, b'{"error":"not_found"}'

        if method == "GET":
            return 405, "Method Not Allowed", {"Allow": "POST, DELETE"}, b""
        if method == "DELETE":
            return 204, "No Content", {}, b""
        if method != "POST":
            return 405, "Method Not Allowed", {"Allow": "POST, DELETE"}, b""

        try:
            msg = json.loads(body.decode("utf-8")) if body else {}
        except Exception:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            return 400, "Bad Request", {"Content-Type": "application/json"}, json.dumps(err).encode("utf-8")

        if not isinstance(msg, dict):
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
            return 400, "Bad Request", {"Content-Type": "application/json"}, json.dumps(err).encode("utf-8")

        rpc_id = msg.get("id")
        rpc_method = str(msg.get("method") or "")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        # JSON-RPC notifications (no `id`) receive 202 Accepted per MCP Streamable-HTTP spec.
        if rpc_id is None:
            return 202, "Accepted", {}, b""

        resp_headers = {"Content-Type": "application/json"}
        proto_ver = headers.get("mcp-protocol-version")
        if proto_ver and re.fullmatch(r"[0-9A-Za-z._-]{1,32}", proto_ver):
            resp_headers["MCP-Protocol-Version"] = proto_ver

        rpc_resp = await self._handle_rpc(rpc_id=rpc_id, method=rpc_method, params=params)
        payload = json.dumps(rpc_resp, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return 200, "OK", resp_headers, payload

    async def _handle_rpc(
        self,
        *,
        rpc_id: Any,
        method: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        if method == "initialize":
            req_ver = str(params.get("protocolVersion") or "2025-06-18")
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "protocolVersion": req_ver,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": self.server_name, "version": "1.0.0"},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": rpc_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": rpc_id, "result": {"tools": _tool_definitions()}}
        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": rpc_id, "result": {"prompts": []}}
        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": rpc_id, "result": {"resources": []}}
        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            result = await self._call_tool(tool_name, args)
            return {"jsonrpc": "2.0", "id": rpc_id, "result": result}
        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _text_tool_result(self, payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
        return {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
            "isError": is_error,
        }

    def _is_revoked(self) -> bool:
        return self._revoked or self._closed or self.tool_gate.is_run_revoked(self.run_id)

    async def _call_tool(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        self._tool_call_count += 1
        if tool_name == "observe_screen":
            return await self._tool_observe_screen(args)
        if tool_name == "act_desktop":
            return await self._tool_act_desktop(args)
        if tool_name == "report_progress":
            return await self._tool_report_progress(args)
        return self._text_tool_result(
            {"ok": False, "error": f"unknown_tool:{tool_name}", "evidence_state": EvidenceState.NOT_EXECUTED.value},
            is_error=True,
        )

    async def _tool_observe_screen(self, args: dict[str, Any]) -> dict[str, Any]:
        if self._is_revoked():
            return self._text_tool_result(
                {"ok": False, "error": "run_revoked", "evidence_state": EvidenceState.NOT_EXECUTED.value, "must_stop": True},
                is_error=True,
            )
        if self.hooks.frame_hold_reason is not None:
            hold = self.hooks.frame_hold_reason()
            if hold:
                return self._text_tool_result(
                    {
                        "ok": False,
                        "error": f"frame_held:{hold}",
                        "evidence_state": EvidenceState.NOT_EXECUTED.value,
                        "must_stop": False,
                    },
                    is_error=True,
                )
        include_ax = bool(args.get("include_ax", False))
        include_image = bool(args.get("include_image", True))
        try:
            obs = await self.hooks.observe(include_ax, include_image)
        except Exception as exc:
            _log.debug("desktop_mcp_observe_err err=%s", type(exc).__name__)
            return self._text_tool_result(
                {"ok": False, "error": "observe_failed", "evidence_state": EvidenceState.NOT_EXECUTED.value},
                is_error=True,
            )
        if self._is_revoked():
            return self._text_tool_result(
                {"ok": False, "error": "run_revoked", "evidence_state": EvidenceState.NOT_EXECUTED.value, "must_stop": True},
                is_error=True,
            )
        if not obs.ok:
            return self._text_tool_result(
                {
                    "ok": False,
                    "error": obs.error or "screen_unavailable",
                    "evidence_state": EvidenceState.NOT_EXECUTED.value,
                    "must_stop": obs.error in ("run_revoked", "user_takeover_active"),
                },
                is_error=True,
            )
        self._desktop_used = True
        token = self.tool_gate.coord.issue_observation(
            task_id=self.task_id,
            run_id=self.run_id,
            target_id=self.target_id,
            window_identity=obs.window_identity,
            frame_seq=obs.frame_seq,
        )
        self._observations[token.observation_id] = obs
        while len(self._observations) > _MAX_CACHED_OBSERVATIONS:
            self._observations.popitem(last=False)

        payload: dict[str, Any] = {
            "ok": True,
            "observation_id": token.observation_id,
            "target_id": self.target_id,
            "frame_seq": obs.frame_seq,
            "width": obs.width,
            "height": obs.height,
            "coord_space": "0-1000 normalized (0,0 top-left to 1000,1000 bottom-right)",
            "mode": obs.mode,
            "can_act": bool(obs.can_act),
            "frontmost_app": redact(obs.frontmost_app or "")[:120],
            "window_title": redact(obs.window_title or "")[:160],
            "window_identity": redact(obs.window_identity or "")[:160],
        }
        if obs.ax_summary:
            payload["ax_summary"] = obs.ax_summary
        content: list[dict[str, Any]] = [
            {"type": "text", "text": json.dumps(payload, ensure_ascii=False)},
        ]
        if include_image and obs.jpeg_bytes:
            content.append(
                {
                    "type": "image",
                    "data": base64.b64encode(obs.jpeg_bytes).decode("ascii"),
                    "mimeType": "image/jpeg",
                }
            )
        return {"content": content, "isError": False}

    async def _tool_act_desktop(self, args: dict[str, Any]) -> dict[str, Any]:
        if self._is_revoked():
            return self._text_tool_result(
                {
                    "ok": False,
                    "evidence_state": EvidenceState.NOT_EXECUTED.value,
                    "receipt": "run_revoked",
                    "must_reobserve": False,
                    "must_stop": True,
                },
                is_error=True,
            )

        obs_id = str(args.get("observation_id") or "").strip()
        dsl_line = str(args.get("dsl_line") or "").strip()
        action_key = str(args.get("action_key") or "").strip()
        idempotent = bool(args.get("idempotent", False))

        if not obs_id or not dsl_line or not action_key:
            return self._text_tool_result(
                {
                    "ok": False,
                    "evidence_state": EvidenceState.NOT_EXECUTED.value,
                    "receipt": "missing_required_arguments",
                    "must_reobserve": True,
                    "must_stop": False,
                },
                is_error=True,
            )
        if len(dsl_line) > _MAX_DSL_LINE_CHARS or len(action_key) > _MAX_ACTION_KEY_CHARS:
            return self._text_tool_result(
                {
                    "ok": False,
                    "evidence_state": EvidenceState.NOT_EXECUTED.value,
                    "receipt": "argument_too_long",
                    "must_reobserve": False,
                    "must_stop": False,
                },
                is_error=True,
            )

        if self.hooks.frame_hold_reason is not None:
            hold = self.hooks.frame_hold_reason()
            if hold:
                return self._text_tool_result(
                    {
                        "ok": False,
                        "evidence_state": EvidenceState.NOT_EXECUTED.value,
                        "receipt": f"frame_held:{hold}",
                        "must_reobserve": True,
                        "must_stop": False,
                    },
                    is_error=True,
                )

        action_cmd = parse_dsl_line(dsl_line)
        if action_cmd is None or action_cmd.verb not in ALLOWED_DESKTOP_DSL_VERBS:
            bad_verb = action_cmd.verb if action_cmd is not None else "unparsed"
            return self._text_tool_result(
                {
                    "ok": False,
                    "evidence_state": EvidenceState.NOT_EXECUTED.value,
                    "receipt": f"disallowed_desktop_verb:{bad_verb}",
                    "must_reobserve": False,
                    "must_stop": False,
                },
                is_error=True,
            )

        obs = self._observations.get(obs_id)
        if obs is None or not obs.ok:
            return self._text_tool_result(
                {
                    "ok": False,
                    "evidence_state": EvidenceState.NOT_EXECUTED.value,
                    "receipt": "unknown_observation",
                    "must_reobserve": True,
                    "must_stop": False,
                },
                is_error=True,
            )
        if not obs.can_act:
            return self._text_tool_result(
                {
                    "ok": False,
                    "evidence_state": EvidenceState.DENIED.value,
                    "receipt": "mode_readonly_or_unavailable",
                    "must_reobserve": False,
                    "must_stop": True,
                },
                is_error=True,
            )

        translator = self.hooks.translate_dsl
        wire_line = (
            translator(action_cmd, obs.width, obs.height, obs.platform)
            if translator is not None
            else translate_desktop_dsl_to_wire(action_cmd, obs.width, obs.height, platform=obs.platform)
        )
        if not wire_line:
            return self._text_tool_result(
                {
                    "ok": False,
                    "evidence_state": EvidenceState.NOT_EXECUTED.value,
                    "receipt": "bad_command",
                    "must_reobserve": False,
                    "must_stop": False,
                },
                is_error=True,
            )

        current_win = (
            self.hooks.current_window_identity()
            if self.hooks.current_window_identity is not None
            else obs.window_identity
        )
        under_label = " ".join(part for part in (obs.frontmost_app, obs.window_title) if part).strip()
        self._desktop_used = True

        async def _guarded_exec(canonical_wire_line: str) -> tuple[bool, str]:
            if self._is_revoked():
                return False, "run_revoked"
            if self.hooks.frame_hold_reason is not None:
                hold_now = self.hooks.frame_hold_reason()
                if hold_now:
                    return False, f"frame_held:{hold_now}"
            res = await self.hooks.execute(action_cmd, canonical_wire_line, obs)
            return bool(res.ok), (res.receipt or res.error or ("ok" if res.ok else "effect_unknown"))

        state, receipt = await self.tool_gate.execute_desktop_action(
            task_id=self.task_id,
            run_id=self.run_id,
            observation_id=obs_id,
            action_key=action_key,
            dsl_line=wire_line,
            target_id=self.target_id,
            current_window_identity=current_win,
            under=under_label,
            idempotent=idempotent,
            executor=_guarded_exec,
            confirm_override=self.hooks.confirm,
            consume_on_mutation=True,
        )
        # Drop cached observation after mutating execution so stale frames cannot be reused.
        if action_cmd.verb in MUTATING or action_cmd.verb in ("double_click", "right_click", "key", "hold_key"):
            self._observations.pop(obs_id, None)

        ok = state in (EvidenceState.VERIFIED, EvidenceState.DISPATCHED)
        must_stop = (
            state in (EvidenceState.UNKNOWN, EvidenceState.DENIED)
            or receipt in ("run_revoked", "user_takeover_active")
            or self._is_revoked()
        )
        return self._text_tool_result(
            {
                "ok": ok,
                "evidence_state": state.value,
                "evidence_label": state.label_zh(),
                "receipt": redact(str(receipt))[:200],
                "must_reobserve": not must_stop,
                "must_stop": must_stop,
            },
            is_error=not ok,
        )

    async def _tool_report_progress(self, args: dict[str, Any]) -> dict[str, Any]:
        if self._is_revoked():
            return self._text_tool_result(
                {"ok": False, "error": "run_revoked", "must_stop": True},
                is_error=True,
            )
        raw = str(args.get("summary") or "").replace("\r", " ").replace("\n", " ").strip()
        summary = redact(raw)[:_MAX_PROGRESS_SUMMARY_CHARS].strip()
        if not summary:
            return self._text_tool_result({"ok": False, "error": "empty_summary"}, is_error=True)
        if self.progress_callback is not None:
            try:
                cb_res = self.progress_callback(
                    {
                        "task_id": self.task_id,
                        "method": "stardive_desktop/report_progress",
                        "item_type": "desktopProgress",
                        "stage": "desktopProgress",
                        "summary": summary,
                    }
                )
                if inspect.isawaitable(cb_res):
                    await cb_res
            except Exception as exc:
                _log.debug("desktop_mcp_progress_err err=%s", type(exc).__name__)
        return self._text_tool_result({"ok": True})


__all__ = [
    "ALLOWED_DESKTOP_DSL_VERBS",
    "DESKTOP_MCP_DEFAULT_SERVER_NAME",
    "DESKTOP_MCP_ENV_VAR_RE",
    "DESKTOP_MCP_PATH",
    "DESKTOP_MCP_SERVER_NAME_RE",
    "DESKTOP_MCP_TOKEN_ENV_VAR",
    "DESKTOP_MCP_URL_RE",
    "ConfirmDesktopCallback",
    "DesktopActionResult",
    "DesktopBridgeHooks",
    "DesktopMcpBridge",
    "DesktopObservation",
    "ExecuteDesktopCallback",
    "FrameHoldCheckCallback",
    "ObserveDesktopCallback",
    "WindowIdentityCallback",
    "translate_desktop_dsl_to_wire",
]
