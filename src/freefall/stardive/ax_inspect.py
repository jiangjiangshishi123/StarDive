"""Bounded local accessibility (AX) structural summary for ROI and full-screen inspect.

Built strictly on top of existing protocol v1 `ax.query` -> `ax.result` (zero wire changes,
capability-gated across macOS and Windows with zero platform branching).

Privacy invariants:
- Any element whose role/subrole/title/label/placeholder/id indicates a password or secure
  field is dropped unconditionally.
- Text input controls (`AXTextField`, `AXTextArea`, `AXSearchField`, `AXComboBox`, `edit`,
  `textfield`, `textarea`, `searchfield`, `combobox`, `document`, etc.) NEVER expose `value`.
- Toggle/checkbox controls only expose normalized boolean checked state (`[已勾选]` / `[未勾选]`).
- Strictly fail-open: missing capability, active `frames_held`, invalid frame, timeout, or
  malformed replies return `None` without ever blocking or failing an inspect turn.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

HEADER_LINE = "[局部AX控件摘要（坐标与当前画面0-1000一致）]"
DEFAULT_MAX_ITEMS = 12
DEFAULT_MAX_CHARS = 900
DEFAULT_LABEL_MAX_CHARS = 36
DEFAULT_TIMEOUT_S = 0.18

_SECURE_MARKER_RE = re.compile(r"(?:secure|password|passwd|passcode)", re.I)
_ZH_PASSWORD_RE = re.compile(r"(?:密码|口令)")
_SENSITIVE_VALUE_RE = re.compile(
    r"(?:sk-[A-Za-z0-9]{12,}|gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|"
    r"AKIA[0-9A-Z]{16}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|Bearer\s+\S{12,})",
    re.I,
)
_WHITESPACE_RE = re.compile(r"\s+")

_TEXT_INPUT_ROLES: frozenset[str] = frozenset(
    {
        "axtextfield",
        "axtextarea",
        "axsearchfield",
        "axcombobox",
        "axdocument",
        "edit",
        "field",
        "textfield",
        "textarea",
        "search",
        "searchfield",
        "combobox",
        "document",
        "webarea",
        "textentry",
        "input",
    }
)

_TOGGLE_ROLES: frozenset[str] = frozenset(
    {
        "axcheckbox",
        "axradiobutton",
        "axswitch",
        "checkbox",
        "radio",
        "radiobutton",
        "switch",
        "toggle",
        "togglebutton",
    }
)

_INTERACTIVE_ROLES: frozenset[str] = (
    _TEXT_INPUT_ROLES
    | _TOGGLE_ROLES
    | frozenset(
        {
            "axbutton",
            "button",
            "axtab",
            "tab",
            "tabitem",
            "axlink",
            "link",
            "hyperlink",
            "axmenuitem",
            "menuitem",
            "axmenubutton",
            "menubutton",
            "axpopupbutton",
            "popup",
            "popupbutton",
            "axdisclosuretriangle",
            "disclosure",
            "axslider",
            "slider",
            "axmenubaritem",
            "menubaritem",
            "axincrementor",
            "spinner",
        }
    )
)

_STATIC_CONTENT_ROLES: frozenset[str] = frozenset(
    {
        "axstatictext",
        "statictext",
        "text",
        "aximage",
        "image",
    }
)

_DISPLAY_ROLE_MAP: dict[str, str] = {
    "axbutton": "Button",
    "button": "Button",
    "axcheckbox": "CheckBox",
    "checkbox": "CheckBox",
    "axradiobutton": "RadioButton",
    "radio": "RadioButton",
    "radiobutton": "RadioButton",
    "axswitch": "Switch",
    "switch": "Switch",
    "toggle": "Switch",
    "togglebutton": "Switch",
    "axtab": "Tab",
    "tab": "Tab",
    "tabitem": "Tab",
    "axlink": "Link",
    "link": "Link",
    "hyperlink": "Link",
    "axmenuitem": "MenuItem",
    "menuitem": "MenuItem",
    "axmenubutton": "MenuButton",
    "menubutton": "MenuButton",
    "axpopupbutton": "PopUpButton",
    "popup": "PopUpButton",
    "popupbutton": "PopUpButton",
    "axtextfield": "TextField",
    "textfield": "TextField",
    "field": "TextField",
    "edit": "TextField",
    "textentry": "TextField",
    "input": "TextField",
    "axtextarea": "TextArea",
    "textarea": "TextArea",
    "axsearchfield": "SearchField",
    "searchfield": "SearchField",
    "search": "SearchField",
    "axcombobox": "ComboBox",
    "combobox": "ComboBox",
    "axdocument": "Document",
    "document": "Document",
    "webarea": "Document",
    "axstatictext": "StaticText",
    "statictext": "StaticText",
    "text": "StaticText",
    "aximage": "Image",
    "image": "Image",
    "axslider": "Slider",
    "slider": "Slider",
    "axdisclosuretriangle": "Disclosure",
    "disclosure": "Disclosure",
    "axmenubaritem": "MenuBarItem",
    "menubaritem": "MenuBarItem",
}

_CHECKED_TRUE_TOKENS: frozenset[str] = frozenset({"1", "true", "on", "checked"})
_CHECKED_FALSE_TOKENS: frozenset[str] = frozenset({"0", "false", "off", "unchecked"})


@dataclass(frozen=True)
class LocalAXSummary:
    items: tuple[str, ...]
    block: str
    total_matched: int
    elapsed_ms: float


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _normalize_role_key(raw_role: Any) -> str:
    if not isinstance(raw_role, str):
        return ""
    return raw_role.strip().lower().replace("_", "").replace("-", "").replace(" ", "")


def _display_role(raw_role: str, role_key: str) -> str:
    mapped = _DISPLAY_ROLE_MAP.get(role_key)
    if mapped is not None:
        return mapped
    cleaned = raw_role.strip()
    if cleaned.startswith("AX") and len(cleaned) > 2:
        return cleaned[2:]
    return cleaned or "Control"


def _clean_label(raw: Any, *, max_chars: int = DEFAULT_LABEL_MAX_CHARS) -> str:
    if not isinstance(raw, str):
        return ""
    collapsed = _WHITESPACE_RE.sub(" ", raw).strip()
    if not collapsed:
        return ""
    sanitized = "".join(ch for ch in collapsed if ch.isprintable()).replace('"', "'").strip()
    if not sanitized or _SENSITIVE_VALUE_RE.search(sanitized):
        return ""
    if len(sanitized) > max_chars:
        return sanitized[: max(1, max_chars - 1)] + "…"
    return sanitized


def _is_secure_element(el: dict[str, Any], role_key: str) -> bool:
    for field in ("role", "subrole", "title", "label", "placeholder", "id"):
        val = el.get(field)
        if isinstance(val, str) and val and _SECURE_MARKER_RE.search(val):
            return True
    if role_key in _TEXT_INPUT_ROLES:
        for field in ("title", "label", "placeholder", "help", "id"):
            val = el.get(field)
            if isinstance(val, str) and val and _ZH_PASSWORD_RE.search(val):
                return True
    return False


def _toggle_state_tag(raw_value: Any) -> str | None:
    if isinstance(raw_value, bool):
        return "[已勾选]" if raw_value else "[未勾选]"
    if isinstance(raw_value, int):
        if raw_value == 1:
            return "[已勾选]"
        if raw_value == 0:
            return "[未勾选]"
        return None
    if isinstance(raw_value, str):
        token = raw_value.strip().lower()
        if token in _CHECKED_TRUE_TOKENS:
            return "[已勾选]"
        if token in _CHECKED_FALSE_TOKENS:
            return "[未勾选]"
    return None


def _layer_tag(el: dict[str, Any]) -> str | None:
    layer = el.get("layer")
    if isinstance(layer, str):
        low = layer.strip().lower()
        if low == "menu":
            return "[菜单]"
        if low == "popover":
            return "[浮层]"
        if low in ("dialog", "sheet"):
            return "[弹窗]"
    dialog = el.get("dialog")
    if isinstance(dialog, str) and dialog.strip():
        return "[弹窗]"
    return None


def _extract_label(el: dict[str, Any], role_key: str) -> str:
    if role_key in _TEXT_INPUT_ROLES:
        # Text inputs must NEVER expose `value`; also skip a title mirrored verbatim from `value`.
        raw_val = el.get("value")
        val_str = raw_val.strip() if isinstance(raw_val, str) and raw_val.strip() else None
        for key in ("title", "label", "placeholder", "help"):
            raw = el.get(key)
            if not isinstance(raw, str) or not raw.strip():
                continue
            if val_str is not None and key in ("title", "label") and raw.strip() == val_str:
                continue
            cleaned = _clean_label(raw)
            if cleaned:
                return cleaned
        return ""

    for key in ("title", "label", "placeholder", "help", "ancestor"):
        cleaned = _clean_label(el.get(key))
        if cleaned:
            return cleaned

    if role_key in ("axstatictext", "statictext", "text"):
        return _clean_label(el.get("value"))
    return ""


def _parse_frame_size(reply: dict[str, Any]) -> tuple[float, float] | None:
    frame = reply.get("frame")
    if not isinstance(frame, (list, tuple)) or len(frame) != 2:
        return None
    fw, fh = frame[0], frame[1]
    if not (_is_finite_number(fw) and _is_finite_number(fh)) or fw <= 0 or fh <= 0:
        return None
    return float(fw), float(fh)


def _parse_crop_region(
    crop_region: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float] | None:
    if crop_region is None:
        return None
    if not isinstance(crop_region, (list, tuple)) or len(crop_region) != 4:
        return None
    rx, ry, rw, rh = crop_region
    if not all(_is_finite_number(v) for v in (rx, ry, rw, rh)):
        return None
    if rw <= 0 or rh <= 0:
        return None
    return float(rx), float(ry), float(rw), float(rh)


def _map_center_norm1000(
    el: dict[str, Any],
    fw: float,
    fh: float,
    crop: tuple[float, float, float, float] | None,
) -> tuple[int, int] | None:
    x, y, w, h = el.get("x"), el.get("y"), el.get("w"), el.get("h")
    if not all(_is_finite_number(v) for v in (x, y, w, h)):
        return None
    if w <= 0 or h <= 0:
        return None

    ex0 = (float(x) / fw) * 1000.0
    ey0 = (float(y) / fh) * 1000.0
    ex1 = ((float(x) + float(w)) / fw) * 1000.0
    ey1 = ((float(y) + float(h)) / fh) * 1000.0

    vx0 = max(0.0, min(1000.0, ex0))
    vy0 = max(0.0, min(1000.0, ey0))
    vx1 = max(0.0, min(1000.0, ex1))
    vy1 = max(0.0, min(1000.0, ey1))
    if vx1 <= vx0 or vy1 <= vy0:
        return None

    if crop is not None:
        rx, ry, rw, rh = crop
        ix0 = max(vx0, rx)
        iy0 = max(vy0, ry)
        ix1 = min(vx1, rx + rw)
        iy1 = min(vy1, ry + rh)
        if ix1 <= ix0 or iy1 <= iy0:
            return None
        full_cx = (ix0 + ix1) * 0.5
        full_cy = (iy0 + iy1) * 0.5
        cx = int(round(((full_cx - rx) / rw) * 1000.0))
        cy = int(round(((full_cy - ry) / rh) * 1000.0))
    else:
        cx = int(round((vx0 + vx1) * 0.5))
        cy = int(round((vy0 + vy1) * 0.5))

    return max(0, min(1000, cx)), max(0, min(1000, cy))


def format_local_ax_summary(
    reply: dict[str, Any] | None,
    *,
    crop_region: tuple[float, float, float, float] | None = None,
    max_items: int = DEFAULT_MAX_ITEMS,
    max_chars: int = DEFAULT_MAX_CHARS,
    elapsed_ms: float = 0.0,
) -> LocalAXSummary | None:
    """Format a bounded, privacy-redacted local AX summary from an `ax.result` payload."""
    if not isinstance(reply, dict) or max_items <= 0 or max_chars <= len(HEADER_LINE) + 1:
        return None
    elements = reply.get("elements")
    if not isinstance(elements, list) or not elements:
        return None
    frame_size = _parse_frame_size(reply)
    if frame_size is None:
        return None
    if crop_region is not None:
        crop = _parse_crop_region(crop_region)
        if crop is None:
            return None
    else:
        crop = None

    fw, fh = frame_size
    candidates: list[tuple[tuple[int, int, int, int, int], str]] = []
    seen_keys: set[tuple[str, str, int, int]] = set()

    for idx, el in enumerate(elements):
        if not isinstance(el, dict):
            continue
        raw_role = el.get("role")
        if not isinstance(raw_role, str) or not raw_role.strip():
            continue
        role_key = _normalize_role_key(raw_role)
        if not role_key or _is_secure_element(el, role_key):
            continue

        coords = _map_center_norm1000(el, fw, fh, crop)
        if coords is None:
            continue
        cx, cy = coords

        is_interactive = role_key in _INTERACTIVE_ROLES
        is_static = role_key in _STATIC_CONTENT_ROLES
        label = _extract_label(el, role_key)
        if not is_interactive and not label:
            continue
        if not is_interactive and not is_static and not _layer_tag(el):
            continue

        role_disp = _display_role(raw_role, role_key)
        dedupe_key = (role_disp, label, cx, cy)
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)

        tags: list[str] = []
        ltag = _layer_tag(el)
        if ltag is not None:
            tags.append(ltag)
        if role_key in _TOGGLE_ROLES:
            ttag = _toggle_state_tag(el.get("value"))
            if ttag is not None:
                tags.append(ttag)
        if el.get("enabled") is False:
            tags.append("[已禁用]")

        tag_suffix = (" " + " ".join(tags)) if tags else ""
        if label:
            line = f'- {role_disp} "{label}" @({cx},{cy}){tag_suffix}'
        else:
            line = f"- {role_disp} @({cx},{cy}){tag_suffix}"

        has_layer = ltag is not None
        if has_layer and is_interactive:
            tier = 0
        elif has_layer:
            tier = 1
        elif is_interactive:
            tier = 2
        else:
            tier = 3

        sort_key = (tier, 0 if label else 1, cy // 20, cx, idx)
        candidates.append((sort_key, line))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])
    total_matched = len(candidates)

    selected: list[str] = []
    used_chars = len(HEADER_LINE)
    for _, line in candidates:
        if len(selected) >= max_items:
            break
        next_chars = used_chars + 1 + len(line)
        if next_chars > max_chars:
            break
        selected.append(line)
        used_chars = next_chars

    if not selected:
        return None

    block = "\n".join([HEADER_LINE, *selected])
    return LocalAXSummary(
        items=tuple(selected),
        block=block,
        total_matched=total_matched,
        elapsed_ms=float(elapsed_ms),
    )


def _is_frames_held(session: Any) -> bool:
    if getattr(session, "frames_held", None):
        return True
    state = getattr(session, "state", None)
    if isinstance(state, dict) and state.get("frames_held"):
        return True
    return False


def _is_valid_frame(frame: Any) -> bool:
    if frame is None:
        return False
    w = getattr(frame, "width", None)
    h = getattr(frame, "height", None)
    return _is_finite_number(w) and _is_finite_number(h) and w > 0 and h > 0


async def fetch_local_ax_summary(
    session: Any,
    frame: Any,
    *,
    crop_region: tuple[float, float, float, float] | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_items: int = DEFAULT_MAX_ITEMS,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> LocalAXSummary | None:
    """Query `ax.query` with strict capability/privacy guards and return a bounded summary.

    Strictly fail-open: returns `None` on missing capability, active `frames_held`, invalid
    frame, timeout, transport error, or empty/unmappable AX reply.
    """
    if session is None or not _is_valid_frame(frame):
        return None
    caps = getattr(session, "capabilities", ()) or ()
    if "ax.query" not in caps:
        return None
    if _is_frames_held(session):
        return None
    request_fn = getattr(session, "request", None)
    if not callable(request_fn):
        return None
    if not _is_finite_number(timeout_s) or timeout_s <= 0:
        return None

    qid = "ax_local_" + uuid.uuid4().hex[:16]
    t0 = time.monotonic()
    try:
        async with asyncio.timeout(float(timeout_s)):
            reply = await request_fn(qid, "ax.query", float(timeout_s), query_id=qid)
    except asyncio.CancelledError:
        raise
    except Exception:
        return None

    elapsed_ms = round(max(0.0, (time.monotonic() - t0) * 1000.0), 2)
    if _is_frames_held(session):
        return None
    if not isinstance(reply, dict):
        return None
    return format_local_ax_summary(
        reply,
        crop_region=crop_region,
        max_items=max_items,
        max_chars=max_chars,
        elapsed_ms=elapsed_ms,
    )
