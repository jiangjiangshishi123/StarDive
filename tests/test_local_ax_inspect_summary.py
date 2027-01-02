"""Unit tests for the shared bounded local AX structural summary engine (`ax_inspect.py`)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from freefall.stardive.ax_inspect import (
    HEADER_LINE,
    LocalAXSummary,
    fetch_local_ax_summary,
    format_local_ax_summary,
)


def _sample_reply(elements: list[dict[str, Any]], frame: list[int] | None = None) -> dict[str, Any]:
    return {
        "query_id": "ax_test_1",
        "app": "DemoApp",
        "frame": [1000, 1000] if frame is None else frame,
        "elements": elements,
    }


def test_fullscreen_norm1000_mapping_checkbox_disabled_and_layer_ordering():
    reply = _sample_reply(
        frame=[1280, 800],
        elements=[
            # StaticText (lowest priority)
            {"role": "AXStaticText", "title": "航班筛选", "x": 64, "y": 40, "w": 128, "h": 40},
            # Ordinary interactive controls
            {"role": "AXCheckBox", "title": "上午出发", "value": "0", "x": 320, "y": 280, "w": 176, "h": 99},
            {"role": "AXCheckBox", "title": "仅看直飞", "value": "1", "x": 320, "y": 400, "w": 176, "h": 40},
            {"role": "button", "title": "确认提交", "enabled": False, "x": 576, "y": 616, "w": 160, "h": 80},
            {"role": "AXSwitch", "title": "自动续费", "value": "on", "x": 128, "y": 500, "w": 64, "h": 32},
            # Dialog / menu layer elements MUST sort ahead of ordinary controls
            {"role": "AXButton", "title": "赠送", "layer": "dialog", "x": 813, "y": 564, "w": 128, "h": 40},
            {"role": "menuitem", "title": "复制链接", "layer": "menu", "x": 100, "y": 100, "w": 100, "h": 30},
        ],
    )

    summary = format_local_ax_summary(reply)
    assert isinstance(summary, LocalAXSummary)
    assert summary.total_matched == 7
    assert summary.block.startswith(HEADER_LINE + "\n")

    # Dialog & menu interactive controls appear first.
    assert "[菜单]" in summary.items[0] and "复制链接" in summary.items[0]
    assert "[弹窗]" in summary.items[1] and 'Button "赠送"' in summary.items[1]
    assert "@(685,730)" in summary.items[1]

    joined = summary.block
    assert '- CheckBox "上午出发" @(319,412) [未勾选]' in joined
    assert '- CheckBox "仅看直飞" @(319,525) [已勾选]' in joined
    assert '- Switch "自动续费" @(125,645) [已勾选]' in joined
    assert '- Button "确认提交" @(512,820) [已禁用]' in joined
    # StaticText appears after interactive controls.
    assert summary.items[-1].startswith('- StaticText "航班筛选"')


def test_roi_intersection_filter_and_local_0_1000_coordinate_remapping():
    # Full screen 1000x1000; ROI covers [200..600, 300..700] -> (200, 300, 400, 400).
    reply = _sample_reply(
        frame=[1000, 1000],
        elements=[
            # Completely outside ROI -> dropped
            {"role": "AXButton", "title": "左侧无关按钮", "x": 10, "y": 10, "w": 100, "h": 50},
            {"role": "AXButton", "title": "右下无关按钮", "x": 700, "y": 800, "w": 120, "h": 50},
            # Centered inside ROI: full center (400, 500) -> local ROI (500, 500)
            {"role": "AXButton", "title": "中心确认", "x": 300, "y": 450, "w": 200, "h": 100},
            # Near ROI top-left: full center (240, 340) -> local ROI (100, 100)
            {"role": "checkbox", "label": "记住选择", "value": "unchecked", "x": 220, "y": 320, "w": 40, "h": 40},
            # Partially intersecting right edge of ROI: [560..680, 480..520]
            # Clipped intersection is [560..600, 480..520] -> center (580, 500) -> local (950, 500)
            {"role": "AXButton", "title": "边缘按钮", "x": 560, "y": 480, "w": 120, "h": 40},
        ],
    )

    summary = format_local_ax_summary(reply, crop_region=(200.0, 300.0, 400.0, 400.0))
    assert summary is not None
    assert summary.total_matched == 3
    assert "左侧无关按钮" not in summary.block
    assert "右下无关按钮" not in summary.block
    assert '- CheckBox "记住选择" @(100,100) [未勾选]' in summary.block
    assert '- Button "中心确认" @(500,500)' in summary.block
    assert '- Button "边缘按钮" @(950,500)' in summary.block


def test_hard_privacy_redaction_drops_secure_and_strips_text_input_values():
    reply = _sample_reply(
        elements=[
            # Secure / password elements MUST be dropped completely
            {"role": "AXSecureTextField", "title": "主密码", "value": "TopSecret123!", "x": 100, "y": 100, "w": 200, "h": 30},
            {"role": "AXTextField", "subrole": "AXSecureTextField", "title": "PIN", "value": "998877", "x": 100, "y": 140, "w": 200, "h": 30},
            {"role": "edit", "id": "user_password_input", "title": "Login", "value": "Hunter2!", "x": 100, "y": 180, "w": 200, "h": 30},
            {"role": "AXTextField", "title": "Account Password", "value": "MyPass!99", "x": 100, "y": 220, "w": 200, "h": 30},
            {"role": "AXTextField", "placeholder": "请输入密码", "value": "CnPass!88", "x": 100, "y": 260, "w": 200, "h": 30},
            # Text inputs MUST keep role/label metadata ONLY, NEVER `value`
            {"role": "AXTextField", "title": "收件人", "value": "ceo@secret-corp.internal", "x": 100, "y": 320, "w": 200, "h": 30},
            {"role": "AXTextArea", "placeholder": "正文内容", "value": "CONFIDENTIAL_BODY_XYZ", "x": 100, "y": 370, "w": 300, "h": 80},
            {"role": "AXSearchField", "label": "站内搜索", "value": "PRIVATE_QUERY_42", "x": 100, "y": 470, "w": 200, "h": 30},
            {"role": "combobox", "title": "城市", "value": "PRIVATE_COMBO_VAL", "x": 100, "y": 520, "w": 200, "h": 30},
            {"role": "document", "title": "合同草稿", "value": "PRIVATE_DOC_CONTENT", "x": 100, "y": 570, "w": 300, "h": 80},
            # Edit control where UIA mirrored `value` into `title` must not leak it either
            {"role": "edit", "title": "MIRRORED_USER_DRAFT", "value": "MIRRORED_USER_DRAFT", "placeholder": "备注", "x": 100, "y": 670, "w": 200, "h": 30},
            # Toggle with non-boolean arbitrary string value must NOT echo the string
            {"role": "AXCheckBox", "title": "匿名提交", "value": "NOT_A_BOOL_SECRET", "x": 100, "y": 720, "w": 120, "h": 24},
        ]
    )

    summary = format_local_ax_summary(reply)
    assert summary is not None

    for leaked in (
        "TopSecret123!",
        "998877",
        "Hunter2!",
        "MyPass!99",
        "CnPass!88",
        "主密码",
        "user_password_input",
        "Account Password",
        "ceo@secret-corp.internal",
        "CONFIDENTIAL_BODY_XYZ",
        "PRIVATE_QUERY_42",
        "PRIVATE_COMBO_VAL",
        "PRIVATE_DOC_CONTENT",
        "MIRRORED_USER_DRAFT",
        "NOT_A_BOOL_SECRET",
    ):
        assert leaked not in summary.block

    assert '- TextField "收件人"' in summary.block
    assert '- TextArea "正文内容"' in summary.block
    assert '- SearchField "站内搜索"' in summary.block
    assert '- ComboBox "城市"' in summary.block
    assert '- Document "合同草稿"' in summary.block
    assert '- TextField "备注"' in summary.block
    assert '- CheckBox "匿名提交"' in summary.block


def test_strict_max_items_12_label_36_and_max_chars_900_caps():
    # 30 buttons with very long labels -> strictly <= 12 items, label <= 36 chars, total <= 900 chars.
    long_label = "这是一个非常非常长长长长长长长长长长长长长长长长长长长长的按钮标题超过三十六个字符"
    elements = [
        {
            "role": "AXButton",
            "title": f"条目{i:02d}_{long_label}",
            "x": 50 + (i % 5) * 180,
            "y": 50 + (i // 5) * 120,
            "w": 120,
            "h": 40,
        }
        for i in range(30)
    ]
    summary = format_local_ax_summary(_sample_reply(elements))
    assert summary is not None
    assert summary.total_matched == 30
    assert len(summary.items) <= 12
    assert len(summary.block) <= 900
    for item in summary.items:
        # Extract quoted label and assert <= 36 chars.
        first_q = item.index('"')
        second_q = item.index('"', first_q + 1)
        label = item[first_q + 1 : second_q]
        assert len(label) <= 36
        assert label.endswith("…")

    # Tight explicit max_chars cap is strictly enforced without truncating mid-line.
    tight = format_local_ax_summary(_sample_reply(elements), max_items=12, max_chars=220)
    assert tight is not None
    assert len(tight.block) <= 220
    assert len(tight.items) < 12


def test_fetch_local_ax_summary_guards_and_fail_open():
    valid_frame = SimpleNamespace(width=1280, height=800)

    async def run():
        called = 0

        async def ok_request(qid: str, kind: str, timeout: float, **kwargs):
            nonlocal called
            called += 1
            assert kind == "ax.query"
            assert kwargs.get("query_id") == qid
            return {
                "query_id": qid,
                "frame": [1280, 800],
                "elements": [
                    {"role": "AXButton", "title": "提交", "x": 600, "y": 380, "w": 80, "h": 40},
                ],
            }

        # 1. Missing "ax.query" capability -> fail-open None without calling request.
        no_cap_session = SimpleNamespace(capabilities=set(), frames_held=None, state={}, request=ok_request)
        assert await fetch_local_ax_summary(no_cap_session, valid_frame) is None
        assert called == 0

        # 2. Active `frames_held` on session or session.state -> fail-open None without calling request.
        held_session = SimpleNamespace(
            capabilities={"ax.query"},
            frames_held=("password field visible", 1.0),
            state={},
            request=ok_request,
        )
        assert await fetch_local_ax_summary(held_session, valid_frame) is None
        assert called == 0

        held_state_session = SimpleNamespace(
            capabilities={"ax.query"},
            frames_held=None,
            state={"frames_held": "privacy hold"},
            request=ok_request,
        )
        assert await fetch_local_ax_summary(held_state_session, valid_frame) is None
        assert called == 0

        # 3. Invalid frame -> fail-open None without calling request.
        ok_session = SimpleNamespace(capabilities={"ax.query"}, frames_held=None, state={}, request=ok_request)
        assert await fetch_local_ax_summary(ok_session, None) is None
        assert await fetch_local_ax_summary(ok_session, SimpleNamespace(width=0, height=800)) is None
        assert called == 0

        # 4. Normal happy path succeeds and records elapsed_ms.
        res = await fetch_local_ax_summary(ok_session, valid_frame)
        assert res is not None
        assert called == 1
        assert '- Button "提交" @(500,500)' in res.block
        assert res.elapsed_ms >= 0.0

        # 5. Timeout -> strictly fail-open None.
        async def slow_request(*_args, **_kwargs):
            await asyncio.sleep(0.5)
            return {}

        slow_session = SimpleNamespace(capabilities={"ax.query"}, frames_held=None, state={}, request=slow_request)
        assert await fetch_local_ax_summary(slow_session, valid_frame, timeout_s=0.04) is None

        # 6. Exception in request -> strictly fail-open None.
        async def error_request(*_args, **_kwargs):
            raise RuntimeError("ws disconnected")

        err_session = SimpleNamespace(capabilities={"ax.query"}, frames_held=None, state={}, request=error_request)
        assert await fetch_local_ax_summary(err_session, valid_frame) is None

        # 7. Empty elements or missing frame metadata -> fail-open None.
        async def empty_request(qid: str, *_args, **_kwargs):
            return {"query_id": qid, "frame": [1280, 800], "elements": []}

        empty_session = SimpleNamespace(capabilities={"ax.query"}, frames_held=None, state={}, request=empty_request)
        assert await fetch_local_ax_summary(empty_session, valid_frame) is None

    asyncio.run(run())
