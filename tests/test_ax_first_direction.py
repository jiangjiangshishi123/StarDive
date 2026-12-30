"""A directional request must resolve among controls of the named role."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from brain_host import as_brain_host
from freefall.config import Config
from freefall.server.controls import match_unique_control
from freefall.server.session import NoModel, Session


@pytest.mark.parametrize("platform", ["macos", "windows"])
@pytest.mark.parametrize("side,expected", [("左", 1), ("右", 2)])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "name,suffix,role,other",
    [
        ("下载", "按钮", "Button", "Link"),
        ("下载", "链接", "Link", "Button"),
        ("新建", "标签页", "Tab", "Button"),
        ("下载", "按钮", "Button", "Button"),
        ("下载", "链接", "Link", "Link"),
        ("新建", "标签页", "Tab", "Tab"),
    ],
)
def test_visible_plan_keeps_direction_within_the_named_role(
    monkeypatch, platform, side, expected, reverse, name, suffix, role, other
):
    as_brain_host(monkeypatch, platform)
    frame = SimpleNamespace(seq=7, width=800, height=600)
    words = f"点击{side}边的{name}{suffix}"

    def row(n, x, kind, title):
        native = "AX" + kind if platform == "macos" else kind.lower()
        return dict(n=n, id=f"item{n}|fixture", role=native, title=title, x=x, y=40, w=80, h=24)

    rows = [row(1, 200, role, name), row(2, 400, role, name), row(3, 20 if side == "左" else 620, other, name + suffix)]
    # A full title of the requested role remains eligible at the outer edge.
    if other == role:
        expected = 3
    if reverse:
        rows.reverse()

    async def query(key, event, timeout, **data):
        assert event == "ax.query" and data == {"query_id": key, "controls_frame": frame.seq}
        return dict(controls_table="ui_synthetic", frame=[800, 600], elements=rows)

    async def run():
        s = Session(Config(provider="fake", decider="fake", log_sessions=False), ws=AsyncMock())
        try:
            s.platform, s.owner, s.owner_proof = platform, True, "fixture"
            s.capabilities.update({"ax.query", "ax.controls"})
            s.current = 1
            s.user_tasks.add(1)
            s.request = query
            planner = s.brain(planning=True, model=NoModel())
            planner.task = words
            table, lines = await planner._visible_plan(frame, turn=1)
            assert lines == [f"press #{expected}"]
            assert planner.gate.control_table is table
            assert planner.gate.control_command == lines[0]
            choice, line = match_unique_control(words, table)
            assert (choice.n, line) == (expected, lines[0])
            assert not s.acted
            s.ws.send.assert_not_awaited()
        finally:
            await s.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "words,roles_and_titles,expected",
    [
        ("点击左边的新建标签页", [("AXButton", "新建标签页"), ("AXButton", "新建标签页")], 1),
        ("点击右边的新建标签页", [("AXButton", "新建标签页"), ("AXButton", "新建标签页")], 2),
        ("点击新建标签页", [("AXButton", "新建标签页")], 1),
        ("点击新建标签页", [("AXTab", "新建"), ("AXButton", "新建标签页")], None),
        ("点击右边的新建标签页", [("AXTab", "新建"), ("AXButton", "新建标签页")], None),
        ("点击右边的下载", [("AXButton", "下载"), ("AXLink", "下载")], 2),
    ],
)
def test_literal_titles_and_unqualified_choices(words, roles_and_titles, expected):
    from freefall.server.controls import read_controls

    frame = SimpleNamespace(seq=7, width=800, height=600)
    rows = [
        dict(n=n, id=f"item{n}|fixture", role=role, title=title, x=200 * n, y=40, w=80, h=24)
        for n, (role, title) in enumerate(roles_and_titles, 1)
    ]
    table = read_controls(dict(controls_table="ui_synthetic", frame=[800, 600], elements=rows), frame)
    assert table is not None
    matched = match_unique_control(words, table)
    assert (matched[0].n if matched else None) == expected
