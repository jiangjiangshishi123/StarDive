import pytest

from freefall.stardive.dsl import DSLStreamParser, parse_dsl_line


@pytest.mark.parametrize(
    "line",
    [
        "Click option 1 or 2",
        "点击 2026-12-23 报告",
        "double_click 12 34 56",
        "右击 12 34 报告",
        "move -1 500",
        "click 1001 0",
        "click 1.2 3",
        "drag 1 2 to 3 4",
        "scroll 1 2 3",
        "draw_line 1 2 3 4 5",
        "draw_box item 1 2 3 4",
        "draw_ink 1 2 3 4 5",
        '<click x="1001" y="2" />',
        "<click>option 1 or 2</click>",
        "Click option <｜｜point｜｜>[[1,2]]<｜｜/point｜｜>",
    ],
)
def test_reject_invalid_coordinates(line):
    assert parse_dsl_line(line) is None


def test_only_valid_pointer_lines_become_ready():
    parser = DSLStreamParser()
    events = parser.feed("Click option 1") + parser.feed(" or 2\n点击 2026-12-23 报告\n点击 0, 1000")
    events += parser.finish()
    assert [e.command.args for e in events if e.kind == "ready"] == [{"x": 0, "y": 1000}]


def test_scroll_deltas_and_numeric_labels():
    assert parse_dsl_line("scroll 0 -120").args == {"x": 500, "y": 500, "dx": 0, "dy": -120}
    assert parse_dsl_line("scroll 1 2 -3 4").args == {"x": 1, "y": 2, "dx": -3, "dy": 4}
    assert parse_dsl_line("draw_label 1 2 2026-12-23 报告").args["text"] == "2026-12-23 报告"


def test_multi_point_commands_preserve_order():
    assert parse_dsl_line("拖动 10 20 30 40").args == {"x1": 10, "y1": 20, "x2": 30, "y2": 40}
    assert parse_dsl_line("ink 10,20 30,40 50,60").args["points"] == [(10, 20), (30, 40), (50, 60)]


def test_ask_parses_structured_options_and_falls_back_cleanly():
    cmd = parse_dsl_line("ask 你要操作哪个页面？ | 微信 | 浏览器")
    assert cmd is not None and cmd.verb == "ask"
    assert cmd.args == {"text": "你要操作哪个页面？", "options": ["微信", "浏览器"]}

    # Full-width separator, deduplication, and 4-option cap.
    capped = parse_dsl_line("ask 选哪一个？｜微信｜浏览器｜微信｜飞书｜钉钉｜备忘录")
    assert capped is not None
    assert capped.args == {"text": "选哪一个？", "options": ["微信", "浏览器", "飞书", "钉钉"]}

    # Single option after pipe falls back to plain question without options.
    plain = parse_dsl_line("ask 只需要确认一下吗？ | 好的")
    assert plain is not None
    assert plain.args == {"text": "只需要确认一下吗？ | 好的"}
    assert "options" not in plain.args

    # Plain question without separator stays plain.
    simple = parse_dsl_line("ask 要发给谁？")
    assert simple is not None
    assert simple.args == {"text": "要发给谁？"}


def test_multipoint_drag_dsl_wire_remap_and_events():
    from freefall.act.events import HeldState, plan_events
    from freefall.act.mapping import Mapping
    from freefall.commands import parse_line
    from freefall.live.qwen_direct import _replay_norm_key, dsl_to_stardive_line
    from freefall.stardive.vision import remap_dsl_command_from_crop_region

    # Two-point drag preserves legacy args shape (no points key).
    two = parse_dsl_line("drag 100 200 300 400")
    assert two is not None and two.args == {"x1": 100, "y1": 200, "x2": 300, "y2": 400}

    # Multi-point curve drag parses cleanly and preserves x1/y1/x2/y2 + full points.
    curve = parse_dsl_line("drag 500 300 560 350 540 430 460 430 440 350 500 300")
    assert curve is not None
    assert curve.verb == "drag"
    assert curve.args["x1"] == 500 and curve.args["y1"] == 300
    assert curve.args["x2"] == 500 and curve.args["y2"] == 300
    assert len(curve.args["points"]) == 6

    # Invalid counts rejected (odd number of coords, >40 waypoints).
    assert parse_dsl_line("drag 100 200 300 400 500") is None
    assert parse_dsl_line("drag " + " ".join(["100 200"] * 41)) is None

    # Replay keys distinguish two different closed curves with identical start/end.
    curve_b = parse_dsl_line("drag 500 300 440 350 460 430 540 430 560 350 500 300")
    assert _replay_norm_key(curve) != _replay_norm_key(curve_b)

    # Crop remapping maps every waypoint into full-screen normalized space.
    remapped = remap_dsl_command_from_crop_region(curve, (200.0, 100.0, 500.0, 500.0))
    assert remapped.args["points"][0] == [450, 250]
    assert remapped.args["points"][1] == [480, 275]
    assert remapped.args["x1"] == 450 and remapped.args["y1"] == 250

    # Wire line translation -> commands.parse_line -> act.events.plan_events.
    wire = dsl_to_stardive_line(curve, 1000, 1000)
    assert wire == "drag 500 300 560 350 540 430 460 430 440 350 500 300"
    parsed = parse_line(wire, width=1000, height=1000)
    assert parsed.verb == "drag" and len(parsed.args["points"]) == 6
    evs = plan_events(parsed, Mapping(1000, 1000, 0.0, 0.0, 1000.0, 1000.0), HeldState())
    kinds = [e.kind for e in evs]
    assert kinds[0] == "mouse_move" and kinds[1] == "mouse_down" and kinds[-1] == "mouse_up"
    drags = [e for e in evs if e.kind == "mouse_drag"]
    assert len(drags) == 10  # 5 segments * 2 substeps
    assert (drags[1].x, drags[1].y) == (560.5, 350.5)
    assert (drags[-1].x, drags[-1].y) == (500.5, 300.5)


def test_hold_key_release_key_dsl_and_wire_translation():
    from freefall.commands import parse_line
    from freefall.live.qwen_direct import dsl_to_stardive_line
    from freefall.stardive.dsl import ActionCommand

    # Valid modifier keys canonicalize cleanly across aliases.
    assert parse_dsl_line("hold_key ctrl") == ActionCommand("hold_key", {"key": "control"}, raw="hold_key ctrl")
    assert parse_dsl_line("release_key ctrl") == ActionCommand(
        "release_key", {"key": "control"}, raw="release_key ctrl"
    )
    assert parse_dsl_line("hold shift") == ActionCommand("hold_key", {"key": "shift"}, raw="hold shift")
    assert parse_dsl_line("release alt") == ActionCommand("release_key", {"key": "option"}, raw="release alt")
    assert parse_dsl_line("按住 cmd") == ActionCommand("hold_key", {"key": "cmd"}, raw="按住 cmd")
    assert parse_dsl_line("松开 shift") == ActionCommand("release_key", {"key": "shift"}, raw="松开 shift")

    # Reject non-modifier keys, mouse, and multi-token garbage.
    assert parse_dsl_line("hold_key mouse") is None
    assert parse_dsl_line("hold mouse left") is None
    assert parse_dsl_line("hold_key a") is None
    assert parse_dsl_line("hold_key enter") is None
    assert parse_dsl_line("hold_key ctrl shift") is None
    assert parse_dsl_line("release_key") is None

    # Wire translation round-trips cleanly through commands.parse_line.
    h = parse_dsl_line("hold_key ctrl")
    r = parse_dsl_line("release_key ctrl")
    assert h is not None and r is not None
    w_h = dsl_to_stardive_line(h, 1000, 1000)
    w_r = dsl_to_stardive_line(r, 1000, 1000)
    assert w_h == "hold control"
    assert w_r == "release control"
    assert parse_line(w_h, width=1000, height=1000).verb == "hold"
    assert parse_line(w_r, width=1000, height=1000).verb == "release"


def test_on_demand_prompt_slimming_and_held_key_auto_release():
    import asyncio
    from types import SimpleNamespace
    from freefall.config import Config
    from freefall.live.qwen_direct import QwenDirectLiveAgent
    from freefall.server.session import Session
    from freefall.stardive.context import DEFAULT_SYSTEM_PROMPT
    from freefall.ui_surface import CAP_UI_SURFACE

    # Default prompt trims redundant overlay verbs that pollute canvas drawing while exposing hold_key/release_key.
    assert "- hold_key MOD" in DEFAULT_SYSTEM_PROMPT
    assert "- release_key MOD" in DEFAULT_SYSTEM_PROMPT
    for noisy in ("- draw_ink ", "- draw_arrow ", "- draw_line "):
        assert noisy not in DEFAULT_SYSTEM_PROMPT

    class _NoopWS:
        async def send(self, text: str) -> None:
            return None

    class _NoopAdapter:
        arch = "realtime"
        model = "test"

        async def open(self, system_prompt: str) -> None:
            return None

        async def close(self) -> None:
            return None

    async def run():
        s = Session(Config(stt="none"), _NoopWS())
        s.mode = "drive"
        s.capture_mode = "screen"
        s.capabilities = {CAP_UI_SURFACE}
        dispatched: list[str] = []

        async def fake_dispatch(cmd, step):
            dispatched.append(f"{cmd.verb} {cmd.args.get('key', '')}".strip())
            step.acknowledged_at = 1.0

        async def fake_live_act(lines, *, step=None):
            dispatched.extend(lines)

        s.live_act = fake_live_act  # type: ignore[method-assign]
        s.ring.newest = lambda: SimpleNamespace(width=1000, height=1000, seq=1)  # type: ignore[method-assign]

        agent = QwenDirectLiveAgent(s, spec="qwen-direct:test", adapter=_NoopAdapter(), db_path=":memory:")
        try:
            # Ordinary desktop prompt omits bloated ui JSON, vfs_patch, and callout instructions.
            ordinary = agent._effective_base_prompt(user_hint="点击保存按钮并关闭弹窗")
            assert "vfs_patch" not in ordinary
            assert '"preset":"countdown"' not in ordinary
            assert "callout X Y" not in ordinary

            # Timer/widget intent activates ui JSON rule on-demand.
            timer_p = agent._effective_base_prompt(user_hint="帮我设一个 10 秒倒计时")
            assert '"preset":"countdown"' in timer_p
            assert "vfs_patch" not in timer_p

            # Notes/draft intent activates VFS rule on-demand.
            notes_p = agent._effective_base_prompt(user_hint="把要点记到草稿笔记里")
            assert "vfs_patch" in notes_p
            assert '"preset":"countdown"' not in notes_p

            # Auto-release safety invariant: forgotten held modifiers are released in LIFO order.
            agent._held_keys = ["control", "shift"]
            await agent._release_held_keys()
            assert agent._held_keys == []
            assert dispatched == ["release shift", "release control"]
        finally:
            await agent.close()

    asyncio.run(run())


def test_two_point_drag_steps_scale_with_distance():
    from freefall.act.events import HeldState, plan_events
    from freefall.act.mapping import Mapping
    from freefall.commands import parse_line

    m = Mapping(1000, 1000, 0.0, 0.0, 1000.0, 1000.0, 1)
    short_evs = plan_events(parse_line("drag 0 0 100 100", width=1000, height=1000), m, HeldState())
    assert sum(1 for e in short_evs if e.kind == "mouse_drag") == 8
    assert any(e.kind == "sleep" and e.ms == 12 for e in short_evs)

    med_evs = plan_events(parse_line("drag 0 500 600 500", width=1000, height=1000), m, HeldState())
    assert sum(1 for e in med_evs if e.kind == "mouse_drag") == 25
    assert any(e.kind == "sleep" and e.ms == 8 for e in med_evs)

    long_evs = plan_events(parse_line("drag 0 0 999 999", width=1000, height=1000), m, HeldState())
    assert sum(1 for e in long_evs if e.kind == "mouse_drag") == 32
    assert any(e.kind == "sleep" and e.ms == 8 for e in long_evs)


def test_dsl_combo_and_timed_keys_strict_parsing():
    from freefall.live.qwen_direct import dsl_to_stardive_line
    from freefall.stardive.dsl import DSLStreamParser, parse_dsl_line, parse_dsl_text
    from freefall.stardive.vision import remap_dsl_command_from_crop_region

    # Timed single key & simultaneous multi-key
    c1 = parse_dsl_line("hold_key right 600")
    assert c1 is not None and c1.verb == "timed_keys"
    assert c1.args["segments"] == (("right", 0, 600),)
    assert dsl_to_stardive_line(c1, 1000, 1000) == "timed_keys right:0:600"

    c2 = parse_dsl_line("hold_key right+d 400")
    assert c2 is not None and c2.verb == "timed_keys"
    assert c2.args["segments"] == (("right", 0, 400), ("d", 0, 400))
    assert dsl_to_stardive_line(c2, 1000, 1000) == "timed_keys right:0:400 d:0:400"

    # Disallowed keys or out-of-range durations rejected
    assert parse_dsl_line("hold_key cmd 300") is None
    assert parse_dsl_line("hold_key return 300") is None
    assert parse_dsl_line("hold_key right 10") is None
    assert parse_dsl_line("hold_key right 3500") is None

    # Closed `combo keys ... end` timeline (Fireboy/Watergirl staggered run+jump)
    timeline = """\
combo keys
hold_key right
wait 200
hold_key up
wait 150
release_key up
wait 300
release_key right
end
"""
    cmds = parse_dsl_text(timeline)
    assert len(cmds) == 1 and cmds[0].verb == "timed_keys"
    assert cmds[0].args["segments"] == (("right", 0, 650), ("up", 200, 150))
    assert cmds[0].args["total_ms"] == 650

    # Unclosed key in `combo keys` -> whole-block rejection (zero ready events)
    parser = DSLStreamParser()
    evs = parser.feed("combo keys\nhold_key right\nwait 200\nend\n") + parser.finish()
    assert not [e for e in evs if e.kind == "ready"]
    assert any(e.kind == "cancelled" and e.verb == "combo" and e.reason == "unclosed_timed_key" for e in evs)

    # Valid multi-card + play combo batch (4 clicks + 1 play click = 5 clicks <= 6)
    combo_text = """\
combo
click 300 800
wait 50
click 360 800
click 420 800
click 500 680
end
"""
    parsed_combo = parse_dsl_text(combo_text)
    assert len(parsed_combo) == 1 and parsed_combo[0].verb == "combo"
    assert [a.verb for a in parsed_combo[0].args["actions"]] == ["click", "wait", "click", "click", "click"]

    # Crop remapping recursively maps every child click inside a combo
    remapped = remap_dsl_command_from_crop_region(parsed_combo[0], (200.0, 500.0, 600.0, 500.0), 1000, 1000)
    assert remapped.verb == "combo"
    first_click = remapped.args["actions"][0]
    assert first_click.args["x"] == 380 and first_click.args["y"] == 900

    # Strict whole-batch rejection cases: truncated, nested, disallowed verb (`done`/`open`/`scroll`), >6 clicks, >250ms wait
    for bad_text, expected_reason in [
        ("combo\nclick 300 800\nclick 360 800\n", "truncated_combo"),
        ("combo\ncombo\nclick 300 800\nend\nend\n", "nested_combo"),
        ("combo\nclick 300 800\ndone ok\nend\n", "disallowed_combo_verb"),
        ("combo\nclick 300 800\nopen Safari\nend\n", "disallowed_combo_verb"),
        ("combo\nclick 300 800\nwait 300\nend\n", "combo_wait_exceeded"),
        (
            "combo\n" + "\n".join(f"click {100 + i * 50} 800" for i in range(7)) + "\nend\n",
            "combo_clicks_exceeded",
        ),
        ("combo\nhold_key shift\nclick 300 800\nend\n", "unclosed_combo_modifier"),
        ("combo\nclick 20 20\nkey bogus\nend\n", "invalid_combo_key"),
        ("combo\nhold_key control\nkey return\nrelease_key control\nend\n", "combo_held_modifier_with_key"),
        ("combo\nclick 20 20\ntype " + ("a" * 2001) + "\nend\n", "combo_type_too_long"),
    ]:
        p = DSLStreamParser()
        out = p.feed(bad_text) + p.finish()
        assert not [e for e in out if e.kind == "ready"], f"unexpected ready for {expected_reason}"
        assert any(e.kind == "cancelled" and e.verb == "combo" and e.reason == expected_reason for e in out), (
            f"expected {expected_reason}, got {out}"
        )

    # Wire parser rejects comma-separated timed_keys tokens identically across Python/Swift/Rust.
    from freefall.commands import Rejected, parse_line as parse_wire_line
    from freefall.stardive.private_replay import PrivateReplay
    import json

    assert isinstance(parse_wire_line("timed_keys right:0:400,d:0:400"), Rejected)
    serialized = PrivateReplay._jsonable(parsed_combo[0].args)
    dumped = json.dumps(serialized)
    assert '"click"' in dumped and '"wait"' in dumped


def test_qwen_combo_batch_runner_ledger_and_timed_keys_capability():
    import asyncio
    from types import SimpleNamespace

    from freefall.config import Config
    from freefall.live.qwen_direct import BatchLedger, QwenDirectLiveAgent, _combo_pointer_bbox
    from freefall.server.session import Session
    from freefall.stardive.action_barrier import PostActionBarrier
    from freefall.stardive.dsl import parse_dsl_text
    from freefall.types import Frame

    class _NoopWS:
        async def send(self, text: str) -> None:
            return None

    class _NoopAdapter:
        async def connect(self, *a, **kw):
            pass

        async def close(self):
            pass

    async def run():
        s = Session(Config(stt="none"), _NoopWS())
        s.mode = "drive"
        s.capture_mode = "screen"
        s.capabilities = ("input.timed_keys.v1",)
        frame = Frame(seq=10, jpeg=b"\xff\xd8\xff\xd9", width=1000, height=1000, t=1.0, meta={})
        s.ring.newest = lambda: frame  # type: ignore[method-assign]

        sent_lines: list[str] = []

        async def ok_live_act(lines, *, step=None):
            sent_lines.extend(lines)
            if step is not None:
                step.sent = True
                step.acknowledged_at = s.clock.now()
                step.client_at = 2.5

        s.live_act = ok_live_act  # type: ignore[method-assign]
        agent = QwenDirectLiveAgent(s, spec="qwen-direct:test", adapter=_NoopAdapter(), db_path=":memory:")
        agent.heartbeat_s = 0.02
        try:
            # 1. Prompt includes combo & timed_keys when capability present; hides timed_keys when absent.
            p_on = agent._effective_base_prompt(user_hint="斗地主")
            assert "combo ... end" in p_on
            assert "hold_key KEY MS" in p_on
            s.capabilities = ()
            p_off = agent._effective_base_prompt(user_hint="斗地主")
            assert "combo ... end" in p_off
            assert "hold_key KEY MS" not in p_off

            # 2. Old client without input.timed_keys.v1 refuses timed_keys with zero delivery.
            tk_cmd = parse_dsl_text("hold_key right 600")[0]
            rcpt, ctrl = await agent._dispatch_dsl(tk_cmd, frame, frame.t, barrier=PostActionBarrier())
            assert rcpt == "timed_keys_unsupported" and ctrl == "observe"
            assert sent_lines == []

            # 3. Capable client dispatches timed_keys cleanly and records barrier.
            s.capabilities = ("input.timed_keys.v1",)
            barrier = PostActionBarrier()
            rcpt, ctrl = await agent._dispatch_dsl(tk_cmd, frame, frame.t, barrier=barrier)
            assert sent_lines == ["timed_keys right:0:600"]
            assert barrier.anchor is not None and barrier.anchor.client_at == 2.5

            # 4. 4-click combo executes sequentially in one batch with single post-batch observe.
            sent_lines.clear()
            combo_cmd = parse_dsl_text("combo\nclick 200 800\nclick 300 800\nclick 400 800\nclick 500 650\nend\n")[0]
            assert _combo_pointer_bbox(combo_cmd.args["actions"]) == (200, 650, 500, 800)
            rcpt, ctrl = await agent._dispatch_dsl(combo_cmd, frame, frame.t, barrier=PostActionBarrier())
            assert rcpt == "combo_dispatched(4/4)" and ctrl == "observe"
            assert sent_lines == ["click 200 800", "click 300 800", "click 400 800", "click 500 650"]

            # 5. Partial abort on step 3 stops immediately, skips step 4, and reports do_not_repeat facts.
            sent_lines.clear()

            async def fail_on_third(lines, *, step=None):
                sent_lines.extend(lines)
                if step is not None:
                    if len(sent_lines) < 3:
                        step.sent = True
                        step.acknowledged_at = s.clock.now()
                        step.client_at = 3.0
                    else:
                        step.sent = False
                        step.not_executed = True
                        step.error = "stale_target"

            s.live_act = fail_on_third  # type: ignore[method-assign]
            rcpt, ctrl = await agent._dispatch_dsl(combo_cmd, frame, frame.t, barrier=PostActionBarrier())
            assert rcpt.startswith("combo_aborted(2/4:") and ctrl == "observe"
            assert len(sent_lines) == 3  # step 4 was never sent
            assert "do_not_repeat=click(200,800),click(300,800)" in agent._last_batch_hint
            assert "skipped=1" in agent._last_batch_hint

            # 6. Ambiguous/partial delivery (not_executed=False) halts combo with control="failed" and do_not_repeat.
            sent_lines.clear()

            async def partial_on_second(lines, *, step=None):
                sent_lines.extend(lines)
                if step is not None:
                    if len(sent_lines) == 1:
                        step.sent = True
                        step.acknowledged_at = s.clock.now()
                        step.client_at = 4.0
                    else:
                        step.sent = False
                        step.not_executed = False
                        step.error = "target_changed"

            s.live_act = partial_on_second  # type: ignore[method-assign]
            rcpt, ctrl = await agent._dispatch_dsl(combo_cmd, frame, frame.t, barrier=PostActionBarrier())
            assert rcpt.startswith("combo_aborted_unknown(1/4:") and ctrl == "failed"
            assert "do_not_repeat=click(200,800),click(300,800)" in agent._last_batch_hint

            # 7. Type-step verified receipt (`field_value_verified`) counts as dispatched inside combo.
            sent_lines.clear()

            async def verified_type_act(lines, *, step=None):
                sent_lines.extend(lines)
                if step is not None:
                    step.sent = True
                    step.acknowledged_at = s.clock.now()
                    step.client_at = 5.0
                    step.observed = {"via": "ax-value", "verified": "true", "text_target": "Search"}

            s.live_act = verified_type_act  # type: ignore[method-assign]
            type_combo = parse_dsl_text("combo\nclick 200 200\ntype hello\nend\n")[0]
            rcpt, ctrl = await agent._dispatch_dsl(type_combo, frame, frame.t, barrier=PostActionBarrier())
            assert rcpt == "combo_dispatched(2/2)" and ctrl == "observe"
            assert sent_lines == ["click 200 200", 'type "hello"']

            # 8. Brain.loop focus_key/sends_keys & Executor INPUT_VERBS support timed_keys.
            from freefall.act.executor import Executor
            from freefall.commands import parse_line as parse_wire_line

            posted_evs = []

            class _FakeBackend:
                def post(self, ev):
                    posted_evs.append(ev)

            tk_wire = parse_wire_line("timed_keys space:0:30")
            assert tk_wire is not None
            ex = Executor(_FakeBackend(), s.clock, live=False)
            ex_res = await ex.execute(tk_wire, frame)
            assert ex_res.error is None
            assert [e.kind for e in posted_evs] == ["key_down", "key_up"]

            # Live CLI Executor refuses timed_keys (needs desktop client Deadman), and offline Executor refuses when keys held.
            ex_live = Executor(_FakeBackend(), s.clock, live=True)
            ex_live_res = await ex_live.execute(tk_wire, frame)
            assert ex_live_res.error is not None and "app client" in ex_live_res.error
            ex.held.keys.append("shift")
            ex_held_res = await ex.execute(tk_wire, frame)
            assert ex_held_res.error is not None and "held" in ex_held_res.error
            ex.held.keys.clear()

            # 9. Joint ROI coordinate echo catches ANY originating combo point (not just bbox midpoint).
            from freefall.live.qwen_direct import _combo_pointer_points, _is_roi_fullscreen_coord_echo

            orig_combo = parse_dsl_text("combo\nclick 200 800\nclick 500 650\nend\n")[0]
            orig_pts = _combo_pointer_points(orig_combo.args["actions"])
            assert orig_pts == ((200, 800), (500, 650))
            assert _is_roi_fullscreen_coord_echo(
                orig_combo,
                (350, 725),
                (150.0, 600.0, 400.0, 250.0),
                origin_globals=orig_pts,
            )

            # 10. Combo typing safeguards block AI meta-reply inside combo before typing anything.
            sent_lines.clear()
            s.live_act = ok_live_act  # type: ignore[method-assign]
            meta_combo = parse_dsl_text("combo\nclick 200 200\ntype 抱歉，我刚才点错了，已为你完成操作\nend\n")[0]
            rcpt, ctrl = await agent._dispatch_dsl(meta_combo, frame, frame.t, barrier=PostActionBarrier())
            assert "ai_meta_text_in_type" in rcpt and ctrl == "observe"
            assert sent_lines == ["click 200 200"]  # type step was blocked

            # 11. Gate 4 confirm_handoff inside a modifier combo releases held modifier and returns confirm_handoff (halts turn).
            sent_lines.clear()

            async def confirm_on_click(lines, *, step=None):
                sent_lines.extend(lines)
                if step is not None:
                    if lines and lines[0].startswith("hold "):
                        step.sent = True
                        step.acknowledged_at = s.clock.now()
                    elif lines and lines[0].startswith("click "):
                        step.sent = False
                        step.not_executed = True
                        step.error = "local_ax_guard_confirm"
                        step.confirm_pending = ("cfm_1234", "Delete")
                        step.observed = {"via": "none", "posted": "0", "confirm_token": "cfm_1234", "confirm_summary": "Delete"}
                    else:
                        step.sent = True
                        step.acknowledged_at = s.clock.now()

            s.live_act = confirm_on_click  # type: ignore[method-assign]
            mod_confirm_combo = parse_dsl_text("combo\nhold_key shift\nclick 300 300\nrelease_key shift\nend\n")[0]
            rcpt, ctrl = await agent._dispatch_dsl(mod_confirm_combo, frame, frame.t, barrier=PostActionBarrier())
            assert rcpt == "local_ax_guard_confirm" and ctrl == "confirm_handoff"
            assert not agent._held_keys
            assert agent._pending_confirm is not None and agent._pending_confirm.token == "cfm_1234"
            assert "release all" in sent_lines
        finally:
            await agent.close()

    asyncio.run(run())


def test_prompt_promotes_combo_and_timed_keys_examples_and_no_visual_change_hint():
    from types import SimpleNamespace

    from freefall.live.qwen_direct import QwenDirectLiveAgent, _no_visual_change_hint
    from freefall.stardive.dsl import ActionCommand, parse_dsl_text

    # 1. Stub session without `mode` attribute works cleanly and exposes combo in Available commands.
    stub_no_mode = SimpleNamespace(
        platform="macos",
        capabilities=("frame.inspect",),
        cfg=SimpleNamespace(data_dir=""),
        can_open=True,
    )
    ag_no_mode = QwenDirectLiveAgent(stub_no_mode, adapter=SimpleNamespace(), db_path=":memory:")
    try:
        prompt_no_mode = ag_no_mode._effective_base_prompt()
        cmds_section = prompt_no_mode.split("Operating rules:", 1)[0]
        assert "- combo ... end" in cmds_section
        assert "click 380 860" in cmds_section
        assert "hold_key KEY MS" not in cmds_section
        assert "timed_keys" not in ag_no_mode._diag_caps()
        # Literal combo example in prompt parses cleanly into 3-click combo.
        combo_sample = "combo\nclick 380 860\nclick 460 860\nclick 620 740\nend\n"
        assert combo_sample.strip() in "\n".join(ln.strip() for ln in cmds_section.splitlines())
        parsed_combo = parse_dsl_text(combo_sample)
        assert len(parsed_combo) == 1 and parsed_combo[0].verb == "combo"
        assert len(parsed_combo[0].args["actions"]) == 3
    finally:
        ag_no_mode.context.store.close()

    # 2. Drive mode + `input.timed_keys.v1` promotes timed hold_key & `combo keys ... end` timeline example.
    stub_timed = SimpleNamespace(
        platform="macos",
        mode="drive",
        capabilities=("frame.inspect", "input.timed_keys.v1"),
        cfg=SimpleNamespace(data_dir=""),
        can_open=True,
    )
    ag_timed = QwenDirectLiveAgent(stub_timed, adapter=SimpleNamespace(), db_path=":memory:")
    try:
        prompt_timed = ag_timed._effective_base_prompt()
        cmds_section = prompt_timed.split("Operating rules:", 1)[0]
        assert "hold_key KEY MS" in cmds_section
        assert "hold_key K1+K2 MS" in cmds_section
        assert "- combo keys ... end" in cmds_section
        assert "timed_keys" in ag_timed._diag_caps()
        timeline_sample = (
            "combo keys\nhold_key right\nwait 200\nhold_key up\nwait 150\n"
            "release_key up\nwait 250\nrelease_key right\nend\n"
        )
        assert timeline_sample.strip() in "\n".join(ln.strip() for ln in cmds_section.splitlines())
        parsed_tl = parse_dsl_text(timeline_sample)
        assert len(parsed_tl) == 1 and parsed_tl[0].verb == "timed_keys"
        assert parsed_tl[0].args["segments"] == (("right", 0, 600), ("up", 200, 150))
    finally:
        ag_timed.context.store.close()

    # 3. `_no_visual_change_hint` guides timed hold_key only when enabled & whitelisted.
    right_cmd = ActionCommand("key", {"combo": "right"}, raw="key right")
    d_cmd = ActionCommand("key", {"combo": "d"}, raw="key d")
    up_cmd = ActionCommand("key", {"combo": "up"}, raw="key up")
    tab_cmd = ActionCommand("key", {"combo": "tab"}, raw="key tab")

    assert "hold_key" not in _no_visual_change_hint(right_cmd, timed_keys_enabled=False)
    h_right = _no_visual_change_hint(right_cmd, timed_keys_enabled=True)
    assert "hold_key right 400" in h_right and "hold_key right+d 500" in h_right and "hold_key right+up 350" in h_right
    h_d = _no_visual_change_hint(d_cmd, timed_keys_enabled=True)
    assert "hold_key d 400" in h_d and "hold_key d+up 350" in h_d
    h_up = _no_visual_change_hint(up_cmd, timed_keys_enabled=True)
    assert "hold_key up 400" in h_up and "up+up" not in h_up
    assert "hold_key" not in _no_visual_change_hint(tab_cmd, timed_keys_enabled=True)


def test_dsl_think_primitive_parsing_streaming_and_plain_reply_guard():
    """Fast-brain optional single-line `think <text>` parses as a side-effect-free draft,
    never collapses into `plain_reply`, chains cleanly before click/combo/ask/done, and
    never leaks into wire lines or user-facing `done` replies."""
    from freefall.live.qwen_direct import dsl_to_stardive_line
    from freefall.stardive.dsl import (
        ActionCommand,
        DSLStreamParser,
        VERBS,
        extract_multiline_terminal_text,
        parse_dsl_line,
        parse_dsl_text,
        plain_reply,
    )
    from freefall.stardive.progress import action_command_signature

    assert "think" in VERBS

    # Single-line parsing (plain and quoted) + unclosed quote rejection
    c_plain = parse_dsl_line("think 已点击 2/5 格，下一步点中间")
    assert c_plain == ActionCommand(
        "think", {"text": "已点击 2/5 格，下一步点中间"}, raw="think 已点击 2/5 格，下一步点中间"
    )
    c_quoted = parse_dsl_line('think "先核对目标坐标"')
    assert c_quoted == ActionCommand("think", {"text": "先核对目标坐标"}, raw='think "先核对目标坐标"')
    assert parse_dsl_line('think "unclosed quote') is None
    assert parse_dsl_line("Think about this option") is None

    # No OS wire action and empty anti-loop action signature
    assert dsl_to_stardive_line(c_plain, 1000, 1000) is None
    assert action_command_signature(c_plain) == ""

    # Never mistaken for plain_reply ending a turn, while capitalized English prose still passes
    assert plain_reply("think 先数一下已点击次数") == ""
    assert plain_reply("think 核对价格\nask 确认支付 50 元吗？") == ""
    assert plain_reply("Think about these two trade-offs.") == "Think about these two trade-offs."

    # Chaining before click, combo, ask, and done
    seq_click = parse_dsl_text("think 第 3/5 次点击\nclick 420 530\n")
    assert [c.verb for c in seq_click] == ["think", "click"]
    assert seq_click[1].args == {"x": 420, "y": 530}

    seq_combo = parse_dsl_text("think 连选两张牌并出牌\ncombo\nclick 360 840\nclick 440 840\nclick 520 680\nend\n")
    assert [c.verb for c in seq_combo] == ["think", "combo"]
    assert len(seq_combo[1].args["actions"]) == 3

    seq_ask = parse_dsl_text("think 涉及直播礼物消耗，先确认\nask 确认赠送 1 个玫瑰吗？ | 确认 | 取消\n")
    assert [c.verb for c in seq_ask] == ["think", "ask"]
    assert seq_ask[1].args["options"] == ["确认", "取消"]

    raw_done = "think 已完成全部 5 次并标雷\ndone 已完成 5 次点击并标出雷。\n第二行说明\nthink trailing internal"
    seq_done = parse_dsl_text(raw_done)
    assert [c.verb for c in seq_done] == ["think", "done", "think"]
    assert extract_multiline_terminal_text(raw_done, seq_done[1]) == "已完成 5 次点击并标出雷。\n第二行说明"

    # Incremental streaming emits ready events in order without leaking partial deltas
    parser = DSLStreamParser()
    evs = parser.feed("think 计数 1") + parser.feed("/5\nclick 300 400\n") + parser.finish()
    ready = [e.command for e in evs if e.kind == "ready" and e.command is not None]
    assert [c.verb for c in ready] == ["think", "click"]
    assert ready[0].args == {"text": "计数 1/5"}
    assert ready[1].args == {"x": 300, "y": 400}
