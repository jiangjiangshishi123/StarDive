"""Unit tests for 2-step alternating toggle-button loop detection in TaskProgress."""

from __future__ import annotations

from freefall.stardive.dsl import parse_dsl_line
from freefall.stardive.progress import TaskProgress
from freefall.stardive.vision import TILE_GRID_LUMA_BYTES, TILE_GRID_RGB_BYTES

_EXPECTED_GUIDANCE = (
    "检测到反复点击同一组切换按钮且页面未向前推进："
    "先核对当前画面是否已处于该目标状态（如视图/开关已切换完成）；"
    "若已达成，严禁再重复点击该按钮，立即推进下一个子目标！"
)


def _distinct_grid(seed: int) -> tuple[bytes, bytes]:
    """Generate distinct coarse tile grids so popup flips look like real coarse visual changes."""
    luma = bytes(((seed * 53 + i * 7) % 240) for i in range(TILE_GRID_LUMA_BYTES))
    rgb = bytes(((seed * 53 + (i // 3) * 7 + (i % 3) * 19) % 240) for i in range(TILE_GRID_RGB_BYTES))
    return luma, rgb


def test_toggle_loop_catches_layers_satellite_alternating_cycle_by_step4_and_halts_by_step6():
    """Reproduce 0.99.6 sid=eaa24a0c: Click A (Layers popup opens/closes -> coarse change)
    alternating with Click B (Satellite already active -> dispatched_no_visual_change).
    Must warn by Step 4 (2 cycles) with exact guidance and halt by Step 6 if ignored."""
    prog = TaskProgress(stall_limit=5.0)
    l0, r0 = _distinct_grid(0)
    prog.seed_initial_state(b"map_0", frame_luma=l0, frame_rgb=r0, page_key=("Chrome", "Google Maps"))

    # Simulate slight realistic coordinate jitter (<= 45 norm units) around Layers (A) & Satellite (B)
    # and distinct coarse map frames on every A click (defeating simple exact-luma oscillation checks).
    steps = [
        # Cycle 1
        ((55, 920), "click->dispatched_check_new_frame", True),
        ((130, 860), "click->dispatched_no_visual_change", False),
        # Cycle 2 (jittered within 45 norm)
        ((72, 912), "click->dispatched_check_new_frame", True),
        ((148, 868), "click->dispatched_no_visual_change", False),
        # Cycle 3 (model ignores Watchdog)
        ((58, 926), "click->dispatched_check_new_frame", True),
        ((134, 855), "click->dispatched_no_visual_change", False),
    ]

    cur_l, cur_r, cur_j = l0, r0, b"map_0"
    verdicts = []
    inspect_flags = []
    for idx, (pt, receipt, coarse_flip) in enumerate(steps, start=1):
        if coarse_flip:
            nxt_l, nxt_r = _distinct_grid(idx * 3)
            nxt_j = f"map_flip_{idx}".encode()
        else:
            nxt_l, nxt_r, nxt_j = cur_l, cur_r, cur_j

        prog.observe_click(
            parse_dsl_line(f"click {pt[0]} {pt[1]}"),
            frame_jpeg=cur_j,
            frame_w=1280,
            frame_h=800,
            receipt=receipt,
            failed=False,
            after_jpeg=nxt_j,
            frame_luma=cur_l,
            after_luma=nxt_l,
            verified_pixel_change=coarse_flip,
        )
        v = prog.evaluate_step(
            verbs=["click"],
            receipts=[receipt],
            before_jpeg=cur_j,
            after_jpeg=nxt_j,
            before_luma=cur_l,
            after_luma=nxt_l,
            before_rgb=cur_r,
            after_rgb=nxt_r,
            page_key=("Chrome", "Google Maps"),
            verified_pixel_change=coarse_flip,
            click_points=[pt],
            click_frame_size=(1280, 800),
        )
        verdicts.append(v)
        inspect_flags.append(prog.consume_inspect_flag())
        cur_l, cur_r, cur_j = nxt_l, nxt_r, nxt_j

    # Steps 1..3 allow one honest retry without false alarm
    assert verdicts[0].progressed is True and verdicts[0].toggle_loop_detected is False
    assert verdicts[1].toggle_loop_detected is False
    assert verdicts[2].progressed is True and verdicts[2].toggle_loop_detected is False

    # Step 4 (2 full cycles): dedicated early warning fires!
    v4 = verdicts[3]
    assert v4.toggle_loop_detected is True
    assert v4.is_cycle is True
    assert v4.stall_reason == "toggle_loop"
    assert v4.should_halt is False
    assert _EXPECTED_GUIDANCE in v4.watchdog_hint
    assert inspect_flags[3] == ("watchdog", None)

    summary = prog.avoid_toggles_summary()
    assert summary != ""
    assert "切换区域" in summary
    assert "(" in summary and ")" in summary

    # Step 5 (Click A with coarse popup flip) MUST NOT reset stall_score!
    v5 = verdicts[4]
    assert v5.toggle_loop_detected is True
    assert v5.progressed is False
    assert v5.stall_score >= 4.0

    # Step 6 halts cleanly well before burning 38 steps!
    v6 = verdicts[5]
    assert v6.toggle_loop_detected is True
    assert v6.should_halt is True
    assert v6.halt_reason == "toggle_loop"
    msg = prog.limit_message("stall:toggle_loop", action_steps=6)
    assert "切换按钮" in msg and "停滞" in msg


def test_toggle_loop_recovery_advances_cleanly_while_preserving_avoid_toggles_summary():
    """After Watchdog fires on Step 4, clicking a brand-new subgoal target C recovers cleanly
    while `avoid_toggles_summary()` stays available across context pruning on the same app."""
    prog = TaskProgress(stall_limit=5.0)
    l0, r0 = _distinct_grid(10)
    prog.seed_initial_state(b"m0", frame_luma=l0, frame_rgb=r0, page_key=("Chrome", "Google Maps"))

    cur_l, cur_r, cur_j = l0, r0, b"m0"
    for idx, (pt, receipt, flip) in enumerate(
        [
            ((60, 910), "click->dispatched_check_new_frame", True),
            ((140, 860), "click->dispatched_no_visual_change", False),
            ((65, 915), "click->dispatched_check_new_frame", True),
            ((145, 855), "click->dispatched_no_visual_change", False),
        ],
        start=1,
    ):
        nxt_l, nxt_r = _distinct_grid(10 + idx * 5) if flip else (cur_l, cur_r)
        nxt_j = f"m{idx}".encode() if flip else cur_j
        v = prog.evaluate_step(
            verbs=["click"],
            receipts=[receipt],
            before_jpeg=cur_j,
            after_jpeg=nxt_j,
            before_luma=cur_l,
            after_luma=nxt_l,
            before_rgb=cur_r,
            after_rgb=nxt_r,
            page_key=("Chrome", "Google Maps"),
            verified_pixel_change=flip,
            click_points=[pt],
            click_frame_size=(1280, 800),
        )
        cur_l, cur_r, cur_j = nxt_l, nxt_r, nxt_j

    assert v.toggle_loop_detected is True
    assert prog.avoid_toggles_summary() != ""

    # Model obeys Watchdog and clicks a red balloon at (700, 360) -> recovers!
    l_new, r_new = _distinct_grid(99)
    v_rec = prog.evaluate_step(
        verbs=["click"],
        receipts=["click->dispatched_check_new_frame"],
        before_jpeg=cur_j,
        after_jpeg=b"balloon_clicked",
        before_luma=cur_l,
        after_luma=l_new,
        before_rgb=cur_r,
        after_rgb=r_new,
        page_key=("Chrome", "Google Maps"),
        verified_pixel_change=True,
        click_points=[(700, 360)],
        click_frame_size=(1280, 800),
    )
    assert v_rec.progressed is True
    assert v_rec.toggle_loop_detected is False
    assert v_rec.stall_score == 0.0
    # Exhausted toggle zones stay preserved for context pruning within the same app!
    assert prog.avoid_toggles_summary() != ""

    # Switching to a completely different app clears old app toggle coordinates.
    l_other, r_other = _distinct_grid(120)
    prog.evaluate_step(
        verbs=["open"],
        receipts=["open->ok"],
        before_jpeg=b"balloon_clicked",
        after_jpeg=b"notes_app",
        before_luma=l_new,
        after_luma=l_other,
        before_rgb=r_new,
        after_rgb=r_other,
        page_key=("Notes", "All iCloud"),
    )
    assert prog.avoid_toggles_summary() == ""


def test_toggle_loop_survives_interleaved_inspect_wait_and_catches_reverse_or_drifting_single_toggle():
    # 1. Interleaved inspect & wait + reversed order B(nvc) -> A(ok) -> inspect -> B(nvc) -> wait -> A(ok)
    prog = TaskProgress(stall_limit=5.0)
    l0, r0 = _distinct_grid(1)
    prog.seed_initial_state(b"s0", frame_luma=l0, frame_rgb=r0, page_key=("Maps", "Turkey"))

    l1, r1 = _distinct_grid(2)
    l2, r2 = _distinct_grid(3)
    prog.evaluate_step(
        verbs=["click"],
        receipts=["click->dispatched_no_visual_change"],
        before_jpeg=b"s0",
        after_jpeg=b"s0",
        before_luma=l0,
        after_luma=l0,
        page_key=("Maps", "Turkey"),
        click_points=[(130, 860)],
    )
    prog.evaluate_step(
        verbs=["click"],
        receipts=["click->dispatched_check_new_frame"],
        before_jpeg=b"s0",
        after_jpeg=b"s1",
        before_luma=l0,
        after_luma=l1,
        page_key=("Maps", "Turkey"),
        verified_pixel_change=True,
        click_points=[(55, 920)],
    )
    prog.evaluate_step(verbs=["inspect"], receipts=["inspect->scheduled_inspect"], is_pure_observe=True)
    prog.evaluate_step(
        verbs=["click"],
        receipts=["click->dispatched_no_visual_change"],
        before_jpeg=b"s1",
        after_jpeg=b"s1",
        before_luma=l1,
        after_luma=l1,
        page_key=("Maps", "Turkey"),
        click_points=[(145, 870)],
    )
    prog.evaluate_step(
        verbs=["wait"],
        receipts=["wait->waited"],
        before_jpeg=b"s1",
        after_jpeg=b"s1",
        before_luma=l1,
        after_luma=l1,
        page_key=("Maps", "Turkey"),
    )
    v4 = prog.evaluate_step(
        verbs=["click"],
        receipts=["click->dispatched_check_new_frame"],
        before_jpeg=b"s1",
        after_jpeg=b"s2",
        before_luma=l1,
        after_luma=l2,
        page_key=("Maps", "Turkey"),
        verified_pixel_change=True,
        click_points=[(68, 912)],
    )
    assert v4.toggle_loop_detected is True
    assert v4.stall_reason == "toggle_loop"
    assert _EXPECTED_GUIDANCE in v4.watchdog_hint

    # 2. Single-cluster drifting toggle within 45 norm (>16px apart) with >=2 no_visual_change legs
    prog_drift = TaskProgress(stall_limit=5.0)
    d0, _ = _distinct_grid(20)
    d1, _ = _distinct_grid(21)
    d2, _ = _distinct_grid(22)
    prog_drift.seed_initial_state(b"d0", frame_luma=d0, page_key=("App", "Toggle"))
    drift_steps = [
        ((500, 500), "click->dispatched_check_new_frame", d0, d1, b"d0", b"d1", True),
        ((528, 508), "click->dispatched_no_visual_change", d1, d1, b"d1", b"d1", False),
        ((506, 494), "click->dispatched_check_new_frame", d1, d2, b"d1", b"d2", True),
        ((524, 512), "click->dispatched_no_visual_change", d2, d2, b"d2", b"d2", False),
    ]
    last_v = None
    for pt, rcpt, bl, al, bj, aj, chg in drift_steps:
        last_v = prog_drift.evaluate_step(
            verbs=["click"],
            receipts=[rcpt],
            before_jpeg=bj,
            after_jpeg=aj,
            before_luma=bl,
            after_luma=al,
            page_key=("App", "Toggle"),
            verified_pixel_change=chg,
            click_points=[pt],
            click_frame_size=(1280, 800),
        )
    assert last_v is not None and last_v.toggle_loop_detected is True
    assert last_v.stall_reason == "toggle_loop"
    assert _EXPECTED_GUIDANCE in last_v.watchdog_hint


def test_zero_false_positives_minesweeper_card_game_and_3x_zoom():
    # 1. Minesweeper: clicking 12 distinct tiles on a board
    ms = TaskProgress(stall_limit=5.0)
    base_l, base_r = _distinct_grid(30)
    ms.seed_initial_state(b"ms_0", frame_luma=base_l, frame_rgb=base_r, page_key=("Browser", "Minesweeper"))
    tiles = [
        (220, 300),
        (280, 300),
        (340, 300),
        (400, 300),
        (220, 360),
        (280, 360),
        (340, 360),
        (400, 360),
        (460, 300),
        (520, 300),
        (460, 360),
        (520, 360),
    ]
    prev_l, prev_r = base_l, base_r
    for i, pt in enumerate(tiles, start=1):
        nxt_l, nxt_r = _distinct_grid(30 + i)
        v = ms.evaluate_step(
            verbs=["click"],
            receipts=["click->dispatched_check_new_frame"],
            before_jpeg=f"ms_{i - 1}".encode(),
            after_jpeg=f"ms_{i}".encode(),
            before_luma=prev_l,
            after_luma=nxt_l,
            before_rgb=prev_r,
            after_rgb=nxt_r,
            page_key=("Browser", "Minesweeper"),
            verified_pixel_change=True,
            click_points=[pt],
            click_frame_size=(1280, 800),
        )
        assert v.progressed is True and v.toggle_loop_detected is False and not v.watchdog_hint
        prev_l, prev_r = nxt_l, nxt_r
    assert ms.avoid_toggles_summary() == ""

    # 2. Card game: repeatedly selecting a re-centered hand card near (495, 850) then clicking Play (500, 720)
    # where every click genuinely advances the game (no dispatched_no_visual_change / no_progress).
    cards = TaskProgress(stall_limit=5.0)
    cl, cr = _distinct_grid(60)
    cards.seed_initial_state(b"card_0", frame_luma=cl, frame_rgb=cr, page_key=("Browser", "CardGame"))
    card_clicks = [
        (490, 850),
        (500, 720),
        (502, 850),
        (500, 720),
        (496, 852),
        (504, 718),
        (498, 848),
        (500, 720),
    ]
    for i, pt in enumerate(card_clicks, start=1):
        nxt_l, nxt_r = _distinct_grid(60 + i)
        v = cards.evaluate_step(
            verbs=["click"],
            receipts=["click->dispatched_check_new_frame"],
            before_jpeg=f"card_{i - 1}".encode(),
            after_jpeg=f"card_{i}".encode(),
            before_luma=cl,
            after_luma=nxt_l,
            before_rgb=cr,
            after_rgb=nxt_r,
            page_key=("Browser", "CardGame"),
            verified_pixel_change=True,
            strong_visual_evidence=True,
            click_points=[pt],
            click_frame_size=(1280, 800),
        )
        assert v.progressed is True and v.toggle_loop_detected is False and not v.watchdog_hint
        cl, cr = nxt_l, nxt_r
    assert cards.avoid_toggles_summary() == ""

    # 3. Clicking zoom "+" 3 times in a row on the same button -> zero false positives
    zoom = TaskProgress(stall_limit=5.0)
    zl, zr = _distinct_grid(90)
    zoom.seed_initial_state(b"z_0", frame_luma=zl, frame_rgb=zr, page_key=("Chrome", "Maps"))
    for i in range(1, 4):
        nxt_l, nxt_r = _distinct_grid(90 + i)
        v = zoom.evaluate_step(
            verbs=["click"],
            receipts=["click->dispatched_check_new_frame"],
            before_jpeg=f"z_{i - 1}".encode(),
            after_jpeg=f"z_{i}".encode(),
            before_luma=zl,
            after_luma=nxt_l,
            before_rgb=zr,
            after_rgb=nxt_r,
            page_key=("Chrome", "Maps"),
            verified_pixel_change=True,
            click_points=[(940, 810)],
            click_frame_size=(1280, 800),
        )
        assert v.progressed is True and v.toggle_loop_detected is False and not v.watchdog_hint
        zl, zr = nxt_l, nxt_r
    assert zoom.avoid_toggles_summary() == ""
