"""Synthetic client receipts and real planner decisions. No model, socket or native input."""

import asyncio
import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from brain_host import as_brain_host
from freefall import providers
from freefall.config import Config
from freefall.decide.base import Answer
from freefall.decide.local import LocalDecider
from freefall.providers.fake import FakeProvider
from freefall.server import session as session_module
from freefall.server.session import Session
from freefall.types import Frame
from test_brain import _screen_moves_after_each_action, clicks, make
from test_server import frame

_CASES = json.loads(
    (Path(__file__).parents[1] / "protocol/client-contract/planner_completion_cases.json").read_text(encoding="utf-8")
)["cases"]


async def _run(
    decider,
    turns,
    *,
    platform="macos",
    mode="drive",
    planning=False,
    override=None,
    color="green",
    tables=(),
    profile="payment_only",
    planner_spec="fake",
):
    posted = []

    async def receive(raw):
        event = json.loads(raw)
        if event["type"] == "computer.commands":
            for cmd in event["data"]["cmds"]:
                line = cmd["line"]
                via = "noop"
                if line.startswith(("click ", "type ", "press ", "scroll ")):
                    posted.append(line)
                    via = "pid-events" if mode == "background" else "hid-events"
                session.resolve(cmd["cmd_id"], {"ok": True, "at": 0.2, "observed": {"via": via}})

    async def show(seq, fill):
        session.media(frame(seq, fill))
        meta = dict(seq=seq, display=1, scale=2.0, captured=0.3)
        await session.receive(json.dumps(dict(type="media.frame.meta", data=meta)))
        if tables:
            session.elements.receive(
                dict(table=f"t{seq}", frame_seq=seq, frame=[128, 96], elements=tables[min(seq - 1, len(tables) - 1)])
            )

    cfg = Config(provider="fake", decider=decider, grounder="", stt="none", app_notes=False, safety_profile=profile)
    session = Session(cfg, ws=SimpleNamespace(send=receive))
    try:
        await session.create(dict(platform=platform, mode=mode, modes=[mode], displays=[]))
        await show(1, "white")
        options = {"planning": True} if planning else {"model": FakeProvider()}
        if not planning and planner_spec != "fake":
            # The route is simulated by a recording provider. No vendor is constructed.
            session.cfg.provider = options["model"].name = planner_spec
        brain = session.brain(decider=override, **options)
        if not override and profile == "payment_only":
            assert isinstance(brain.gate.decider, LocalDecider)
        brain.provider.scripts = [line + "\n" for line in turns]
        brain.cfg.max_turns = brain.cfg.max_turns_hard = len(turns)
        brain.cfg.app_response_timeout_s = 0.03
        settle = brain._settle

        async def settled():
            if len(posted) >= session.ring.seq:
                await show(session.ring.seq + 1, color if len(posted) == 1 else "red")
            return await settle()

        brain._settle = settled
        async with asyncio.timeout(3):
            result = await brain.run("Turn the panel green.")
        return result, posted, len(brain.provider.calls)
    finally:
        await session.close()


@pytest.mark.parametrize("platform,mode", [("macos", "drive"), ("windows", "background")])
@pytest.mark.parametrize("case", _CASES, ids=lambda case: case["id"])
def test_planner_completion_on_wire(monkeypatch, platform, mode, case):
    as_brain_host(monkeypatch, platform)
    monkeypatch.setenv("FREEFALL_FAKE_ANSWERS", json.dumps({"step_done": case.get("score")}))
    result, posted, _ = asyncio.run(_run(case["decider"], case["turns"], platform=platform, mode=mode))
    assert posted == case["posted"]
    assert (result.status, result.verified_p) == (case["status"], case.get("score"))


@pytest.mark.parametrize("planning", [True, False])
@pytest.mark.parametrize("override", [True, False])
@pytest.mark.parametrize("color", ["green", "blue"])
def test_session_and_per_call_offline_judges_see_the_post_input_image(monkeypatch, color, override, planning):
    as_brain_host(monkeypatch, "macos")
    observations = []

    class PanelReader(FakeProvider):
        async def stream_json(self, messages, *, images, **kwargs):
            (question,) = json.loads(messages[-1].content)["questions"]
            assert question["name"] == "step_done"
            with Image.open(BytesIO(images[-1].jpeg)) as image:
                red, green, blue = image.getpixel((image.width // 2, image.height // 2))
            correct = green > max(red, blue) + 50
            observations.append(correct)
            yield json.dumps({"answers": [{"name": "step_done", "probability": 0.95 if correct else 0.05}]})

    get_provider = providers.get_provider

    def build(spec, *args, **kwargs):
        if spec == "fake:panel":
            return PanelReader()
        assert spec == "fake"
        return get_provider(spec, *args, **kwargs)

    monkeypatch.setattr(providers, "get_provider", build)
    judge = "structured:fake:panel"
    turns = ["click 10 10", "click 20 20\ndone checked"]
    result, posted, calls = asyncio.run(
        _run(
            "local" if override else judge, turns, planning=planning, override=judge if override else None, color=color
        )
    )
    assert observations == ([True] if color == "green" else [False, False])
    if color == "green":
        assert (result.status, posted) == ("done", ["click 10 10"])
        assert calls <= 2  # The second plan may have started, but cannot send any input.
    else:
        assert (result.status, posted, calls) == ("unverified", ["click 10 10", "click 20 20"], 2)


@pytest.mark.parametrize("spec", ["structured:openai:example", "structured:ollama:example", "nemotron", "jev"])
def test_default_profile_never_builds_a_model_even_on_loopback(monkeypatch, spec):
    as_brain_host(monkeypatch, "macos")
    make_decider = session_module.get_decider

    def offline_only(name, cfg):
        assert name == "local"
        return make_decider(name, cfg)

    monkeypatch.setattr(session_module, "get_decider", offline_only)
    result, posted, calls = asyncio.run(_run(spec, ["click 10 10\ndone checked"]))
    assert (result.status, result.verified_p, posted, calls) == ("unverified", None, ["click 10 10"], 1)


@pytest.mark.parametrize("ending", ["explicit", "early", "last"])
def test_placeholder_is_never_a_passing_score_even_at_lower_thresholds(ending):
    turns = ["click 10 10"]
    if ending == "explicit":
        turns[0] += "\ndone checked"
    if ending == "early":
        turns.append("click 10 10\ndone checked")
    brain, _, backend, _ = make(
        [t + "\n" for t in turns],
        decider=LocalDecider(),
        max_turns=len(turns),
        done_threshold=0.2,
        early_done_threshold=0.4,
    )
    _screen_moves_after_each_action(brain)
    result = asyncio.run(brain.run("Check the panel"))
    assert (result.status, result.verified_p, len(clicks(backend))) == ("unverified", None, 1)


def test_a_real_midpoint_survives_even_when_a_custom_judge_is_named_local():
    class Judge(LocalDecider):
        async def decide(self, questions, **kwargs):
            if questions[0].name == "step_done":
                return [Answer("step_done", "predicate", probability=0.5, backend=self.name)]
            return await super().decide(questions, **kwargs)

    brain, *_ = make("done checked\n", decider=Judge())
    result = asyncio.run(brain.run("Check the panel"))
    assert (result.status, result.verified_p) == ("done", 0.5)


@pytest.mark.parametrize("missing", ["none", "empty", "timeout", "probability"])
def test_missing_verdict_does_not_replay_or_dispatch_the_remaining_plan(missing):
    class Judge(LocalDecider):
        async def decide(self, questions, **kwargs):
            if questions[0].name != "step_done":
                return await super().decide(questions, **kwargs)
            if missing == "timeout":
                raise TimeoutError("no verdict")
            if missing == "probability":
                return [Answer("step_done", "predicate")]
            return None if missing == "none" else []

    brain, _, backend, _ = make(
        ["click 10 10\n", "click 10 10\nclick 20 20\ndone checked\n"], decider=Judge(), max_turns=2
    )
    _screen_moves_after_each_action(brain)
    result = asyncio.run(brain.run("Check the panel"))
    assert (result.status, result.verified_p, len(clicks(backend))) == ("unverified", None, 1)


@pytest.mark.parametrize(
    "first,again",
    [
        ("click 10 10", "click 10 10 left"),
        ("double 10 10", "click 10 10 left x2"),
        ('type "sample"', 'write "sample"'),
        ("press tab", "press tab"),
    ],
)
def test_observation_cannot_reset_an_unconfirmed_input(first, again):
    brain, _, _, _ = make([first + "\n", "wait 1\n", again + "\nclick 20 20\ndone checked\n"], decider=LocalDecider())
    _screen_moves_after_each_action(brain)
    result = asyncio.run(brain.run("Check the panel"))
    assert [t.command for t in result.timings] == [first, "wait 1"]
    assert result.status == "unverified" and "sample" not in result.error


@pytest.mark.parametrize("change", ["stop", "hold", "discard"])
def test_explicit_judgment_loses_authority_when_the_view_is_revoked(change):
    class Judge(LocalDecider):
        async def decide(self, questions, **kwargs):
            if questions[0].name != "step_done":
                return await super().decide(questions, **kwargs)
            if change == "stop":
                brain.killswitch.trigger("stop")
            elif change == "hold":
                brain.frames_held = lambda: ("privacy", brain.clock.now())
            else:
                kwargs["images"][0].meta["discarded"] = True
            return [Answer("step_done", "predicate", probability=0.99)]

    brain, provider, backend, _ = make("click 10 10\ndone checked\n", decider=Judge())
    _screen_moves_after_each_action(brain)
    result = asyncio.run(brain.run("Check the panel"))
    assert result.status == ("stopped" if change == "stop" else "unverified")
    assert result.verified_p is None and len(clicks(backend)) == len(provider.calls) == 1


def test_an_extension_does_not_turn_an_unknown_last_check_into_permission_to_repeat(monkeypatch):
    brain, planner, backend, _ = make(
        ["click 10 10\n", "click 10 10\ndone checked\n"], decider=LocalDecider(), max_turns=1, max_turns_hard=2
    )
    _screen_moves_after_each_action(brain)

    async def extend(**kwargs):
        return True, "structural_progress"

    monkeypatch.setattr(brain, "_assess_extension", extend)
    result = asyncio.run(brain.run("Check the panel"))
    assert (result.status, len(planner.calls), len(clicks(backend))) == ("unverified", 2, 1)


@pytest.mark.parametrize("profile", ["strict", "payment_only"])
def test_completion_configuration_does_not_change_the_original_input_route(monkeypatch, profile):
    from freefall.decide.base import needs_replan, step_done

    monkeypatch.setenv("FREEFALL_FAKE_ANSWERS", '{"needs_replan":0.9, "step_done":0.96}')

    async def run():
        session = Session(Config(provider="fake", decider="fake", safety_profile=profile, grounder="", stt="none"))
        try:
            brain = session.brain(planning=True)
            (replan,) = await brain._decide([needs_replan()], text="")
            (done,) = await brain._decide([step_done()], text="")
            assert done.probability == 0.96
            if profile == "strict":
                assert replan.probability == 0.9 and brain.gate.decider is brain.decider
            else:
                assert replan.probability == 0.1 and isinstance(brain.gate.decider, LocalDecider)
                assert [c["questions"] for c in brain.decider.calls] == [["step_done"]]
                assert isinstance(session.brain(direct=True).decider, LocalDecider)
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("bound,score", [(True, None), (False, None), (True, 0.5)])
def test_only_a_bound_open_receipt_keeps_the_existing_workflow_review(monkeypatch, bound, score):
    from unittest.mock import AsyncMock

    from freefall.server import dispatch

    as_brain_host(monkeypatch, "windows")

    async def run():
        session = Session(Config(provider="fake", decider="local", stt="none", grounder=""))
        try:
            _frame = session.ring.push(Frame(b"panel", 128, 96, session.clock.now()))
            brain = session.brain(model=FakeProvider())
            brain.task = "Open an editor and check the panel"
            brain._check_workflow = bound
            brain.executor.open_receipt = "c_000000000001"
            brain.executor.last_input_seq = 0
            if score is not None:
                verdict = Answer("step_done", "predicate", probability=score, backend="local")
                monkeypatch.setattr(brain.decider, "decide", AsyncMock(return_value=[verdict]))
            wait = AsyncMock(return_value=_frame)
            monkeypatch.setattr(dispatch, "_wait_after_input", wait)
            review = AsyncMock(return_value="confirmed")
            monkeypatch.setattr(brain, "_visual_outcome", review)
            result = await brain._verify_done("checked")
            if bound and score is None:
                assert result == 1.0
                review.assert_awaited_once_with(_frame)
            else:
                assert result == score
                review.assert_not_awaited()
                wait.assert_not_awaited()
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("style", ["element", "focused"])
@pytest.mark.parametrize("same", [True, False])
@pytest.mark.parametrize("platform", ["macos", "windows"])
def test_repeating_text_requires_a_different_field(monkeypatch, platform, style, same):
    as_brain_host(monkeypatch, platform)
    field_role = "AXTextField" if platform == "macos" else "field"
    fields = [
        dict(n=1, role=field_role, title="Width", id="width", x=2, y=2, w=30, h=20),
        dict(n=2, role=field_role, title="Height", id="height", x=2, y=42, w=30, h=20),
    ]
    n = 1 if same else 2
    if style == "element":
        turns = ['type #1 "12"', f'type #{n} "12"\ndone checked']
        expected = ['type #1 "12"'] if same else ['type #1 "12"', 'type #2 "12"']
    else:
        turns = ['click 10 10\ntype "12"', f'click 10 {10 if same else 50}\ntype "12"\ndone checked']
        expected = ["click 10 10", 'type "12"']
        if not same:
            expected.extend(["click 10 50", 'type "12"'])
    result, posted, _ = asyncio.run(_run("local", turns, platform=platform, tables=[fields]))
    assert posted == expected and result.status == "unverified"


@pytest.mark.parametrize("updated", ["new-button", "same-button", "reindexed", "unnamed"])
@pytest.mark.parametrize("platform", ["macos", "windows"])
def test_reused_coordinates_require_a_new_target(monkeypatch, platform, updated):
    as_brain_host(monkeypatch, platform)
    first = dict(
        n=1, role="AXButton" if platform == "macos" else "button", title="First", id="first", x=2, y=2, w=30, h=20
    )
    second = dict(first, value="changed")
    if updated == "new-button":
        second.update(title="Next", id="next")
    elif updated == "reindexed":
        second.update(n=2)
    elif updated == "unnamed":
        second.update(title="", id="")
    turns = ["click 10 10", "click 10 10\ndone checked"]
    result, posted, _ = asyncio.run(_run("local", turns, platform=platform, tables=[[first], [second]]))
    assert posted == ["click 10 10"] * (2 if updated == "new-button" else 1)
    assert result.status == "unverified"


@pytest.mark.parametrize("line", ["press pagedown", "scroll 10 10 0 20"])
@pytest.mark.parametrize("platform", ["macos", "windows"])
def test_plain_navigation_retains_the_ordinary_progress_checks(monkeypatch, platform, line):
    as_brain_host(monkeypatch, platform)
    result, posted, _ = asyncio.run(
        _run("local", [line, line, line + "\ndone checked"], platform=platform, tables=[[]])
    )
    assert posted == [line] * 3
    assert result.status == "unverified"


@pytest.mark.parametrize(
    "profile,override,first_claim,calls",
    [
        ("payment_only", None, True, 1),
        ("payment_only", None, False, 2),
        ("payment_only", "fake", True, 2),
        ("strict", None, True, 2),
    ],
)
def test_an_additional_offline_verdict_cannot_request_another_plan(monkeypatch, profile, override, first_claim, calls):
    as_brain_host(monkeypatch, "macos")
    monkeypatch.setenv("FREEFALL_FAKE_ANSWERS", '{"risk":0,"step_done":0.05}')
    turns = ["click 10 10" + ("\ndone checked" if first_claim else ""), "click 20 20\ndone checked"]
    result, posted, requests = asyncio.run(
        _run("fake", turns, profile=profile, override=override, planner_spec="openai:recording")
    )
    assert (result.status, result.verified_p) == ("unverified", 0.05)
    assert requests == calls
    assert posted == ["click 10 10", "click 20 20"][:calls]


def test_only_offline_fake_demo_local_dryrun_exempts_verify_done():
    from freefall.providers.fake import FakeProvider

    assert Session(Config(provider="fake:demo", decider="local")).brain(planning=True).cfg.verify_done is False
    assert Session(Config(provider="fake:scripted", decider="local")).brain(planning=True).cfg.verify_done is True
    assert Session(Config(provider="fake:demo", decider="fake")).brain(planning=True).cfg.verify_done is True
    assert (
        Session(Config(provider="fake:demo", decider="local"))
        .brain(planning=True, model=FakeProvider("demo"))
        .cfg.verify_done
        is True
    )
