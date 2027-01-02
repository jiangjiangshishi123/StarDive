"""Unit tests for Raixis Qwen4-35B-A3B gateway routing, reasoning-effort normalization,
official config validation, CWD_CONFIG_UNTRUSTED defense, and dynamic reasoning classifier."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from freefall import raixis_auth
from freefall.config import (
    CWD_CONFIG_UNTRUSTED,
    RAIXIS_QWEN4_35B_A3B,
    RAIXIS_SEED,
    Config,
    ConfigError,
    is_raixis_gui_model,
    load_config,
)
from freefall.providers import _http as providers_http
from freefall.providers import get_provider
from freefall.providers.ark import ArkProvider, normalize_ark_reasoning_effort
from freefall.providers.base import Message
from freefall.providers.raixis import RaixisProvider, normalize_raixis_reasoning_effort
from freefall.stardive.slow_brain import (
    resolve_visual_advisor_provider,
    resolve_visual_advisor_providers,
    select_reasoning_effort,
)


def _sse_response(events: list[dict]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n" for ev in events).encode("utf-8")
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def _install_mock_http(monkeypatch: pytest.MonkeyPatch, handler) -> tuple[list[httpx.Request], httpx.AsyncClient]:
    seen: list[httpx.Request] = []

    def _wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(_wrapped))
    monkeypatch.setattr(providers_http, "client", lambda *_args, **_kwargs: client)
    return seen, client


def _ok_sse_reply(text: str = "done ok\n") -> httpx.Response:
    return _sse_response(
        [
            {"type": "response.output_text.delta", "delta": text},
            {"type": "response.output_text.done", "text": text},
            {
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "usage": {"input_tokens": 32, "output_tokens": 8},
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
                },
            },
        ]
    )


# ---------------------------------------------------------------------------
# 1. Config constants, GUI model classifier, env vars, and CWD untrusted guard
# ---------------------------------------------------------------------------


def test_raixis_qwen4_constant_and_default_seed_preserved():
    assert RAIXIS_QWEN4_35B_A3B == "raixis:qwen4-35b-a3b"
    assert RAIXIS_SEED == "raixis:doubao-seed-2-2-turbo"
    assert "advisor_provider" in CWD_CONFIG_UNTRUSTED
    assert Config().advisor_provider == ""


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("raixis:qwen4-35b-a3b", True),
        ("raixis:Qwen4-35B-A3B", True),
        ("raixis:qwen4-35b-a3b-instruct", True),
        ("raixis:agent-venus-35b", True),
        ("raixis:Agent-Venus-v2", True),
        ("raixis:youtu-vl-gui-7b", True),
        ("raixis:doubao-seed-2-2-turbo", False),
        ("raixis:coze-2-2-turbo-261215", False),
        ("raixis:ep-20260101-abc", False),
        ("ark:qwen4-35b-a3b", False),
        ("openai:qwen4-35b-a3b", False),
        ("raixis:", False),
        ("", False),
    ],
)
def test_is_raixis_gui_model(spec: str, expected: bool):
    assert is_raixis_gui_model(spec) is expected


def test_advisor_provider_env_loading_and_cwd_config_untrusted(tmp_path, monkeypatch):
    monkeypatch.delenv("STARDIVE_ADVISOR_MODEL", raising=False)
    monkeypatch.delenv("FREEFALL_ADVISOR_PROVIDER", raising=False)

    # Working-directory ./stardive.toml MUST NOT set advisor_provider.
    (tmp_path / "stardive.toml").write_text('advisor_provider = "openai:gpt-5"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    cfg_from_cwd = load_config()
    assert cfg_from_cwd.advisor_provider == ""

    # Explicit trusted config file MAY set advisor_provider.
    trusted_cfg = tmp_path / "trusted.toml"
    trusted_cfg.write_text(f'advisor_provider = "{RAIXIS_QWEN4_35B_A3B}"\n', encoding="utf-8")
    cfg_trusted = load_config(trusted_cfg)
    assert cfg_trusted.advisor_provider == RAIXIS_QWEN4_35B_A3B

    # FREEFALL_ADVISOR_PROVIDER loads cleanly.
    monkeypatch.setenv("FREEFALL_ADVISOR_PROVIDER", "raixis:agent-venus-35b")
    cfg_freefall_env = load_config(trusted_cfg)
    assert cfg_freefall_env.advisor_provider == "raixis:agent-venus-35b"

    # STARDIVE_ADVISOR_MODEL takes precedence over FREEFALL_ADVISOR_PROVIDER.
    monkeypatch.setenv("STARDIVE_ADVISOR_MODEL", RAIXIS_QWEN4_35B_A3B)
    cfg_stardive_env = load_config(trusted_cfg)
    assert cfg_stardive_env.advisor_provider == RAIXIS_QWEN4_35B_A3B


# ---------------------------------------------------------------------------
# 2. Raixis official config validation (`validate_official_config` / `enforce_raixis_config`)
# ---------------------------------------------------------------------------


def test_raixis_official_config_validates_advisor_provider():
    assert raixis_auth.is_raixis_provider(RAIXIS_QWEN4_35B_A3B) is True
    assert raixis_auth.is_raixis_advisor_provider("") is True
    assert raixis_auth.is_raixis_advisor_provider(RAIXIS_QWEN4_35B_A3B) is True
    assert raixis_auth.is_raixis_advisor_provider("openai:gpt-5") is False

    # Empty or Raixis advisor_provider passes validation.
    cfg_ok = Config(
        provider=RAIXIS_SEED,
        decider="local",
        stt="off",
        live_provider=RAIXIS_SEED,
        grounder=RAIXIS_SEED,
        advisor_provider=RAIXIS_QWEN4_35B_A3B,
    )
    validated = raixis_auth.validate_official_config(cfg_ok)
    assert validated.advisor_provider == RAIXIS_QWEN4_35B_A3B

    # Non-Raixis advisor_provider is rejected in official builds.
    cfg_bad = Config(
        provider=RAIXIS_SEED,
        decider="local",
        stt="off",
        live_provider=RAIXIS_SEED,
        grounder=RAIXIS_SEED,
        advisor_provider="openai:gpt-5",
    )
    with pytest.raises(ConfigError, match="advisor_provider"):
        raixis_auth.validate_official_config(cfg_bad)

    # Bare "raixis:" without a model name is also rejected.
    cfg_missing_model = Config(
        provider=RAIXIS_SEED,
        decider="local",
        stt="off",
        live_provider=RAIXIS_SEED,
        grounder=RAIXIS_SEED,
        advisor_provider="raixis:",
    )
    with pytest.raises(ConfigError, match="advisor_provider"):
        raixis_auth.enforce_raixis_config(cfg_missing_model)

    # Self-test demo clears advisor_provider as well.
    cfg_demo = Config(provider="fake:demo", advisor_provider="openai:gpt-5")
    clamped = raixis_auth.validate_official_config(cfg_demo, allow_self_test_demo=True)
    assert clamped.advisor_provider == ""


# ---------------------------------------------------------------------------
# 3. Reasoning-effort passthrough (Qwen4) vs safe folding (Doubao / Ark)
# ---------------------------------------------------------------------------


def test_reasoning_effort_normalization_helpers():
    for eff in ("none", "xlow", "minimal", "low", "medium", "high"):
        assert normalize_raixis_reasoning_effort(RAIXIS_QWEN4_35B_A3B, "qwen4-35b-a3b", eff) == eff
    assert normalize_raixis_reasoning_effort(RAIXIS_QWEN4_35B_A3B, "qwen4-35b-a3b", None) == "none"

    for model in ("doubao-seed-2-2-turbo", "coze-2-2-turbo-261215", "ep-20260101-test"):
        spec = f"raixis:{model}"
        assert normalize_raixis_reasoning_effort(spec, model, "none") == "minimal"
        assert normalize_raixis_reasoning_effort(spec, model, "xlow") == "minimal"
        assert normalize_raixis_reasoning_effort(spec, model, "minimal") == "minimal"
        assert normalize_raixis_reasoning_effort(spec, model, "low") == "low"
        assert normalize_raixis_reasoning_effort(spec, model, "medium") == "medium"
        assert normalize_raixis_reasoning_effort(spec, model, "high") == "high"
        assert normalize_raixis_reasoning_effort(spec, model, None) == "minimal"

    assert normalize_ark_reasoning_effort("none") == "minimal"
    assert normalize_ark_reasoning_effort("xlow") == "minimal"
    assert normalize_ark_reasoning_effort("low") == "low"
    assert normalize_ark_reasoning_effort("high") == "high"


def test_raixis_provider_wire_payload_qwen4_vs_doubao(monkeypatch):
    monkeypatch.setenv("RAIXIS_ACCESS_TOKEN", "raixis-test-token-qwen4")
    monkeypatch.delenv("FREEFALL_RAIXIS_BASE_URL", raising=False)
    monkeypatch.delenv("STARDIVE_RAIXIS_API_BASE", raising=False)
    monkeypatch.delenv("SEEDDIVE_RAIXIS_API_BASE", raising=False)

    seen, client = _install_mock_http(monkeypatch, lambda _r: _ok_sse_reply())
    qwen_provider = get_provider(RAIXIS_QWEN4_35B_A3B, Config())
    seed_provider = get_provider(RAIXIS_SEED, Config())
    assert isinstance(qwen_provider, RaixisProvider)
    assert isinstance(seed_provider, RaixisProvider)

    async def run():
        try:
            for eff in ("none", "xlow", "low", "medium", "high"):
                chunks = [
                    c
                    async for c in qwen_provider.stream(
                        [Message("user", "inspect screen")],
                        max_tokens=128,
                        reasoning_effort=eff,
                    )
                ]
                assert chunks == ["done ok\n"]

            for eff in ("none", "xlow", "low"):
                chunks = [
                    c
                    async for c in seed_provider.stream(
                        [Message("user", "inspect screen")],
                        max_tokens=128,
                        reasoning_effort=eff,
                    )
                ]
                assert chunks == ["done ok\n"]
        finally:
            await client.aclose()

    asyncio.run(run())

    assert len(seen) == 8
    qwen_efforts = [json.loads(req.content)["reasoning"]["effort"] for req in seen[:5]]
    qwen_models = [json.loads(req.content)["model"] for req in seen[:5]]
    assert qwen_models == ["qwen4-35b-a3b"] * 5
    assert qwen_efforts == ["none", "xlow", "low", "medium", "high"]

    seed_efforts = [json.loads(req.content)["reasoning"]["effort"] for req in seen[5:]]
    seed_models = [json.loads(req.content)["model"] for req in seen[5:]]
    assert seed_models == ["doubao-seed-2-2-turbo"] * 3
    assert seed_efforts == ["minimal", "minimal", "low"]


def test_ark_provider_folds_none_and_xlow_to_minimal(monkeypatch):
    monkeypatch.setenv("ARK_API_KEY", "ark-test-key-0001")
    seen, client = _install_mock_http(monkeypatch, lambda _r: _ok_sse_reply())
    ark_provider = ArkProvider("coze-2-2-turbo-261215", Config())

    async def run():
        try:
            for eff in ("none", "xlow", "low", "high"):
                chunks = [
                    c
                    async for c in ark_provider.stream(
                        [Message("user", "click")],
                        max_tokens=64,
                        reasoning_effort=eff,
                    )
                ]
                assert chunks == ["done ok\n"]
        finally:
            await client.aclose()

    asyncio.run(run())

    efforts = [json.loads(req.content)["reasoning"]["effort"] for req in seen]
    assert efforts == ["minimal", "minimal", "low", "high"]


# ---------------------------------------------------------------------------
# 4. Visual Advisor provider resolution (env switch, config, official guard, fallback)
# ---------------------------------------------------------------------------


def test_resolve_visual_advisor_provider_env_switch_and_fallback(monkeypatch):
    monkeypatch.delenv("STARDIVE_ADVISOR_MODEL", raising=False)
    monkeypatch.delenv("STARDIVE_SLOW_BRAIN", raising=False)
    monkeypatch.setattr(raixis_auth, "is_logged_in", lambda: True)
    monkeypatch.setattr(raixis_auth, "is_official_build", lambda: False)

    base_session = SimpleNamespace(cfg=Config(provider=RAIXIS_SEED, advisor_provider=""))

    # 1. No explicit advisor configured -> defaults to Qwen4 primary with Doubao slow-brain fallback.
    default_chain = resolve_visual_advisor_providers(base_session)
    assert [p.name for p in default_chain] == [RAIXIS_QWEN4_35B_A3B, RAIXIS_SEED]
    assert all(isinstance(p, RaixisProvider) for p in default_chain)
    primary = resolve_visual_advisor_provider(base_session)
    assert isinstance(primary, RaixisProvider)
    assert primary.name == RAIXIS_QWEN4_35B_A3B

    # 2. STARDIVE_ADVISOR_MODEL selects RaixisProvider("qwen4-35b-a3b", cfg).
    monkeypatch.setenv("STARDIVE_ADVISOR_MODEL", RAIXIS_QWEN4_35B_A3B)
    advisor_env = resolve_visual_advisor_provider(base_session)
    assert isinstance(advisor_env, RaixisProvider)
    assert advisor_env.name == RAIXIS_QWEN4_35B_A3B
    assert advisor_env.model == "qwen4-35b-a3b"
    monkeypatch.delenv("STARDIVE_ADVISOR_MODEL", raising=False)

    # 3. cfg.advisor_provider works when env var is unset.
    cfg_session = SimpleNamespace(cfg=Config(provider=RAIXIS_SEED, advisor_provider=RAIXIS_QWEN4_35B_A3B))
    advisor_cfg = resolve_visual_advisor_provider(cfg_session)
    assert isinstance(advisor_cfg, RaixisProvider)
    assert advisor_cfg.name == RAIXIS_QWEN4_35B_A3B

    # 4. Official build rejects non-Raixis advisor_provider and keeps [RAIXIS_QWEN4_35B_A3B, RAIXIS_SEED].
    monkeypatch.setattr(raixis_auth, "is_official_build", lambda: True)
    monkeypatch.setenv("STARDIVE_ADVISOR_MODEL", "openai:gpt-5")
    official_chain = resolve_visual_advisor_providers(base_session)
    assert [p.name for p in official_chain] == [RAIXIS_QWEN4_35B_A3B, RAIXIS_SEED]
    official_primary = resolve_visual_advisor_provider(base_session)
    assert isinstance(official_primary, RaixisProvider)
    assert official_primary.name == RAIXIS_QWEN4_35B_A3B
    monkeypatch.delenv("STARDIVE_ADVISOR_MODEL", raising=False)

    # 5. Logged out (key_missing=True) -> safely returns None instead of throwing.
    monkeypatch.setattr(raixis_auth, "is_logged_in", lambda: False)
    monkeypatch.setenv("STARDIVE_ADVISOR_MODEL", RAIXIS_QWEN4_35B_A3B)
    assert resolve_visual_advisor_provider(base_session) is None

    # 6. Explicit provider short-circuits everything.
    sentinel = object()
    assert resolve_visual_advisor_provider(base_session, explicit_provider=sentinel) is sentinel


# ---------------------------------------------------------------------------
# 5. Dynamic reasoning-effort classifier (`select_reasoning_effort`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("goal", "kwargs", "expected"),
    [
        # "low": board/strategy games, no-hint rules, watchdog, stall/no-change >= 2
        ("帮我玩一局扫雷", {}, "low"),
        ("继续出牌，这是斗地主残局", {}, "low"),
        ("帮我打麻将", {}, "low"),
        ("下五子棋黑棋落子", {}, "low"),
        ("象棋红方下一步怎么走", {}, "low"),
        ("自己推理，禁止按提示", {}, "low"),
        ("不要按提示，自己算出答案", {}, "low"),
        ("别按提示，直接解开", {}, "low"),
        ("不要点提示按钮", {}, "low"),
        ("别点提示", {}, "low"),
        ("点击发送", {"watchdog_triggered": True}, "low"),
        ("点击发送", {"no_change_streak": 2}, "low"),
        ("点击发送", {"stall_streak": 2}, "low"),
        # Priority: "low" overrides "xlow" signals when both are present.
        ("扫雷连续点3次", {"has_negative_constraint": True, "is_model_inspect": True}, "low"),
        # "xlow": explicit counting, multi-condition filter/checkbox/comparison, negative constraint, model inspect
        ("连续点击加号5次", {}, "xlow"),
        ("连续翻页3次", {}, "xlow"),
        ("点4次刷新按钮", {}, "xlow"),
        ("筛选上午出发的航班", {}, "xlow"),
        ("勾选同意协议并提交", {}, "xlow"),
        ("对比这两个价格方案", {}, "xlow"),
        ("比较一下左侧和右侧的日程", {}, "xlow"),
        ("打开设置并且关闭通知", {}, "xlow"),
        ("找出报错位置并标出", {}, "xlow"),
        ("点击提交", {"has_negative_constraint": True}, "xlow"),
        ("看看当前对话框", {"is_model_inspect": True}, "xlow"),
        # "none": ordinary single-step desktop actions (0 thinking overhead)
        ("打开飞书", {}, "none"),
        ("点击发送", {}, "none"),
        ("关闭当前标签页", {}, "none"),
        ("在搜索框输入天气", {"stall_streak": 1, "no_change_streak": 1}, "none"),
        ("", {}, "none"),
    ],
)
def test_select_reasoning_effort_three_tiers(goal: str, kwargs: dict, expected: str):
    assert select_reasoning_effort(goal, **kwargs) == expected
