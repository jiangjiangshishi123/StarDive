"""Unit tests for StarDive slow_brain visual advisor defaults/fallbacks and live web search context."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from freefall import raixis_auth
from freefall.config import RAIXIS_QWEN4_35B_A3B, RAIXIS_SEED, Config
from freefall.providers.base import Message
from freefall.providers.raixis import RaixisProvider
from freefall.stardive.slow_brain import (
    SLOW_BRAIN_SYSTEM_PROMPT,
    build_slow_brain_messages,
    resolve_visual_advisor_provider,
    resolve_visual_advisor_providers,
    run_slow_brain_answer,
)
from freefall.stardive.web_search import (
    WEB_SEARCH_UNTRUSTED_HEADER,
    WebSearchItem,
    WebSearchResponse,
    format_web_search_context,
)


def test_resolve_visual_advisor_providers_defaults_qwen4_with_doubao_fallback(monkeypatch):
    monkeypatch.delenv("STARDIVE_ADVISOR_MODEL", raising=False)
    monkeypatch.delenv("STARDIVE_SLOW_BRAIN", raising=False)
    monkeypatch.setattr(raixis_auth, "is_logged_in", lambda: True)
    monkeypatch.setattr(raixis_auth, "is_official_build", lambda: False)

    # 1. Raixis Seed session with no explicit advisor -> [qwen4-35b-a3b, doubao-seed-2-2-turbo]
    seed_session = SimpleNamespace(cfg=Config(provider=RAIXIS_SEED, advisor_provider=""))
    providers = resolve_visual_advisor_providers(seed_session)
    assert [p.name for p in providers] == [RAIXIS_QWEN4_35B_A3B, RAIXIS_SEED]
    assert all(isinstance(p, RaixisProvider) for p in providers)
    primary = resolve_visual_advisor_provider(seed_session)
    assert primary is not None and primary.name == RAIXIS_QWEN4_35B_A3B

    # 2. Deduplicated when cfg.provider is already qwen4-35b-a3b
    qwen_session = SimpleNamespace(cfg=Config(provider=RAIXIS_QWEN4_35B_A3B, advisor_provider=""))
    deduped = resolve_visual_advisor_providers(qwen_session)
    assert [p.name for p in deduped] == [RAIXIS_QWEN4_35B_A3B]

    # 3. STARDIVE_ADVISOR_MODEL takes precedence over cfg.advisor_provider and defaults
    monkeypatch.setenv("STARDIVE_ADVISOR_MODEL", "raixis:agent-venus-35b")
    cfg_session = SimpleNamespace(cfg=Config(provider=RAIXIS_SEED, advisor_provider=RAIXIS_QWEN4_35B_A3B))
    ordered = resolve_visual_advisor_providers(cfg_session)
    assert [p.name for p in ordered] == ["raixis:agent-venus-35b", RAIXIS_QWEN4_35B_A3B, RAIXIS_SEED]
    monkeypatch.delenv("STARDIVE_ADVISOR_MODEL", raising=False)

    # 4. Official build skips non-Raixis env advisor and keeps [qwen4, doubao]
    monkeypatch.setattr(raixis_auth, "is_official_build", lambda: True)
    monkeypatch.setenv("STARDIVE_ADVISOR_MODEL", "openai:gpt-5")
    official_list = resolve_visual_advisor_providers(seed_session)
    assert [p.name for p in official_list] == [RAIXIS_QWEN4_35B_A3B, RAIXIS_SEED]
    monkeypatch.delenv("STARDIVE_ADVISOR_MODEL", raising=False)
    monkeypatch.setattr(raixis_auth, "is_official_build", lambda: False)

    # 5. Logged out -> empty list and None
    monkeypatch.setattr(raixis_auth, "is_logged_in", lambda: False)
    assert resolve_visual_advisor_providers(seed_session) == []
    assert resolve_visual_advisor_provider(seed_session) is None

    # 6. Explicit provider short-circuits everything
    sentinel = object()
    assert resolve_visual_advisor_providers(seed_session, explicit_provider=sentinel) == [sentinel]
    assert resolve_visual_advisor_provider(seed_session, explicit_provider=sentinel) is sentinel


def test_resolve_visual_advisor_providers_never_uses_raixis_on_offline_or_fake_config(monkeypatch):
    monkeypatch.delenv("STARDIVE_ADVISOR_MODEL", raising=False)
    monkeypatch.delenv("STARDIVE_SLOW_BRAIN", raising=False)
    # Even if the local machine happens to be logged into Raixis, offline/fake providers stay offline!
    monkeypatch.setattr(raixis_auth, "is_logged_in", lambda: True)
    monkeypatch.setattr(raixis_auth, "is_official_build", lambda: False)

    for fake_spec in ("fake:demo", "fake:scripted", "demo:test", "stub:local", ""):
        session = SimpleNamespace(cfg=Config(provider=fake_spec, advisor_provider=""))
        assert resolve_visual_advisor_providers(session) == []
        assert resolve_visual_advisor_provider(session) is None

    # Non-Raixis local provider (e.g. ollama) never injects raixis:qwen4-35b-a3b
    ollama_session = SimpleNamespace(cfg=Config(provider="ollama:qwen2.5vl:7b", advisor_provider=""))
    providers = resolve_visual_advisor_providers(ollama_session)
    assert all(not str(getattr(p, "name", "")).startswith("raixis:") for p in providers)


def test_build_slow_brain_messages_dynamic_rule5_for_web_search_context():
    # Without web_search_context: exact offline rule #5 preserved
    offline_msgs = build_slow_brain_messages(user_query="写一份600字的产品复盘总结")
    assert len(offline_msgs) == 2
    assert offline_msgs[0].role == "system"
    assert "无实时联网搜索或订票能力" in offline_msgs[0].content
    assert "严禁编造实时" in offline_msgs[0].content
    assert "[实时联网搜索结果" not in offline_msgs[1].content

    # With pre-formatted web_search_context: rule #5 adapts dynamically, no double fence
    search_resp = WebSearchResponse(
        ok=True,
        provider="bocha",
        query="今天的新闻",
        freshness="oneDay",
        credits_charged=1,
        results=(
            WebSearchItem(
                title="AI 模型新发布",
                url="https://news.example.com/ai",
                snippet="发布新一代多模态模型。",
                site_name="科技日报",
                published_at="2027-01-02",
            ),
        ),
    )
    ctx = format_web_search_context(search_resp)
    online_msgs = build_slow_brain_messages(user_query="查一下今天的新闻", web_search_context=ctx)
    assert len(online_msgs) == 2
    assert "无实时联网搜索或订票能力" not in online_msgs[0].content
    assert "本轮已附带实时联网搜索结果" in online_msgs[0].content
    assert "来源与日期" in online_msgs[0].content
    assert "严禁编造搜索结果中未出现" in online_msgs[0].content
    assert online_msgs[1].content.count(WEB_SEARCH_UNTRUSTED_HEADER) == 1
    assert "AI 模型新发布" in online_msgs[1].content

    # Raw (unfenced) web_search_context is automatically wrapped in the untrusted fence
    raw_msgs = build_slow_brain_messages(user_query="今天北京天气怎么样", web_search_context="北京今日晴 18~26°C")
    assert WEB_SEARCH_UNTRUSTED_HEADER in raw_msgs[1].content
    assert "北京今日晴 18~26°C" in raw_msgs[1].content

    # Global constant remains untouched for backward compatibility
    assert "无实时联网搜索或订票能力" in SLOW_BRAIN_SYSTEM_PROMPT
    assert "严禁编造实时" in SLOW_BRAIN_SYSTEM_PROMPT


def test_run_slow_brain_answer_forwards_web_search_context_and_streams():
    captured: list[list[Message]] = []
    partials: list[str] = []

    class _FakeProvider:
        supports_images = True

        async def stream(self, messages, *, images=(), max_tokens=2400, reasoning_effort=None):
            captured.append(list(messages))
            yield "根据 2027-01-02 科技日报："
            yield "今天发布了新一代多模态模型。"

    async def _on_partial(text: str) -> None:
        partials.append(text)

    reply = asyncio.run(
        run_slow_brain_answer(
            provider=_FakeProvider(),
            user_query="查一下今天的新闻",
            web_search_context=f"{WEB_SEARCH_UNTRUSTED_HEADER}\n1. 新模型发布 (科技日报, 2027-01-02) — 多模态升级 [https://news.example.com/1]",
            on_partial=_on_partial,
        )
    )
    assert reply == "根据 2027-01-02 科技日报：今天发布了新一代多模态模型。"
    assert len(captured) == 1
    assert "本轮已附带实时联网搜索结果" in captured[0][0].content
    assert "新模型发布" in captured[0][-1].content
    assert partials


def test_feishu_and_recipient_send_greetings_stay_on_desktop_action_path():
    from freefall.stardive.slow_brain import is_slow_brain_qa_intent

    for action_query in (
        "去飞书给刚哥发100字新年祝词",
        "去微信给小明发一段100字祝福",
        "给刚哥写100字新年祝词发过去",
        "帮我给刚哥发100字新年祝词",
        "去飞书给刚哥发新年祝词",
        "帮我到飞书给刚哥发一段200字拜年祝福",
        "去浏览器帮我查一下今天的天气",
    ):
        assert is_slow_brain_qa_intent(action_query) is False, f"must not hijack: {action_query}"

    for pure_writing_query in (
        "帮我写一个100字的新年祝词",
        "帮我写一个200字的新年祝词",
        "给我制定一个5天4晚的北京去成都的行程",
        "帮我写一封给客户的感谢信",
    ):
        assert is_slow_brain_qa_intent(pure_writing_query) is True, f"must stay slow_brain: {pure_writing_query}"
