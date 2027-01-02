"""Unit tests for Codex slow-brain argv construction (web_search unlocked, MCP/desktop isolated)."""

from __future__ import annotations

import pytest

from freefall.stardive.engines import codex as codex_mod
from freefall.stardive.engines.codex import build_codex_slow_brain_argv


def test_build_codex_slow_brain_argv_unlocks_web_search_and_keeps_isolation(monkeypatch):
    monkeypatch.setattr(
        codex_mod,
        "available_features",
        lambda _bin: {
            "computer_use",
            "browser_use",
            "browser_use_external",
            "apps",
            "hooks",
            "plugins",
            "memories",
            "goals",
            "multi_agent",
            "web_search_request",
        },
    )
    monkeypatch.setattr(codex_mod, "mcp_server_names", lambda _bin, flags=(): ["github", "slack"])

    argv = build_codex_slow_brain_argv(
        codex_bin="/usr/local/bin/codex",
        extra_args=("--extra", "1"),
    )

    assert argv[:2] == ["/usr/local/bin/codex", "app-server"]
    # Local Codex slow brain MUST NOT disable web_search
    assert 'web_search="disabled"' not in argv
    assert not any("web_search" in tok for tok in argv)

    # Desktop/plugin features stay disabled so StarDive owns desktop hands & memory
    for feat in (
        "computer_use",
        "browser_use",
        "browser_use_external",
        "apps",
        "hooks",
        "plugins",
        "memories",
        "goals",
        "multi_agent",
    ):
        idx = argv.index(feat)
        assert idx > 0 and argv[idx - 1] == "--disable"

    # Sandbox tmpdir/notify isolation and external MCP lockdown remain intact
    assert "notify=[]" in argv
    assert "sandbox_workspace_write.exclude_tmpdir_env_var=true" in argv
    assert "sandbox_workspace_write.exclude_slash_tmp=true" in argv
    assert "mcp_servers.github.enabled=false" in argv
    assert "mcp_servers.slack.enabled=false" in argv
    assert argv[-2:] == ["--extra", "1"]


def test_build_codex_slow_brain_argv_fails_closed_when_unverifiable(monkeypatch):
    monkeypatch.setattr(codex_mod, "find_codex", lambda: None)
    with pytest.raises(RuntimeError, match="codex CLI not found"):
        build_codex_slow_brain_argv()

    monkeypatch.setattr(codex_mod, "available_features", lambda _bin: set())
    monkeypatch.setattr(codex_mod, "mcp_server_names", lambda _bin, flags=(): None)
    with pytest.raises(RuntimeError, match="unable to verify Codex MCP server list"):
        build_codex_slow_brain_argv(codex_bin="/usr/local/bin/codex")
