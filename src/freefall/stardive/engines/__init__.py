"""Slow-brain external engine framework and Codex adapter for StarDive Agent OS v2."""

from freefall.stardive.engines.base import (
    EngineApprovalDecision,
    EngineApprovalRequest,
    EngineProbeResult,
    EngineTaskResult,
    ObservedDesktopToolGate,
    SlowBrainEngine,
)
from freefall.stardive.engines.codex import (
    CodexRpcClient,
    CodexSlowBrainEngine,
    build_codex_slow_brain_argv,
    is_codex_slow_brain_intent,
)
from freefall.stardive.engines.desktop_mcp import (
    DesktopActionResult,
    DesktopBridgeHooks,
    DesktopMcpBridge,
    DesktopObservation,
)

__all__ = [
    "CodexRpcClient",
    "CodexSlowBrainEngine",
    "DesktopActionResult",
    "DesktopBridgeHooks",
    "DesktopMcpBridge",
    "DesktopObservation",
    "EngineApprovalDecision",
    "EngineApprovalRequest",
    "EngineProbeResult",
    "EngineTaskResult",
    "ObservedDesktopToolGate",
    "SlowBrainEngine",
    "build_codex_slow_brain_argv",
    "is_codex_slow_brain_intent",
]
