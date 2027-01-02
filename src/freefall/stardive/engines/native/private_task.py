"""Task-scoped native execution while the user has paused history."""

from __future__ import annotations

import tempfile
import weakref
from contextlib import suppress
from copy import copy
from functools import cached_property
from pathlib import Path

from freefall.stardive.agent_os.context_view import ContextViewBuilder
from freefall.stardive.agent_os.store import AgentOSStore
from freefall.stardive.engines.native.engine import NativeSlowBrainEngine
from freefall.stardive.engines.native.skills import SkillManager


class PrivateNativeTask:
    """Own one transient task, including its pending questions, never a whole off period."""

    def __init__(self, engine: NativeSlowBrainEngine, *, data_dir: str, supplied_workspace: Path | None = None) -> None:
        base = Path(data_dir).expanduser() if data_dir else Path.home() / ".stardive"
        self._root = base / "private-workspaces"
        if supplied_workspace is not None and self._root.resolve().is_relative_to(supplied_workspace.resolve()):
            self._root = Path(tempfile.gettempdir())
        store = AgentOSStore(db_path=":memory:")
        # A preflight or question may also be abandoned on stop, close or a memory toggle.
        weakref.finalize(self, store.close)
        self.coord = engine.coord.for_private_task(store)
        self.views = ContextViewBuilder(self.coord)

        # Share the model, run handles, revocation set, safety gate and registered tools.
        # Rebind all history owners before dispatch, without mutating the shared engine.
        self.engine = copy(engine)
        self.engine.allow_history = False
        self.engine.coord = self.coord
        self.engine.store = store
        self.engine.tool_gate = copy(engine.tool_gate)
        self.engine.tool_gate.coord = self.coord
        self.engine.skill_manager = SkillManager(builtin_dir=engine.skill_manager.builtin_dir, builtin_only=True)

    @cached_property
    def workdir(self) -> Path:
        # Never nest below the shared default or matter directory. Reusing either
        # would expose earlier names during the engine's recursive file inventory.
        self._root.mkdir(parents=True, exist_ok=True, mode=0o700)
        directory = Path(tempfile.mkdtemp(dir=self._root, prefix="task-"))
        weakref.finalize(self, self._release_empty_workspace, directory)
        return directory

    @staticmethod
    def _release_empty_workspace(directory: Path) -> None:
        # Only remove an empty task directory. Never delete user output or unknown files.
        with suppress(OSError):
            directory.rmdir()
