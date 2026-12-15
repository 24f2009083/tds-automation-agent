"""Authenticated owner-command runner for the verified 1-member private logs group."""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, Iterable, Optional

from core.task_manager import TaskManager
from kit.telegram_policy import VALID_OWNER_COMMANDS, authorised_owner_command, redact_secrets


class OwnerCommandRunner:
    """Executes !commands exclusively from the authenticated owner inside LOGS_GROUP_ID."""

    def __init__(
        self,
        *,
        task_manager: TaskManager,
        logs_group_id: int,
        owner_id: int,
        dry_run: bool = True,
        registered_secrets: Iterable[str] = (),
        on_stop: Optional[Callable[[], Awaitable[None] | None]] = None,
        on_restart: Optional[Callable[[], Awaitable[None] | None]] = None,
        quota_provider: Optional[Callable[[], str]] = None,
        github_status_provider: Optional[Callable[[], str]] = None,
        selftest_runner: Optional[Callable[[str], Awaitable[str] | str]] = None,
    ) -> None:
        self.task_manager = task_manager
        self.logs_group_id = logs_group_id
        self.owner_id = owner_id
        self.dry_run = dry_run
        self.registered_secrets = tuple(registered_secrets)
        self.on_stop = on_stop
        self.on_restart = on_restart
        self.quota_provider = quota_provider
        self.github_status_provider = github_status_provider
        self.selftest_runner = selftest_runner
        self._restart_pending = False
        self._selftest_lock = asyncio.Lock()

    def is_authorised(
        self,
        *,
        chat_id: int,
        sender_id: Optional[int],
        text: str,
        is_forwarded: bool = False,
        via_bot_id: Optional[int] = None,
    ) -> bool:
        return authorised_owner_command(
            chat_id=chat_id,
            sender_id=sender_id,
            owner_id=self.owner_id,
            logs_group_id=self.logs_group_id,
            text=text,
            is_forwarded=is_forwarded,
            via_bot_id=via_bot_id,
        )

    async def handle_command(
        self,
        *,
        chat_id: int,
        sender_id: Optional[int],
        text: str,
        is_forwarded: bool = False,
        via_bot_id: Optional[int] = None,
    ) -> Optional[str]:
        if not self.is_authorised(
            chat_id=chat_id,
            sender_id=sender_id,
            text=text,
            is_forwarded=is_forwarded,
            via_bot_id=via_bot_id,
        ):
            return None

        parts = (text or "").strip().split()
        cmd = parts[0].lower()
        arg = parts[1].lower() if len(parts) > 1 else ""

        try:
            response = await self._dispatch(cmd, arg)
        except Exception as exc:
            response = f"Command {cmd} failed safely: {type(exc).__name__}"

        return redact_secrets(response, self.registered_secrets)

    async def _dispatch(self, cmd: str, arg: str) -> str:
        if cmd == "!help":
            cmds = ", ".join(sorted(VALID_OWNER_COMMANDS))
            return f"Available owner commands: {cmds}"

        if cmd == "!status":
            paused = self.task_manager.is_paused()
            return f"Status: paused={paused}, dry_run={self.dry_run}"

        if cmd == "!health":
            return f"Health: ok, db={self.task_manager.store.db_path.name}, paused={self.task_manager.is_paused()}"

        if cmd == "!quota":
            if self.quota_provider is not None:
                return self.quota_provider()
            return "Quota: probe not configured"

        if cmd in {"!stats", "!history"}:
            with self.task_manager.store.connect() as conn:
                t_count = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
                q_count = conn.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
            return f"{cmd}: tasks={t_count}, questions={q_count}"

        if cmd == "!githubstatus":
            if self.github_status_provider is not None:
                return self.github_status_provider()
            return "GitHub: gateway not configured"

        if cmd in {"!security", "!functional", "!githubtest", "!selftest"}:
            if self._selftest_lock.locked():
                return f"{cmd}: another self-test is already running"
            async with self._selftest_lock:
                if self.selftest_runner is not None:
                    res = self.selftest_runner(cmd)
                    if asyncio.iscoroutine(res):
                        res = await res
                    return str(res)
                return f"{cmd}: self-test runner not configured"

        if cmd == "!stop":
            self.task_manager.set_paused(True)
            if self.on_stop is not None:
                res = self.on_stop()
                if asyncio.iscoroutine(res):
                    await res
            return "Emergency stop activated: paused=True persisted."

        if cmd == "!resume":
            self.task_manager.set_paused(False)
            self._restart_pending = False
            return "Agent resumed: paused=False persisted."

        if cmd == "!restart":
            if arg == "confirm" and self._restart_pending:
                self._restart_pending = False
                if self.on_restart is not None:
                    res = self.on_restart()
                    if asyncio.iscoroutine(res):
                        await res
                return "Restart confirmed."
            self._restart_pending = True
            return "Send `!restart confirm` to confirm restart."

        return f"Unsupported command: {cmd}"
