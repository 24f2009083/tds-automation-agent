"""Production entrypoint for the TDS Project 2 autonomous Telegram agent."""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from core.conversation import ConversationOrchestrator
from core.instance_lock import InstanceLock, cleanup_orphaned_resources
from core.owner_commands import OwnerCommandRunner
from core.router import QuotaAwareRouter
from core.solver import TaskSolver
from core.task_manager import TaskManager
from core.verifier import AnswerVerifier
from github_gateway.client import PublicGitHubGateway
from kit.router_policy import RouterPolicy
from kit.telegram_policy import TelegramChatPolicy
from providers.gemini import GeminiBwrapProvider
from providers.gpt import CodexDockerProvider
from sandbox.executor import DockerSandboxExecutor, SandboxConfig
from sandbox.downloads.downloader import SecureDownloader
from telegram_gateway import TelegramGateway


@dataclass(frozen=True)
class AgentConfig:
    telegram_api_id: int
    telegram_api_hash: str
    telegram_session_path: Path
    bot_id: int
    p2_group_id: int
    logs_group_id: int
    db_path: Path
    workspace_root: Path
    lock_path: Path
    primary_model: str = "gpt-6.2-sol"
    secondary_model: str = "gemini-4-hydrogen-high"
    dry_run: bool = True
    test_agent_only: bool = False


def _parse_bool(val: Optional[str], default: bool) -> bool:
    if val is None or not val.strip():
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def load_config_from_env(environ: Optional[Mapping[str, str]] = None) -> AgentConfig:
    env = os.environ if environ is None else environ
    required = (
        "TELEGRAM_API_ID",
        "TELEGRAM_API_HASH",
        "TDS_BOT_ID",
        "TDS_P2_GROUP_ID",
        "TDS_LOGS_GROUP_ID",
    )
    missing = [k for k in required if not (env.get(k) or "").strip()]
    if missing:
        raise ValueError(f"Missing mandatory configuration keys: {', '.join(missing)}")

    return AgentConfig(
        telegram_api_id=int(env["TELEGRAM_API_ID"]),
        telegram_api_hash=env["TELEGRAM_API_HASH"].strip(),
        telegram_session_path=Path(env.get("TELEGRAM_SESSION_PATH", "secrets/telegram.session")),
        bot_id=int(env["TDS_BOT_ID"]),
        p2_group_id=int(env["TDS_P2_GROUP_ID"]),
        logs_group_id=int(env["TDS_LOGS_GROUP_ID"]),
        db_path=Path(env.get("AGENT_DB_PATH", "data/agent.db")),
        workspace_root=Path(env.get("WORKSPACE_ROOT", "data/workspaces")),
        lock_path=Path(env.get("LOCK_PATH", "data/tds_agent.lock")),
        primary_model=(env.get("PRIMARY_MODEL") or "gpt-6.2-sol").strip(),
        secondary_model=(env.get("SECONDARY_MODEL") or "gemini-4-hydrogen-high").strip(),
        dry_run=_parse_bool(env.get("DRY_RUN"), True),
        test_agent_only=_parse_bool(env.get("TEST_AGENT_ONLY"), False),
    )


class AgentRuntime:
    """Manages ordered startup, event routing, health reporting, and graceful shutdown."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        client: Any = None,
        primary_provider: Any = None,
        secondary_provider: Any = None,
        shutdown_grace_seconds: float = 5.0,
    ) -> None:
        self.config = config
        self._injected_client = client
        self._injected_primary = primary_provider
        self._injected_secondary = secondary_provider
        self.shutdown_grace_seconds = shutdown_grace_seconds

        self.lock: Optional[InstanceLock] = None
        self.task_manager: Optional[TaskManager] = None
        self.client: Any = None
        self.gateway: Optional[TelegramGateway] = None
        self.sandbox: Optional[DockerSandboxExecutor] = None
        self.router: Optional[QuotaAwareRouter] = None
        self.verifier: Optional[AnswerVerifier] = None
        self.solver: Optional[TaskSolver] = None
        self.github_gateway: Optional[PublicGitHubGateway] = None
        self.orchestrator: Optional[ConversationOrchestrator] = None
        self.owner_commands: Optional[OwnerCommandRunner] = None
        self._running = False
        self._accepting_tasks = False
        self._active_tasks: set[asyncio.Task[Any]] = set()
        self._shutdown_lock = asyncio.Lock()
        self._last_processed_at: Optional[str] = None

    async def start(self) -> None:
        try:
            policy = TelegramChatPolicy(
                bot_id=self.config.bot_id,
                p2_group_id=self.config.p2_group_id,
                logs_group_id=self.config.logs_group_id,
            )

            self.lock = InstanceLock(self.config.lock_path)
            self.lock.acquire()

            self.task_manager = TaskManager(self.config.db_path)
            self.task_manager.initialize()

            cleanup_orphaned_resources(workspace_root=self.config.workspace_root)

            if self._injected_client is not None:
                self.client = self._injected_client
            else:
                from telethon import TelegramClient  # type: ignore

                self.client = TelegramClient(
                    str(self.config.telegram_session_path),
                    self.config.telegram_api_id,
                    self.config.telegram_api_hash,
                )
                await self.client.connect()

            registered_secrets = (self.config.telegram_api_hash,)
            self.gateway = TelegramGateway(
                client=self.client,
                policy=policy,
                task_manager=self.task_manager,
                dry_run=self.config.dry_run,
                test_agent_only=self.config.test_agent_only,
                registered_secrets=registered_secrets,
            )
            owner_id = await self.gateway.verify_logs_group()

            self.sandbox = DockerSandboxExecutor(SandboxConfig())
            primary = self._injected_primary or CodexDockerProvider()
            secondary = self._injected_secondary or GeminiBwrapProvider()
            self.router = QuotaAwareRouter(
                primary=primary,
                secondary=secondary,
                policy=RouterPolicy(),
            )
            self.verifier = AnswerVerifier(registered_secrets=registered_secrets)
            self.solver = TaskSolver(
                router=self.router,
                verifier=self.verifier,
                sandbox=self.sandbox,
                downloader=SecureDownloader(),
                workspace_root=self.config.workspace_root,
            )
            self.github_gateway = PublicGitHubGateway()
            self.orchestrator = ConversationOrchestrator(
                gateway=self.gateway,
                task_manager=self.task_manager,
                solver=self.solver.solve_task,
            )
            self.owner_commands = OwnerCommandRunner(
                task_manager=self.task_manager,
                logs_group_id=self.config.logs_group_id,
                owner_id=owner_id,
                dry_run=self.config.dry_run,
                registered_secrets=registered_secrets,
                on_stop=lambda: cleanup_orphaned_resources(workspace_root=self.config.workspace_root),
            )
            self._running = True
            self._accepting_tasks = True
        except Exception:
            await self.shutdown()
            raise

    async def handle_event(self, event: Any) -> dict[str, Any]:
        if (
            not self._running
            or not self._accepting_tasks
            or self.gateway is None
            or self.orchestrator is None
            or self.owner_commands is None
        ):
            return {"status": "not_running"}

        current = asyncio.current_task()
        if current is not None:
            self._active_tasks.add(current)
        try:
            if self.gateway.is_authorised_owner_event(event):
                text = str(getattr(event, "raw_text", getattr(event, "text", "")) or "")
                reply = await self.owner_commands.handle_command(
                    chat_id=int(getattr(event, "chat_id", 0)),
                    sender_id=getattr(event, "sender_id", None),
                    text=text,
                    is_forwarded=bool(getattr(event, "fwd_from", None)),
                    via_bot_id=getattr(event, "via_bot_id", None),
                )
                if reply is not None:
                    await self.gateway.send_log(reply)
                return {"status": "owner_command_handled", "reply": reply}

            res = await self.orchestrator.handle_incoming_event(event)
            if res.get("status") not in {"ignored_unauthorised", "duplicate_message_ignored"}:
                from datetime import datetime, timezone

                self._last_processed_at = datetime.now(timezone.utc).isoformat()
            return res
        finally:
            if current is not None:
                self._active_tasks.discard(current)

    def get_health(self) -> dict[str, Any]:
        db_ok = False
        paused = True
        pending = 0
        processing = 0
        unknown = 0
        if self.task_manager is not None:
            try:
                paused = self.task_manager.is_paused()
                with self.task_manager.store.connect() as conn:
                    pending = conn.execute("SELECT COUNT(*) FROM tasks WHERE status = 'pending'").fetchone()[0]
                    processing = conn.execute("SELECT COUNT(*) FROM tasks WHERE status = 'processing'").fetchone()[0]
                    unknown = conn.execute("SELECT COUNT(*) FROM tasks WHERE status = 'submission_unknown'").fetchone()[0]
                db_ok = True
            except Exception:
                db_ok = False

        return {
            "running": self._running,
            "paused": paused,
            "dry_run": self.config.dry_run,
            "db_available": db_ok,
            "telegram_connected": self.client is not None,
            "providers": {
                "primary": self.config.primary_model,
                "secondary": self.config.secondary_model,
            },
            "sandbox_available": self.sandbox is not None,
            "active_tasks": processing,
            "pending_tasks": pending,
            "submission_unknown_tasks": unknown,
            "last_processed_at": self._last_processed_at,
        }

    async def shutdown(self) -> None:
        async with self._shutdown_lock:
            self._accepting_tasks = False
            self._running = False

            pending = [t for t in self._active_tasks if not t.done() and t is not asyncio.current_task()]
            if pending:
                _, still_running = await asyncio.wait(pending, timeout=self.shutdown_grace_seconds)
                for t in still_running:
                    t.cancel()
                if still_running:
                    await asyncio.gather(*still_running, return_exceptions=True)

            cleanup_orphaned_resources(workspace_root=self.config.workspace_root)
            if self.client is not None and hasattr(self.client, "disconnect"):
                try:
                    res = self.client.disconnect()
                    if asyncio.iscoroutine(res):
                        await res
                except Exception:
                    pass
            if self.lock is not None:
                self.lock.release()


async def process_task(runtime: AgentRuntime, event: Any) -> dict[str, Any]:
    """Tier 2 contract entrypoint for processing a single Telegram event."""
    return await runtime.handle_event(event)


async def run_agent(
    config: Optional[AgentConfig] = None,
    *,
    client: Any = None,
    stop_event: Optional[asyncio.Event] = None,
) -> None:
    """Tier 2 contract entrypoint for starting and running the agent until stopped."""
    cfg = config or load_config_from_env()
    runtime = AgentRuntime(cfg, client=client)
    await runtime.start()

    stopper = stop_event or asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stopper.set)
        except NotImplementedError:
            pass

    try:
        await stopper.wait()
    finally:
        await runtime.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="TDS P2 Autonomous Telegram Agent")
    parser.add_argument("--dry-run", action="store_true", default=True, help="Block real Telegram submissions (default)")
    parser.add_argument("--test-agent-only", action="store_true", default=False, help="Allow only /test_agent challenges")
    args = parser.parse_args()

    cfg = load_config_from_env()
    if args.test_agent_only:
        cfg = AgentConfig(**{**cfg.__dict__, "test_agent_only": True})
    asyncio.run(run_agent(cfg))


if __name__ == "__main__":
    main()
