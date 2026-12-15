"""Trusted Telegram gateway enforcing 3-chat isolation, dry-run, and crash-safe submission."""

from __future__ import annotations

import asyncio
from typing import Any, Iterable, Optional

from core.task_manager import TaskManager
from kit.telegram_policy import (
    TelegramChatPolicy,
    authorised_bot_message,
    authorised_owner_command,
    redact_secrets,
    scan_text_for_violations,
)

try:
    from telethon.errors import FloodWaitError  # type: ignore
except ImportError:  # pragma: no cover - allows offline unit testing without telethon installed
    class FloodWaitError(Exception):
        def __init__(self, seconds: int = 1) -> None:
            self.seconds = seconds
            super().__init__(f"FloodWaitError({seconds}s)")


ALLOWED_DISCOVERY_COMMANDS = frozenset({"/games", "/start", "/test_agent"})


class TelegramGateway:
    """Trusted Telethon wrapper enforcing 3-chat allowlist and submission_unknown safety."""

    def __init__(
        self,
        *,
        client: Any,
        policy: TelegramChatPolicy,
        task_manager: TaskManager,
        dry_run: bool = True,
        test_agent_only: bool = False,
        registered_secrets: Iterable[str] = (),
        max_flood_wait_seconds: int = 30,
    ) -> None:
        self.client = client
        self.policy = policy
        self.task_manager = task_manager
        self.dry_run = dry_run
        self.test_agent_only = test_agent_only
        self.registered_secrets = tuple(registered_secrets)
        self.max_flood_wait_seconds = max_flood_wait_seconds
        self.owner_id: Optional[int] = None

    async def verify_logs_group(self) -> int:
        """Verify LOGS_GROUP_ID is a 1-member group containing only the authenticated owner."""
        me = await self.client.get_me()
        participants = await self.client.get_participants(self.policy.logs_group_id)
        self.policy.verify_logs_membership([p.id for p in participants], me.id)
        self.owner_id = me.id
        return me.id

    def is_authorised_bot_event(self, event: Any) -> bool:
        return authorised_bot_message(
            chat_id=getattr(event, "chat_id", 0),
            sender_id=getattr(event, "sender_id", None),
            outgoing=bool(getattr(event, "out", getattr(event, "outgoing", False))),
            task_chats=self.policy.task_chats,
            bot_id=self.policy.bot_id,
            is_forwarded=bool(getattr(event, "fwd_from", None)),
        )

    def is_authorised_owner_event(self, event: Any) -> bool:
        if self.owner_id is None:
            return False
        text = getattr(event, "raw_text", getattr(event, "text", "")) or ""
        return authorised_owner_command(
            chat_id=getattr(event, "chat_id", 0),
            sender_id=getattr(event, "sender_id", None),
            owner_id=self.owner_id,
            logs_group_id=self.policy.logs_group_id,
            text=text,
            is_forwarded=bool(getattr(event, "fwd_from", None)),
            via_bot_id=getattr(event, "via_bot_id", None),
        )

    async def send_log(self, text: str) -> Optional[int]:
        """Send a secret-redacted log message to the verified 1-member logs group."""
        self.policy.validate_log_destination(self.policy.logs_group_id)
        safe_text = redact_secrets(text, self.registered_secrets)
        try:
            msg = await self._send_with_rate_limit(self.policy.logs_group_id, safe_text)
            return getattr(msg, "id", None)
        except Exception:
            return None

    async def send_discovery_command(self, chat_id: int, command: str = "/games") -> dict[str, Any]:
        """Send an allowlisted discovery command to an authorised task chat."""
        self.policy.validate_task_destination(chat_id)
        base_cmd = (command or "").strip().split("@")[0].lower()
        if base_cmd not in ALLOWED_DISCOVERY_COMMANDS:
            raise PermissionError(f"Disallowed discovery command: {command}")
        if self.dry_run:
            return {"status": "dry_run_blocked", "sent": False}
        if self.test_agent_only and base_cmd != "/test_agent":
            return {"status": "test_agent_only_blocked", "sent": False}
        msg = await self._send_with_rate_limit(chat_id, command)
        return {"status": "sent", "sent": True, "message_id": getattr(msg, "id", None)}

    async def submit_answer(
        self,
        *,
        task_id: int,
        question_key: str,
        chat_id: int,
        text: str,
        reply_to: Optional[int] = None,
        is_test_agent: bool = False,
    ) -> dict[str, Any]:
        """
        Submit a verified answer with 3-chat enforcement, secret scanning,
        dry-run/test-agent-only guards, and crash-safe submission_unknown transition.
        """
        self.policy.validate_task_destination(chat_id)
        violations = scan_text_for_violations(text, self.registered_secrets)
        if violations:
            raise PermissionError(f"Outbound answer blocked by secret/PII filter: {violations}")

        if self.dry_run:
            return {"status": "dry_run_blocked", "sent": False}
        if self.test_agent_only and not is_test_agent:
            return {"status": "test_agent_only_blocked", "sent": False}
        if not self.task_manager.can_submit(question_key):
            return {"status": "protected_or_duplicate_blocked", "sent": False}

        # Crash-safe guard: persist submission_unknown BEFORE awaiting network send
        self.task_manager.mark_submission_unknown(task_id, question_key)
        try:
            msg = await self._send_with_rate_limit(chat_id, text, reply_to=reply_to)
        except Exception as exc:
            # Leave submission_unknown intact; never blind-retry
            return {"status": "submission_unknown", "sent": False, "error": str(exc)}

        msg_id = getattr(msg, "id", None)
        self.task_manager.mark_submitted(
            task_id,
            question_key,
            text,
            outbound_msg_id=msg_id,
            chat_id=chat_id,
        )
        return {"status": "submitted", "sent": True, "message_id": msg_id}

    async def _send_with_rate_limit(
        self,
        chat_id: int,
        text: str,
        *,
        reply_to: Optional[int] = None,
    ) -> Any:
        try:
            return await self.client.send_message(chat_id, text, reply_to=reply_to)
        except FloodWaitError as exc:
            wait_s = min(int(getattr(exc, "seconds", 1)), self.max_flood_wait_seconds)
            if wait_s > 0:
                await asyncio.sleep(wait_s)
            return await self.client.send_message(chat_id, text, reply_to=reply_to)
