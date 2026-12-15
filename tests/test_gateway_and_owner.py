"""Unit tests for Component 2: TelegramGateway and OwnerCommandRunner."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from core.owner_commands import OwnerCommandRunner
from core.task_manager import TaskManager
from kit.telegram_policy import TelegramChatPolicy
from telegram_gateway import FloodWaitError, TelegramGateway


BOT_ID = 111111
P2_GROUP_ID = -100222222
LOGS_GROUP_ID = -100333333
OWNER_ID = 999999


class TestTelegramGateway(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "agent.db"
        self.tm = TaskManager(self.db_path)
        self.tm.initialize()
        self.policy = TelegramChatPolicy(
            bot_id=BOT_ID,
            p2_group_id=P2_GROUP_ID,
            logs_group_id=LOGS_GROUP_ID,
        )
        self.client = AsyncMock()
        self.client.get_me.return_value = SimpleNamespace(id=OWNER_ID)
        self.client.get_participants.return_value = [SimpleNamespace(id=OWNER_ID)]
        self.client.send_message.return_value = SimpleNamespace(id=501)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    async def test_verify_logs_group_requires_single_owner_member(self):
        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm)
        owner = await gw.verify_logs_group()
        self.assertEqual(owner, OWNER_ID)

        self.client.get_participants.return_value = [
            SimpleNamespace(id=OWNER_ID),
            SimpleNamespace(id=888888),
        ]
        with self.assertRaises(PermissionError):
            await gw.verify_logs_group()

    async def test_three_chat_allowlist_and_unauthorised_rejection(self):
        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=False)
        self.assertTrue(gw.is_authorised_bot_event(SimpleNamespace(chat_id=BOT_ID, sender_id=BOT_ID, out=False)))
        self.assertTrue(gw.is_authorised_bot_event(SimpleNamespace(chat_id=P2_GROUP_ID, sender_id=BOT_ID, out=False)))
        self.assertFalse(gw.is_authorised_bot_event(SimpleNamespace(chat_id=-100999, sender_id=BOT_ID, out=False)))
        self.assertFalse(gw.is_authorised_bot_event(SimpleNamespace(chat_id=P2_GROUP_ID, sender_id=777, out=False)))

        with self.assertRaises(PermissionError):
            await gw.submit_answer(task_id=1, question_key="slug:x", chat_id="me", text="42")  # type: ignore[arg-type]

        with self.assertRaises(PermissionError):
            await gw.submit_answer(task_id=1, question_key="slug:x", chat_id=LOGS_GROUP_ID, text="42")

    async def test_dry_run_and_test_agent_only_restrictions(self):
        self.tm.upsert_question(question_key="slug:q1", chat_id=BOT_ID, question_text="Q1")
        tid = self.tm.enqueue_task("slug:q1", BOT_ID, 10, "Q1")
        self.tm.claim_next_task()

        gw_dry = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=True)
        res_dry = await gw_dry.submit_answer(task_id=tid, question_key="slug:q1", chat_id=BOT_ID, text="42")
        self.assertEqual(res_dry["status"], "dry_run_blocked")
        self.client.send_message.assert_not_awaited()

        gw_test_only = TelegramGateway(
            client=self.client,
            policy=self.policy,
            task_manager=self.tm,
            dry_run=False,
            test_agent_only=True,
        )
        res_graded = await gw_test_only.submit_answer(
            task_id=tid, question_key="slug:q1", chat_id=BOT_ID, text="42", is_test_agent=False
        )
        self.assertEqual(res_graded["status"], "test_agent_only_blocked")
        self.client.send_message.assert_not_awaited()

    async def test_interrupted_submission_preserves_submission_unknown_and_blocks_duplicate(self):
        self.tm.upsert_question(question_key="slug:q2", chat_id=BOT_ID, question_text="Q2")
        tid = self.tm.enqueue_task("slug:q2", BOT_ID, 11, "Q2")
        self.tm.claim_next_task()

        self.client.send_message.side_effect = RuntimeError("network drop")
        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=False)
        res = await gw.submit_answer(task_id=tid, question_key="slug:q2", chat_id=BOT_ID, text="42")
        self.assertEqual(res["status"], "submission_unknown")
        self.assertFalse(self.tm.can_submit("slug:q2"))

        # Subsequent attempt must be blocked without calling send_message again
        self.client.send_message.reset_mock()
        res2 = await gw.submit_answer(task_id=tid, question_key="slug:q2", chat_id=BOT_ID, text="42")
        self.assertEqual(res2["status"], "protected_or_duplicate_blocked")
        self.client.send_message.assert_not_awaited()

    async def test_rate_limit_flood_wait_retry(self):
        self.tm.upsert_question(question_key="slug:q3", chat_id=BOT_ID, question_text="Q3")
        tid = self.tm.enqueue_task("slug:q3", BOT_ID, 12, "Q3")
        self.tm.claim_next_task()

        self.client.send_message.side_effect = [FloodWaitError(1), SimpleNamespace(id=777)]
        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=False)
        with patch("telegram_gateway.asyncio.sleep", new=AsyncMock()) as mock_sleep:
            res = await gw.submit_answer(task_id=tid, question_key="slug:q3", chat_id=BOT_ID, text="42")

        self.assertEqual(res["status"], "submitted")
        self.assertEqual(res["message_id"], 777)
        mock_sleep.assert_awaited_once_with(1)


class TestOwnerCommandRunner(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "agent.db"
        self.tm = TaskManager(self.db_path)
        self.tm.initialize()
        self.runner = OwnerCommandRunner(
            task_manager=self.tm,
            logs_group_id=LOGS_GROUP_ID,
            owner_id=OWNER_ID,
            dry_run=True,
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    async def test_owner_only_auth_and_all_commands(self):
        # Unauthorised sender / chat / forwarded / via_bot rejected
        self.assertIsNone(await self.runner.handle_command(chat_id=LOGS_GROUP_ID, sender_id=888, text="!status"))
        self.assertIsNone(await self.runner.handle_command(chat_id=P2_GROUP_ID, sender_id=OWNER_ID, text="!status"))
        self.assertIsNone(
            await self.runner.handle_command(chat_id=LOGS_GROUP_ID, sender_id=OWNER_ID, text="!status", is_forwarded=True)
        )
        self.assertIsNone(
            await self.runner.handle_command(chat_id=LOGS_GROUP_ID, sender_id=OWNER_ID, text="!status", via_bot_id=BOT_ID)
        )

        for cmd in [
            "!help", "!status", "!health", "!quota", "!stats", "!history",
            "!githubstatus", "!security", "!functional", "!githubtest", "!selftest",
        ]:
            out = await self.runner.handle_command(chat_id=LOGS_GROUP_ID, sender_id=OWNER_ID, text=cmd)
            self.assertIsNotNone(out, f"Expected output for {cmd}")

    async def test_stop_persists_across_restarts_and_resume_requires_owner(self):
        out = await self.runner.handle_command(chat_id=LOGS_GROUP_ID, sender_id=OWNER_ID, text="!stop")
        self.assertIn("paused=True", out)

        tm_restarted = TaskManager(self.db_path)
        self.assertTrue(tm_restarted.is_paused())

        # Non-owner cannot resume
        self.assertIsNone(await self.runner.handle_command(chat_id=LOGS_GROUP_ID, sender_id=12345, text="!resume"))
        self.assertTrue(tm_restarted.is_paused())

        out_resume = await self.runner.handle_command(chat_id=LOGS_GROUP_ID, sender_id=OWNER_ID, text="!resume")
        self.assertIn("paused=False", out_resume)
        self.assertFalse(tm_restarted.is_paused())


if __name__ == "__main__":
    unittest.main(verbosity=2)
