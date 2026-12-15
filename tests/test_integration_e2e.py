"""Tier 2 end-to-end integration tests for agent.py (mocked Telegram & providers)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from agent import AgentConfig, AgentRuntime, load_config_from_env, process_task
from providers.gemini import GeminiBwrapProvider
from providers.gpt import CodexDockerProvider


BOT_ID = 111111
P2_GROUP_ID = -100222222
LOGS_GROUP_ID = -100333333
OWNER_ID = 999999


class TestAgentEndToEnd(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.config = AgentConfig(
            telegram_api_id=12345,
            telegram_api_hash="dummy_hash_for_test_only",
            telegram_session_path=self.root / "telegram.session",
            bot_id=BOT_ID,
            p2_group_id=P2_GROUP_ID,
            logs_group_id=LOGS_GROUP_ID,
            db_path=self.root / "agent.db",
            workspace_root=self.root / "workspaces",
            lock_path=self.root / "agent.lock",
            dry_run=True,
        )
        self.client = AsyncMock()
        self.client.get_me.return_value = SimpleNamespace(id=OWNER_ID)
        self.client.get_participants.return_value = [SimpleNamespace(id=OWNER_ID)]
        self.client.send_message.return_value = SimpleNamespace(id=701)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_missing_env_fails_closed(self):
        with self.assertRaises(ValueError):
            load_config_from_env({})

    async def test_startup_failure_releases_lock_cleanly(self):
        self.client.get_participants.return_value = [SimpleNamespace(id=OWNER_ID), SimpleNamespace(id=888)]
        rt = AgentRuntime(self.config, client=self.client)
        with self.assertRaises(PermissionError):
            await rt.start()
        self.assertFalse(rt.lock.is_acquired)

    async def test_full_e2e_dry_run_owner_commands_health_and_shutdown(self):
        primary = CodexDockerProvider(
            quota_probe=lambda: (10.0, 10.0),
            runner=lambda *a: SimpleNamespace(returncode=0, stdout='{"ok": true, "answer": "42"}', stderr=""),
        )
        secondary = GeminiBwrapProvider(quota_probe=lambda: (10.0, 10.0))
        rt = AgentRuntime(
            self.config,
            client=self.client,
            primary_provider=primary,
            secondary_provider=secondary,
        )
        await rt.start()

        health = rt.get_health()
        self.assertTrue(health["running"])
        self.assertTrue(health["dry_run"])
        self.assertTrue(health["db_available"])
        self.assertNotIn("dummy_hash_for_test_only", str(health))

        # Unauthorised chat ignored
        res_unauth = await process_task(
            rt, SimpleNamespace(chat_id=-100999, id=1, sender_id=BOT_ID, out=False, raw_text="Question: 1+1?")
        )
        self.assertEqual(res_unauth["status"], "ignored_unauthorised")

        # Valid question solved & blocked by dry_run
        ev_q = SimpleNamespace(
            chat_id=BOT_ID,
            id=2,
            sender_id=BOT_ID,
            out=False,
            raw_text="Question: Compute 6 * 7.\nReply with `/submit`.",
        )
        res_q = await process_task(rt, ev_q)
        self.assertEqual(res_q["status"], "dry_run_blocked")

        # Duplicate message ignored
        res_dup = await process_task(rt, ev_q)
        self.assertEqual(res_dup["status"], "duplicate_message_ignored")

        # Owner !stop persists pause
        res_stop = await process_task(
            rt, SimpleNamespace(chat_id=LOGS_GROUP_ID, id=3, sender_id=OWNER_ID, out=True, raw_text="!stop")
        )
        self.assertEqual(res_stop["status"], "owner_command_handled")
        self.assertTrue(rt.task_manager.is_paused())

        await rt.shutdown()
        self.assertFalse(rt.lock.is_acquired)

    async def test_graceful_shutdown_cancels_active_task_and_is_idempotent(self):
        import asyncio

        started = asyncio.Event()
        cancelled = {"flag": False}

        async def _slow_solve(_payload):
            started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled["flag"] = True
                raise
            return {"ok": True, "answer": "1"}

        rt = AgentRuntime(self.config, client=self.client, shutdown_grace_seconds=0.05)
        await rt.start()
        rt.orchestrator.solver = _slow_solve  # type: ignore[assignment]

        ev = SimpleNamespace(
            chat_id=BOT_ID, id=50, sender_id=BOT_ID, out=False,
            raw_text="Question: Slow task\nReply with `/submit`.",
        )
        task = asyncio.create_task(process_task(rt, ev))
        await started.wait()

        # Repeated shutdown must be safe and cancel the active task after grace period
        await rt.shutdown()
        await rt.shutdown()
        self.assertTrue(cancelled["flag"])
        self.assertFalse(rt.lock.is_acquired)

        # New tasks rejected after shutdown
        res_after = await process_task(rt, ev)
        self.assertEqual(res_after["status"], "not_running")
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_concurrent_shutdown_and_subprocess_terminate_kill_reap(self):
        import asyncio
        import sys

        rt = AgentRuntime(self.config, client=self.client, shutdown_grace_seconds=0.05)
        await rt.start()

        # Two concurrent shutdown calls must not race
        await asyncio.gather(rt.shutdown(), rt.shutdown())
        self.assertFalse(rt.lock.is_acquired)

        # Controlled subprocess ignoring SIGTERM must be killed and reaped
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(10)",
        )
        p = CodexDockerProvider(quota_probe=lambda: (10.0, 10.0))
        await p._terminate_and_reap(proc, grace_seconds=0.05)
        self.assertIsNotNone(proc.returncode)


if __name__ == "__main__":
    unittest.main(verbosity=2)
