"""Unit tests for Component 3: ConversationOrchestrator."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from core.conversation import ConversationOrchestrator
from core.task_manager import TaskManager
from kit.telegram_policy import TelegramChatPolicy
from telegram_gateway import TelegramGateway


BOT_ID = 111111
P2_GROUP_ID = -100222222
LOGS_GROUP_ID = -100333333
OWNER_ID = 999999


class TestConversationOrchestrator(unittest.IsolatedAsyncioTestCase):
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
        self.client.send_message.return_value = SimpleNamespace(id=900)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    async def test_unauthorised_and_forwarded_events_ignored(self):
        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=True)
        solver = AsyncMock()
        orch = ConversationOrchestrator(gateway=gw, task_manager=self.tm, solver=solver)

        res1 = await orch.handle_incoming_event(
            SimpleNamespace(chat_id=-100999, id=1, sender_id=BOT_ID, out=False, raw_text="Question: 1+1?")
        )
        self.assertEqual(res1["status"], "ignored_unauthorised")

        res2 = await orch.handle_incoming_event(
            SimpleNamespace(chat_id=BOT_ID, id=2, sender_id=BOT_ID, out=False, fwd_from=object(), raw_text="Question: 1+1?")
        )
        self.assertEqual(res2["status"], "ignored_unauthorised")
        solver.assert_not_awaited()

    async def test_informational_message_no_reply_and_duplicate_ignored(self):
        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=False)
        solver = AsyncMock()
        orch = ConversationOrchestrator(gateway=gw, task_manager=self.tm, solver=solver)

        ev = SimpleNamespace(
            chat_id=P2_GROUP_ID,
            id=10,
            sender_id=BOT_ID,
            out=False,
            raw_text="Announcement: Maintenance window tonight at 23:00 UTC.",
        )
        res = await orch.handle_incoming_event(ev)
        self.assertEqual(res["status"], "handled_no_reply")
        self.assertEqual(res["decision"], "NO_REPLY")
        solver.assert_not_awaited()

        # Duplicate message_id ignored without re-logging
        res_dup = await orch.handle_incoming_event(ev)
        self.assertEqual(res_dup["status"], "duplicate_message_ignored")

    async def test_new_question_solved_and_routed_through_gateway_dry_run(self):
        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=True)
        solver = AsyncMock(return_value={"ok": True, "answer": "42"})
        orch = ConversationOrchestrator(gateway=gw, task_manager=self.tm, solver=solver)

        ev = SimpleNamespace(
            chat_id=BOT_ID,
            id=20,
            sender_id=BOT_ID,
            out=False,
            raw_text="Question: Compute 6 * 7.\nReply with `/submit`.",
        )
        res = await orch.handle_incoming_event(ev)
        self.assertEqual(res["status"], "dry_run_blocked")
        solver.assert_awaited_once()

    async def test_paused_state_blocks_solving_and_discovery(self):
        self.tm.set_paused(True)
        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=False)
        solver = AsyncMock()
        orch = ConversationOrchestrator(gateway=gw, task_manager=self.tm, solver=solver)

        disc = await orch.run_discovery(BOT_ID)
        self.assertEqual(disc["status"], "paused_blocked")

        ev = SimpleNamespace(
            chat_id=BOT_ID,
            id=30,
            sender_id=BOT_ID,
            out=False,
            raw_text="Question: Compute 2 + 2.",
        )
        res = await orch.handle_incoming_event(ev)
        self.assertEqual(res["status"], "paused_blocked")
        solver.assert_not_awaited()

    async def test_games_menu_protects_attempted_and_identifies_open(self):
        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=True)
        orch = ConversationOrchestrator(gateway=gw, task_manager=self.tm)

        ev = SimpleNamespace(
            chat_id=BOT_ID,
            id=40,
            sender_id=BOT_ID,
            out=False,
            raw_text=(
                "TDS Sample Term Project 2\n\n"
                "Total marks earned: 1\n\n"
                "Alpha Task · 1 mark\n"
                "Attempted · Your current guess is 420\n\n"
                "Beta Task · 2 marks\n"
                "Not attempted · Open to view instructions.\n"
            ),
            buttons=[[SimpleNamespace(text="Open Beta Task")]],
        )
        res = await orch.handle_incoming_event(ev)
        self.assertEqual(res["status"], "discovery_parsed")
        self.assertIn("Beta Task", res["open_targets"])
        q_alpha = self.tm.get_question("slug:alpha-task")
        self.assertIsNotNone(q_alpha)
        self.assertEqual(q_alpha["manual_protected"], 1)

    async def test_solver_exception_marks_failed_and_no_submission(self):
        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=False)
        solver = AsyncMock(side_effect=RuntimeError("solver crash"))
        orch = ConversationOrchestrator(gateway=gw, task_manager=self.tm, solver=solver)

        ev = SimpleNamespace(
            chat_id=BOT_ID,
            id=50,
            sender_id=BOT_ID,
            out=False,
            raw_text="Question: Compute 10 + 5.\nReply with `/submit`.",
        )
        res = await orch.handle_incoming_event(ev)
        self.assertEqual(res["status"], "solver_failed")
        self.assertEqual(res["error"], "RuntimeError")
        self.client.send_message.assert_awaited_once()  # only the private log, never a task submission

    async def test_solver_ok_false_and_empty_answer_do_not_submit(self):
        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=False)

        for idx, payload in enumerate([{"ok": False, "answer": "42"}, {"ok": True, "answer": ""}], start=60):
            solver = AsyncMock(return_value=payload)
            orch = ConversationOrchestrator(gateway=gw, task_manager=self.tm, solver=solver)
            ev = SimpleNamespace(
                chat_id=BOT_ID,
                id=idx,
                sender_id=BOT_ID,
                out=False,
                raw_text=f"Question: Compute {idx} + 1.\nReply with `/submit`.",
            )
            res = await orch.handle_incoming_event(ev)
            self.assertEqual(res["status"], "solver_failed")

        # Only the 2 private log messages were sent, never task submissions
        for call in self.client.send_message.call_args_list:
            self.assertEqual(call.args[0], LOGS_GROUP_ID)

    async def test_submission_unknown_and_already_submitted_cannot_resubmit(self):
        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=False)
        solver = AsyncMock(return_value={"ok": True, "answer": "42"})
        orch = ConversationOrchestrator(gateway=gw, task_manager=self.tm, solver=solver)

        from kit.protocol_classifier import classify_message

        ev_unknown = SimpleNamespace(
            chat_id=BOT_ID,
            id=70,
            sender_id=BOT_ID,
            out=False,
            raw_text="Question: Protected Q\nReply with /submit protected-q <answer>",
        )
        q_key_unknown = classify_message(ev_unknown.raw_text).question_key or "msg:111111:70"
        self.tm.upsert_question(question_key=q_key_unknown, chat_id=BOT_ID, status="SUBMISSION_UNKNOWN")
        res1 = await orch.handle_incoming_event(ev_unknown)
        self.assertEqual(res1["status"], "handled_no_reply")
        solver.assert_not_awaited()

        ev_sub = SimpleNamespace(
            chat_id=BOT_ID,
            id=71,
            sender_id=BOT_ID,
            out=False,
            raw_text="Question: Submitted Q\nReply with /submit submitted-q <answer>",
        )
        q_key_sub = classify_message(ev_sub.raw_text).question_key or "msg:111111:71"
        self.tm.upsert_question(question_key=q_key_sub, chat_id=BOT_ID, status="ANSWER_RECORDED")
        res2 = await orch.handle_incoming_event(ev_sub)
        self.assertEqual(res2["status"], "handled_no_reply")
        solver.assert_not_awaited()

    async def test_answer_rejected_correlated_and_ambiguous_feedback_no_reply(self):
        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=True)
        solver = AsyncMock(return_value={"ok": True, "answer": "99"})
        orch = ConversationOrchestrator(gateway=gw, task_manager=self.tm, solver=solver)

        self.tm.upsert_question(question_key="slug:corr-q", chat_id=BOT_ID, status="UNANSWERED")
        self.tm.store.record_outbound_message("slug:corr-q", BOT_ID, 500)

        ev_rej = SimpleNamespace(
            chat_id=BOT_ID,
            id=80,
            sender_id=BOT_ID,
            out=False,
            reply_to_msg_id=500,
            raw_text="Incorrect answer. Please try again.",
        )
        res_rej = await orch.handle_incoming_event(ev_rej)
        self.assertEqual(res_rej["decision"], "SOLVE_AND_RETRY")
        solver.assert_awaited_once()

        solver.reset_mock()
        ev_ambig = SimpleNamespace(
            chat_id=BOT_ID,
            id=81,
            sender_id=BOT_ID,
            out=False,
            reply_to_msg_id=99999,
            raw_text="Incorrect answer. Please try again.",
        )
        res_ambig = await orch.handle_incoming_event(ev_ambig)
        self.assertEqual(res_ambig["decision"], "NO_REPLY")
        solver.assert_not_awaited()

    async def test_question_continuation_and_duplicate_across_restart(self):
        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=True)
        orch1 = ConversationOrchestrator(gateway=gw, task_manager=self.tm)

        self.tm.upsert_question(question_key="slug:cont-q", chat_id=BOT_ID, question_text="Part 1")
        ev_cont = SimpleNamespace(
            chat_id=BOT_ID,
            id=90,
            sender_id=BOT_ID,
            out=False,
            raw_text="Part 2 of Slug: cont-q\nAdditional constraint: integer only.",
        )
        res_cont = await orch1.handle_incoming_event(ev_cont)
        self.assertIn(res_cont["status"], {"continuation_appended", "handled_no_reply"})

        # Simulate restart with new TaskManager & ConversationOrchestrator on same SQLite DB
        tm2 = TaskManager(self.db_path)
        orch2 = ConversationOrchestrator(gateway=gw, task_manager=tm2)
        res_dup = await orch2.handle_incoming_event(ev_cont)
        self.assertEqual(res_dup["status"], "duplicate_message_ignored")

    async def test_atomic_transaction_rollback_and_recovery_across_restart(self):
        from unittest.mock import patch

        gw = TelegramGateway(client=self.client, policy=self.policy, task_manager=self.tm, dry_run=True)
        solver = AsyncMock(return_value={"ok": True, "answer": "42"})
        orch1 = ConversationOrchestrator(gateway=gw, task_manager=self.tm, solver=solver)

        ev = SimpleNamespace(
            chat_id=BOT_ID,
            id=95,
            sender_id=BOT_ID,
            out=False,
            raw_text="Question: Atomic Q\nReply with /submit atomic-q <answer>",
        )

        # Simulate crash inside atomic transaction: neither decision nor task should be committed
        with patch.object(self.tm, "record_decision_and_enqueue", side_effect=RuntimeError("db crash")):
            with self.assertRaises(RuntimeError):
                await orch1.handle_incoming_event(ev)

        self.assertIsNone(self.tm.store.get_message_decision(BOT_ID, 95))

        # Construct a new TaskManager & ConversationOrchestrator on the same SQLite DB
        tm2 = TaskManager(self.db_path)
        orch2 = ConversationOrchestrator(gateway=gw, task_manager=tm2, solver=solver)
        res = await orch2.handle_incoming_event(ev)
        self.assertEqual(res["status"], "dry_run_blocked")
        solver.assert_awaited_once()
        self.assertIsNotNone(tm2.store.get_message_decision(BOT_ID, 95))


if __name__ == "__main__":
    unittest.main(verbosity=2)
