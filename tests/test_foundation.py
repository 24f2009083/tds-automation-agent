"""Unit tests for Component 1: InstanceLock, orphaned-resource cleanup, and TaskManager."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from core.instance_lock import (
    AGENT_CONTAINER_LABEL,
    InstanceLock,
    InstanceLockError,
    cleanup_orphaned_resources,
)
from core.task_manager import ProtectedAnswerError, TaskManager


class TestInstanceLockAndCleanup(unittest.TestCase):
    def test_single_instance_lock_blocks_concurrent_acquire_and_releases(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lock_path = Path(tmpdir) / "agent.lock"
            lock1 = InstanceLock(lock_path)
            lock2 = InstanceLock(lock_path)

            lock1.acquire()
            self.assertTrue(lock1.is_acquired)
            self.assertEqual(lock_path.read_text(encoding="ascii").strip(), str(os.getpid()))

            with self.assertRaises(InstanceLockError):
                lock2.acquire()

            lock1.release()
            self.assertFalse(lock1.is_acquired)

            lock2.acquire()
            self.assertTrue(lock2.is_acquired)
            lock2.release()

    def test_cleanup_orphaned_resources_targets_only_agent_label_and_task_dirs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            stale_dir = root / "tds-task-1234"
            stale_dir.mkdir()
            (stale_dir / "temp.txt").write_text("x", encoding="utf-8")

            keep_dir = root / "other-dir"
            keep_dir.mkdir()

            ps_res = MagicMock(returncode=0, stdout="cid_1\ncid_2\n", stderr="")
            rm_res = MagicMock(returncode=0, stdout="cid_1\ncid_2\n", stderr="")

            with patch("core.instance_lock.subprocess.run", side_effect=[ps_res, rm_res]) as mock_run:
                summary = cleanup_orphaned_resources(workspace_root=root)

            self.assertEqual(summary["containers_removed"], ["cid_1", "cid_2"])
            self.assertIsNone(summary["docker_error"])
            self.assertFalse(stale_dir.exists())
            self.assertTrue(keep_dir.exists())

            first_cmd = mock_run.call_args_list[0].args[0]
            second_cmd = mock_run.call_args_list[1].args[0]
            self.assertIn(f"label={AGENT_CONTAINER_LABEL}", first_cmd)
            self.assertNotIn("prune", first_cmd)
            self.assertEqual(second_cmd, ["docker", "rm", "-f", "cid_1", "cid_2"])


class TestTaskManager(unittest.TestCase):
    def test_pause_state_persists_across_restarts_and_blocks_claim(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "agent.db"
            tm1 = TaskManager(db_path)
            tm1.initialize()

            tm1.upsert_question(question_key="slug:q1", chat_id=100, question_text="Solve Q1")
            task_id = tm1.enqueue_task("slug:q1", 100, 1, "Solve Q1")
            self.assertIsNotNone(task_id)

            tm1.set_paused(True)
            self.assertTrue(tm1.is_paused())

            # Simulate process restart with a fresh TaskManager instance
            tm2 = TaskManager(db_path)
            self.assertTrue(tm2.is_paused())
            self.assertIsNone(tm2.claim_next_task())

            tm2.set_paused(False)
            claimed = tm2.claim_next_task()
            self.assertIsNotNone(claimed)
            self.assertEqual(claimed["id"], task_id)

    def test_submission_unknown_guard_and_manual_protection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "agent.db"
            tm = TaskManager(db_path)
            tm.initialize()

            tm.upsert_question(question_key="slug:q2", chat_id=100, question_text="Solve Q2")
            task_id = tm.enqueue_task("slug:q2", 100, 2, "Solve Q2")
            claimed = tm.claim_next_task()
            self.assertEqual(claimed["id"], task_id)
            self.assertTrue(tm.can_submit("slug:q2"))

            tm.mark_submission_unknown(task_id, "slug:q2")
            self.assertFalse(tm.can_submit("slug:q2"))

            with self.assertRaises(ProtectedAnswerError):
                tm.mark_submission_unknown(task_id, "slug:q2")

            tm.mark_submitted(task_id, "slug:q2", "42", outbound_msg_id=99, chat_id=100)
            self.assertFalse(tm.can_submit("slug:q2"))
            self.assertIsNone(tm.enqueue_task("slug:q2", 100, 3, "Solve Q2"))

    def test_crash_recovery_requeues_processing_and_protects_submission_pending(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "agent.db"
            tm = TaskManager(db_path)
            tm.initialize()

            tm.upsert_question(question_key="slug:q3", chat_id=100, question_text="Solve Q3")
            task_id = tm.enqueue_task("slug:q3", 100, 4, "Solve Q3")
            tm.claim_next_task()

            with tm.store.connect() as conn:
                conn.execute(
                    "UPDATE questions SET status = 'SUBMISSION_UNKNOWN' WHERE question_key = 'slug:q3'"
                )

            tm_restarted = TaskManager(db_path)
            stats = tm_restarted.initialize()
            self.assertEqual(stats["requeued_tasks"], 1)
            self.assertFalse(tm_restarted.can_submit("slug:q3"))
            self.assertEqual(tm_restarted.get_question("slug:q3")["status"], "SUBMISSION_UNKNOWN")


if __name__ == "__main__":
    unittest.main(verbosity=2)
