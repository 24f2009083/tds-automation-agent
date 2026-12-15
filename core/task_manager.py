"""Persistent SQLite WAL task manager wrapping kit.lifecycle_store.LifecycleStore."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from kit.lifecycle_store import LifecycleStore, _utc_now


NON_SUBMITTABLE_QUESTION_STATES = frozenset({
    "SUBMISSION_UNKNOWN",
    "ANSWER_RECORDED",
    "ACCEPTED",
    "EXPIRED",
    "CLOSED",
})


class ProtectedAnswerError(RuntimeError):
    """Raised when an operation attempts to overwrite a protected or unknown submission."""


class TaskManager:
    """High-level task persistence, crash recovery, and submission-safety wrapper."""

    def __init__(self, db_path: Path | str) -> None:
        self.store = LifecycleStore(db_path)

    def initialize(self) -> dict[str, Any]:
        """Initialize schema, migrate legacy non-question rows, and recover interrupted work."""
        self.store.initialize()
        migrated_ids = self.store.migrate_non_question_pending()
        requeued_tasks, unknown_questions = self.store.recover_interrupted()
        return {
            "migrated_non_question_ids": migrated_ids,
            "requeued_tasks": requeued_tasks,
            "unknown_questions": unknown_questions,
        }

    def is_paused(self) -> bool:
        return self.store.is_paused()

    def set_paused(self, paused: bool) -> None:
        self.store.set_paused(paused)

    def get_question(self, question_key: str) -> Optional[dict[str, Any]]:
        return self.store.get_question(question_key)

    def upsert_question(self, **kwargs: Any) -> dict[str, Any]:
        return self.store.upsert_question(**kwargs)

    def enqueue_task(
        self,
        question_key: str,
        chat_id: int,
        message_id: int,
        question_text: str,
        *,
        allow_retry: bool = False,
    ) -> Optional[int]:
        return self.store.enqueue_task(
            question_key,
            chat_id,
            message_id,
            question_text,
            allow_retry=allow_retry,
        )

    def claim_next_task(self) -> Optional[dict[str, Any]]:
        return self.store.claim_next_task()

    def can_submit(self, question_key: str) -> bool:
        q = self.store.get_question(question_key)
        if not q:
            return False
        if q.get("manual_protected") == 1:
            return False
        if q.get("status") in NON_SUBMITTABLE_QUESTION_STATES:
            return False
        return True

    def mark_submission_unknown(self, task_id: int, question_key: str) -> None:
        """
        Crash-safe guard called BEFORE awaiting Telegram send_message/send_file.
        Prevents blind duplicate submissions if the process crashes mid-send.
        """
        now = _utc_now()
        with self.store.connect() as conn:
            q = conn.execute(
                "SELECT status, manual_protected FROM questions WHERE question_key = ?",
                (question_key,),
            ).fetchone()
            if q is None:
                raise ProtectedAnswerError(f"Unknown question_key: {question_key}")
            if q["manual_protected"] == 1 or q["status"] in NON_SUBMITTABLE_QUESTION_STATES:
                raise ProtectedAnswerError(
                    f"Refusing submission for {question_key}: status={q['status']}, "
                    f"manual_protected={q['manual_protected']}"
                )
            conn.execute(
                "UPDATE tasks SET status = 'submission_unknown', updated_at = ? WHERE id = ?",
                (now, task_id),
            )
            conn.execute(
                "UPDATE questions SET status = 'SUBMISSION_UNKNOWN', updated_at = ? WHERE question_key = ?",
                (now, question_key),
            )

    def mark_submitted(
        self,
        task_id: int,
        question_key: str,
        answer: str,
        *,
        outbound_msg_id: Optional[int] = None,
        chat_id: Optional[int] = None,
    ) -> None:
        """Transition a task from submission_unknown/processing to submitted."""
        now = _utc_now()
        with self.store.connect() as conn:
            conn.execute(
                "UPDATE tasks SET status = 'submitted', answer = ?, verified = 1, updated_at = ? WHERE id = ?",
                (answer, now, task_id),
            )
            conn.execute(
                "UPDATE questions SET status = 'ANSWER_RECORDED', answer = ?, recorded_answer = ?, "
                "active_task_id = NULL, updated_at = ? WHERE question_key = ?",
                (answer, answer, now, question_key),
            )
        if outbound_msg_id is not None and chat_id is not None:
            self.store.record_outbound_message(question_key, chat_id, outbound_msg_id, task_id=task_id)

    def mark_failed(self, task_id: int, question_key: str, error: str) -> None:
        now = _utc_now()
        with self.store.connect() as conn:
            conn.execute(
                "UPDATE tasks SET status = 'failed', error = ?, updated_at = ? WHERE id = ?",
                (error, now, task_id),
            )
            conn.execute(
                "UPDATE questions SET active_task_id = NULL, updated_at = ? "
                "WHERE question_key = ? AND manual_protected = 0 AND status NOT IN ('ANSWER_RECORDED', 'ACCEPTED', 'SUBMISSION_UNKNOWN')",
                (now, question_key),
            )

    def recover_interrupted(self) -> tuple[int, int]:
        return self.store.recover_interrupted()

    def record_decision_and_enqueue(
        self,
        *,
        chat_id: int,
        message_id: int,
        content_hash: str,
        category: str,
        decision: str,
        question_key: str,
        explanation: str,
        canonical_title: Optional[str] = None,
        slug: Optional[str] = None,
        question_text: str = "",
        allow_retry: bool = False,
    ) -> dict[str, Any]:
        """
        Atomically check message_decisions, upsert question, enqueue task (unless protected),
        and persist message_decisions in a single SQLite transaction.
        """
        now = _utc_now()
        with self.store.connect() as conn:
            existing = conn.execute(
                "SELECT decision, category FROM message_decisions WHERE chat_id = ? AND message_id = ?",
                (chat_id, message_id),
            ).fetchone()
            if existing is not None:
                return {"duplicate": True, "task_id": None, "decision": existing["decision"]}

            q_row = conn.execute(
                "SELECT id, status, manual_protected FROM questions WHERE question_key = ?",
                (question_key,),
            ).fetchone()
            if q_row is None:
                conn.execute(
                    """
                    INSERT INTO questions (
                        question_key, chat_id, canonical_title, slug, source_msg_id,
                        question_text, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'DISCOVERED', ?, ?)
                    """,
                    (question_key, chat_id, canonical_title, slug, message_id, question_text, now, now),
                )
                is_protected = False
            else:
                is_protected = (
                    q_row["manual_protected"] == 1
                    or q_row["status"] in NON_SUBMITTABLE_QUESTION_STATES
                    or (q_row["status"] == "ANSWER_RECORDED" and not allow_retry)
                )

            task_id: Optional[int] = None
            if not is_protected:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO tasks (
                        chat_id, message_id, question, question_key, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'pending', ?, ?)
                    """,
                    (chat_id, message_id, question_text, question_key, now, now),
                )
                if cur.rowcount > 0:
                    task_id = cur.lastrowid

            conn.execute(
                """
                INSERT INTO message_decisions (
                    chat_id, message_id, content_hash, category, decision, question_key, explanation, classification_source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'deterministic', ?)
                """,
                (chat_id, message_id, content_hash, category, decision, question_key, explanation, now),
            )
            return {"duplicate": False, "task_id": task_id, "protected": is_protected}
