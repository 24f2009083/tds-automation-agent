"""Conversation orchestrator integrating 16-category classification, NO_REPLY gate, and solver routing."""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Optional

from core.task_manager import TaskManager
from kit.protocol_classifier import (
    ActionDecision,
    MessageCategory,
    authorise_action,
    classify_message,
    compute_content_hash,
    normalize_title_slug,
    parse_games_menu,
)
from telegram_gateway import TelegramGateway


SolverFn = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
AIClassifierFn = Callable[[str], Awaitable[dict[str, Any]]]


class ConversationOrchestrator:
    """Coordinates authorised bot events, classification, state, discovery, solver, and gateway."""

    def __init__(
        self,
        *,
        gateway: TelegramGateway,
        task_manager: TaskManager,
        solver: Optional[SolverFn] = None,
        ai_classifier: Optional[AIClassifierFn] = None,
    ) -> None:
        self.gateway = gateway
        self.task_manager = task_manager
        self.solver = solver
        self.ai_classifier = ai_classifier

    async def run_discovery(self, chat_id: int, command: str = "/games") -> dict[str, Any]:
        if self.task_manager.is_paused():
            return {"status": "paused_blocked", "sent": False}
        return await self.gateway.send_discovery_command(chat_id, command)

    async def handle_incoming_event(self, event: Any) -> dict[str, Any]:
        if not self.gateway.is_authorised_bot_event(event):
            return {"status": "ignored_unauthorised", "decision": ActionDecision.NO_REPLY.value}

        chat_id = int(getattr(event, "chat_id", 0))
        message_id = int(getattr(event, "id", getattr(event, "message_id", 0)))
        text = str(getattr(event, "raw_text", getattr(event, "text", "")) or "")
        buttons = getattr(event, "buttons", None)

        existing_decision = self.task_manager.store.get_message_decision(chat_id, message_id)
        if existing_decision is not None:
            return {
                "status": "duplicate_message_ignored",
                "decision": existing_decision["decision"],
                "category": existing_decision["category"],
            }

        parsed = classify_message(text, buttons=buttons)
        content_hash = compute_content_hash(text)

        if parsed.category == MessageCategory.UNKNOWN_MESSAGE:
            cached = self.task_manager.store.get_cached_classification(content_hash)
            if cached is not None:
                try:
                    parsed.category = MessageCategory(cached["category"])
                except ValueError:
                    pass
            elif self.ai_classifier is not None:
                try:
                    ai_res = await self.ai_classifier(text)
                    ai_cat = str(ai_res.get("category", MessageCategory.UNKNOWN_MESSAGE.value))
                    ai_action = str(ai_res.get("recommended_action", ActionDecision.NO_REPLY.value))
                    self.task_manager.store.save_cached_classification(
                        content_hash,
                        category=ai_cat,
                        recommended_action=ai_action,
                        reason=ai_res.get("reason"),
                    )
                    parsed.category = MessageCategory(ai_cat)
                except Exception:
                    pass

        existing_q = (
            self.task_manager.get_question(parsed.question_key)
            if parsed.question_key
            else None
        )
        correlated_q = None
        if parsed.category == MessageCategory.ANSWER_REJECTED and existing_q is None:
            reply_to_msg_id = getattr(event, "reply_to_msg_id", None)
            correlated_q = self.task_manager.store.correlate_feedback(
                chat_id=chat_id,
                reply_to_msg_id=reply_to_msg_id,
                question_key=parsed.question_key,
                category=parsed.category.value,
                raw_text=text,
            )

        decision, explanation = authorise_action(
            parsed,
            existing_question=existing_q,
            correlated_question=correlated_q,
        )

        if decision in {ActionDecision.SOLVE_AND_SUBMIT, ActionDecision.SOLVE_AND_RETRY}:
            if self.task_manager.is_paused():
                self.task_manager.store.save_message_decision(
                    chat_id=chat_id,
                    message_id=message_id,
                    content_hash=content_hash,
                    category=parsed.category.value,
                    decision=decision.value,
                    question_key=parsed.question_key,
                    explanation=explanation,
                )
                await self.gateway.send_log(f"[{parsed.category.value} -> {decision.value}] {explanation}")
                return {
                    "status": "paused_blocked",
                    "category": parsed.category.value,
                    "decision": decision.value,
                }
            if self.solver is None:
                self.task_manager.store.save_message_decision(
                    chat_id=chat_id,
                    message_id=message_id,
                    content_hash=content_hash,
                    category=parsed.category.value,
                    decision=decision.value,
                    question_key=parsed.question_key,
                    explanation=explanation,
                )
                await self.gateway.send_log(f"[{parsed.category.value} -> {decision.value}] {explanation}")
                return {
                    "status": "solver_not_configured",
                    "category": parsed.category.value,
                    "decision": decision.value,
                }

            q_key = parsed.question_key or f"msg:{chat_id}:{message_id}"
            allow_retry = decision == ActionDecision.SOLVE_AND_RETRY
            atomic_res = self.task_manager.record_decision_and_enqueue(
                chat_id=chat_id,
                message_id=message_id,
                content_hash=content_hash,
                category=parsed.category.value,
                decision=decision.value,
                question_key=q_key,
                explanation=explanation,
                canonical_title=parsed.canonical_title,
                slug=parsed.slug,
                question_text=text,
                allow_retry=allow_retry,
            )
            if atomic_res.get("duplicate"):
                return {
                    "status": "duplicate_message_ignored",
                    "decision": atomic_res.get("decision"),
                    "category": parsed.category.value,
                }
            await self.gateway.send_log(f"[{parsed.category.value} -> {decision.value}] {explanation}")
            task_id = atomic_res.get("task_id")
            if task_id is None:
                return {
                    "status": "task_not_enqueued_protected",
                    "category": parsed.category.value,
                    "decision": decision.value,
                }

            claimed = self.task_manager.claim_next_task()
            if claimed is None:
                return {"status": "claim_skipped", "category": parsed.category.value, "decision": decision.value}

            try:
                solver_res = await self.solver({
                    "task_id": claimed["id"],
                    "question_key": q_key,
                    "chat_id": chat_id,
                    "question_text": text,
                })
            except Exception as exc:
                self.task_manager.mark_failed(claimed["id"], q_key, f"solver_error: {type(exc).__name__}")
                return {"status": "solver_failed", "error": type(exc).__name__}

            if not solver_res.get("ok") or not solver_res.get("answer"):
                err = str(solver_res.get("error") or "solver_returned_no_answer")
                self.task_manager.mark_failed(claimed["id"], q_key, err)
                return {"status": "solver_failed", "error": err}

            submit_res = await self.gateway.submit_answer(
                task_id=claimed["id"],
                question_key=q_key,
                chat_id=chat_id,
                text=str(solver_res["answer"]),
                reply_to=message_id,
                is_test_agent=bool(q_key.startswith("test_agent:")),
            )
            return {
                "status": submit_res.get("status", "unknown"),
                "category": parsed.category.value,
                "decision": decision.value,
                "submit_result": submit_res,
            }

        self.task_manager.store.save_message_decision(
            chat_id=chat_id,
            message_id=message_id,
            content_hash=content_hash,
            category=parsed.category.value,
            decision=decision.value,
            question_key=parsed.question_key,
            explanation=explanation,
        )
        await self.gateway.send_log(f"[{parsed.category.value} -> {decision.value}] {explanation}")

        if decision in {ActionDecision.NO_REPLY, ActionDecision.UPDATE_STATE_NO_REPLY}:
            self._apply_state_update(parsed, chat_id)
            return {
                "status": "handled_no_reply",
                "category": parsed.category.value,
                "decision": decision.value,
            }

        if decision == ActionDecision.APPEND_CONTINUATION:
            if parsed.question_key:
                self.task_manager.upsert_question(
                    question_key=parsed.question_key,
                    chat_id=chat_id,
                    question_text=text,
                )
            return {
                "status": "continuation_appended",
                "category": parsed.category.value,
                "decision": decision.value,
            }

        if decision == ActionDecision.DISCOVER_OPEN:
            entries = parse_games_menu(text, buttons=buttons)
            open_targets = []
            for entry in entries:
                if entry.is_attempted or entry.is_completed:
                    q_key = f"slug:{normalize_title_slug(entry.title)}"
                    self.task_manager.upsert_question(
                        question_key=q_key,
                        chat_id=chat_id,
                        canonical_title=entry.title,
                        manual_protected=True,
                        status="ANSWER_RECORDED",
                        recorded_answer=entry.recorded_answer,
                    )
                elif entry.is_not_attempted:
                    open_targets.append(entry.title)
            return {
                "status": "discovery_parsed",
                "category": parsed.category.value,
                "decision": decision.value,
                "open_targets": open_targets,
            }

        return {"status": "no_action", "category": parsed.category.value, "decision": decision.value}

    def _apply_state_update(self, parsed: Any, chat_id: int) -> None:
        if not parsed.question_key:
            return
        if parsed.category == MessageCategory.QUESTION_ALREADY_ANSWERED:
            self.task_manager.upsert_question(
                question_key=parsed.question_key,
                chat_id=chat_id,
                manual_protected=True,
                status="ANSWER_RECORDED",
                recorded_answer=parsed.recorded_answer,
            )
        elif parsed.category in {MessageCategory.ANSWER_RECORDED, MessageCategory.ANSWER_ACCEPTED}:
            self.task_manager.upsert_question(
                question_key=parsed.question_key,
                chat_id=chat_id,
                status="ACCEPTED" if parsed.category == MessageCategory.ANSWER_ACCEPTED else "ANSWER_RECORDED",
            )
        elif parsed.category == MessageCategory.QUESTION_EXPIRED:
            self.task_manager.upsert_question(
                question_key=parsed.question_key,
                chat_id=chat_id,
                status="EXPIRED",
            )
