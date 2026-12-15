"""Quota-aware dual-provider router enforcing 90% threshold and 360s shared deadline."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

from kit.router_policy import ProviderSpec, RouterPolicy, remaining_task_deadline
from providers.base import BaseProvider, ProviderError, ProviderResponse


class QuotaAwareRouter:
    """Routes solving through Primary (GPT) -> Secondary (Gemini) with fail-closed quota checks."""

    def __init__(
        self,
        *,
        primary: BaseProvider,
        secondary: BaseProvider,
        policy: Optional[RouterPolicy] = None,
        backoff_seconds: float = 0.5,
    ) -> None:
        self.primary = primary
        self.secondary = secondary
        self.policy = policy or RouterPolicy()
        self.backoff_seconds = backoff_seconds

    async def route_and_solve(
        self,
        prompt: str,
        *,
        task_started_at: Optional[float] = None,
        official_deadline_ts: Optional[float] = None,
    ) -> ProviderResponse:
        started = task_started_at if task_started_at is not None else time.time()
        errors: list[str] = []

        schedule: list[tuple[BaseProvider, ProviderSpec]] = [
            (self.primary, self.policy.providers[0]),
            (self.secondary, self.policy.providers[1]),
        ]

        for provider, spec in schedule:
            try:
                five_h, weekly = await provider.check_quota()
            except ProviderError as exc:
                errors.append(f"{spec.name}: quota_error ({exc.kind})")
                continue

            eligible, reason = self.policy.is_quota_eligible({
                "available": True,
                "five_hour_used_pct": five_h,
                "weekly_used_pct": weekly,
            })
            if not eligible:
                errors.append(f"{spec.name}: {reason}")
                continue

            max_attempts = len(spec.efforts)
            for attempt_idx in range(1, max_attempts + 1):
                remaining = remaining_task_deadline(
                    created_epoch=started,
                    official_deadline_seconds=official_deadline_ts,
                )
                if remaining <= 0:
                    raise ProviderError("timeout", "Shared 360s task deadline exhausted")

                effort = self.policy.effort_for_attempt(spec.name, attempt_idx)
                try:
                    resp = await provider.solve(
                        prompt,
                        model=spec.model,
                        reasoning_effort=effort,
                        timeout_seconds=remaining,
                    )
                    if resp.ok and resp.answer:
                        return resp
                    errors.append(f"{spec.name}[{attempt_idx}]: empty_or_not_ok")
                except ProviderError as exc:
                    errors.append(f"{spec.name}[{attempt_idx}]: {exc.kind}")
                    if exc.kind == "auth_error":
                        break  # do not retry auth failures on same provider
                    if attempt_idx < max_attempts and self.backoff_seconds > 0:
                        await asyncio.sleep(min(self.backoff_seconds * attempt_idx, max(0.0, remaining)))

        raise ProviderError("unavailable", f"All providers failed or over quota: {'; '.join(errors)}")
