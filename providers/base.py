"""Base provider interfaces and structured error/response types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class ProviderError(RuntimeError):
    """Structured provider failure (auth_error, rate_limit, timeout, malformed_response, unavailable)."""

    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        super().__init__(f"{kind}: {message}")


@dataclass(frozen=True)
class ProviderResponse:
    ok: bool
    answer: str
    provider: str
    model: str
    reasoning_effort: str
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class BaseProvider(ABC):
    """Abstract interface for isolated subscription-based AI providers."""

    name: str

    @abstractmethod
    async def check_quota(self) -> tuple[float, float]:
        """Return (five_hour_pct, weekly_pct). Must raise ProviderError if unreadable."""

    @abstractmethod
    async def solve(
        self,
        prompt: str,
        *,
        model: str,
        reasoning_effort: str,
        timeout_seconds: float,
    ) -> ProviderResponse:
        """Execute a single isolated solve turn and return a ProviderResponse."""
