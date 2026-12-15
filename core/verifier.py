"""Independent answer verifier (structure, format, secret/PII, fail-closed uncertainty)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Optional

from kit.telegram_policy import contains_secret, scan_text_for_violations


class VerificationStatus(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class VerificationResult:
    status: VerificationStatus
    reason: str

    @property
    def accepted_for_submission(self) -> bool:
        return self.status == VerificationStatus.ACCEPTED


class AnswerVerifier:
    """Validates proposed answers before they can reach ConversationOrchestrator/TelegramGateway."""

    def __init__(self, *, registered_secrets: Iterable[str] = ()) -> None:
        self.registered_secrets = tuple(registered_secrets)

    def verify(
        self,
        answer: Optional[str],
        *,
        expected_format: Optional[str] = None,
    ) -> VerificationResult:
        if not isinstance(answer, str) or not answer.strip():
            return VerificationResult(VerificationStatus.REJECTED, "Empty or non-string answer")

        cleaned = answer.strip()
        violations = scan_text_for_violations(cleaned, self.registered_secrets)
        if violations or contains_secret(cleaned, self.registered_secrets):
            return VerificationResult(
                VerificationStatus.REJECTED,
                f"Secret/PII violation detected: {violations or ['registered_secret']}",
            )

        lowered = cleaned.lower()
        if any(marker in lowered for marker in ("i am not sure", "uncertain", "cannot determine", "todo")):
            return VerificationResult(
                VerificationStatus.UNCERTAIN,
                "Answer contains uncertainty markers; failing closed",
            )

        if expected_format == "integer":
            if not re.fullmatch(r"-?\d+", cleaned):
                return VerificationResult(
                    VerificationStatus.REJECTED,
                    f"Expected bare integer, got {cleaned!r}",
                )

        return VerificationResult(VerificationStatus.ACCEPTED, "Verified")
