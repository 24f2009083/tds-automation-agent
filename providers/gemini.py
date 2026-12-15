"""OS-isolated (bwrap) Gemini CLI adapter (Secondary fallback)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

from kit.sandbox_policy import build_bwrap_args
from providers.base import BaseProvider, ProviderError, ProviderResponse


class GeminiBwrapProvider(BaseProvider):
    """Runs Gemini CLI inside Linux `bwrap` with scrubbed credential environment."""

    name = "google"

    def __init__(
        self,
        *,
        cli_bin: str = "gemini",
        quota_probe: Optional[Callable[[], tuple[float, float]]] = None,
        runner: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.cli_bin = cli_bin
        self._quota_probe = quota_probe
        self._runner = runner

    async def check_quota(self) -> tuple[float, float]:
        if self._quota_probe is None:
            raise ProviderError("unavailable", "Gemini quota probe not configured (fail closed)")
        try:
            five_h, weekly = self._quota_probe()
            return float(five_h), float(weekly)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError("unavailable", f"Quota probe failed: {type(exc).__name__}") from exc

    async def solve(
        self,
        prompt: str,
        *,
        model: str,
        reasoning_effort: str,
        timeout_seconds: float,
    ) -> ProviderResponse:
        if not model or not isinstance(model, str) or any(c in model for c in (" ", "\n", "/", "..")):
            raise ProviderError("unavailable", f"Unsupported model identifier: {model!r}")
        with tempfile.TemporaryDirectory(prefix="tds-gemini-") as tmpdir:
            inner_cmd = [
                self.cli_bin,
                "--model",
                model,
                "--reasoning-effort",
                reasoning_effort,
                "--json",
            ]
            bwrap_cmd = build_bwrap_args(task_dir=tmpdir, home_dir=str(Path.home()), cmd=inner_cmd)
            clean_env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp"}

            if self._runner is not None:
                try:
                    proc = await asyncio.to_thread(self._runner, bwrap_cmd, prompt, timeout_seconds)
                except subprocess.TimeoutExpired as exc:
                    raise ProviderError("timeout", f"Gemini timed out after {timeout_seconds:.1f}s") from exc
                except OSError as exc:
                    raise ProviderError("unavailable", f"Gemini bwrap error: {type(exc).__name__}") from exc
                rc = int(getattr(proc, "returncode", 1))
                stdout = str(getattr(proc, "stdout", "") or "").strip()
                stderr = str(getattr(proc, "stderr", "") or "").lower()
            else:
                try:
                    proc = await asyncio.create_subprocess_exec(
                        *bwrap_cmd,
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        env=clean_env,
                    )
                except OSError as exc:
                    raise ProviderError("unavailable", f"Gemini bwrap error: {type(exc).__name__}") from exc

                try:
                    out_b, err_b = await asyncio.wait_for(
                        proc.communicate(input=prompt.encode("utf-8")),
                        timeout=timeout_seconds,
                    )
                except asyncio.CancelledError:
                    await self._terminate_and_reap(proc)
                    raise
                except asyncio.TimeoutError as exc:
                    await self._terminate_and_reap(proc)
                    raise ProviderError("timeout", f"Gemini timed out after {timeout_seconds:.1f}s") from exc

                rc = int(proc.returncode or 0)
                stdout = out_b.decode("utf-8", errors="replace").strip()
                stderr = err_b.decode("utf-8", errors="replace").lower()

        if rc != 0:
            if "auth" in stderr or "unauthorized" in stderr or "login" in stderr:
                raise ProviderError("auth_error", "Gemini authentication failed")
            if "rate" in stderr or "429" in stderr or "quota" in stderr:
                raise ProviderError("rate_limit", "Gemini rate limit or quota exceeded")
            raise ProviderError("unavailable", f"Gemini exited with code {rc}")

        try:
            data = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise ProviderError("malformed_response", "Gemini returned non-JSON output") from exc

        if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
            raise ProviderError("malformed_response", "Gemini JSON missing string 'answer'")

        return ProviderResponse(
            ok=bool(data.get("ok", True)),
            answer=data["answer"].strip(),
            provider=self.name,
            model=model,
            reasoning_effort=reasoning_effort,
        )

    async def _terminate_and_reap(self, proc: asyncio.subprocess.Process, grace_seconds: float = 2.0) -> None:
        if proc.returncode is not None:
            return
        try:
            proc.terminate()
            await asyncio.wait_for(proc.wait(), timeout=grace_seconds)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
        except ProcessLookupError:
            pass
