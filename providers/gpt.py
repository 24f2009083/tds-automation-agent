"""Isolated Dockerized Codex app-server adapter (GPT primary)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import uuid
from typing import Any, Callable, Optional

from core.instance_lock import AGENT_CONTAINER_LABEL
from providers.base import BaseProvider, ProviderError, ProviderResponse


class CodexDockerProvider(BaseProvider):
    """Runs `codex app-server --stdio` inside a read-only --cap-drop ALL Docker container."""

    name = "openai"

    def __init__(
        self,
        *,
        image: str = "tds-codex:1.0",
        docker_bin: str = "docker",
        quota_probe: Optional[Callable[[], tuple[float, float]]] = None,
        runner: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.image = image
        self.docker_bin = docker_bin
        self._quota_probe = quota_probe
        self._runner = runner

    async def check_quota(self) -> tuple[float, float]:
        if self._quota_probe is None:
            raise ProviderError("unavailable", "Codex quota probe not configured (fail closed)")
        try:
            five_h, weekly = self._quota_probe()
            return float(five_h), float(weekly)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError("unavailable", f"Quota probe failed: {type(exc).__name__}") from exc

    def build_container_command(self, *, container_name: str, model: str, reasoning_effort: str) -> list[str]:
        return [
            self.docker_bin,
            "run",
            "--rm",
            "-i",
            "--name",
            container_name,
            "--label",
            AGENT_CONTAINER_LABEL,
            "--user",
            "10001:10001",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--cpus",
            "1.0",
            "--memory",
            "512m",
            "--pids-limit",
            "64",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            self.image,
            "codex",
            "app-server",
            "--stdio",
            "--model",
            model,
            "--reasoning-effort",
            reasoning_effort,
            "--disable",
            "shell_tool",
        ]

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
        container_name = f"tds-codex-{uuid.uuid4().hex[:12]}"
        cmd = self.build_container_command(
            container_name=container_name,
            model=model,
            reasoning_effort=reasoning_effort,
        )
        payload = json.dumps({
            "prompt": prompt,
            "environments": [],
            "dynamicTools": [],
            "sandbox": "read-only",
        })

        if self._runner is not None:
            try:
                proc = await asyncio.to_thread(self._runner, cmd, payload, timeout_seconds)
            except subprocess.TimeoutExpired as exc:
                await self._remove_container(container_name)
                raise ProviderError("timeout", f"Codex timed out after {timeout_seconds:.1f}s") from exc
            except OSError as exc:
                raise ProviderError("unavailable", f"Codex container error: {type(exc).__name__}") from exc
            rc = int(getattr(proc, "returncode", 1))
            stdout = str(getattr(proc, "stdout", "") or "").strip()
            stderr = str(getattr(proc, "stderr", "") or "").lower()
        else:
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except OSError as exc:
                raise ProviderError("unavailable", f"Codex container error: {type(exc).__name__}") from exc

            try:
                out_b, err_b = await asyncio.wait_for(
                    proc.communicate(input=payload.encode("utf-8")),
                    timeout=timeout_seconds,
                )
            except asyncio.CancelledError:
                await self._terminate_and_reap(proc)
                await self._remove_container(container_name)
                raise
            except asyncio.TimeoutError as exc:
                await self._terminate_and_reap(proc)
                await self._remove_container(container_name)
                raise ProviderError("timeout", f"Codex timed out after {timeout_seconds:.1f}s") from exc

            rc = int(proc.returncode or 0)
            stdout = out_b.decode("utf-8", errors="replace").strip()
            stderr = err_b.decode("utf-8", errors="replace").lower()

        if rc != 0:
            if "auth" in stderr or "unauthorized" in stderr or "login" in stderr:
                raise ProviderError("auth_error", "Codex authentication failed")
            if "rate" in stderr or "429" in stderr or "quota" in stderr:
                raise ProviderError("rate_limit", "Codex rate limit or quota exceeded")
            raise ProviderError("unavailable", f"Codex exited with code {rc}")

        try:
            data = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise ProviderError("malformed_response", "Codex returned non-JSON output") from exc

        if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
            raise ProviderError("malformed_response", "Codex JSON missing string 'answer'")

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

    async def _remove_container(self, container_name: str) -> None:
        try:
            rm_proc = await asyncio.create_subprocess_exec(
                self.docker_bin, "rm", "-f", container_name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(rm_proc.wait(), timeout=10.0)
        except Exception:
            pass
