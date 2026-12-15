"""Hardened offline Docker sandbox executor (--network none, --read-only, --cap-drop ALL)."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from core.instance_lock import AGENT_CONTAINER_LABEL
from kit.sandbox_policy import check_path_safety


@dataclass(frozen=True)
class SandboxConfig:
    image: str = "tds-sandbox:1.0"
    cpus: str = "1.0"
    memory: str = "512m"
    pids_limit: int = 64
    timeout_seconds: int = 60
    max_output_bytes: int = 65536
    uid_gid: str = "10001:10001"
    agent_label: str = AGENT_CONTAINER_LABEL
    docker_bin: str = "docker"


class DockerSandboxExecutor:
    """Executes untrusted code inside an unprivileged, offline, read-only Docker container."""

    def __init__(self, config: Optional[SandboxConfig] = None) -> None:
        self.config = config or SandboxConfig()
        # A workspace may only be deleted after the exact Docker process using it
        # has exited and its container cleanup has completed.
        self._active_workspaces: set[Path] = set()

    def create_task_workspace(self, base_dir: Path | str, task_id: int | str) -> Path:
        root = Path(base_dir).resolve()
        if root.is_symlink():
            raise PermissionError("Workspace base_dir must not be a symlink")
        root.mkdir(parents=True, exist_ok=True)
        ws = root / f"tds-task-{task_id}-{uuid.uuid4().hex[:8]}"
        ws.mkdir(mode=0o700, parents=False, exist_ok=False)
        return ws

    def cleanup_workspace(self, workspace_dir: Path | str) -> None:
        ws = Path(workspace_dir).resolve(strict=False)
        if ws in self._active_workspaces:
            raise RuntimeError(f"Workspace is still active: {ws}")
        if ws.exists() and ws.is_dir() and not ws.is_symlink() and ws.name.startswith("tds-task-"):
            shutil.rmtree(ws, ignore_errors=True)

    def _activate_workspace(self, workspace_dir: Path | str) -> Path:
        ws = Path(workspace_dir).resolve(strict=False)
        if ws in self._active_workspaces:
            raise RuntimeError(f"Workspace is already active: {ws}")
        self._active_workspaces.add(ws)
        return ws

    def _release_workspace(self, workspace_dir: Path | str) -> None:
        self._active_workspaces.discard(Path(workspace_dir).resolve(strict=False))

    def build_run_command(
        self,
        *,
        container_name: str,
        workspace_dir: Path | str,
        command: list[str],
        datasets_dir: Optional[Path | str] = None,
    ) -> list[str]:
        ws = Path(workspace_dir)
        if ws.is_symlink() or not ws.is_dir():
            raise PermissionError(f"Invalid workspace directory: {ws}")

        cmd = [
            self.config.docker_bin,
            "run",
            "--rm",
            "--name",
            container_name,
            "--label",
            self.config.agent_label,
            "--user",
            self.config.uid_gid,
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--network",
            "none",
            "--cpus",
            self.config.cpus,
            "--memory",
            self.config.memory,
            "--pids-limit",
            str(self.config.pids_limit),
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "-v",
            f"{ws.resolve()}:/workspace:rw",
            "-w",
            "/workspace",
        ]

        if datasets_dir is not None:
            ds = Path(datasets_dir)
            if ds.is_symlink() or not ds.is_dir():
                raise PermissionError(f"Invalid datasets directory: {ds}")
            cmd.extend(["-v", f"{ds.resolve()}:/datasets:ro"])

        cmd.append(self.config.image)
        cmd.extend(command)
        return cmd

    def run(
        self,
        *,
        workspace_dir: Path | str,
        command: list[str],
        datasets_dir: Optional[Path | str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> dict[str, Any]:
        container_name = f"tds-sbx-{uuid.uuid4().hex[:12]}"
        timeout = timeout_seconds if timeout_seconds is not None else self.config.timeout_seconds
        docker_cmd = self.build_run_command(
            container_name=container_name,
            workspace_dir=workspace_dir,
            command=command,
            datasets_dir=datasets_dir,
        )

        active_ws = self._activate_workspace(workspace_dir)
        try:
            proc = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": (proc.stdout or "")[: self.config.max_output_bytes],
                "stderr": (proc.stderr or "")[: self.config.max_output_bytes],
                "timed_out": False,
                "container_name": container_name,
            }
        except subprocess.TimeoutExpired:
            self.cleanup_container(container_name)
            return {
                "ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": f"Sandbox execution timed out after {timeout}s",
                "timed_out": True,
                "container_name": container_name,
            }
        except Exception as exc:
            self.cleanup_container(container_name)
            return {
                "ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": str(exc),
                "timed_out": False,
                "container_name": container_name,
            }
        finally:
            self._release_workspace(active_ws)

    def cleanup_container(self, container_name: str) -> None:
        """Remove only the exact named container (never global prune)."""
        try:
            subprocess.run(
                [self.config.docker_bin, "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except Exception:
            pass

    async def cleanup_container_async(self, container_name: str) -> None:
        try:
            rm_proc = await asyncio.create_subprocess_exec(
                self.config.docker_bin, "rm", "-f", container_name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(rm_proc.wait(), timeout=10.0)
        except Exception:
            pass

    async def run_async(
        self,
        *,
        workspace_dir: Path | str,
        command: list[str],
        datasets_dir: Optional[Path | str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> dict[str, Any]:
        container_name = f"tds-sbx-{uuid.uuid4().hex[:12]}"
        timeout = timeout_seconds if timeout_seconds is not None else self.config.timeout_seconds
        docker_cmd = self.build_run_command(
            container_name=container_name,
            workspace_dir=workspace_dir,
            command=command,
            datasets_dir=datasets_dir,
        )
        active_ws = self._activate_workspace(workspace_dir)
        try:
            proc = await asyncio.create_subprocess_exec(
                *docker_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            self._release_workspace(active_ws)
            return {
                "ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": str(exc),
                "timed_out": False,
                "container_name": container_name,
            }
        try:
            try:
                out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
                return {
                    "ok": proc.returncode == 0,
                    "returncode": int(proc.returncode or 0),
                    "stdout": out_b.decode("utf-8", errors="replace")[: self.config.max_output_bytes],
                    "stderr": err_b.decode("utf-8", errors="replace")[: self.config.max_output_bytes],
                    "timed_out": False,
                    "container_name": container_name,
                }
            except asyncio.CancelledError:
                if proc.returncode is None:
                    try:
                        proc.terminate()
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        proc.kill()
                        await proc.wait()
                    except ProcessLookupError:
                        pass
                await self.cleanup_container_async(container_name)
                raise
            except asyncio.TimeoutError:
                if proc.returncode is None:
                    try:
                        proc.terminate()
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        proc.kill()
                        await proc.wait()
                    except ProcessLookupError:
                        pass
                await self.cleanup_container_async(container_name)
                return {
                    "ok": False,
                    "returncode": -1,
                    "stdout": "",
                    "stderr": f"Sandbox execution timed out after {timeout}s",
                    "timed_out": True,
                    "container_name": container_name,
                }
        finally:
            self._release_workspace(active_ws)
