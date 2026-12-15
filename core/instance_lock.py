"""Single-instance fcntl lock and startup orphaned-resource cleanup."""

from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional


AGENT_CONTAINER_LABEL = "tds-agent.managed=true"


class InstanceLockError(RuntimeError):
    """Raised when another agent instance already holds the fcntl lock."""


class InstanceLock:
    """Advisory non-blocking exclusive fcntl lock for single-instance enforcement."""

    def __init__(self, lock_path: Path | str) -> None:
        self.lock_path = Path(lock_path)
        self._fd: Optional[int] = None

    @property
    def is_acquired(self) -> bool:
        return self._fd is not None

    def acquire(self) -> None:
        if self._fd is not None:
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise InstanceLockError(f"Another instance holds lock: {self.lock_path}") from exc
        except OSError:
            os.close(fd)
            raise

        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        os.fsync(fd)
        self._fd = fd

    def release(self) -> None:
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> "InstanceLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


def cleanup_orphaned_resources(
    *,
    agent_label: str = AGENT_CONTAINER_LABEL,
    workspace_root: Optional[Path | str] = None,
    docker_bin: str = "docker",
    timeout_seconds: int = 15,
) -> dict[str, Any]:
    """
    Remove only Docker containers explicitly labelled as belonging to this agent
    and stale `tds-task-*` temp directories under `workspace_root`.
    Never runs global Docker prune commands.
    """
    summary: dict[str, Any] = {
        "containers_removed": [],
        "workspaces_removed": [],
        "docker_error": None,
    }

    try:
        ps_proc = subprocess.run(
            [docker_bin, "ps", "-aq", "--filter", f"label={agent_label}"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if ps_proc.returncode != 0:
            summary["docker_error"] = (ps_proc.stderr or ps_proc.stdout or "docker ps failed").strip()
        else:
            container_ids = [line.strip() for line in ps_proc.stdout.splitlines() if line.strip()]
            if container_ids:
                rm_proc = subprocess.run(
                    [docker_bin, "rm", "-f", *container_ids],
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
                if rm_proc.returncode == 0:
                    summary["containers_removed"] = container_ids
                else:
                    summary["docker_error"] = (rm_proc.stderr or rm_proc.stdout or "docker rm failed").strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        summary["docker_error"] = str(exc)

    if workspace_root is not None:
        root = Path(workspace_root)
        if root.exists() and root.is_dir() and not root.is_symlink():
            for entry in root.iterdir():
                if entry.name.startswith("tds-task-") and entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry, ignore_errors=True)
                    summary["workspaces_removed"].append(str(entry))

    return summary
