"""Structured provenance models for public GitHub evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class PublicRepoMetadata:
    owner: str
    name: str
    repo_url: str
    default_branch: str
    private: bool
    retrieved_at: str


@dataclass(frozen=True)
class PublicEvidence:
    owner: str
    name: str
    repo_url: str
    default_branch: str
    commit_sha: str
    file_path: str
    local_path: Optional[str]
    source_url: str
    retrieved_at: str
