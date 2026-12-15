"""Unauthenticated public-only GitHub API & raw file client."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from github_gateway.models import PublicEvidence, PublicRepoMetadata
from kit.sandbox_policy import resolve_and_validate_url
from sandbox.downloads.downloader import DownloadSecurityError, SecureDownloader


ALLOWED_GITHUB_HOSTS = frozenset({
    "api.github.com",
    "github.com",
    "raw.githubusercontent.com",
})
SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
DEFAULT_MAX_API_BYTES = 2 * 1024 * 1024  # 2 MiB


class GitHubGatewayError(PermissionError):
    """Raised when a GitHub request violates public-only, host, or response policy."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PublicGitHubGateway:
    """Fetches public GitHub metadata, branches, trees, and raw files without authentication."""

    def __init__(
        self,
        *,
        downloader: Optional[SecureDownloader] = None,
        http_get: Optional[Callable[[str], Any]] = None,
        max_api_bytes: int = DEFAULT_MAX_API_BYTES,
    ) -> None:
        self._http_get = http_get
        self.max_api_bytes = max_api_bytes
        if downloader is not None:
            self.downloader = downloader
        else:
            dl = SecureDownloader(http_get=http_get)
            dl.validate_url = self.validate_github_url  # type: ignore[method-assign]
            self.downloader = dl

    def validate_github_url(self, url: str) -> tuple[str, list[str]]:
        parsed = urlparse(url)
        if parsed.scheme.lower() != "https":
            raise GitHubGatewayError(f"Only HTTPS GitHub URLs are permitted: {parsed.scheme!r}")
        if parsed.username is not None or parsed.password is not None:
            raise GitHubGatewayError("Userinfo in GitHub URL is not permitted")
        if parsed.port not in (None, 443):
            raise GitHubGatewayError(f"Unexpected port in GitHub URL: {parsed.port}")
        host = (parsed.hostname or "").lower()
        if host not in ALLOWED_GITHUB_HOSTS:
            raise GitHubGatewayError(f"Host outside GitHub allowlist: {host!r}")
        return resolve_and_validate_url(url)

    def _validate_segment(self, value: str, label: str) -> str:
        if not value or not SAFE_SEGMENT_RE.match(value) or ".." in value:
            raise GitHubGatewayError(f"Invalid {label}: {value!r}")
        return value

    def _api_get_json(self, url: str) -> dict[str, Any]:
        self.validate_github_url(url)
        if self._http_get is not None:
            resp = self._http_get(url)
        else:
            import urllib3
            import certifi

            _, ips = self.validate_github_url(url)
            parsed = urlparse(url)
            pool = urllib3.HTTPSConnectionPool(
                host=ips[0],
                port=parsed.port or 443,
                server_hostname=parsed.hostname,
                assert_hostname=parsed.hostname,
                cert_reqs="CERT_REQUIRED",
                ca_certs=certifi.where(),
                timeout=15.0,
                retries=False,
            )
            path_q = parsed.path or "/"
            if parsed.query:
                path_q = f"{path_q}?{parsed.query}"
            resp = pool.request(
                "GET",
                path_q,
                headers={"Host": parsed.netloc, "Accept": "application/vnd.github+json", "User-Agent": "tds-p2-public-agent"},
                preload_content=False,
                redirect=False,
            )

        status = int(getattr(resp, "status_code", getattr(resp, "status", 200)))
        if status in {301, 302, 303, 307, 308}:
            raise GitHubGatewayError(f"Unexpected redirect ({status}) from GitHub API")
        if status >= 400:
            raise GitHubGatewayError(f"GitHub API error HTTP {status}")

        chunks = []
        total = 0
        iterator = resp.iter_content(65536) if hasattr(resp, "iter_content") else resp.stream(65536)
        for chunk in iterator:
            if not chunk:
                continue
            total += len(chunk)
            if total > self.max_api_bytes:
                raise GitHubGatewayError(f"GitHub API response exceeds {self.max_api_bytes} bytes")
            chunks.append(chunk)

        try:
            data = json.loads(b"".join(chunks).decode("utf-8"))
        except Exception as exc:
            raise GitHubGatewayError("Malformed JSON from GitHub API") from exc

        if not isinstance(data, dict):
            raise GitHubGatewayError("Expected JSON object from GitHub API")
        return data

    def get_repo_metadata(self, owner: str, repo: str) -> PublicRepoMetadata:
        o = self._validate_segment(owner, "owner")
        r = self._validate_segment(repo, "repo")
        url = f"https://api.github.com/repos/{o}/{r}"
        data = self._api_get_json(url)
        if data.get("private") is True:
            raise GitHubGatewayError("Private repositories are permanently blocked")
        default_branch = str(data.get("default_branch") or "")
        if not default_branch:
            raise GitHubGatewayError("Repository metadata missing default_branch")
        return PublicRepoMetadata(
            owner=o,
            name=r,
            repo_url=f"https://github.com/{o}/{r}",
            default_branch=default_branch,
            private=False,
            retrieved_at=_utc_now(),
        )

    def get_branch_commit(self, owner: str, repo: str, branch: str) -> str:
        o = self._validate_segment(owner, "owner")
        r = self._validate_segment(repo, "repo")
        b = self._validate_segment(branch, "branch")
        url = f"https://api.github.com/repos/{o}/{r}/branches/{b}"
        data = self._api_get_json(url)
        sha = str((data.get("commit") or {}).get("sha") or "")
        if not sha:
            raise GitHubGatewayError("Branch response missing commit sha")
        return sha

    def get_tree(self, owner: str, repo: str, sha: str) -> list[dict[str, Any]]:
        o = self._validate_segment(owner, "owner")
        r = self._validate_segment(repo, "repo")
        s = self._validate_segment(sha, "sha")
        url = f"https://api.github.com/repos/{o}/{r}/git/trees/{s}?recursive=1"
        data = self._api_get_json(url)
        tree = data.get("tree")
        if not isinstance(tree, list):
            raise GitHubGatewayError("Tree response missing 'tree' list")
        return tree

    def download_raw_file(
        self,
        *,
        owner: str,
        repo: str,
        ref: str,
        file_path: str,
        workspace_dir: Path | str,
        default_branch: str = "main",
    ) -> PublicEvidence:
        o = self._validate_segment(owner, "owner")
        r = self._validate_segment(repo, "repo")
        ref_clean = self._validate_segment(ref, "ref")
        if not file_path or file_path.startswith("/") or "\\" in file_path or ".." in file_path:
            raise GitHubGatewayError(f"Unsafe file_path: {file_path!r}")

        raw_url = f"https://raw.githubusercontent.com/{o}/{r}/{ref_clean}/{file_path}"
        self.validate_github_url(raw_url)
        dl_res = self.downloader.download(raw_url, workspace_dir, filename=Path(file_path).name)
        return PublicEvidence(
            owner=o,
            name=r,
            repo_url=f"https://github.com/{o}/{r}",
            default_branch=default_branch,
            commit_sha=ref_clean,
            file_path=file_path,
            local_path=dl_res["path"],
            source_url=raw_url,
            retrieved_at=_utc_now(),
        )
