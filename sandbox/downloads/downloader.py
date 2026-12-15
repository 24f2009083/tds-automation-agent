"""SSRF-safe, streaming, size-bounded downloader for task workspaces."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Optional
from urllib.parse import urljoin, urlparse

from kit.sandbox_policy import check_path_safety, resolve_and_validate_url


DEFAULT_MAX_BYTES = 25 * 1024 * 1024  # 25 MiB
DEFAULT_MAX_REDIRECTS = 5
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

MAGIC_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    "application/pdf": (b"%PDF-",),
    ".pdf": (b"%PDF-",),
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    "image/jpeg": (b"\xff\xd8\xff",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    "image/gif": (b"GIF87a", b"GIF89a"),
    ".gif": (b"GIF87a", b"GIF89a"),
    "application/zip": (b"PK\x03\x04", b"PK\x05\x06"),
    ".zip": (b"PK\x03\x04", b"PK\x05\x06"),
}
TEXT_TYPES = frozenset({"text/csv", "text/plain", "application/json", ".csv", ".txt", ".json"})


class DownloadSecurityError(PermissionError):
    """Raised when a download violates URL, redirect, path, size, or content policy."""


class SecureDownloader:
    """Downloads public HTTPS resources into a task workspace with strict validation."""

    def __init__(
        self,
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_redirects: int = DEFAULT_MAX_REDIRECTS,
        allow_http: bool = False,
        allowed_content_types: Optional[Iterable[str]] = None,
        http_get: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.max_bytes = max_bytes
        self.max_redirects = max_redirects
        self.allow_http = allow_http
        self.allowed_content_types = (
            {ct.lower() for ct in allowed_content_types} if allowed_content_types else None
        )
        self._http_get = http_get

    def sanitize_filename(self, raw_name: str) -> str:
        name = (raw_name or "").replace("\x00", "").strip()
        if not name or "/" in name or "\\" in name or ".." in name or Path(name).is_absolute():
            raise DownloadSecurityError(f"Unsafe filename rejected: {raw_name!r}")
        cleaned = SAFE_FILENAME_RE.sub("_", name).strip("._")
        if not cleaned:
            raise DownloadSecurityError(f"Filename empty after sanitization: {raw_name!r}")
        return cleaned

    def validate_url(self, url: str) -> tuple[str, list[str]]:
        parsed = urlparse(url)
        if not self.allow_http and parsed.scheme.lower() != "https":
            raise DownloadSecurityError(f"Only HTTPS URLs are permitted: {parsed.scheme!r}")
        return resolve_and_validate_url(url)

    def download(
        self,
        url: str,
        workspace_dir: Path | str,
        *,
        filename: Optional[str] = None,
    ) -> dict[str, Any]:
        ws = Path(workspace_dir)
        if ws.is_symlink() or not ws.is_dir():
            raise DownloadSecurityError(f"Invalid workspace directory: {ws}")

        current_url = url
        response = None
        for _ in range(self.max_redirects + 1):
            _, validated_ips = self.validate_url(current_url)
            response = self._fetch(current_url, validated_ips=validated_ips)
            status = int(getattr(response, "status_code", 200))
            if status in {301, 302, 303, 307, 308}:
                headers = getattr(response, "headers", {}) or {}
                location = headers.get("Location") or headers.get("location")
                if not location:
                    raise DownloadSecurityError("Redirect response missing Location header")
                current_url = urljoin(current_url, location)
                continue
            break
        else:
            raise DownloadSecurityError(f"Exceeded max redirects ({self.max_redirects})")

        status = int(getattr(response, "status_code", 200))
        if status >= 400:
            raise DownloadSecurityError(f"HTTP error status {status} for {current_url}")

        headers = getattr(response, "headers", {}) or {}
        content_type = str(headers.get("Content-Type") or headers.get("content-type") or "").split(";")[0].strip().lower()
        if self.allowed_content_types is not None and content_type not in self.allowed_content_types:
            raise DownloadSecurityError(f"Disallowed Content-Type: {content_type!r}")

        raw_name = filename or Path(urlparse(current_url).path).name or "download.bin"
        safe_name = self.sanitize_filename(raw_name)
        dest_path = ws / safe_name
        check_path_safety(dest_path, [ws])

        part_path = ws / f".{safe_name}.{uuid.uuid4().hex[:8]}.part"
        total_bytes = 0
        try:
            with open(part_path, "wb") as fh:
                for chunk in response.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > self.max_bytes:
                        raise DownloadSecurityError(
                            f"Download exceeds max_bytes ({total_bytes} > {self.max_bytes})"
                        )
                    fh.write(chunk)
                fh.flush()
                os.fsync(fh.fileno())

            if total_bytes == 0:
                raise DownloadSecurityError("Empty download rejected")

            self.verify_file_content(part_path, content_type=content_type, extension=Path(safe_name).suffix.lower())
            check_path_safety(part_path, [ws])
            os.replace(part_path, dest_path)
            check_path_safety(dest_path, [ws])
        except Exception:
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            raise

        return {
            "ok": True,
            "path": str(dest_path),
            "filename": safe_name,
            "bytes": total_bytes,
            "content_type": content_type,
            "final_url": current_url,
        }

    def verify_file_content(self, file_path: Path, *, content_type: str, extension: str) -> None:
        with open(file_path, "rb") as fh:
            head = fh.read(4096)

        expected_sigs = MAGIC_SIGNATURES.get(content_type) or MAGIC_SIGNATURES.get(extension)
        if expected_sigs is not None:
            if not any(head.startswith(sig) for sig in expected_sigs):
                raise DownloadSecurityError(
                    f"File signature mismatch for content_type={content_type!r}, ext={extension!r}"
                )
            return

        if content_type in TEXT_TYPES or extension in TEXT_TYPES:
            if b"\x00" in head or head.startswith((b"MZ", b"\x7fELF", b"%PDF-", b"\x89PNG", b"PK\x03\x04")):
                raise DownloadSecurityError("Binary content rejected for text/CSV download")
            try:
                head.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise DownloadSecurityError("Invalid UTF-8 encoding in text/CSV download") from exc

    def _fetch(self, url: str, *, validated_ips: Optional[list[str]] = None) -> Any:
        if self._http_get is not None:
            return self._http_get(url)
        if not validated_ips:
            raise DownloadSecurityError("No validated IP available for pinned connection")

        import certifi
        import urllib3

        parsed = urlparse(url)
        orig_host = parsed.hostname or ""
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        pinned_ip = validated_ips[0]
        path_with_query = parsed.path or "/"
        if parsed.query:
            path_with_query = f"{path_with_query}?{parsed.query}"

        if parsed.scheme.lower() == "https":
            pool = urllib3.HTTPSConnectionPool(
                host=pinned_ip,
                port=port,
                server_hostname=orig_host,
                assert_hostname=orig_host,
                cert_reqs="CERT_REQUIRED",
                ca_certs=certifi.where(),
                timeout=15.0,
                retries=False,
            )
        else:
            pool = urllib3.HTTPConnectionPool(
                host=pinned_ip,
                port=port,
                timeout=15.0,
                retries=False,
            )

        resp = pool.request(
            "GET",
            path_with_query,
            headers={"Host": parsed.netloc},
            preload_content=False,
            redirect=False,
        )

        class _Urllib3StreamAdapter:
            def __init__(self, r: Any) -> None:
                self.status_code = r.status
                self.headers = r.headers
                self._r = r

            def iter_content(self, chunk_size: int = 65536):
                try:
                    yield from self._r.stream(chunk_size)
                finally:
                    self._r.release_conn()

        return _Urllib3StreamAdapter(resp)
