"""Unit tests for Component 4: DockerSandboxExecutor and SecureDownloader."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from core.instance_lock import AGENT_CONTAINER_LABEL
from sandbox.downloads.downloader import DownloadSecurityError, SecureDownloader
from sandbox.executor import DockerSandboxExecutor, SandboxConfig


class _FakeResponse:
    def __init__(self, status_code=200, headers=None, chunks=None):
        self.status_code = status_code
        self.headers = headers or {"Content-Type": "text/csv"}
        self._chunks = chunks if chunks is not None else [b"col1,col2\n1,2\n"]

    def iter_content(self, chunk_size=65536):
        yield from self._chunks


class TestDockerSandboxExecutor(unittest.TestCase):
    def test_workspace_cleanup_refuses_active_workspace_until_executor_releases_it(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ex = DockerSandboxExecutor(SandboxConfig())
            ws = ex.create_task_workspace(tmpdir, task_id=43)
            ex._activate_workspace(ws)
            with self.assertRaises(RuntimeError):
                ex.cleanup_workspace(ws)
            self.assertTrue(ws.exists())
            ex._release_workspace(ws)
            ex.cleanup_workspace(ws)
            self.assertFalse(ws.exists())

    def test_build_run_command_enforces_hardened_isolation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ex = DockerSandboxExecutor(SandboxConfig())
            ws = ex.create_task_workspace(tmpdir, task_id=42)
            cmd = ex.build_run_command(
                container_name="tds-sbx-test",
                workspace_dir=ws,
                command=["python3", "-c", "print(1)"],
            )
            joined = " ".join(cmd)
            self.assertIn("--user 10001:10001", joined)
            self.assertIn("--read-only", joined)
            self.assertIn("--cap-drop ALL", joined)
            self.assertIn("--security-opt no-new-privileges", joined)
            self.assertIn("--network none", joined)
            self.assertIn("--pids-limit 64", joined)
            self.assertIn(f"--label {AGENT_CONTAINER_LABEL}", joined)
            self.assertNotIn("/var/run/docker.sock", joined)
            self.assertNotIn(str(Path.home()), joined)

            ex.cleanup_workspace(ws)
            self.assertFalse(ws.exists())

    def test_timeout_triggers_exact_container_cleanup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ex = DockerSandboxExecutor(SandboxConfig(timeout_seconds=1))
            ws = ex.create_task_workspace(tmpdir, task_id=99)

            with patch(
                "sandbox.executor.subprocess.run",
                side_effect=[
                    subprocess.TimeoutExpired(cmd="docker run", timeout=1),
                    MagicMock(returncode=0),
                ],
            ) as mock_run:
                res = ex.run(workspace_dir=ws, command=["python3", "-c", "while True: pass"])

            self.assertFalse(res["ok"])
            self.assertTrue(res["timed_out"])
            cleanup_cmd = mock_run.call_args_list[1].args[0]
            self.assertEqual(cleanup_cmd[:3], ["docker", "rm", "-f"])
            self.assertEqual(cleanup_cmd[3], res["container_name"])


class TestSecureDownloader(unittest.TestCase):
    def test_ssrf_private_ip_and_redirect_to_imds_blocked(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dl = SecureDownloader()
            with self.assertRaises(PermissionError):
                dl.download("https://169.254.169.254/latest/meta-data/", tmpdir)
            with self.assertRaises(PermissionError):
                dl.download("http://127.0.0.1/secret", tmpdir)

            # Redirect from public URL to private/IMDS URL must be blocked
            redir_resp = _FakeResponse(
                status_code=302,
                headers={"Location": "https://169.254.169.254/latest/meta-data/"},
            )
            dl_redir = SecureDownloader(http_get=lambda _url: redir_resp)
            with patch("sandbox.downloads.downloader.resolve_and_validate_url", side_effect=[
                ("https://example.com/file.csv", ["93.184.216.34"]),
                PermissionError("Blocked non-public IP"),
            ]):
                with self.assertRaises(PermissionError):
                    dl_redir.download("https://example.com/file.csv", tmpdir)

    def test_path_traversal_symlink_and_hardlink_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dl = SecureDownloader(http_get=lambda _url: _FakeResponse())
            with patch("sandbox.downloads.downloader.resolve_and_validate_url", return_value=("https://example.com/a.csv", ["93.184.216.34"])):
                with self.assertRaises(DownloadSecurityError):
                    dl.download("https://example.com/a.csv", tmpdir, filename="../escape.csv")
                with self.assertRaises(DownloadSecurityError):
                    dl.download("https://example.com/a.csv", tmpdir, filename="/etc/passwd")

            # Symlink workspace rejected
            sym_ws = Path(tmpdir) / "sym_ws"
            real_ws = Path(tmpdir) / "real_ws"
            real_ws.mkdir()
            os.symlink(real_ws, sym_ws)
            with self.assertRaises(DownloadSecurityError):
                dl.download("https://example.com/a.csv", sym_ws)

    def test_oversized_invalid_content_type_and_partial_cleanup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Oversized download
            big_resp = _FakeResponse(chunks=[b"a" * 600, b"b" * 600])
            dl_small = SecureDownloader(max_bytes=1000, http_get=lambda _url: big_resp)
            with patch("sandbox.downloads.downloader.resolve_and_validate_url", return_value=("https://example.com/big.csv", ["93.184.216.34"])):
                with self.assertRaises(DownloadSecurityError):
                    dl_small.download("https://example.com/big.csv", tmpdir)
            self.assertEqual(list(Path(tmpdir).iterdir()), [])  # .part cleaned up

            # Disallowed content-type
            bad_ct_resp = _FakeResponse(headers={"Content-Type": "application/x-msdownload"})
            dl_ct = SecureDownloader(allowed_content_types={"text/csv"}, http_get=lambda _url: bad_ct_resp)
            with patch("sandbox.downloads.downloader.resolve_and_validate_url", return_value=("https://example.com/evil.exe", ["93.184.216.34"])):
                with self.assertRaises(DownloadSecurityError):
                    dl_ct.download("https://example.com/evil.exe", tmpdir)

            # Valid download succeeds
            ok_resp = _FakeResponse(headers={"Content-Type": "text/csv"}, chunks=[b"a,b\n1,2\n"])
            dl_ok = SecureDownloader(allowed_content_types={"text/csv"}, http_get=lambda _url: ok_resp)
            with patch("sandbox.downloads.downloader.resolve_and_validate_url", return_value=("https://example.com/data.csv", ["93.184.216.34"])):
                res = dl_ok.download("https://example.com/data.csv", tmpdir)
            self.assertTrue(res["ok"])
            self.assertTrue((Path(tmpdir) / "data.csv").exists())

    def test_dns_pinning_uses_validated_ip_and_preserves_tls_sni_and_host(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dl = SecureDownloader()
            fake_pool = MagicMock()
            fake_resp = MagicMock(status=200, headers={"Content-Type": "text/csv"})
            fake_resp.stream.return_value = iter([b"a,b\n1,2\n"])
            fake_pool.request.return_value = fake_resp

            with (
                patch("sandbox.downloads.downloader.resolve_and_validate_url", return_value=("https://example.com/data.csv", ["93.184.216.34"])),
                patch("urllib3.HTTPSConnectionPool", return_value=fake_pool) as mock_pool_cls,
            ):
                res = dl.download("https://example.com/data.csv", tmpdir)

            self.assertTrue(res["ok"])
            mock_pool_cls.assert_called_once()
            kwargs = mock_pool_cls.call_args.kwargs
            self.assertEqual(kwargs["host"], "93.184.216.34")
            self.assertEqual(kwargs["server_hostname"], "example.com")
            self.assertEqual(kwargs["assert_hostname"], "example.com")
            self.assertEqual(kwargs["cert_reqs"], "CERT_REQUIRED")
            req_kwargs = fake_pool.request.call_args.kwargs
            self.assertEqual(req_kwargs["headers"]["Host"], "example.com")
            self.assertFalse(req_kwargs["redirect"])

    def test_content_signature_validation_rejects_mismatched_and_binary_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Executable disguised as CSV
            exe_resp = _FakeResponse(headers={"Content-Type": "text/csv"}, chunks=[b"MZ\x90\x00evil"])
            dl_csv = SecureDownloader(http_get=lambda _url: exe_resp)
            with patch("sandbox.downloads.downloader.resolve_and_validate_url", return_value=("https://example.com/bad.csv", ["93.184.216.34"])):
                with self.assertRaises(DownloadSecurityError):
                    dl_csv.download("https://example.com/bad.csv", tmpdir)
            self.assertEqual(list(Path(tmpdir).iterdir()), [])

            # Invalid UTF-8 in CSV
            bad_utf8 = _FakeResponse(headers={"Content-Type": "text/csv"}, chunks=[b"\xff\xfe\xfd"])
            dl_utf8 = SecureDownloader(http_get=lambda _url: bad_utf8)
            with patch("sandbox.downloads.downloader.resolve_and_validate_url", return_value=("https://example.com/badutf8.csv", ["93.184.216.34"])):
                with self.assertRaises(DownloadSecurityError):
                    dl_utf8.download("https://example.com/badutf8.csv", tmpdir)

            # Non-PDF claiming application/pdf
            fake_pdf = _FakeResponse(headers={"Content-Type": "application/pdf"}, chunks=[b"not a pdf"])
            dl_pdf = SecureDownloader(http_get=lambda _url: fake_pdf)
            with patch("sandbox.downloads.downloader.resolve_and_validate_url", return_value=("https://example.com/fake.pdf", ["93.184.216.34"])):
                with self.assertRaises(DownloadSecurityError):
                    dl_pdf.download("https://example.com/fake.pdf", tmpdir)

            # Valid PDF passes
            valid_pdf = _FakeResponse(headers={"Content-Type": "application/pdf"}, chunks=[b"%PDF-1.4\n%..."])
            dl_pdf_ok = SecureDownloader(http_get=lambda _url: valid_pdf)
            with patch("sandbox.downloads.downloader.resolve_and_validate_url", return_value=("https://example.com/ok.pdf", ["93.184.216.34"])):
                res = dl_pdf_ok.download("https://example.com/ok.pdf", tmpdir)
            self.assertTrue(res["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
