"""Unit tests for Component 6: PublicGitHubGateway."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from github_gateway.client import GitHubGatewayError, PublicGitHubGateway
from sandbox.downloads.downloader import DownloadSecurityError


class _FakeResp:
    def __init__(self, status_code=200, headers=None, chunks=None):
        self.status_code = status_code
        self.headers = headers or {"Content-Type": "application/json"}
        self._chunks = chunks if chunks is not None else [b"{}"]

    def iter_content(self, chunk_size=65536):
        yield from self._chunks


class TestPublicGitHubGateway(unittest.TestCase):
    def test_public_repo_metadata_branch_tree_and_raw_download(self):
        def _fake_get(url: str):
            if url == "https://api.github.com/repos/octocat/hello":
                return _FakeResp(chunks=[json.dumps({"private": False, "default_branch": "main"}).encode()])
            if url == "https://api.github.com/repos/octocat/hello/branches/main":
                return _FakeResp(chunks=[json.dumps({"commit": {"sha": "abc1234"}}).encode()])
            if url == "https://api.github.com/repos/octocat/hello/git/trees/abc1234?recursive=1":
                return _FakeResp(chunks=[json.dumps({"tree": [{"path": "data.csv", "type": "blob"}]}).encode()])
            if url == "https://raw.githubusercontent.com/octocat/hello/abc1234/data.csv":
                return _FakeResp(headers={"Content-Type": "text/csv"}, chunks=[b"a,b\n1,2\n"])
            raise AssertionError(f"Unexpected URL: {url}")

        gw = PublicGitHubGateway(http_get=_fake_get)
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch("github_gateway.client.resolve_and_validate_url", return_value=("https://x", ["140.82.121.4"])),
            patch("sandbox.downloads.downloader.resolve_and_validate_url", return_value=("https://x", ["185.199.108.133"])),
        ):
            meta = gw.get_repo_metadata("octocat", "hello")
            self.assertFalse(meta.private)
            self.assertEqual(meta.default_branch, "main")

            sha = gw.get_branch_commit("octocat", "hello", "main")
            self.assertEqual(sha, "abc1234")

            tree = gw.get_tree("octocat", "hello", sha)
            self.assertEqual(tree[0]["path"], "data.csv")

            ev = gw.download_raw_file(
                owner="octocat",
                repo="hello",
                ref=sha,
                file_path="data.csv",
                workspace_dir=tmpdir,
                default_branch="main",
            )
            self.assertEqual(ev.commit_sha, "abc1234")
            self.assertTrue(Path(ev.local_path).exists())

    def test_private_repo_non_github_url_and_path_traversal_rejected(self):
        gw_priv = PublicGitHubGateway(
            http_get=lambda _u: _FakeResp(chunks=[json.dumps({"private": True, "default_branch": "main"}).encode()])
        )
        with patch("github_gateway.client.resolve_and_validate_url", return_value=("https://x", ["140.82.121.4"])):
            with self.assertRaises(GitHubGatewayError):
                gw_priv.get_repo_metadata("octocat", "secret-repo")

        with self.assertRaises(GitHubGatewayError):
            gw_priv.validate_github_url("https://evil.example.com/octocat/hello")
        with self.assertRaises(GitHubGatewayError):
            gw_priv.validate_github_url("http://api.github.com/repos/octocat/hello")
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(GitHubGatewayError):
                gw_priv.download_raw_file(
                    owner="octocat", repo="hello", ref="main", file_path="../.env", workspace_dir=tmpdir
                )

    def test_oversized_malformed_and_invalid_signature_rejected(self):
        gw_big = PublicGitHubGateway(
            http_get=lambda _u: _FakeResp(chunks=[b"x" * 200]),
            max_api_bytes=100,
        )
        with patch("github_gateway.client.resolve_and_validate_url", return_value=("https://x", ["140.82.121.4"])):
            with self.assertRaises(GitHubGatewayError):
                gw_big.get_repo_metadata("octocat", "hello")

        gw_bad_json = PublicGitHubGateway(http_get=lambda _u: _FakeResp(chunks=[b"not-json"]))
        with patch("github_gateway.client.resolve_and_validate_url", return_value=("https://x", ["140.82.121.4"])):
            with self.assertRaises(GitHubGatewayError):
                gw_bad_json.get_repo_metadata("octocat", "hello")

        gw_bad_sig = PublicGitHubGateway(
            http_get=lambda _u: _FakeResp(headers={"Content-Type": "text/csv"}, chunks=[b"MZ\x90\x00"])
        )
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch("github_gateway.client.resolve_and_validate_url", return_value=("https://x", ["185.199.108.133"])),
            patch("sandbox.downloads.downloader.resolve_and_validate_url", return_value=("https://x", ["185.199.108.133"])),
        ):
            with self.assertRaises(DownloadSecurityError):
                gw_bad_sig.download_raw_file(
                    owner="octocat", repo="hello", ref="main", file_path="bad.csv", workspace_dir=tmpdir
                )
            self.assertEqual(list(Path(tmpdir).iterdir()), [])

    def test_redirect_to_unauthorised_domain_userinfo_port_and_no_auth_header(self):
        gw = PublicGitHubGateway()
        with self.assertRaises(GitHubGatewayError):
            gw.validate_github_url("https://user@api.github.com/repos/octocat/hello")
        with self.assertRaises(GitHubGatewayError):
            gw.validate_github_url("https://api.github.com:8443/repos/octocat/hello")
        with self.assertRaises(GitHubGatewayError):
            gw.validate_github_url("https://sub.api.github.com/repos/octocat/hello")

        # Redirect from raw.githubusercontent.com to evil.example.com must be rejected
        redir = _FakeResp(status_code=302, headers={"Location": "https://evil.example.com/payload.csv"})
        gw_redir = PublicGitHubGateway(http_get=lambda _u: redir)
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch("github_gateway.client.resolve_and_validate_url", return_value=("https://x", ["185.199.108.133"])),
        ):
            with self.assertRaises(GitHubGatewayError):
                gw_redir.download_raw_file(
                    owner="octocat", repo="hello", ref="main", file_path="data.csv", workspace_dir=tmpdir
                )

        # Verify no Authorization header is sent by _api_get_json
        from unittest.mock import MagicMock

        fake_pool = MagicMock()
        fake_resp = MagicMock(status=200, headers={"Content-Type": "application/json"})
        fake_resp.iter_content.return_value = [json.dumps({"private": False, "default_branch": "main"}).encode()]
        fake_pool.request.return_value = fake_resp

        gw_live_mock = PublicGitHubGateway()
        with (
            patch("github_gateway.client.resolve_and_validate_url", return_value=("https://x", ["140.82.121.4"])),
            patch("urllib3.HTTPSConnectionPool", return_value=fake_pool),
        ):
            gw_live_mock.get_repo_metadata("octocat", "hello")
        req_headers = fake_pool.request.call_args.kwargs["headers"]
        self.assertNotIn("Authorization", req_headers)


if __name__ == "__main__":
    unittest.main(verbosity=2)
