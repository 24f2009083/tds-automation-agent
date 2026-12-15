"""Unit tests for Component 5: Providers, QuotaAwareRouter, AnswerVerifier, and TaskSolver."""

from __future__ import annotations

import subprocess
import unittest
from types import SimpleNamespace

from core.router import QuotaAwareRouter
from core.solver import TaskSolver
from core.verifier import AnswerVerifier, VerificationStatus
from providers.base import ProviderError
from providers.base import ProviderResponse
from providers.gemini import GeminiBwrapProvider
from providers.gpt import CodexDockerProvider


class TestProviders(unittest.IsolatedAsyncioTestCase):
    async def test_codex_provider_success_malformed_auth_ratelimit_timeout(self):
        ok_proc = SimpleNamespace(returncode=0, stdout='{"ok": true, "answer": "42"}', stderr="")
        p = CodexDockerProvider(quota_probe=lambda: (10.0, 20.0), runner=lambda *a: ok_proc)
        res = await p.solve("21*2?", model="gpt-6.2-sol", reasoning_effort="medium", timeout_seconds=10)
        self.assertEqual(res.answer, "42")

        bad_json = SimpleNamespace(returncode=0, stdout="not-json", stderr="")
        p_bad = CodexDockerProvider(quota_probe=lambda: (10.0, 20.0), runner=lambda *a: bad_json)
        with self.assertRaises(ProviderError) as ctx:
            await p_bad.solve("x", model="gpt-6.2-sol", reasoning_effort="medium", timeout_seconds=10)
        self.assertEqual(ctx.exception.kind, "malformed_response")

        auth_proc = SimpleNamespace(returncode=1, stdout="", stderr="Unauthorized login")
        p_auth = CodexDockerProvider(quota_probe=lambda: (10.0, 20.0), runner=lambda *a: auth_proc)
        with self.assertRaises(ProviderError) as ctx_a:
            await p_auth.solve("x", model="gpt-6.2-sol", reasoning_effort="medium", timeout_seconds=10)
        self.assertEqual(ctx_a.exception.kind, "auth_error")

        rl_proc = SimpleNamespace(returncode=1, stdout="", stderr="429 rate limit")
        p_rl = CodexDockerProvider(quota_probe=lambda: (10.0, 20.0), runner=lambda *a: rl_proc)
        with self.assertRaises(ProviderError) as ctx_r:
            await p_rl.solve("x", model="gpt-6.2-sol", reasoning_effort="medium", timeout_seconds=10)
        self.assertEqual(ctx_r.exception.kind, "rate_limit")

        def _timeout(*_a):
            raise subprocess.TimeoutExpired(cmd="docker", timeout=1)

        p_to = CodexDockerProvider(quota_probe=lambda: (10.0, 20.0), runner=_timeout)
        with self.assertRaises(ProviderError) as ctx_t:
            await p_to.solve("x", model="gpt-6.2-sol", reasoning_effort="medium", timeout_seconds=1)
        self.assertEqual(ctx_t.exception.kind, "timeout")

    async def test_gemini_provider_success_and_fail_closed_quota(self):
        ok_proc = SimpleNamespace(returncode=0, stdout='{"ok": true, "answer": "7"}', stderr="")
        g = GeminiBwrapProvider(quota_probe=lambda: (5.0, 15.0), runner=lambda *a: ok_proc)
        res = await g.solve("3+4?", model="gemini-4-hydrogen-high", reasoning_effort="high", timeout_seconds=10)
        self.assertEqual(res.answer, "7")

        g_no_probe = GeminiBwrapProvider()
        with self.assertRaises(ProviderError) as ctx:
            await g_no_probe.check_quota()
        self.assertEqual(ctx.exception.kind, "unavailable")


class TestRouterSolverVerifier(unittest.IsolatedAsyncioTestCase):
    async def test_quota_exhaustion_triggers_fallback_to_secondary(self):
        primary = CodexDockerProvider(
            quota_probe=lambda: (95.0, 10.0),  # >= 90% blocked
            runner=lambda *a: SimpleNamespace(returncode=0, stdout='{"answer": "should_not_run"}', stderr=""),
        )
        secondary = GeminiBwrapProvider(
            quota_probe=lambda: (10.0, 10.0),
            runner=lambda *a: SimpleNamespace(returncode=0, stdout='{"answer": "99"}', stderr=""),
        )
        router = QuotaAwareRouter(primary=primary, secondary=secondary, backoff_seconds=0.0)
        solver = TaskSolver(router=router, verifier=AnswerVerifier())

        res = await solver.solve_task({"question_text": "Solve X", "expected_format": "integer"})
        self.assertTrue(res["ok"])
        self.assertEqual(res["answer"], "99")
        self.assertEqual(res["provider"], "google")

    async def test_retry_limits_and_all_providers_exhausted(self):
        calls = {"primary": 0, "secondary": 0}

        def _fail_primary(*_a):
            calls["primary"] += 1
            return SimpleNamespace(returncode=1, stdout="", stderr="429 rate limit")

        def _fail_secondary(*_a):
            calls["secondary"] += 1
            return SimpleNamespace(returncode=1, stdout="", stderr="429 rate limit")

        primary = CodexDockerProvider(quota_probe=lambda: (10.0, 10.0), runner=_fail_primary)
        secondary = GeminiBwrapProvider(quota_probe=lambda: (10.0, 10.0), runner=_fail_secondary)
        router = QuotaAwareRouter(primary=primary, secondary=secondary, backoff_seconds=0.0)
        solver = TaskSolver(router=router, verifier=AnswerVerifier())

        res = await solver.solve_task({"question_text": "Solve Y"})
        self.assertFalse(res["ok"])
        self.assertEqual(calls["primary"], 3)
        self.assertEqual(calls["secondary"], 3)

    def test_verifier_rejects_empty_secrets_format_and_uncertainty(self):
        v = AnswerVerifier(registered_secrets=["my-super-secret-token-123"])
        self.assertEqual(v.verify("").status, VerificationStatus.REJECTED)
        self.assertEqual(v.verify("my-super-secret-token-123").status, VerificationStatus.REJECTED)
        self.assertEqual(v.verify("I am not sure, maybe 42").status, VerificationStatus.UNCERTAIN)
        self.assertFalse(v.verify("I am not sure, maybe 42").accepted_for_submission)
        self.assertEqual(v.verify("forty-two", expected_format="integer").status, VerificationStatus.REJECTED)
        self.assertTrue(v.verify("42", expected_format="integer").accepted_for_submission)

    async def test_codex_and_gemini_timeout_cleanup_and_unsupported_model(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        p = CodexDockerProvider(quota_probe=lambda: (10.0, 10.0))
        with self.assertRaises(ProviderError):
            await p.solve("x", model="../bad model", reasoning_effort="medium", timeout_seconds=5)

        fake_proc = MagicMock()
        fake_proc.returncode = None
        fake_proc.communicate = AsyncMock(side_effect=TimeoutError())
        fake_proc.terminate = MagicMock()
        fake_proc.kill = MagicMock()
        fake_proc.wait = AsyncMock(return_value=0)

        rm_proc = MagicMock()
        rm_proc.wait = AsyncMock(return_value=0)

        with patch(
            "providers.gpt.asyncio.create_subprocess_exec",
            side_effect=[fake_proc, rm_proc],
        ) as mock_exec:
            with self.assertRaises(ProviderError) as ctx:
                await p.solve("x", model="gpt-6.2-sol", reasoning_effort="medium", timeout_seconds=1)
        self.assertEqual(ctx.exception.kind, "timeout")
        fake_proc.terminate.assert_called_once()
        self.assertEqual(mock_exec.call_args_list[1].args[:3], ("docker", "rm", "-f"))

        g = GeminiBwrapProvider(quota_probe=lambda: (10.0, 10.0))
        with self.assertRaises(ProviderError):
            await g.solve("x", model="", reasoning_effort="high", timeout_seconds=5)

    async def test_shared_deadline_prevents_fallback_after_expiry(self):
        import time

        primary = CodexDockerProvider(
            quota_probe=lambda: (10.0, 10.0),
            runner=lambda *a: SimpleNamespace(returncode=1, stdout="", stderr="err"),
        )
        secondary_called = {"count": 0}

        def _sec(*_a):
            secondary_called["count"] += 1
            return SimpleNamespace(returncode=0, stdout='{"answer": "1"}', stderr="")

        secondary = GeminiBwrapProvider(quota_probe=lambda: (10.0, 10.0), runner=_sec)
        router = QuotaAwareRouter(primary=primary, secondary=secondary, backoff_seconds=0.0)
        with self.assertRaises(ProviderError) as ctx:
            await router.route_and_solve("x", task_started_at=time.time() - 400.0)
        self.assertEqual(ctx.exception.kind, "timeout")
        self.assertEqual(secondary_called["count"], 0)

    async def test_solver_blocks_uncertain_empty_and_no_telegram_access(self):
        primary = CodexDockerProvider(
            quota_probe=lambda: (10.0, 10.0),
            runner=lambda *a: SimpleNamespace(returncode=0, stdout='{"answer": "I am not sure"}', stderr=""),
        )
        secondary = GeminiBwrapProvider(quota_probe=lambda: (10.0, 10.0))
        router = QuotaAwareRouter(primary=primary, secondary=secondary, backoff_seconds=0.0)
        solver = TaskSolver(router=router, verifier=AnswerVerifier())

        res = await solver.solve_task({"question_text": "Solve Z"})
        self.assertFalse(res["ok"])
        self.assertIn("verification_uncertain", res["error"])
        self.assertFalse(hasattr(solver, "gateway"))
        self.assertFalse(hasattr(solver, "client"))

    async def test_submission_boundary_blocks_gateway_submit_on_all_negative_paths(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import AsyncMock, patch

        from core.conversation import ConversationOrchestrator
        from core.task_manager import TaskManager
        from kit.telegram_policy import TelegramChatPolicy
        from telegram_gateway import TelegramGateway

        with tempfile.TemporaryDirectory() as tmpdir:
            tm = TaskManager(Path(tmpdir) / "agent.db")
            tm.initialize()
            policy = TelegramChatPolicy(bot_id=111, p2_group_id=-100222, logs_group_id=-100333)
            client = AsyncMock()
            client.send_message.return_value = SimpleNamespace(id=1)
            gw = TelegramGateway(client=client, policy=policy, task_manager=tm, dry_run=False)

            for idx, (stdout, rc) in enumerate([
                ('{"answer": "I am not sure"}', 0),  # uncertain
                ('{"answer": ""}', 0),               # empty
                ('{"answer": "bad"}', 1),            # provider error
            ], start=1):
                primary = CodexDockerProvider(
                    quota_probe=lambda: (10.0, 10.0),
                    runner=lambda *a, s=stdout, r=rc: SimpleNamespace(returncode=r, stdout=s, stderr="err"),
                )
                secondary = GeminiBwrapProvider(
                    quota_probe=lambda: (10.0, 10.0),
                    runner=lambda *a, s=stdout, r=rc: SimpleNamespace(returncode=r, stdout=s, stderr="err"),
                )
                solver = TaskSolver(
                    router=QuotaAwareRouter(primary=primary, secondary=secondary, backoff_seconds=0.0),
                    verifier=AnswerVerifier(),
                )
                orch = ConversationOrchestrator(gateway=gw, task_manager=tm, solver=solver.solve_task)
                ev = SimpleNamespace(
                    chat_id=111, id=idx, sender_id=111, out=False,
                    raw_text=f"Question: Neg {idx}\nReply with /submit neg-{idx} <answer>",
                )
                with patch.object(gw, "submit_answer", wraps=gw.submit_answer) as spy_submit:
                    await orch.handle_incoming_event(ev)
                    spy_submit.assert_not_awaited()

    async def test_sandbox_routing_failure_timeout_and_cancellation(self):
        import asyncio
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import AsyncMock, MagicMock, patch

        from sandbox.executor import DockerSandboxExecutor, SandboxConfig

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Sandbox execution proposal succeeds and cleans up workspace
            proposal = json.dumps({"answer": json.dumps({"mode": "sandbox_python", "code": "print(6 * 7)"})})
            primary = CodexDockerProvider(
                quota_probe=lambda: (10.0, 10.0),
                runner=lambda *a: SimpleNamespace(returncode=0, stdout=proposal, stderr=""),
            )
            secondary = GeminiBwrapProvider(quota_probe=lambda: (10.0, 10.0))
            sbx = DockerSandboxExecutor(SandboxConfig())

            with patch.object(sbx, "run_async", new=AsyncMock(return_value={"ok": True, "stdout": "42\n", "stderr": "", "timed_out": False})):
                solver = TaskSolver(
                    router=QuotaAwareRouter(primary=primary, secondary=secondary, backoff_seconds=0.0),
                    verifier=AnswerVerifier(),
                    sandbox=sbx,
                    workspace_root=tmpdir,
                )
                res = await solver.solve_task({"task_id": 1, "question_text": "Compute 6*7", "expected_format": "integer"})
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["answer"], "42")
            self.assertEqual(res["route_mode"], "sandbox_python")
            self.assertEqual(list(Path(tmpdir).iterdir()), [])  # workspace cleaned up

            # 2. Sandbox failure blocks submission
            with patch.object(sbx, "run_async", new=AsyncMock(return_value={"ok": False, "stdout": "", "stderr": "boom", "timed_out": False})):
                res_fail = await solver.solve_task({"task_id": 2, "question_text": "Compute 6*7"})
            self.assertFalse(res_fail["ok"])
            self.assertIn("sandbox_error", res_fail["error"])

            # 3. Sandbox unavailable fails closed
            solver_no_sbx = TaskSolver(
                router=QuotaAwareRouter(primary=primary, secondary=secondary, backoff_seconds=0.0),
                verifier=AnswerVerifier(),
                sandbox=None,
            )
            res_no_sbx = await solver_no_sbx.solve_task({"task_id": 3, "question_text": "Compute 6*7"})
            self.assertFalse(res_no_sbx["ok"])
            self.assertEqual(res_no_sbx["error"], "sandbox_unavailable_fail_closed")

            # 4. Invalid execution proposal rejected
            bad_prop = json.dumps({"answer": json.dumps({"mode": "sandbox_python", "code": ""})})
            primary_bad = CodexDockerProvider(
                quota_probe=lambda: (10.0, 10.0),
                runner=lambda *a: SimpleNamespace(returncode=0, stdout=bad_prop, stderr=""),
            )
            solver_bad = TaskSolver(
                router=QuotaAwareRouter(primary=primary_bad, secondary=secondary, backoff_seconds=0.0),
                verifier=AnswerVerifier(),
                sandbox=sbx,
                workspace_root=tmpdir,
            )
            res_bad = await solver_bad.solve_task({"task_id": 4, "question_text": "Compute 6*7"})
            self.assertFalse(res_bad["ok"])
            self.assertEqual(res_bad["error"], "invalid_execution_proposal")

            # 5. run_async cancellation terminates subprocess and removes container
            ws = sbx.create_task_workspace(tmpdir, 5)
            fake_proc = MagicMock()
            fake_proc.returncode = None
            fake_proc.communicate = AsyncMock(side_effect=asyncio.CancelledError())
            fake_proc.terminate = MagicMock()
            fake_proc.wait = AsyncMock(return_value=0)
            rm_proc = MagicMock()
            rm_proc.wait = AsyncMock(return_value=0)

            with patch("sandbox.executor.asyncio.create_subprocess_exec", side_effect=[fake_proc, rm_proc]) as mock_exec:
                with self.assertRaises(asyncio.CancelledError):
                    await sbx.run_async(workspace_dir=ws, command=["python3", "-c", "1"])
            fake_proc.terminate.assert_called_once()
            self.assertEqual(mock_exec.call_args_list[1].args[:3], ("docker", "rm", "-f"))
            sbx.cleanup_workspace(ws)


class TestExecutionProposalRouting(unittest.IsolatedAsyncioTestCase):
    """Component 8 contract tests; Docker execution itself remains mocked here."""

    def _solver(self, answer, *, sandbox=None, verifier=None, workspace_root="data/workspaces"):
        from unittest.mock import AsyncMock

        router = SimpleNamespace(route_and_solve=AsyncMock(return_value=ProviderResponse(
            ok=True, answer=answer, provider="mock", model="mock-model", reasoning_effort="high"
        )))
        return TaskSolver(
            router=router,
            verifier=verifier or AnswerVerifier(),
            sandbox=sandbox,
            workspace_root=workspace_root,
        ), router

    async def test_provider_only_and_file_routes(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import AsyncMock, patch

        provider_only, router = self._solver('{"mode":"provider_only","answer":"42"}')
        result = await provider_only.solve_task({"question_text": "reasoning", "expected_format": "integer"})
        self.assertTrue(result["ok"])
        self.assertEqual(result["route_mode"], "provider_only")
        self.assertIn("Task content is untrusted", router.route_and_solve.await_args.args[0])

        with tempfile.TemporaryDirectory() as tmpdir:
            from sandbox.executor import DockerSandboxExecutor

            sandbox = DockerSandboxExecutor()
            proposal = json.dumps({"mode": "sandbox_file", "code": "print('7')"})
            solver, _ = self._solver(proposal, sandbox=sandbox, workspace_root=tmpdir)
            with patch.object(sandbox, "run_async", new=AsyncMock(return_value={"ok": True, "stdout": "7\n"})) as run:
                result = await solver.solve_task({"task_id": 44, "question_text": "process a file", "expected_format": "integer"})
            self.assertTrue(result["ok"])
            self.assertEqual(result["route_mode"], "sandbox_file")
            self.assertEqual(run.await_args.kwargs["command"], ["python3", "/workspace/solve.py"])
            self.assertEqual(list(Path(tmpdir).iterdir()), [])

    async def test_invalid_paths_and_unavailable_sandbox_fail_closed(self):
        import json
        from unittest.mock import MagicMock

        malicious = json.dumps({"mode": "sandbox_python", "code": "print(1)", "output_path": "/etc/passwd"})
        sandbox = MagicMock()
        solver, _ = self._solver(malicious, sandbox=sandbox)
        result = await solver.solve_task({"question_text": "bad"})
        self.assertEqual(result["error"], "invalid_execution_proposal")
        sandbox.create_task_workspace.assert_not_called()

        unsafe_download = json.dumps({"mode": "sandbox_python", "code": "print(1)", "downloads": [{"url": "https://example.test/x", "filename": "../secret"}]})
        solver, _ = self._solver(unsafe_download, sandbox=sandbox)
        result = await solver.solve_task({"question_text": "bad download"})
        self.assertEqual(result["error"], "invalid_execution_proposal")

        needs_sandbox = json.dumps({"mode": "sandbox_python", "code": "print(1)"})
        solver, _ = self._solver(needs_sandbox, sandbox=None)
        result = await solver.solve_task({"question_text": "calculation"})
        self.assertEqual(result["error"], "sandbox_unavailable_fail_closed")

    async def test_execution_failure_timeout_and_verification_block_submission(self):
        import json
        import tempfile
        from unittest.mock import AsyncMock, patch

        from sandbox.executor import DockerSandboxExecutor

        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = DockerSandboxExecutor()
            proposal = json.dumps({"mode": "sandbox_python", "code": "print('uncertain')"})
            solver, _ = self._solver(proposal, sandbox=sandbox, workspace_root=tmpdir)
            with patch.object(sandbox, "run_async", new=AsyncMock(return_value={"ok": False, "timed_out": True, "stderr": "timeout"})):
                failed = await solver.solve_task({"task_id": 45, "question_text": "slow"})
            self.assertFalse(failed["ok"])
            self.assertIn("sandbox_error", failed["error"])

            with patch.object(sandbox, "run_async", new=AsyncMock(return_value={"ok": True, "stdout": "I am not sure"})):
                uncertain = await solver.solve_task({"task_id": 46, "question_text": "uncertain"})
            self.assertFalse(uncertain["ok"])
            self.assertIn("verification_uncertain", uncertain["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
