from __future__ import annotations

import multiprocessing as mp
import os
from contextlib import closing
from dataclasses import dataclass, field
from collections.abc import Callable
from hashlib import sha256
from http.client import BadStatusLine, IncompleteRead
from typing import Any, Mapping
from unittest.mock import Mock, patch

import pytest

from openminion.modules.brain.adapters.tool import ToolAdapter, project_github
from openminion.modules.brain.adapters.tool.project_github import (
    github_open_pr_action_scope,
)
from openminion.modules.task import (
    AutonomyRunPhase,
    AutonomyRunStatus,
    TaskManager,
    build_autonomy_run,
    build_project_run_projection,
    load_latest_project_checkpoint,
    save_project_run_checkpoint,
)
from openminion.modules.task.project.effects import (
    ProjectEffectStatus,
    load_project_effect_record,
    load_project_effect_receipt,
    save_project_effect_record,
)
from openminion.modules.task.project.policy import (
    save_project_policy_state,
    issue_project_permission_grant,
    load_project_policy_state,
)
from openminion.modules.task.autonomy import now_ms
from openminion.modules.task.project.checkpoints import commit_project_run_checkpoint
from openminion.modules.task.runtime.lifecycle_models import (
    StaleProjectCycleClaim,
    TaskLifecycleState,
    project_cycle_scope,
)
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.modules.tool.registry import ToolRegistry
from openminion.tools.github.constants import DEFAULT_GITHUB_PROVIDER_ID
from openminion.tools.github.plugin import register
from openminion.tools.github.providers import provider_registry, register_provider
from openminion.tools.github.rest import GithubRestProvider


_ARGS = {
    "owner": "openminion",
    "repo": "test-repo-for-agent",
    "head": "openminion-smoke/orel-04",
    "base": "main",
    "title": "OREL-04",
    "body": "Project-owned pull request",
}
_HEAD_SHA = "abc1234"
_BRANCHES = {
    "head": {"ref": _ARGS["head"], "sha": _HEAD_SHA},
    "base": {"ref": _ARGS["base"]},
}


@dataclass
class _Telemetry:
    operations: list[dict[str, Any]] = field(default_factory=list)

    def emit_module_operation(
        self,
        session_id: str,
        turn_id: str,
        module_id: str,
        operation: str,
        **kwargs: Any,
    ) -> None:
        self.operations.append(
            {
                "session_id": session_id,
                "turn_id": turn_id,
                "module_id": module_id,
                "operation": operation,
                **kwargs,
            }
        )


class _ProjectGithubProvider:
    provider_id = DEFAULT_GITHUB_PROVIDER_ID

    def __init__(self) -> None:
        self.mutation_calls = 0
        self.readback: dict[str, Any] | None = None
        self.return_uncertain = False
        self.head_sha = _HEAD_SHA
        self.on_open_pr: Callable[[], None] | None = None

    def resolve_open_pr_head_sha(self, *, args: Mapping[str, Any], ctx: Any) -> str:
        del args, ctx
        return self.head_sha

    def find_open_pr(
        self,
        *,
        args: Mapping[str, Any],
        ctx: Any,
        head_sha: str,
    ) -> Mapping[str, Any] | None:
        del args, ctx
        assert head_sha == _HEAD_SHA
        return self.readback

    def open_pr(self, *, args: Mapping[str, Any], ctx: Any) -> dict[str, Any]:
        reconciled = getattr(ctx, "github_open_pr_reconciled_result", None)
        if isinstance(reconciled, Mapping):
            return dict(reconciled)
        self.mutation_calls += 1
        if self.on_open_pr is not None:
            self.on_open_pr()
        if self.return_uncertain:
            return {
                "ok": False,
                "error": {
                    "code": "REMOTE_ERROR",
                    "message": "GitHub REST API request failed.",
                    "details": {"reason_code": "github_api_unreachable"},
                },
            }
        result = _open_pr_result()
        result["data"]["head_sha"] = self.head_sha
        if args.get("draft"):
            result["data"].update(draft=True, title=args["title"], body=args["body"])
        return result


@pytest.fixture(autouse=True)
def _reset_provider_registry() -> None:
    provider_registry().reset()
    yield
    provider_registry().reset()


def _open_pr_result() -> dict[str, Any]:
    return {
        "ok": True,
        "data": {
            "owner": _ARGS["owner"],
            "repo": _ARGS["repo"],
            "number": 17,
            "html_url": "https://github.com/openminion/test-repo-for-agent/pull/17",
            "head": _ARGS["head"],
            "base": _ARGS["base"],
            "head_sha": _HEAD_SHA,
            "state": "open",
        },
        "source": {"provider_id": DEFAULT_GITHUB_PROVIDER_ID},
    }


def _project_manager(tmp_path: Any) -> TaskManager:
    manager = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    manager.create_task(
        session_id="session-1",
        mode_name="project",
        goal="open one pull request",
        agent_id="agent-1",
        task_id="task-1",
    )
    autonomy_run = build_autonomy_run(
        goal_text="open one pull request",
        goal_id="goal-1",
        session_id="session-1",
        workspace_ref="local:/workspace#commit=abc;dirty=clean",
        max_iterations=3,
    ).model_copy(
        update={
            "task_id": "task-1",
            "checkpoint_id": "checkpoint-1",
            "status": AutonomyRunStatus.RUNNING,
            "phase": AutonomyRunPhase.EXECUTE,
        }
    )
    project_run = build_project_run_projection(
        autonomy_run,
        objective_ledger_ref="project:objective",
        evidence_ledger_ref="project:evidence",
        resume_packet_ref="project:resume",
        operator_decision_log_ref="project:decisions",
        capability_plan_ref="project:capabilities",
        metrics_summary_ref="project:metrics",
    )
    save_project_run_checkpoint(
        manager,
        project_run,
        checkpoint_id="checkpoint-1",
    )
    return manager


def _scope(head_sha=_HEAD_SHA) -> str:
    return github_open_pr_action_scope(
        owner=str(_ARGS["owner"]),
        repo=str(_ARGS["repo"]),
        head=str(_ARGS["head"]),
        base=str(_ARGS["base"]),
        head_sha=head_sha,
    )


def _issue_grant(
    manager: TaskManager,
    *,
    grant_id: str = "grant-1",
    scope: str | None = None,
    issued_at_ms: int | None = None,
    expires_at_ms: int | None = None,
    max_uses: int = 1,
) -> None:
    issued = now_ms() if issued_at_ms is None else issued_at_ms
    issue_project_permission_grant(
        manager,
        task_id="task-1",
        grant_id=grant_id,
        tool_name="github.open_pr",
        scope=scope or _scope(),
        issued_at_ms=issued,
        expires_at_ms=expires_at_ms or issued + 60_000,
        max_uses=max_uses,
    )


def _adapter(
    tmp_path: Any,
    manager: TaskManager,
    *,
    telemetry: _Telemetry | None = None,
) -> ToolAdapter:
    registry = ToolRegistry()
    register(registry)
    return ToolAdapter(
        workspace_root=tmp_path,
        runtime_registry=registry,
        policy={"tools": {"allow_exact": ["github.open_pr"]}},
        task_manager=manager,
        telemetryctl=telemetry,
        agent_id="agent-1",
    )


def _command(*, idempotency_key: str = "open-pr-1") -> dict[str, Any]:
    command: dict[str, Any] = {
        "tool_name": "github.open_pr",
        "args": dict(_ARGS),
        "meta": {"orchestration": {"project_task_id": "task-1"}},
    }
    if idempotency_key:
        command["idempotency_key"] = idempotency_key
    return command


@pytest.mark.parametrize("uncertain", [False, True])
def test_draft_handoff_requires_exact_grant_and_receipt(tmp_path, uncertain):
    manager = _project_manager(tmp_path)
    provider = _ProjectGithubProvider()
    provider.return_uncertain = uncertain
    register_provider(provider)
    args = dict(
        _ARGS, draft=True, body="Reviewed candidate artifact://sha256/" + "a" * 64
    )
    scope = github_open_pr_action_scope(**args, head_sha=_HEAD_SHA)
    _issue_grant(manager, scope=scope)
    effect_id = f"effect:github.open_pr:{scope}"

    def send(key, **changes):
        command = _command(idempotency_key=key)
        command["args"] = {**args, **changes}
        return _adapter(tmp_path, manager).execute(
            command=command, session_id="session-1", trace_id=key
        )

    try:
        for key, value in [
            ("draft", False),
            ("title", "Other"),
            ("body", "Other"),
            ("repo", "other"),
        ]:
            assert send(key, **{key: value})["error"]["code"] == "POLICY_DENIED"
        assert provider.mutation_calls == 0
        first = send("approved")
        if uncertain:
            assert first["error"]["code"] == "UPSTREAM_ERROR"
            assert (
                send("unavailable")["error"]["details"]["reason_code"]
                == "github_open_pr_readback_not_found"
            )
            provider.readback = _open_pr_result()
            provider.readback["data"].update(
                draft=True, title=args["title"], body="Other"
            )
            assert send("wrong")["error"]["code"] == "INVALID_RESPONSE"
            provider.readback["data"]["body"] = args["body"]
            del provider.readback["data"]["head_sha"]
            assert send("missing-sha")["error"]["code"] == "INVALID_RESPONSE"
            assert (
                load_project_effect_receipt(
                    manager, task_id="task-1", effect_id=effect_id
                )
                is None
            )
            provider.readback["data"]["head_sha"] = _HEAD_SHA
        else:
            assert first["status"] == "success"
        replay = send("replay")
        assert replay["status"] == "success"
        assert replay["outputs"]["data"]["reconciled"] is True
        assert all(
            replay["outputs"]["data"][key] == value for key, value in args.items()
        )
        receipt = load_project_effect_receipt(
            manager, task_id="task-1", effect_id=effect_id
        )
        assert all(receipt[key] == value for key, value in args.items())
        assert receipt["number"] == 17 and receipt["head_sha"] == _HEAD_SHA
        cid, checkpoint = manager.get_latest_checkpoint("task-1")
        checkpoint["payload"]["project_effect_receipts"][effect_id]["body"] = "Other"
        manager.save_checkpoint("task-1", cid, checkpoint)
        assert (
            send("changed")["error"]["details"]["reason_code"]
            == "project_effect_receipt_mismatch"
        )
        assert provider.mutation_calls == 1
    finally:
        manager.close()


def _publish(tmp_path, manager, key="open-pr-1"):
    return _adapter(tmp_path, manager).execute(
        command=_command(idempotency_key=key), session_id="session-1", trace_id=key
    )


@pytest.mark.parametrize(
    "other_key,spare", [("open-pr-1", False), ("open-pr-1", True), ("second", True)]
)
def test_interleaved_project_reservations(tmp_path, other_key, spare):
    provider = _ProjectGithubProvider()
    register_provider(provider)
    with (
        closing(_project_manager(tmp_path)) as manager,
        closing(TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")) as peer,
    ):
        _issue_grant(manager)
        if spare:
            other_sha = "def5678" if other_key == "second" else _HEAD_SHA
            _issue_grant(manager, grant_id="second-grant", scope=_scope(other_sha))
        before = load_project_policy_state(manager, task_id="task-1")
        winner = []

        def compete(*, args, ctx):
            provider.resolve_open_pr_head_sha = resolve
            if other_key == "second":
                provider.head_sha = other_sha
            winner.append(_publish(tmp_path, peer, other_key))
            provider.head_sha = _HEAD_SHA
            return _HEAD_SHA

        resolve = provider.resolve_open_pr_head_sha
        provider.resolve_open_pr_head_sha = compete
        result = _publish(tmp_path, manager)
        assert winner[0]["status"] == "success"
        if other_key == "second":
            assert result["status"] == "success"
        else:
            assert result["error"]["code"] == "POLICY_DENIED"
        with pytest.raises(ValueError, match="policy changed"):
            save_project_policy_state(peer, before)
        expected = len({other_key, "open-pr-1"})
        policy = load_project_policy_state(peer, task_id="task-1")
        assert sum(g.uses for g in policy.grants) == provider.mutation_calls == expected
        checkpoint = load_latest_project_checkpoint(peer, task_id="task-1")
        assert len(checkpoint.project_run.effect_refs) == expected
        assert len(checkpoint.payload["project_effect_receipts"]) == expected


@pytest.mark.parametrize("during", ["preflight", "handler"])
def test_distinct_in_flight_actions_can_share_one_grant(tmp_path, during):
    provider = _ProjectGithubProvider()
    register_provider(provider)
    with closing(_project_manager(tmp_path)) as manager:
        _issue_grant(manager, max_uses=2)

        resolve = provider.resolve_open_pr_head_sha

        def second(**kwargs):
            provider.resolve_open_pr_head_sha = resolve
            provider.on_open_pr = None
            assert _publish(tmp_path, manager, "another")["status"] == "success"
            return _HEAD_SHA

        if during == "preflight":
            provider.resolve_open_pr_head_sha = second
        else:
            provider.on_open_pr = second
        assert _publish(tmp_path, manager)["status"] == "success"
        checkpoint = load_latest_project_checkpoint(manager, task_id="task-1")
        assert (
            len(checkpoint.payload["project_effect_receipts"])
            == provider.mutation_calls
            == 2
        )
        assert load_project_policy_state(manager, task_id="task-1").grants[0].uses == 2


def test_session_rebound_during_project_publication(tmp_path):
    provider = _ProjectGithubProvider()
    register_provider(provider)
    with closing(_project_manager(tmp_path)) as manager:
        _issue_grant(manager)
        claim = manager.lifecycle_repository.acquire_project_cycle_claim(
            task_id="task-1", owner_id="worker", expected_checkpoint_id="checkpoint-1"
        )

        def rebind(**kwargs):
            manager.mutate_task_metadata(
                task_id="task-1",
                mutate=lambda data: {**data, "parent_session_id": "other"},
            )
            return _HEAD_SHA

        provider.resolve_open_pr_head_sha = rebind
        with project_cycle_scope(claim):
            assert _publish(tmp_path, manager)["error"]["code"] == "POLICY_DENIED"
        assert provider.mutation_calls == 0
        assert load_project_policy_state(manager, task_id="task-1").grants[0].uses == 0


@pytest.mark.parametrize("change", ["revoke", "replace", "expire"])
def test_permission_change_during_preflight(tmp_path, change):
    provider = _ProjectGithubProvider()
    register_provider(provider)
    with closing(_project_manager(tmp_path)) as manager:
        _issue_grant(manager)
        initial = manager.get_latest_checkpoint("task-1")

        def change_grant(**kwargs):
            policy = load_project_policy_state(manager, task_id="task-1")
            if change == "revoke":
                save_project_policy_state(
                    manager, policy.model_copy(update={"grants": ()})
                )
            elif change == "replace":
                _issue_grant(manager, grant_id="replacement")
            else:
                _issue_grant(manager, issued_at_ms=1, expires_at_ms=2)
            return _HEAD_SHA

        provider.resolve_open_pr_head_sha = change_grant
        result = _publish(tmp_path, manager)
        assert result["error"]["code"] == "POLICY_DENIED"
        assert manager.get_latest_checkpoint("task-1") == initial
        assert provider.mutation_calls == 0
        assert not any(
            g.uses for g in load_project_policy_state(manager, task_id="task-1").grants
        )


@pytest.mark.parametrize("table", ["task_checkpoints", "scheduled_tasks"])
def test_failed_reservation_rolls_back_both_writes(tmp_path, table):
    provider = _ProjectGithubProvider()
    register_provider(provider)
    with closing(_project_manager(tmp_path)) as manager:
        _issue_grant(manager)
        initial = manager.get_latest_checkpoint("task-1")
        manager.lifecycle_repository._conn.execute(
            f"CREATE TEMP TRIGGER fail_write AFTER UPDATE ON {table} "
            "BEGIN SELECT RAISE(ABORT, 'write failed'); END"
        )
        assert _publish(tmp_path, manager)["status"] == "error"
        assert provider.mutation_calls == 0
    with closing(TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")) as reader:
        assert reader.get_latest_checkpoint("task-1") == initial
        assert load_project_policy_state(reader, task_id="task-1").grants[0].uses == 0


@pytest.mark.parametrize("interrupt", ["cancel", "advance"])
def test_in_flight_publication_retains_only_bound_result(tmp_path, interrupt):
    provider = _ProjectGithubProvider()
    register_provider(provider)
    with (
        closing(_project_manager(tmp_path)) as manager,
        closing(TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")) as peer,
    ):
        _issue_grant(manager)

        def interrupt_send():
            if interrupt == "cancel":
                peer.transition_task(
                    task_id="task-1", to_state=TaskLifecycleState.CANCELLED
                )
                return
            checkpoint = load_latest_project_checkpoint(peer, task_id="task-1")
            claim = peer.lifecycle_repository.acquire_project_cycle_claim(
                task_id="task-1",
                owner_id="successor",
                expected_checkpoint_id=checkpoint.checkpoint_id,
            )
            commit_project_run_checkpoint(
                peer,
                checkpoint.project_run,
                claim=claim,
                checkpoint_id="next",
                payload={},
            )
            peer.lifecycle_repository.release_project_cycle_claim(claim)

        provider.on_open_pr = interrupt_send
        result = _publish(tmp_path, manager)
        checkpoint = load_latest_project_checkpoint(peer, task_id="task-1")
        if interrupt == "cancel":
            assert result["status"] == "success"
            assert peer.get_task("task-1").state == TaskLifecycleState.CANCELLED
            _issue_grant(manager, grant_id="spare")
            assert (
                _publish(tmp_path, manager, "second")["error"]["code"]
                == "POLICY_DENIED"
            )
        else:
            assert result["error"]["code"] == "POLICY_DENIED"
            assert checkpoint.checkpoint_id == "next"
            assert not checkpoint.payload.get("project_effect_receipts")
            provider.readback = _open_pr_result()
            assert _publish(tmp_path, manager)["outputs"]["data"]["reconciled"] is True
        final = load_latest_project_checkpoint(peer, task_id="task-1")
        assert (
            len(final.payload["project_effect_receipts"])
            == provider.mutation_calls
            == 1
        )
        assert (
            sum(
                g.uses for g in load_project_policy_state(peer, task_id="task-1").grants
            )
            == 1
        )


def test_late_refusal_cannot_overwrite_reissued_approval(tmp_path):
    provider = _ProjectGithubProvider()
    register_provider(provider)
    with closing(_project_manager(tmp_path)) as manager:
        attempts = []

        def refuse(*args, **kwargs):
            if "started" in kwargs:
                attempts.append(kwargs["started"].model_copy())
            return save_project_effect_record(*args, **kwargs)

        with (
            patch.object(
                provider,
                "open_pr",
                side_effect=ToolRuntimeError(
                    "UPSTREAM_ERROR",
                    "refused",
                    {"reason_code": "github_api_error", "status_code": 422},
                ),
            ),
            patch.object(
                project_github, "save_project_effect_record", side_effect=refuse
            ),
        ):
            for grant in ("first", "second"):
                _issue_grant(manager, grant_id=grant)
                assert _publish(tmp_path, manager)["status"] == "error"

        checkpoint = load_latest_project_checkpoint(manager, task_id="task-1")
        old = attempts[0]
        failed = old.model_copy(update={"status": ProjectEffectStatus.FAILED})
        _issue_grant(manager, grant_id="first", expires_at_ms=now_ms() + 120000)

        def delayed():
            with pytest.raises(StaleProjectCycleClaim):
                save_project_effect_record(
                    manager, failed, checkpoint=checkpoint, started=old
                )

        provider.on_open_pr = delayed
        assert _publish(tmp_path, manager)["status"] == "success"
        assert provider.mutation_calls == 1


def _stop_publication(tmp_path, phase):
    manager = _project_manager(tmp_path)
    _issue_grant(manager)
    provider = _ProjectGithubProvider()
    register_provider(provider)

    def stop(**kwargs):
        os._exit(73)

    def sent():
        (tmp_path / "sent").write_text("one")
        stop()

    provider.on_open_pr = sent
    if phase == "before-commit":
        manager.lifecycle_repository._conn.set_trace_callback(
            lambda sql: (
                stop()
                if sql.startswith("UPDATE scheduled_tasks SET metadata")
                else None
            )
        )
    elif phase == "before-send":
        project_github.run_tool_spec = stop
    _publish(tmp_path, manager)


@pytest.mark.parametrize("phase", ["before-commit", "before-send", "after-send"])
def test_publication_process_loss(tmp_path, phase):
    writer = mp.get_context("spawn").Process(
        target=_stop_publication, args=(tmp_path, phase)
    )
    writer.start()
    writer.join(30)
    if writer.is_alive():
        writer.terminate()
        writer.join(10)
    assert writer.exitcode == 73
    assert (tmp_path / "sent").exists() == (phase == "after-send")
    provider = _ProjectGithubProvider()
    register_provider(provider)
    with closing(TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")) as reader:
        admitted = phase != "before-commit"
        policy = load_project_policy_state(reader, task_id="task-1")
        assert policy.grants[0].uses == admitted
        checkpoint = load_latest_project_checkpoint(reader, task_id="task-1")
        assert len(checkpoint.project_run.effect_refs) == admitted
        if admitted:
            assert (
                checkpoint.payload["project_effects"][
                    "effect:github.open_pr:open-pr-1"
                ]["status"]
                == "started"
            )
            _issue_grant(reader, grant_id="spare")
            assert _publish(tmp_path, reader)["status"] == "error"
            assert provider.mutation_calls == 0
            if phase == "after-send":
                provider.readback = _open_pr_result()
                assert _publish(tmp_path, reader)["status"] == "success"
                assert provider.mutation_calls == 0
            assert (
                load_project_policy_state(reader, task_id="task-1").grants[-1].uses == 0
            )
        else:
            assert _publish(tmp_path, reader)["status"] == "success"
            assert provider.mutation_calls == 1


def test_project_open_pr_consumes_grant_and_persists_receipt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _project_manager(tmp_path)
    _issue_grant(manager)
    provider = _ProjectGithubProvider()
    register_provider(provider)
    telemetry = _Telemetry()
    observed_at_invocation: dict[str, Any] = {}

    def observe_started_state() -> None:
        effect = load_project_effect_record(
            manager,
            task_id="task-1",
            effect_id="effect:github.open_pr:open-pr-1",
        )
        policy = load_project_policy_state(manager, task_id="task-1")
        observed_at_invocation.update(
            effect_status=effect.status if effect is not None else None,
            grant_uses=policy.grants[0].uses if policy is not None else None,
        )

    provider.on_open_pr = observe_started_state

    result = _adapter(tmp_path, manager, telemetry=telemetry).execute(
        command=_command(),
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["status"] == "success"
    assert provider.mutation_calls == 1
    output = result["outputs"]["data"]
    assert output["owner"] == _ARGS["owner"]
    assert output["repo"] == _ARGS["repo"]
    assert output["project_permission_grant_id"] == "grant-1"
    assert output["project_effect_status"] == "succeeded"
    assert observed_at_invocation == {
        "effect_status": ProjectEffectStatus.STARTED,
        "grant_uses": 1,
    }
    effect = load_project_effect_record(
        manager,
        task_id="task-1",
        effect_id="effect:github.open_pr:open-pr-1",
    )
    assert effect is not None
    assert effect.status == ProjectEffectStatus.SUCCEEDED
    assert effect.result_ref == "github:pull:openminion/test-repo-for-agent#17"
    checkpoint = load_latest_project_checkpoint(manager, task_id="task-1")
    assert checkpoint is not None
    assert effect.effect_id in checkpoint.project_run.effect_refs
    receipts = checkpoint.payload["project_effect_receipts"]
    assert receipts[effect.effect_id]["head_sha"] == _HEAD_SHA
    policy = load_project_policy_state(manager, task_id="task-1")
    assert policy is not None and policy.grants[0].uses == 1
    assert telemetry.operations[-1]["extra"]["project_run_id"]
    assert telemetry.operations[-1]["extra"]["repository_head_sha"] == _HEAD_SHA


def test_project_open_pr_denial_skips_mutation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _project_manager(tmp_path)
    provider = _ProjectGithubProvider()
    register_provider(provider)

    result = _adapter(tmp_path, manager).execute(
        command=_command(),
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == "POLICY_DENIED"
    assert result["error"]["details"]["repository_action_scope"] == _scope()
    assert provider.mutation_calls == 0


def test_newer_project_grant_supersedes_expired_matching_grant(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _project_manager(tmp_path)
    now = now_ms()
    _issue_grant(
        manager,
        grant_id="expired-grant",
        issued_at_ms=now - 2_000,
        expires_at_ms=now - 1_000,
    )
    _issue_grant(manager, grant_id="current-grant", issued_at_ms=now)
    provider = _ProjectGithubProvider()
    register_provider(provider)

    result = _adapter(tmp_path, manager).execute(
        command=_command(),
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["status"] == "success"
    policy = load_project_policy_state(manager, task_id="task-1")
    assert policy is not None
    assert [(grant.grant_id, grant.uses) for grant in policy.grants] == [
        ("expired-grant", 0),
        ("current-grant", 1),
    ]


def test_expired_only_project_grant_denies_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _project_manager(tmp_path)
    now = now_ms()
    _issue_grant(
        manager,
        grant_id="expired-grant",
        issued_at_ms=now - 2_000,
        expires_at_ms=now - 1_000,
    )
    provider = _ProjectGithubProvider()
    register_provider(provider)

    result = _adapter(tmp_path, manager).execute(
        command=_command(),
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["error"]["code"] == "POLICY_DENIED"
    assert result["error"]["details"]["reason_code"] == "expired"
    assert provider.mutation_calls == 0


def test_uncertain_open_pr_stays_started_and_reconciles_after_restart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _project_manager(tmp_path)
    _issue_grant(manager)
    provider = _ProjectGithubProvider()
    provider.return_uncertain = True
    register_provider(provider)
    command = _command()

    first = _adapter(tmp_path, manager).execute(
        command=command,
        session_id="session-1",
        trace_id="turn-1",
    )

    assert first["error"]["code"] == "UPSTREAM_ERROR"
    assert first["error"]["details"]["provider_error_code"] == "REMOTE_ERROR"
    assert first["error"]["details"]["project_effect_uncertain"] is True
    effect_id = "effect:github.open_pr:open-pr-1"
    effect = load_project_effect_record(
        manager,
        task_id="task-1",
        effect_id=effect_id,
    )
    assert effect is not None and effect.status == ProjectEffectStatus.STARTED
    assert provider.mutation_calls == 1
    manager.close()

    restarted = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    provider.return_uncertain = False
    provider.readback = _open_pr_result()
    second = _adapter(tmp_path, restarted).execute(
        command=command,
        session_id="session-1",
        trace_id="turn-2",
    )

    assert second["status"] == "success"
    assert second["outputs"]["data"]["reconciled"] is True
    assert provider.mutation_calls == 1
    effect = load_project_effect_record(
        restarted,
        task_id="task-1",
        effect_id=effect_id,
    )
    assert effect is not None and effect.status == ProjectEffectStatus.SUCCEEDED
    assert effect.verification_refs == ("github.open_pr:readback",)


@pytest.mark.parametrize("status_code", [502, 422])
@pytest.mark.parametrize("raised", [False, True], ids=["returned", "raised"])
def test_project_open_pr_only_retries_known_refusal_with_new_grant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, status_code: int, raised: bool
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _project_manager(tmp_path)
    _issue_grant(manager)
    provider = _ProjectGithubProvider()
    register_provider(provider)
    details = {
        "reason_code": "github_api_error",
        "status_code": status_code,
        "body_excerpt": "private-body",
        "detail": "private-detail",
    }
    message = "private-message"
    telemetry = _Telemetry()
    with patch.object(provider, "open_pr") as write:
        if raised:
            write.side_effect = ToolRuntimeError("UPSTREAM_ERROR", message, details)
        else:
            write.return_value = {
                "ok": False,
                "error": {
                    "code": "REMOTE_ERROR",
                    "message": message,
                    "details": details,
                },
            }
        first = _adapter(tmp_path, manager, telemetry=telemetry).execute(
            command=_command(), session_id="session-1", trace_id="turn-1"
        )
        write.assert_called_once()
    effect = load_project_effect_record(
        manager, task_id="task-1", effect_id="effect:github.open_pr:open-pr-1"
    )
    _issue_grant(manager, grant_id="spare")
    manager.close()

    restarted = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    second = _adapter(tmp_path, restarted).execute(
        command=_command(), session_id="session-1", trace_id="turn-2"
    )
    policy = load_project_policy_state(restarted, task_id="task-1")
    assert first["error"]["code"] == "UPSTREAM_ERROR"
    assert first["error"]["details"]["status_code"] == status_code
    assert "private-" not in str((first, telemetry.operations))
    assert effect is not None and policy is not None
    uses = [grant.uses for grant in policy.grants]
    if status_code == 502:
        assert effect.status == ProjectEffectStatus.STARTED
        assert first["error"]["details"]["project_effect_uncertain"] is True
        assert (
            second["error"]["details"]["reason_code"]
            == "github_open_pr_readback_not_found"
        )
        assert provider.mutation_calls == 0
        assert uses == [1, 0]
    else:
        assert effect.status == ProjectEffectStatus.FAILED
        assert first["error"]["details"]["project_effect_uncertain"] is False
        assert second["status"] == "success"
        assert provider.mutation_calls == 1
        assert uses == [1, 1]


@pytest.mark.parametrize(
    "failure",
    [
        TimeoutError("private-timeout"),
        IncompleteRead(b"private-body"),
        BadStatusLine("private-status"),
    ],
)
def test_project_open_pr_transport_loss_keeps_private_key_and_blocks_repeat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, failure: Exception
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _project_manager(tmp_path)
    _issue_grant(manager)
    provider = _ProjectGithubProvider()
    register_provider(provider)
    telemetry = _Telemetry()
    key = "private-command"
    command = _command(idempotency_key=f"  {key}  ")
    provider.on_open_pr = Mock(side_effect=failure)
    first = _adapter(tmp_path, manager, telemetry=telemetry).execute(
        command=command, session_id="session-1", trace_id="turn-1"
    )
    _issue_grant(manager, grant_id="spare")
    manager.close()

    restarted = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
    second = _adapter(tmp_path, restarted, telemetry=telemetry).execute(
        command=command, session_id="session-1", trace_id="turn-2"
    )
    assert provider.mutation_calls == 1
    assert [
        g.uses for g in load_project_policy_state(restarted, task_id="task-1").grants
    ] == [1, 0]
    effect = load_project_effect_record(
        restarted, task_id="task-1", effect_id=f"effect:github.open_pr:{key}"
    )
    assert effect is not None and effect.status == ProjectEffectStatus.STARTED
    assert first["error"]["details"]["reason_code"] == "github_api_unreachable"
    assert first["error"]["details"]["project_effect_uncertain"] is True
    public_id = f"effect:github.open_pr:sha256:{sha256(key.encode()).hexdigest()}"
    for result in (first, second):
        assert result["error"]["details"]["project_effect_id"] == public_id
    assert "private-" not in str((first, second, telemetry.operations))


def test_project_open_pr_invalid_provider_number_fails_before_completion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _project_manager(tmp_path)
    _issue_grant(manager)
    provider = _ProjectGithubProvider()
    register_provider(provider)
    telemetry = _Telemetry()
    telemetry.emit_canonical_event = Mock()
    response = _open_pr_result()
    response["data"]["number"] = True
    with patch.object(provider, "open_pr", return_value=response):
        result = _adapter(tmp_path, manager, telemetry=telemetry).execute(
            command=_command(), session_id="session-1", trace_id="turn-1"
        )
    assert result["error"]["code"] == "INVALID_RESPONSE"
    assert result["error"]["details"]["project_effect_uncertain"] is True
    events = [call.args[2] for call in telemetry.emit_canonical_event.call_args_list]
    assert "tool.execution.completed" not in events
    assert events.count("tool.execution.failed") == 1


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(None, id="non-object"),
        pytest.param({}, id="missing"),
        pytest.param({"number": 17}, id="missing-branches"),
        pytest.param({**_BRANCHES, "number": True}, id="boolean"),
        pytest.param({**_BRANCHES, "number": 0}, id="zero"),
        pytest.param({**_BRANCHES, "number": "17"}, id="numeric-text"),
        pytest.param({**_BRANCHES, "number": "bad"}, id="text"),
        pytest.param(
            {
                "number": 17,
                "head": {"ref": _ARGS["head"], "sha": "def5678"},
                "base": {"ref": _ARGS["base"]},
            },
            id="stale-sha",
        ),
        pytest.param(
            {
                "number": 17,
                "head": {"ref": _ARGS["head"], "sha": _HEAD_SHA},
                "base": {"ref": "dev"},
            },
            id="wrong-base",
        ),
    ],
)
def test_project_open_pr_malformed_rest_success_stays_started(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, row: Any
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _project_manager(tmp_path)
    _issue_grant(manager)
    provider = GithubRestProvider()
    register_provider(provider)
    ref = {"object": {"sha": _HEAD_SHA}}
    with patch.object(provider, "_request_json", side_effect=[ref, row]) as request:
        result = _adapter(tmp_path, manager).execute(
            command=_command(), session_id="session-1", trace_id="turn-1"
        )
        assert request.call_args.kwargs["method"] == "POST"
    effect = load_project_effect_record(
        manager, task_id="task-1", effect_id="effect:github.open_pr:open-pr-1"
    )
    assert result["status"] == "error"
    assert result["error"]["details"]["project_effect_uncertain"] is True
    assert effect is not None and effect.status == ProjectEffectStatus.STARTED
    assert effect.result_ref is None


def test_missing_command_id_uses_exact_action_scope_as_stable_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _project_manager(tmp_path)
    _issue_grant(manager)
    register_provider(_ProjectGithubProvider())

    result = _adapter(tmp_path, manager).execute(
        command=_command(idempotency_key=""),
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["status"] == "success"
    effect_id = f"effect:github.open_pr:{_scope()}"
    effect = load_project_effect_record(
        manager,
        task_id="task-1",
        effect_id=effect_id,
    )
    assert effect is not None and effect.idempotency_key == _scope()


def test_changed_head_sha_blocks_stale_open_pr_replay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    manager = _project_manager(tmp_path)
    _issue_grant(manager)
    provider = _ProjectGithubProvider()
    provider.return_uncertain = True
    register_provider(provider)
    command = _command()
    _adapter(tmp_path, manager).execute(
        command=command,
        session_id="session-1",
        trace_id="turn-1",
    )
    provider.return_uncertain = False
    provider.head_sha = "def5678"

    result = _adapter(tmp_path, manager).execute(
        command=command,
        session_id="session-1",
        trace_id="turn-2",
    )

    assert result["error"]["code"] == "INVALID_REQUEST"
    assert result["error"]["details"]["reason_code"] == "precondition_refs_changed"
    assert provider.mutation_calls == 1


def test_non_project_open_pr_keeps_existing_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    provider = _ProjectGithubProvider()
    register_provider(provider)
    manager = _project_manager(tmp_path)

    result = _adapter(tmp_path, manager).execute(
        command={"tool_name": "github.open_pr", "args": dict(_ARGS)},
        session_id="session-1",
        trace_id="turn-1",
    )

    assert result["status"] == "needs_user"
    assert result["error"]["code"] == "CONFIRM_REQUIRED"
    assert provider.mutation_calls == 0
