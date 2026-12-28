from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from openminion.modules.task import TaskManager
from openminion.modules.task.project.policy import (
    issue_project_permission_grant,
    load_project_policy_state,
)
from openminion.tools.github.providers import provider_registry, register_provider

from . import test_project_merge_pr as merge
from . import test_project_open_pr as opening
from . import test_project_release_actions as release
from . import test_project_update_pr as update


@pytest.fixture(
    params=["open_pr", "update_pr", "merge_pr", "dispatch_workflow", "create_release"]
)
def replay(request, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
    action = request.param
    tool = f"github.{action}"
    provider_registry().reset()
    if action in {"dispatch_workflow", "create_release"}:
        manager = release._manager(tmp_path)
        provider = release._Provider()
        if action == "dispatch_workflow":
            args = release._WORKFLOW_ARGS
            command = release._command(tool, args, "dispatch-1")
            scope = release.github_workflow_action_scope(args)
            counter = "workflow_mutations"
        else:
            args = release._RELEASE_ARGS
            command = release._command(tool, args, "release-1")
            scope = release.github_release_action_scope(args)
            counter = "release_mutations"
        release._grant(manager, tool, scope)
        adapter = release._adapter
    else:
        case = {"open_pr": opening, "update_pr": update, "merge_pr": merge}[action]
        manager = case._project_manager(tmp_path)
        case._issue_grant(manager)
        provider = case._ProjectGithubProvider()
        command = case._command()
        adapter = case._adapter
        counter = "mutation_calls"
    register_provider(provider)
    try:
        first = adapter(tmp_path, manager).execute(
            command=command, session_id="session-1", trace_id="turn-1"
        )
        assert first["status"] == "success", first
        assert getattr(provider, counter) == 1
        if action == "open_pr":
            provider.readback = opening._open_pr_result()
        (grant,) = load_project_policy_state(manager, task_id="task-1").grants
        issue_project_permission_grant(
            manager,
            task_id="task-1",
            grant_id="spare",
            tool_name=tool,
            scope=grant.scope,
            expires_at_ms=grant.expires_at_ms,
            max_uses=1,
            destructive_allowed=grant.destructive_allowed,
        )
        cid, checkpoint = manager.get_latest_checkpoint("task-1")
        payload = checkpoint["payload"]
        (key,) = payload["project_effects"]

        def repeat(*, saves: int = 0, policy=None) -> dict[str, Any]:
            manager.save_checkpoint("task-1", cid, checkpoint)
            manager.close()
            db = TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
            try:
                telemetry = opening._Telemetry()
                telemetry.emit_canonical_event = Mock()
                with (
                    patch.object(
                        db, "save_checkpoint", wraps=db.save_checkpoint
                    ) as save,
                    patch.object(
                        provider,
                        action,
                        side_effect=AssertionError("replay entered provider write"),
                    ) as write,
                ):
                    current = adapter(tmp_path, db, telemetry=telemetry)
                    if policy is not None:
                        current.agent_profile = SimpleNamespace(
                            provider_config_overrides={"github": policy}
                        )
                    result = current.execute(
                        command=command, session_id="session-1", trace_id="turn-2"
                    )
                assert (
                    write.call_count,
                    getattr(provider, counter),
                    save.call_count,
                ) == (0, 1, saves)
                events = [
                    call.args[2]
                    for call in telemetry.emit_canonical_event.call_args_list
                ]
                assert "tool.execution.started" not in events
                grants = load_project_policy_state(db, task_id="task-1").grants
                assert [g.uses for g in grants] == [1, 0]
                _, after = db.get_latest_checkpoint("task-1")
                if not saves:
                    assert after == checkpoint
                else:
                    assert (
                        after["payload"]["project_effects"][key]["status"]
                        == "succeeded"
                    )
                completed = [
                    event
                    for event in telemetry.operations
                    if event["operation"] == "completed"
                ]
                if result["status"] == "success":
                    (event,) = completed
                    assert (event["session_id"], event["turn_id"]) == (
                        "session-1",
                        "turn-2",
                    )
                    assert (
                        event["extra"]["project_effect_id"]
                        == first["outputs"]["data"]["project_effect_id"]
                    )
                    assert [e["operation"] for e in telemetry.operations].count(
                        "invoke"
                    ) == 1
                    assert result["outputs"]["source"] == first["outputs"]["source"]
                    assert result["outputs"]["data"]["reconciled"] is True
                    assert (
                        result["outputs"]["data"]["project_effect_status"]
                        == "succeeded"
                    )
                    assert result.keys() == first.keys()
                else:
                    assert not completed
                return result
            finally:
                db.close()

        yield payload, key, provider, repeat
    finally:
        provider_registry().reset()


@pytest.mark.parametrize("state", ["completed", "recoverable", "unresolved"])
def test_replay_never_enters_the_provider_write(replay, state):
    payload, key, provider, repeat = replay
    if state != "completed":
        payload["project_effects"][key].update(
            status="started",
            result_ref=None,
            verification_refs=[],
            non_reversible_reason=None,
        )
        del payload["project_effect_receipts"][key]
    if state == "unresolved":
        if isinstance(provider, opening._ProjectGithubProvider):
            provider.readback = None
        elif isinstance(provider, update._ProjectGithubProvider):
            provider.title = "Original title"
        elif isinstance(provider, merge._ProjectGithubProvider):
            provider.merged = False
            provider.merge_commit_sha = ""
        else:
            provider.workflow_match = "not_found"
            provider.release = None
        assert repeat()["error"]["code"] == "UPSTREAM_ERROR"
    else:
        result = repeat(saves=int(state == "recoverable"))
        assert result["status"] == "success", result


@pytest.mark.parametrize(
    "field",
    [
        "task_id",
        "effect_id",
        "capability_ref",
        "actor_ref",
        "idempotency_key",
        "missing",
        "orphan",
        "malformed",
        "empty_slot",
    ],
)
def test_wrong_slot_cannot_consume_a_spare_grant(replay, field):
    payload, key, provider, repeat = replay
    effects = payload["project_effects"]
    if field in {"missing", "orphan"}:
        del effects[key]
        if field == "missing":
            del payload["project_effect_receipts"][key]
    elif field == "malformed":
        effects[key] = {"status": "started"}
    elif field == "empty_slot":
        effects[key] = None
    else:
        effects[key][field] = "private-foreign-value"
    if field == "idempotency_key":
        if isinstance(provider, release._Provider):
            provider.release = None
        if isinstance(provider, merge._ProjectGithubProvider):
            provider.merged = False
            provider.merge_commit_sha = ""
    result = repeat()
    assert (
        result["error"]["details"]["reason_code"] == "project_effect_identity_mismatch"
    )
    assert "private-foreign-value" not in str(result)


@pytest.mark.parametrize(
    "status", ["failed", "started", "non_reversible", "rolled_back"]
)
def test_contradictory_or_unsupported_status_is_not_replayed(replay, status):
    payload, key, _, repeat = replay
    effect = payload["project_effects"][key]
    effect["status"] = status
    if status == "rolled_back":
        effect["rollback_ref"] = "fixture:undo"
    elif status == "failed":
        effect["result_ref"] = None
    elif status == "started":
        del payload["project_effect_receipts"][key]
    assert (
        repeat()["error"]["details"]["reason_code"]
        == "project_effect_status_unsupported"
    )


def test_invalid_receipt_is_not_an_absent_receipt(replay):
    payload, key, _, repeat = replay
    payload["project_effects"][key].update(
        status="failed", result_ref=None, non_reversible_reason=None
    )
    payload["project_effect_receipts"][key] = "corrupt"
    assert (
        repeat()["error"]["details"]["reason_code"]
        == "project_effect_identity_mismatch"
    )


def test_replay_enforces_current_profile_even_with_a_custom_provider(replay):
    _, key, _, repeat = replay
    policy = {"allowed_repositories": ["other/repo"]}
    if key.startswith("effect:github.merge_pr:"):
        policy = {"allow_merge": False}
    assert repeat(policy=policy)["error"]["code"] == "POLICY_DENIED"


@pytest.mark.parametrize(
    ("replay", "method", "args"),
    [
        ("update_pr", "read_update_pr", update._ARGS),
        ("merge_pr", "read_merge_pr", merge._ARGS),
        ("dispatch_workflow", "read_dispatch_workflow", release._WORKFLOW_ARGS),
        ("create_release", "read_release", release._RELEASE_ARGS),
    ],
    indirect=["replay"],
)
def test_failed_readback_cannot_confirm_a_write(replay, method, args):
    payload, key, provider, repeat = replay
    payload["project_effects"][key].update(
        status="started", result_ref=None, non_reversible_reason=None
    )
    del payload["project_effect_receipts"][key]
    evidence = getattr(provider, method)(args=args, ctx=None)
    with patch.object(provider, method, return_value={**evidence, "ok": False}):
        assert repeat()["error"]["code"] == "INVALID_RESPONSE"


_RECEIPT_MISMATCH = "project_effect_receipt_mismatch"


@pytest.mark.parametrize(
    ("replay", "changes", "reason"),
    [
        ("open_pr", {}, _RECEIPT_MISMATCH),
        ("open_pr", {"number": 18}, _RECEIPT_MISMATCH),
        ("open_pr", {"number": True}, _RECEIPT_MISMATCH),
        ("open_pr", {"number": 0}, _RECEIPT_MISMATCH),
        ("open_pr", {"number": -1}, _RECEIPT_MISMATCH),
        ("open_pr", {"number": "17"}, _RECEIPT_MISMATCH),
        ("open_pr", {"owner": "other"}, _RECEIPT_MISMATCH),
        ("open_pr", {"repo": "other"}, _RECEIPT_MISMATCH),
        ("open_pr", {"head": "other"}, _RECEIPT_MISMATCH),
        ("open_pr", {"base": "other"}, _RECEIPT_MISMATCH),
        ("open_pr", {"head_sha": "def5678"}, _RECEIPT_MISMATCH),
        ("open_pr", {"head_sha": ""}, _RECEIPT_MISMATCH),
        ("open_pr", {"draft": True}, _RECEIPT_MISMATCH),
        ("update_pr", {"title": "Other"}, "github_update_pr_result_mismatch"),
        ("update_pr", {"state": "closed"}, "github_update_pr_result_mismatch"),
        ("update_pr", {"body": None}, _RECEIPT_MISMATCH),
        ("update_pr", {"number": "17"}, _RECEIPT_MISMATCH),
        ("merge_pr", {"merged": False}, _RECEIPT_MISMATCH),
        ("merge_pr", {"merged": 1}, _RECEIPT_MISMATCH),
        ("merge_pr", {"number": "17"}, _RECEIPT_MISMATCH),
        ("merge_pr", {"merge_commit_sha": "other123"}, _RECEIPT_MISMATCH),
        ("merge_pr", {"number": 18}, "github_merge_pr_result_mismatch"),
        ("merge_pr", {"merge_method": "merge"}, "github_merge_pr_result_mismatch"),
        ("dispatch_workflow", {"run_id": 11}, _RECEIPT_MISMATCH),
        ("dispatch_workflow", {"run": {"run_id": 11}}, _RECEIPT_MISMATCH),
        ("dispatch_workflow", {"run": {"workflow_id": False}}, _RECEIPT_MISMATCH),
        (
            "dispatch_workflow",
            {"run_id": 11, "run": {"run_id": 11}},
            _RECEIPT_MISMATCH,
        ),
        ("dispatch_workflow", {"truncated": True}, _RECEIPT_MISMATCH),
        ("dispatch_workflow", {"match": "ambiguous"}, _RECEIPT_MISMATCH),
        (
            "dispatch_workflow",
            {"request_id": "other"},
            "github_workflow_result_mismatch",
        ),
        ("create_release", {"release_id": 18}, _RECEIPT_MISMATCH),
        ("create_release", {"release_id": 0}, _RECEIPT_MISMATCH),
        ("create_release", {"release_id": True}, _RECEIPT_MISMATCH),
        ("create_release", {"tag": "other"}, "github_release_result_mismatch"),
        (
            "create_release",
            {"tag_sha": "b" * 40},
            "github_release_result_mismatch",
        ),
        ("create_release", {"draft": False}, "github_release_result_mismatch"),
        ("create_release", {"prerelease": 1}, "github_release_result_mismatch"),
    ],
    indirect=["replay"],
)
def test_rejects_inconsistent_receipt(replay, changes, reason):
    payload, key, _, repeat = replay
    receipt = payload["project_effect_receipts"][key]
    if not changes:
        receipt.clear()
    for field, value in changes.items():
        if field == "run":
            receipt["run"].update(value)
        else:
            receipt[field] = value

    result = repeat()
    assert result["status"] == "error"
    assert result["error"]["code"] == (
        "INTERNAL_ERROR" if reason == _RECEIPT_MISMATCH else "INVALID_RESPONSE"
    )
    assert result["error"]["details"]["reason_code"] == reason


@pytest.mark.parametrize("conflict", ["missing", "result_ref", "provider_id"])
def test_completed_evidence_is_not_repaired(replay, conflict):
    payload, key, _, repeat = replay
    receipts = payload["project_effect_receipts"]
    if conflict == "missing":
        del receipts[key]
    elif conflict == "result_ref":
        payload["project_effects"][key]["result_ref"] += "0"
    else:
        receipts[key]["provider_id"] = "foreign"
    expected = "missing" if conflict == "missing" else "mismatch"
    assert (
        repeat()["error"]["details"]["reason_code"]
        == f"project_effect_receipt_{expected}"
    )
