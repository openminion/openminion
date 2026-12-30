from contextlib import closing, contextmanager
from hashlib import sha256
from http.client import BadStatusLine
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from openminion.modules.task import TaskManager
from openminion.modules.task.project.effects import ProjectEffectRecord
from openminion.modules.task.project.github import github_effect_confirmed
from openminion.modules.task.project.policy import (
    consume_project_permission_grant,
    issue_project_permission_grant,
    load_project_policy_state,
    save_project_policy_state,
)
from openminion.modules.task.project.reports import build_project_report_from_task
from openminion.tools.github.providers import provider_registry, register_provider

from ..project_effects import checkpoint_writes
from . import test_project_merge_pr as merge
from . import test_project_open_pr as opening
from . import test_project_release_actions as release
from . import test_project_update_pr as update


_ACTIONS = ("open_pr", "update_pr", "merge_pr", "dispatch_workflow", "create_release")


def _assert_execution_events(telemetry, dispatch):
    calls = telemetry.emit_canonical_event.call_args_list
    events = [call.args[2] for call in calls]
    assert events.count("tool.execution.started") == dispatch
    assert events.count("tool.execution.completed") == dispatch
    assert events.count("tool.execution.failed") == 0
    assert "private-" not in str(calls)


@contextmanager
def _publication(tmp_path, monkeypatch, action, variant=None):
    monkeypatch.setenv("OPENMINION_HOME", str(tmp_path))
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
        provider = case._ProjectGithubProvider()
        if action == "open_pr":
            command = opening._command(
                idempotency_key="" if variant == "derived" else "private-pr-key"
            )
        else:
            command = case._command()
        args = command["args"]
        scope = None
        if variant == "draft":
            args["draft"] = True
            scope = opening.github_open_pr_action_scope(
                **args, head_sha=opening._HEAD_SHA
            )
        elif variant in ("body", "both"):
            args["body"] = "Updated body"
            if variant == "body":
                args["title"] = None
            scope = update.github_update_pr_action_scope(
                **args, head_sha=update._HEAD_SHA
            )
        case._issue_grant(manager, scope=scope)
        adapter = case._adapter
        counter = "mutation_calls"
    register_provider(provider)
    try:
        yield manager, provider, adapter, command, counter
    finally:
        manager.close()
        provider_registry().reset()


def _spare_grant(manager, tool):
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


@pytest.mark.parametrize("action", _ACTIONS)
@pytest.mark.parametrize("failure", [TimeoutError, ConnectionResetError, BadStatusLine])
def test_transport_loss_after_publication(tmp_path, monkeypatch, action, failure):
    with _publication(tmp_path, monkeypatch, action) as setup:
        manager, provider, adapter, command, counter = setup
        send = getattr(provider, action)

        def lose_reply(**kwargs):
            send(**kwargs)
            raise failure("private-transport")

        with patch.object(provider, action, side_effect=lose_reply):
            first = adapter(tmp_path, manager).execute(
                command=command, session_id="session-1", trace_id="lost"
            )
        assert getattr(provider, counter) == 1
        assert "private-transport" not in str(first)
        _spare_grant(manager, f"github.{action}")
        if action == "open_pr":
            provider.readback = opening._open_pr_result()
        manager.close()

        with closing(TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")) as db:
            payload = db.get_latest_checkpoint("task-1")[1]["payload"]
            (record,) = payload["project_effects"].values()
            assert record["status"] == "started"
            assert first["error"]["details"]["reason_code"] == "github_api_unreachable"
            with patch.object(provider, action, wraps=send) as retry:
                result = adapter(tmp_path, db).execute(
                    command=command, session_id="session-1", trace_id="recover"
                )
            retry.assert_not_called()
            assert result["status"] == "success", result
            assert getattr(provider, counter) == 1
            grants = load_project_policy_state(db, task_id="task-1").grants
            assert [grant.uses for grant in grants] == [1, 0]


@pytest.fixture(params=_ACTIONS)
def replay(request, tmp_path, monkeypatch):
    action, variant = (
        request.param if isinstance(request.param, tuple) else (request.param, None)
    )
    tool = f"github.{action}"
    with _publication(tmp_path, monkeypatch, action, variant) as setup:
        manager, provider, adapter, command, counter = setup
        telemetry = opening._Telemetry()
        telemetry.emit_canonical_event = Mock()
        first = adapter(tmp_path, manager, telemetry=telemetry).execute(
            command=command, session_id="session-1", trace_id="turn-1"
        )
        assert first["status"] == "success", first
        _assert_execution_events(telemetry, dispatch=1)
        assert getattr(provider, counter) == 1
        if action == "open_pr":
            provider.readback = opening._open_pr_result()
        _spare_grant(manager, tool)
        cid, checkpoint = manager.get_latest_checkpoint("task-1")
        payload = checkpoint["payload"]
        (key,) = payload["project_effects"]
        if action == "open_pr" and not variant:
            assert key == f"effect:github.open_pr:{command['idempotency_key']}"

        def reopen():
            manager.save_checkpoint("task-1", cid, checkpoint)
            manager.close()
            return closing(TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db"))

        def check_report(db, confirmed):
            with (
                patch.object(provider_registry(), "default") as resolve,
                patch.object(opening.ToolAdapter, "execute") as dispatch,
                checkpoint_writes(db, 0),
            ):
                report = build_project_report_from_task(db, task_id="task-1")
            resolve.assert_not_called()
            dispatch.assert_not_called()
            assert getattr(provider, counter) == 1
            grants = load_project_policy_state(db, task_id="task-1").grants
            assert [g.uses for g in grants] == [1, 0]
            assert db.get_latest_checkpoint("task-1") == (cid, checkpoint)
            display = key
            if action == "open_pr" and (not variant or not confirmed):
                raw = key.removeprefix("effect:github.open_pr:")
                digest = sha256(raw.encode()).hexdigest()
                display = f"effect:github.open_pr:sha256:{digest}"
                assert raw not in report.model_dump_json()
            assert report.project_run.effect_refs == (display,)
            assert report.completed_effect_refs == ((display,) if confirmed else ())
            assert report.uncertain_effect_refs == (() if confirmed else (display,))

        def inspect(confirmed):
            with reopen() as db:
                check_report(db, confirmed)

        def repeat(
            *,
            saves: int = 0,
            policy=None,
            uncertain=False,
            denied=False,
            exhausted=False,
        ) -> dict[str, Any]:
            if denied:
                _deny(manager, tool)
            if exhausted:
                consume_project_permission_grant(
                    manager, task_id="task-1", grant_id="spare"
                )
            with reopen() as db:
                if uncertain:
                    check_report(db, False)
                telemetry = opening._Telemetry()
                telemetry.emit_canonical_event = Mock()
                with (
                    checkpoint_writes(db, saves),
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
                write.assert_not_called()
                assert getattr(provider, counter) == 1
                _assert_execution_events(telemetry, dispatch=0)
            with closing(
                TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")
            ) as db:
                grants = load_project_policy_state(db, task_id="task-1").grants
                assert [g.uses for g in grants] == [1, int(exhausted)]
                current_id, after = db.get_latest_checkpoint("task-1")
                assert current_id == cid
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

        if variant == "fresh":
            checkpoint["project_run"]["effect_refs"] = []
            del payload["project_effects"][key]
            del payload["project_effect_receipts"][key]
            if action == "merge_pr":
                provider.merged = False
                provider.merge_commit_sha = ""
            if action == "create_release":
                provider.release = None
        elif variant == "started":
            _unfinished(payload, key)
        yield payload, key, provider, repeat, inspect


def _deny(manager, tool):
    policy = load_project_policy_state(manager, task_id="task-1")
    save_project_policy_state(
        manager, policy.model_copy(update={"denied_tool_names": (tool.upper(),)})
    )


def _unfinished(payload, key, status="started"):
    record = payload["project_effects"][key]
    record.update(
        status=status, result_ref=None, verification_refs=[], non_reversible_reason=None
    )
    del payload["project_effect_receipts"][key]
    return record


def _assert_project_denied(repeat):
    with patch.object(
        provider_registry(), "default", wraps=provider_registry().default
    ) as resolve:
        result = repeat(denied=True)
    resolve.assert_not_called()
    assert result["error"]["code"] == "POLICY_DENIED"
    assert result["error"]["details"]["reason_code"] == "denied"
    assert "private-" not in str(result)
    assert "repository_action_scope" not in str(result)


def test_project_denial_on_replay(replay):
    _, _, _, repeat, _ = replay
    _assert_project_denied(repeat)


@pytest.mark.parametrize(
    "replay", [(action, "fresh") for action in _ACTIONS], indirect=True
)
def test_project_denial_before_preflight(replay):
    _, _, _, repeat, _ = replay
    _assert_project_denied(repeat)


@pytest.mark.parametrize(
    "replay", [(action, "fresh") for action in _ACTIONS], indirect=True
)
def test_exhausted_grants_block_fresh_write(replay):
    _, _, _, repeat, _ = replay
    error = repeat(exhausted=True)["error"]
    assert error["code"] == "POLICY_DENIED"
    assert error["details"]["reason_code"] == "expired"


def test_project_denial_before_readback(replay):
    payload, key, _, repeat, _ = replay
    _unfinished(payload, key)
    _assert_project_denied(repeat)


@pytest.mark.parametrize("started", [True, False])
def test_exhausted_grants_allow_read_only_replay(replay, started):
    payload, key, _, repeat, _ = replay
    if started:
        _unfinished(payload, key)
    assert repeat(exhausted=True, saves=int(started))["status"] == "success"


@pytest.mark.parametrize(
    "replay,method",
    [
        ("open_pr", "find_open_pr"),
        ("update_pr", "read_update_pr"),
        ("merge_pr", "read_merge_pr"),
        ("dispatch_workflow", "read_dispatch_workflow"),
        ("create_release", "read_release"),
    ],
    indirect=["replay"],
)
def test_project_denial_during_readback(replay, method, tmp_path):
    payload, key, provider, repeat, _ = replay
    record = _unfinished(payload, key)
    read = getattr(provider, method)

    def revoke(**kwargs):
        result = read(**kwargs)
        with closing(TaskManager.for_lifecycle_db(db_path=tmp_path / "tasks.db")) as db:
            _deny(db, record["capability_ref"])
        return result

    with patch.object(provider, method, side_effect=revoke) as lookup:
        result = repeat()
    lookup.assert_called_once()
    assert result["error"]["code"] == "POLICY_DENIED"


@pytest.mark.parametrize(
    "replay,case",
    [
        pytest.param(action, case, id=f"{action}-{case}")
        for action in _ACTIONS
        for case in ("confirmed", "conflict")
    ],
    indirect=["replay"],
)
def test_publication_inspection(replay, case):
    payload, key, _, _, inspect = replay
    if case == "conflict":
        payload["project_effects"][key]["result_ref"] += "0"
    inspect(case == "confirmed")


@pytest.mark.parametrize(
    "replay,changes,confirmed",
    [
        (("open_pr", "derived"), {}, True),
        (("open_pr", "draft"), {}, True),
        (("open_pr", "draft"), {"body": "Other"}, False),
        (("open_pr", "draft"), {"draft": False}, False),
        (("open_pr", "draft"), {"state": "closed"}, False),
        ("update_pr", {"body": "Unrequested"}, True),
        ("update_pr", {"html_url": ""}, False),
        (("update_pr", "body"), {}, True),
        (("update_pr", "body"), {"title": "Unrequested"}, True),
        (("update_pr", "body"), {"title": ""}, False),
        (("update_pr", "body"), {"body": "Other"}, False),
        (("update_pr", "both"), {}, True),
        (("update_pr", "both"), {"title": "Other"}, False),
        (("update_pr", "both"), {"body": "Other"}, False),
        ("merge_pr", {"head_sha": "def5678"}, False),
        ("create_release", {"notes": "Other"}, False),
    ],
    indirect=["replay"],
)
def test_inspection_binds_approved_content(replay, changes, confirmed):
    payload, key, _, _, inspect = replay
    payload["project_effect_receipts"][key].update(changes)
    inspect(confirmed)


@pytest.mark.parametrize("replay", ["dispatch_workflow"], indirect=True)
@pytest.mark.parametrize("missing", ["run_id", "workflow_id"])
def test_inspection_only_requires_run_id(replay, missing):
    payload, key, _, _, inspect = replay
    del payload["project_effect_receipts"][key]["run"][missing]
    inspect(missing == "workflow_id")


@pytest.mark.parametrize("replay", ["merge_pr"], indirect=True)
def test_inspection_rejects_unsupported_merge_even_when_bindings_agree(replay):
    payload, key, _, _, _ = replay
    record = payload["project_effects"][key]
    receipt = payload["project_effect_receipts"][key]
    assert github_effect_confirmed(ProjectEffectRecord.model_validate(record), receipt)
    receipt["merge_method"] = "unsupported"
    scope = record["idempotency_key"].replace("squash", "unsupported")
    record["idempotency_key"] = scope
    record["effect_id"] = f"effect:github.merge_pr:{sha256(scope.encode()).hexdigest()}"
    record["precondition_refs"][2] = "github:merge_method:unsupported"
    assert not github_effect_confirmed(
        ProjectEffectRecord.model_validate(record), receipt
    )


@pytest.mark.parametrize("replay", ["merge_pr", "dispatch_workflow"], indirect=True)
def test_inspection_binds_checks_and_inputs(replay):
    payload, key, _, _, inspect = replay
    refs = payload["project_effects"][key]["precondition_refs"]
    refs[3] = refs[3].rsplit(":", 1)[0] + ":" + "0" * 64
    inspect(False)


@pytest.mark.parametrize("state", ["completed", "recoverable", "unresolved"])
def test_replay_never_enters_the_provider_write(replay, state):
    payload, key, provider, repeat, _ = replay
    if state != "completed":
        _unfinished(payload, key)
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
    payload, key, provider, repeat, _ = replay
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
    result = repeat(uncertain=field != "actor_ref")
    assert (
        result["error"]["details"]["reason_code"] == "project_effect_identity_mismatch"
    )
    assert "private-foreign-value" not in str(result)


@pytest.mark.parametrize(
    "status", ["failed", "started", "non_reversible", "rolled_back"]
)
def test_contradictory_or_unsupported_status_is_not_replayed(replay, status):
    payload, key, _, repeat, _ = replay
    effect = payload["project_effects"][key]
    effect["status"] = status
    if status == "rolled_back":
        effect["rollback_ref"] = "fixture:undo"
    elif status == "failed":
        effect["result_ref"] = None
    elif status == "started":
        del payload["project_effect_receipts"][key]
    result = repeat(uncertain=status in ("started", "non_reversible"))
    assert (
        result["error"]["details"]["reason_code"] == "project_effect_status_unsupported"
    )


def test_missing_status_cannot_default_to_readback(replay):
    payload, key, _, repeat, _ = replay
    del _unfinished(payload, key)["status"]
    assert (
        repeat()["error"]["details"]["reason_code"]
        == "project_effect_identity_mismatch"
    )


@pytest.mark.parametrize("status", ["started", "failed"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("result_ref", "fixture:result"),
        ("rollback_ref", "fixture:rollback"),
        ("non_reversible_reason", "already published"),
        ("verification_refs", ["fixture:verified"]),
    ],
)
def test_unfinished_slot_rejects_terminal_evidence(replay, status, field, value):
    payload, key, _, repeat, _ = replay
    _unfinished(payload, key, status)[field] = value
    assert (
        repeat()["error"]["details"]["reason_code"]
        == "project_effect_status_unsupported"
    )


@pytest.mark.parametrize(
    "changes",
    [{"rollback_ref": "fixture:rollback"}, {"verification_refs": ["foreign:readback"]}],
)
def test_completed_slot_rejects_conflicting_proof(replay, changes):
    payload, key, _, repeat, _ = replay
    payload["project_effects"][key].update(changes)
    assert (
        repeat(uncertain=True)["error"]["details"]["reason_code"]
        == "project_effect_status_unsupported"
    )


def test_completed_readback_is_reusable(replay):
    payload, key, _, repeat, _ = replay
    record = payload["project_effects"][key]
    record["verification_refs"] = [f"{record['capability_ref']}:readback"]
    assert repeat()["status"] == "success"


@pytest.mark.parametrize("replay", ["dispatch_workflow"], indirect=True)
@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({}, id="valid-ambiguous"),
        {"provider_id": "foreign"},
        {"owner": "other"},
        {"repo": "other"},
        {"workflow": "other.yml"},
        {"ref": "other"},
        {"target": "pypi"},
        {"request_id": "other"},
        {"match": "exact"},
        {"run": {"run_id": 10}},
        {"run": []},
        {"run_id": 10},
    ],
)
def test_pending_workflow_requires_bound_request(replay, changes):
    payload, key, _, repeat, _ = replay
    receipt = payload["project_effect_receipts"][key]
    _unfinished(payload, key)
    receipt.update(match="ambiguous", run={}, run_id=None)
    receipt.update(changes)
    payload["project_effect_receipts"][key] = receipt
    if not changes:
        assert repeat(saves=1)["status"] == "success"
        return
    assert (
        repeat()["error"]["details"]["reason_code"]
        == "project_effect_status_unsupported"
    )


def test_invalid_receipt_is_not_an_absent_receipt(replay):
    payload, key, _, repeat, _ = replay
    payload["project_effects"][key].update(
        status="failed", result_ref=None, non_reversible_reason=None
    )
    payload["project_effect_receipts"][key] = "corrupt"
    assert (
        repeat()["error"]["details"]["reason_code"]
        == "project_effect_identity_mismatch"
    )


def test_replay_enforces_current_profile_even_with_a_custom_provider(replay):
    _, key, _, repeat, _ = replay
    policy = {"allowed_repositories": ["other/repo"]}
    if key.startswith("effect:github.merge_pr:"):
        policy = {"allow_merge": False}
    assert repeat(policy=policy)["error"]["code"] == "POLICY_DENIED"


@pytest.mark.parametrize(
    "replay",
    [(action, state) for action in _ACTIONS for state in ("fresh", "started")],
    indirect=True,
)
def test_profile_denial_before_write_or_recovery(replay):
    _, _, _, repeat, _ = replay
    policy = {"allowed_repositories": ["other/repo"]}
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
    payload, key, provider, repeat, _ = replay
    _unfinished(payload, key)
    evidence = getattr(provider, method)(args=args, ctx=None)
    with patch.object(provider, method, return_value={**evidence, "ok": False}):
        assert repeat()["error"]["code"] == "INVALID_RESPONSE"


_RECEIPT_MISMATCH = "project_effect_receipt_mismatch"
_WORKFLOW_MISMATCH = "github_workflow_result_mismatch"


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
        ("dispatch_workflow", {"run": {"workflow_id": 0}}, _RECEIPT_MISMATCH),
        ("dispatch_workflow", {"run": {"workflow_id": "7"}}, _RECEIPT_MISMATCH),
        (
            "dispatch_workflow",
            {"run_id": 11, "run": {"run_id": 11}},
            _RECEIPT_MISMATCH,
        ),
        ("dispatch_workflow", {"truncated": True}, _RECEIPT_MISMATCH),
        ("dispatch_workflow", {"match": "ambiguous"}, _RECEIPT_MISMATCH),
        ("dispatch_workflow", {"run": {"event": "push"}}, _WORKFLOW_MISMATCH),
        ("dispatch_workflow", {"run": {"head_branch": "other"}}, _WORKFLOW_MISMATCH),
        ("dispatch_workflow", {"run": {"request_id": "other"}}, _WORKFLOW_MISMATCH),
        ("dispatch_workflow", {"request_id": "other"}, _WORKFLOW_MISMATCH),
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
    payload, key, _, repeat, _ = replay
    receipt = payload["project_effect_receipts"][key]
    if not changes:
        receipt.clear()
    for field, value in changes.items():
        if field == "run":
            receipt["run"].update(value)
        else:
            receipt[field] = value

    result = repeat(uncertain=True)
    assert result["status"] == "error"
    assert result["error"]["code"] == (
        "INTERNAL_ERROR" if reason == _RECEIPT_MISMATCH else "INVALID_RESPONSE"
    )
    assert result["error"]["details"]["reason_code"] == reason


@pytest.mark.parametrize("conflict", ["missing", "result_ref", "provider_id"])
def test_completed_evidence_is_not_repaired(replay, conflict):
    payload, key, _, repeat, _ = replay
    receipts = payload["project_effect_receipts"]
    if conflict == "missing":
        del receipts[key]
    elif conflict == "result_ref":
        payload["project_effects"][key]["result_ref"] += "0"
    else:
        receipts[key]["provider_id"] = "foreign"
    expected = "missing" if conflict == "missing" else "mismatch"
    assert (
        repeat(uncertain=True)["error"]["details"]["reason_code"]
        == f"project_effect_receipt_{expected}"
    )
