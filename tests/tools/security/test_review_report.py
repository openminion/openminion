from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from openminion.base.config import OpenMinionConfig, save_config
from openminion.cli.parser.base import build_parser
from openminion.modules.brain.loop.tools.messages import action_result_to_tool_message
from openminion.modules.brain.schemas import ActionError, ActionResult
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.tools.security.plugin import _h_publish_report, _h_review_report
from openminion.tools.security.review import (
    render_security_report,
    render_security_review,
    render_security_review_summary,
)
from openminion.tools.security.review_schemas import SecurityReviewArgs
from tests._csc_fixtures import _csc_install_default_agent
from tests.tools.security.test_audit_report import (
    _publish_args,
    _scan,
    _store_scan,
    audit_context as audit_context,
)


def _source(ctx, revision, *, finding_ids=("F-1",), author="researcher", evidence=None):
    ctx.agent_id = author
    ctx.trace_id = f"{author}-trace"
    ctx.tool_name = "security.publish_report"
    scan = _scan(check="code", revision=revision)
    evidence_ref = _store_scan(ctx, scan)
    findings = [
        {
            "finding_id": finding_id,
            "basis": "manual",
            "disposition": "candidate",
            "title": "Synthetic validation issue",
            "category": "validation",
            "severity": "medium",
            "confidence": "high",
            "description": "The fixture accepts an invalid value.",
            "locations": [{"path": "app.py", "line": 1}],
            "evidence_summary": (evidence or {}).get(
                finding_id, "Observed the approved fixture's invalid-value case."
            ),
        }
        for finding_id in finding_ids
    ]
    result = _h_publish_report(
        _publish_args(
            revision=revision, refs={"code": evidence_ref}, findings=findings
        ),
        ctx,
    )
    return result["report_ref"]


def _reviewer(ctx, **changes):
    return replace(
        ctx,
        agent_id="reviewer",
        session_id="review-session",
        trace_id="review-trace",
        tool_name="security.review_report",
        artifacts=[],
        **changes,
    )


def _decision(finding_id="F-1", decision="accepted"):
    item = {
        "finding_id": finding_id,
        "decision": decision,
        "rationale": "Independent fixture review.",
    }
    if decision == "accepted":
        item.update(
            remediation_objective="Reject invalid fixture input.",
            verification_criteria=[
                "The regression fails before and passes after repair."
            ],
        )
    elif decision == "needs_more_evidence":
        item["evidence_requests"] = ["Supply the approved reproduction."]
    return item


def _initial(ref, decisions=None):
    return {
        "review_kind": "initial",
        "report_ref": ref,
        "finding_reviews": decisions or [_decision()],
        "summary": "Independent source review.",
    }


def _followup(prior_ref, rescan_ref, **changes):
    return {
        "review_kind": "follow_up",
        "prior_review_ref": prior_ref,
        "rescan_report_ref": rescan_ref,
        "closure_reviews": [
            {
                "finding_id": "F-1",
                "outcome": "resolved",
                "rationale": "The complete rescan and regression support closure.",
            }
        ],
        "new_finding_reviews": [],
        "summary": "Reviewed the patched revision.",
        **changes,
    }


def _read(ctx, ref):
    return json.loads(ctx.artifactctl.read_bytes(ref))


def _rewrite(ctx, ref, update, **meta_changes):
    payload = _read(ctx, ref)
    update(payload)
    metadata = ctx.artifactctl.get(ref)
    return ctx.artifactctl.ingest_bytes(
        data=json.dumps(payload).encode(),
        mime="application/json",
        session_id=meta_changes.get("session_id", metadata.session_id),
        agent_id=meta_changes.get("agent_id", metadata.agent_id),
        trace_id=meta_changes.get("trace_id", metadata.trace_id),
        meta=meta_changes.get("meta", metadata.meta_json),
    ).ref


@pytest.mark.parametrize("decision", ["accepted", "rejected", "needs_more_evidence"])
def test_one_evidence_response_preserves_settled_decisions(audit_context, decision):
    ctx, revision = audit_context
    ids = ("F-1", "F-2")
    source = _source(ctx, revision, finding_ids=ids)
    initial = _initial(source, [_decision(), _decision("F-2", "needs_more_evidence")])
    prior = _h_review_report(initial, _reviewer(ctx))["review_ref"]
    before = ctx.artifactctl.read_bytes(prior)
    refreshed = _source(
        ctx,
        revision,
        finding_ids=ids,
        evidence={"F-2": "The empty display name was accepted."},
    )
    response = dict(
        _initial(refreshed, [_decision("F-2", decision)]), prior_review_ref=prior
    )
    result = _h_review_report(response, _reviewer(ctx))
    saved = _read(ctx, result["review_ref"])
    assert saved["finding_reviews"] == [_decision(), _decision("F-2", decision)]
    assert prior in saved["evidence_refs"] and saved["source_report_ref"] == refreshed
    assert result["accepted_count"] == (2 if decision == "accepted" else 1)
    assert before == ctx.artifactctl.read_bytes(prior)
    text = render_security_review(ctx.artifactctl, result["review_ref"])
    assert prior in text and refreshed in text
    assert "source_only" in text and (
        "unverified" in text.split("## Finding F-2")[1]
    ) == (decision != "accepted")
    with pytest.raises(ToolRuntimeError, match="one evidence response"):
        _h_review_report(
            dict(response, prior_review_ref=result["review_ref"]), _reviewer(ctx)
        )


@pytest.mark.parametrize(
    "invalid",
    [
        "unchanged",
        "padded",
        "blank",
        "foreign_author",
        "revision",
        "settled",
        "substitute",
        "reviewer",
        "extra_decision",
    ],
)
def test_evidence_response_rejects_unrelated_evidence(audit_context, invalid):
    ctx, revision = audit_context
    ids = ("F-1", "F-2")
    source = _source(ctx, revision, finding_ids=ids)
    prior = _h_review_report(
        _initial(source, [_decision(), _decision("F-2", "needs_more_evidence")]),
        _reviewer(ctx),
    )
    evidence = {} if invalid == "unchanged" else {"F-2": "Additional form evidence."}
    if invalid == "padded":
        evidence["F-2"] = "  Observed the approved fixture's invalid-value case. "
    if invalid == "settled":
        evidence["F-1"] = "Replaced settled evidence."
    refreshed = _source(
        ctx,
        "b" * 40 if invalid == "revision" else revision,
        author="other" if invalid == "foreign_author" else "researcher",
        finding_ids=ids,
        evidence=evidence,
    )
    if invalid == "blank":
        refreshed = _rewrite(
            ctx, refreshed, lambda p: p["findings"][1].update(evidence_summary="  ")
        )
    if invalid == "substitute":
        refreshed = _rewrite(
            ctx, refreshed, lambda p: p["findings"][1].update(title="Different finding")
        )
    reviewer = _reviewer(ctx)
    if invalid == "reviewer":
        reviewer.agent_id = "other"
    response = _initial(refreshed, [_decision("F-2")])
    if invalid == "extra_decision":
        response["finding_reviews"].append(_decision())
    with pytest.raises(ToolRuntimeError):
        _h_review_report(dict(response, prior_review_ref=prior["review_ref"]), reviewer)
    assert not reviewer.artifacts


def test_blank_manual_evidence_cannot_be_published_or_reviewed(audit_context):
    ctx, revision = audit_context
    with pytest.raises(ValidationError, match="manual findings require"):
        _source(ctx, revision, evidence={"F-1": "  "})
    saved = _rewrite(
        ctx,
        _source(ctx, revision),
        lambda p: p["findings"][0].update(evidence_summary="  "),
    )
    with pytest.raises(ToolRuntimeError, match="invalid schema"):
        _h_review_report(_initial(saved), _reviewer(ctx))


@pytest.mark.parametrize(
    "change",
    [
        {"rationale": " "},
        {"remediation_objective": " "},
        {"verification_criteria": ["valid", " "]},
        {"evidence_requests": [" "]},
    ],
)
def test_review_decisions_require_nonblank_guidance(change):
    decision = "needs_more_evidence" if "evidence_requests" in change else "accepted"
    args = _initial(
        "artifact://sha256/" + "a" * 64, [dict(_decision(decision=decision), **change)]
    )
    with pytest.raises(ValidationError):
        SecurityReviewArgs.model_validate(args)


def test_review_terminal_events_bind_call_and_report_without_prose(
    audit_context, tmp_path
):
    import time
    from openminion.modules.brain.adapters.tool.results import run_tool_spec
    from openminion.modules.telemetry.invocation_inspection import (
        read_safe_invocation_event_rows,
    )
    from openminion.modules.telemetry.service import TelemetryCtl, TelemetryService
    from openminion.modules.tool import ToolSpec

    ctx, revision = audit_context
    source = _source(ctx, revision)
    reviewer = _reviewer(ctx)
    service = TelemetryService(
        str(tmp_path / "cas" / "events.db"), include_local_content=True
    )
    ctl = TelemetryCtl(service)
    reviewer.telemetryctl = ctl
    ctl.bind_execution(
        reviewer.session_id,
        reviewer.trace_id,
        invocation_id="invocation",
        execution_id="review-exec",
        agent_id="reviewer",
    )
    spec = ToolSpec(
        name=reviewer.tool_name,
        args_model=SecurityReviewArgs,
        min_scope="READ_ONLY",
        handler=_h_review_report,
    )

    def execute(ref, call):
        reviewer.tool_call_id = call
        return run_tool_spec(
            spec=spec,
            validated_args=dict(_initial(ref), summary="secret-canary"),
            context=reviewer,
            start_time=time.monotonic(),
            background_write_authorized=False,
            tool_name=spec.name,
        )

    try:
        review = execute(source, "review")["outputs"]["review_ref"]
        with pytest.raises(ToolRuntimeError):
            execute(review, "wrong-producer")
        rows = read_safe_invocation_event_rows(service, "invocation")
        persisted = service._store.fetch_session_events(reviewer.session_id)
    finally:
        service.close_sync()
    assert "secret-canary" not in str(persisted)
    assert "Reject invalid fixture" not in str(persisted)
    assert [row["tool_call_id"] for row in rows] == [
        "review",
        "review",
        "wrong-producer",
        "wrong-producer",
    ]
    assert [row["event_type"] for row in rows] == [
        "tool.execution.started",
        "tool.execution.completed",
        "tool.execution.started",
        "tool.execution.failed",
    ]
    assert rows[1]["source_report_ref"] == source and rows[1]["artifact_refs"] == [
        review
    ]
    assert rows[3]["error_code"] == "INVALID_ARGUMENT"


def test_report_summary_counts_dispositions_without_finding_fields(audit_context):
    ctx, revision = audit_context
    source = _source(ctx, revision, finding_ids=("private-id", "other"))

    def mark_rejected(report):
        report["findings"][1].update(disposition="rejected", severity="private-rating")

    report = _rewrite(ctx, source, mark_rejected)
    summary = render_security_report(ctx.artifactctl, report, summary=True)
    assert "Report findings: 1 candidate, 1 rejected" in summary
    assert "private-id" not in summary and "private-rating" not in summary


@pytest.mark.parametrize("status", ["blocked", "partial"])
def test_report_summary_keeps_incomplete_coverage(audit_context, status):
    ctx, revision = audit_context
    ctx.agent_id = "author"
    ctx.trace_id = "report-trace"
    ctx.tool_name = "security.publish_report"
    failed = _scan(check="dependencies", revision=revision, status="failed")
    refs = {"dependencies": _store_scan(ctx, failed)}
    if status == "partial":
        scan = _scan(check="code", revision=revision, truncated=True, finding=True)
        scan.total_findings = 3
        refs["code"] = _store_scan(ctx, scan)
    args = _publish_args(revision=revision, refs=refs, summary="private-note")
    ref = _h_publish_report(args, ctx)["report_ref"]
    summary = render_security_report(ctx.artifactctl, ref, summary=True)
    assert f"Coverage: {status}" in summary
    assert "dependencies: failed, 0/0 returned, truncated: no" in summary
    assert "Report findings: 0 candidate, 0 rejected" in summary
    assert "private-note" not in summary and "EXEC_ERROR" not in summary
    if status == "partial":
        assert "code: completed, 1/3 returned, truncated: yes" in summary


def test_export_saved_review(audit_context, capsys, tmp_path):
    ctx, revision = audit_context
    source = _source(ctx, revision, finding_ids=("F-1", "F-2", "F-3"))
    args = _initial(
        source,
        [
            _decision(),
            _decision("F-2", "rejected"),
            _decision("F-3", "needs_more_evidence"),
        ],
    )
    args["limitations"] = (
        "Source only.\n``` ![image](https://example.invalid) \x1btoken=private"
    )
    ref = _h_review_report(args, _reviewer(ctx))["review_ref"]
    original = ctx.artifactctl.read_bytes(ref)
    config = OpenMinionConfig()
    _csc_install_default_agent(config, provider="echo")
    config_path = str(tmp_path / "config.json")
    save_config(config, config_path)
    parser = build_parser(selected_command="export")
    command = parser.parse_args(
        ["--config", config_path, "export", "security-review", "--review-ref", ref]
    )
    assert command.handler(command) == 0
    output = capsys.readouterr().out
    assert output.startswith("# Source security review — mixed")
    assert ref in output and source in output and revision in output
    assert "```` Source only. ``` ![image]" in output
    assert (
        "private" not in output
        and "\x1b" not in output
        and "review-trace" not in output
    )
    assert "Synthetic validation issue" in output and "app.py:1" in output
    assert "Reject invalid fixture input." in output and "regression fails" in output
    assert output.count("Suggested fix") == 1
    assert "F-2 — rejected" in output and "F-3 — needs_more_evidence" in output
    assert "Supply the approved reproduction." in output
    assert ctx.artifactctl.read_bytes(ref) == original
    assert "Static scanner evidence only." in output
    assert "0/0 returned" in output

    report_command = parser.parse_args(
        ["--config", config_path, "export", "security-report", "--report-ref", source]
    )
    assert report_command.handler(report_command) == 0
    unreviewed = capsys.readouterr().out
    assert "unreviewed" in unreviewed and "F-1 — candidate" in unreviewed
    assert "Suggested fix" not in unreviewed
    for parsed, totals in (
        (command, "Decisions: 1 accepted, 1 rejected, 1 pending evidence"),
        (report_command, "Report findings: 3 candidate, 0 rejected"),
    ):
        parsed.summary = True
        assert parsed.handler(parsed) == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        assert totals in captured.out
        assert "Runtime behavior is unverified" in captured.out
        assert "code: completed, 0/0 returned, truncated: no" in captured.out
        for marker in (
            "artifact://",
            revision,
            "F-1",
            "app.py",
            "example.invalid",
            "fixture",
        ):
            assert marker not in captured.out
        parsed.summary = False
    report_command.report_ref = ref
    assert report_command.handler(report_command) == 1
    assert capsys.readouterr().out == ""

    for invalid in (
        source,
        _rewrite(ctx, ref, lambda p: p.update(reviewer_trace_id="other")),
        _rewrite(ctx, ref, lambda p: p.update(review_kind="private")),
        _rewrite(ctx, ref, lambda p: p.update(assessment_id="other")),
    ):
        command.review_ref = invalid
        assert command.handler(command) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == "Security review unavailable or invalid.\n"

    ctx.artifactctl.delete(source)
    saved = render_security_review(ctx.artifactctl, ref)
    assert "Original report unavailable" in saved
    assert "app.py:1" in saved and "Reject invalid fixture input." in saved
    summary = render_security_review_summary(ctx.artifactctl, ref)
    assert "Report unavailable" in summary and "Coverage:" not in summary
    assert "Decisions: 1 accepted" in summary


def test_export_rejects_changed_review_bytes(audit_context):
    ctx, revision = audit_context
    ref = _h_review_report(_initial(_source(ctx, revision)), _reviewer(ctx))[
        "review_ref"
    ]
    path = Path(ctx.artifactctl.blob_store.path_for(ctx.artifactctl.get(ref).sha256))
    path.write_bytes(
        path.read_bytes().replace(
            b"Independent source review", b"Changed source review"
        )
    )
    with pytest.raises(ToolRuntimeError, match="digest mismatch"):
        render_security_review(ctx.artifactctl, ref)
    with pytest.raises(ToolRuntimeError, match="digest mismatch"):
        render_security_review_summary(ctx.artifactctl, ref)


def test_review_exports_accepted_findings_by_severity(audit_context):
    ctx, revision = audit_context
    ref = _source(ctx, revision, finding_ids=("F-1", "F-2", "F-3"))

    def prioritize(payload):
        payload["findings"][1].update(severity="high", impact="Loss of form input.")
        payload["findings"][2].update(severity="critical")

    source = _rewrite(ctx, ref, prioritize)
    decisions = [_decision(), _decision("F-2"), _decision("F-3", "rejected")]
    review = _h_review_report(_initial(source, decisions), _reviewer(ctx))
    output = render_security_review(ctx.artifactctl, review["review_ref"])
    assert (
        output.index("F-2 — accepted")
        < output.index("F-1 — accepted")
        < output.index("F-3 — rejected")
    )
    assert "Loss of form input." in output


def test_export_separates_reused_finding_ids_across_revisions(audit_context):
    ctx, revision = audit_context
    canary = "sk-" + "a" * 36
    source = _source(ctx, revision, finding_ids=(canary,))
    prior = _h_review_report(_initial(source, [_decision(canary)]), _reviewer(ctx))
    rescan = _source(ctx, "b" * 40, finding_ids=(canary,))
    rescan = _rewrite(
        ctx, rescan, lambda p: p["findings"][0].update(title="New form issue")
    )
    args = _followup(
        prior["review_ref"], rescan, new_finding_reviews=[_decision(canary)]
    )
    args["closure_reviews"][0]["finding_id"] = canary
    ref = _h_review_report(args, _reviewer(ctx))["review_ref"]
    output = render_security_review(ctx.artifactctl, ref)
    assert prior["review_ref"] in output and rescan in output
    assert revision in output and "b" * 40 in output
    assert canary not in output
    earlier, current = output.split("## New finding [REDACTED] — accepted")
    assert (
        "Prior finding [REDACTED] — resolved" in earlier
        and "Suggested fix" not in earlier
    )
    assert "Reject invalid fixture input." in current
    assert "Synthetic validation issue" in earlier and "New form issue" not in earlier
    assert "New form issue" in current and "Synthetic validation issue" not in current
    summary = render_security_review_summary(ctx.artifactctl, ref)
    assert summary.count("Coverage: completed") == 2
    assert "Prior outcomes: 1 resolved, 0 residual, 0 not reproduced" in summary
    assert "New decisions: 1 accepted, 0 rejected, 0 pending evidence" in summary
    assert canary not in summary and "New form issue" not in summary
    ctx.artifactctl.delete(rescan)
    archived = render_security_review(ctx.artifactctl, ref)
    assert "Rescan report unavailable" in archived
    assert "Synthetic validation issue" not in archived.split("## New finding")[1]
    original, rescan_summary = render_security_review_summary(
        ctx.artifactctl, ref
    ).split("## Rescan")
    assert "Coverage: completed" in original
    assert "Report unavailable" in rescan_summary and "Coverage:" not in rescan_summary
    assert "New decisions: 1 accepted" in rescan_summary


def test_initial_review_is_immutable_and_projects_only_accepted_findings(audit_context):
    ctx, revision = audit_context
    ref = _source(ctx, revision, finding_ids=("F-1", "F-2", "F-3"))
    original = ctx.artifactctl.read_bytes(ref)
    result = _h_review_report(
        _initial(
            ref,
            [
                _decision(),
                _decision("F-2", "rejected"),
                _decision("F-3", "needs_more_evidence"),
            ],
        ),
        _reviewer(ctx),
    )
    report = _read(ctx, result["review_ref"])
    assert report["review_status"] == "mixed"
    assert report["reviewer_agent_id"] == "reviewer"
    assert report["report_author_agent_id"] == "researcher"
    assert result["artifact_refs"] == [result["review_ref"]]
    assert result["accepted_count"] == 1
    assert [item["finding_id"] for item in report["remediation_brief"]] == ["F-1"]
    assert result["review_ref"] not in json.dumps(report)
    assert ctx.artifactctl.read_bytes(ref) == original
    assert _read(ctx, ref)["review_status"] == "unreviewed"


@pytest.mark.parametrize("decision", ["accepted", "rejected", "needs_more_evidence"])
def test_initial_status_is_derived(audit_context, decision):
    ctx, revision = audit_context
    ref = _source(ctx, revision)
    result = _h_review_report(
        _initial(ref, [_decision(decision=decision)]), _reviewer(ctx)
    )
    assert result["review_status"] == decision


@pytest.mark.parametrize("ids", [[], ["F-1", "F-1"], ["unknown"]])
def test_initial_requires_exact_nonempty_candidates(audit_context, ids):
    ctx, revision = audit_context
    ref = _source(ctx, revision)
    request = {**_initial(ref), "finding_reviews": [_decision(item) for item in ids]}
    with pytest.raises((ValidationError, ToolRuntimeError)):
        _h_review_report(request, _reviewer(ctx))


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(execution_status="partial"),
        lambda p: p["checks"][0].update(truncated=True),
        lambda p: p.update(checks=[]),
        lambda p: p.update(schema_version="security-audit-report/v2"),
        lambda p: p.update(findings=[]),
    ],
)
def test_review_refuses_incomplete_or_wrong_report(audit_context, change):
    ctx, revision = audit_context
    ref = _rewrite(ctx, _source(ctx, revision), change)
    reviewer = _reviewer(ctx)
    with pytest.raises(ToolRuntimeError):
        _h_review_report(_initial(ref), reviewer)
    assert reviewer.artifacts == []


@pytest.mark.parametrize(
    "metadata",
    [
        {"agent_id": None},
        {"session_id": None},
        {"trace_id": None},
        {"agent_id": "reviewer"},
        {"meta": {}},
        {
            "meta": {
                "runtime_bridge": "RuntimeContext.write_artifact",
                "tool_name": "file.write",
            }
        },
    ],
)
def test_review_requires_producer_identity_and_refuses_self_review(
    audit_context, metadata
):
    ctx, revision = audit_context
    ref = _rewrite(
        ctx,
        _source(ctx, revision),
        lambda p: p.update(summary="Distinct fixture bytes."),
        **metadata,
    )
    with pytest.raises(ToolRuntimeError):
        _h_review_report(_initial(ref), _reviewer(ctx))


@pytest.mark.parametrize(
    "field,value",
    [
        ("permission_mode", "ask"),
        ("agent_id", None),
        ("session_id", None),
        ("trace_id", ""),
        ("artifactctl", None),
    ],
)
def test_review_requires_readonly_runtime_and_identity(audit_context, field, value):
    ctx, revision = audit_context
    ref = _source(ctx, revision)
    reviewer = _reviewer(ctx)
    setattr(reviewer, field, value)
    with pytest.raises(ToolRuntimeError):
        _h_review_report(_initial(ref), reviewer)


def test_review_redacts_free_text_and_requires_canonical_publication(
    audit_context, monkeypatch
):
    ctx, revision = audit_context
    ref = _source(ctx, revision)
    secret = "sk-" + "a" * 36
    args = _initial(ref)
    args["finding_reviews"][0]["rationale"] = f"Credential {secret}"
    result = _h_review_report(args, _reviewer(ctx))
    assert secret not in ctx.artifactctl.read_bytes(result["review_ref"]).decode()
    assert _read(ctx, result["review_ref"])["redaction_count"] > 0
    monkeypatch.setattr(ctx.artifactctl, "ingest_bytes", lambda **kwargs: None)
    with pytest.raises(ToolRuntimeError, match="canonical"):
        _h_review_report(_initial(ref), _reviewer(ctx))


def test_followup_resolves_against_fresh_revision(audit_context):
    ctx, revision = audit_context
    source = _source(ctx, revision)
    prior = _h_review_report(_initial(source), _reviewer(ctx))
    rescan = _source(ctx, "b" * 40, finding_ids=())
    result = _h_review_report(_followup(prior["review_ref"], rescan), _reviewer(ctx))
    report = _read(ctx, result["review_ref"])
    assert result["review_status"] == "resolved"
    assert report["scope"]["target_revision"] == revision
    assert report["rescan_revision"] == "b" * 40
    assert report["source_report_ref"] == source
    assert report["prior_review_ref"] == prior["review_ref"]
    assert report["remediation_brief"] == []


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p["scope"].update(target="other"),
        lambda p: p.update(execution_status="partial"),
        lambda p: p["checks"][0].update(truncated=True),
        lambda p: p["checks"][0].update(scanner_version="different"),
        lambda p: p["checks"][0]["configuration_identity"].update(
            config_sha256="c" * 64
        ),
        lambda p: p["scope"].update(requested_checks=["secrets"]),
    ],
)
def test_followup_refuses_changed_or_incomplete_coverage(audit_context, change):
    ctx, revision = audit_context
    prior = _h_review_report(_initial(_source(ctx, revision)), _reviewer(ctx))
    rescan = _rewrite(ctx, _source(ctx, "b" * 40, finding_ids=()), change)
    with pytest.raises(ToolRuntimeError):
        _h_review_report(_followup(prior["review_ref"], rescan), _reviewer(ctx))


@pytest.mark.parametrize(
    "new_decision,status",
    [("accepted", "mixed"), ("needs_more_evidence", "mixed"), ("rejected", "resolved")],
)
def test_new_actionable_findings_prevent_aggregate_resolution(
    audit_context, new_decision, status
):
    ctx, revision = audit_context
    prior = _h_review_report(_initial(_source(ctx, revision)), _reviewer(ctx))
    rescan = _source(ctx, "b" * 40, finding_ids=("NEW",))
    args = _followup(
        prior["review_ref"],
        rescan,
        new_finding_reviews=[_decision("NEW", new_decision)],
    )
    result = _h_review_report(args, _reviewer(ctx))
    assert result["review_status"] == status
    assert result["accepted_count"] == int(new_decision == "accepted")


@pytest.mark.parametrize(
    "kind",
    [
        "same_revision",
        "no_accepted",
        "rescan_self",
        "original_self",
        "unknown_match",
        "missing_new",
        "duplicate_closure",
        "extra_closure",
    ],
)
def test_followup_admission_and_identity_negatives(audit_context, kind):
    ctx, revision = audit_context
    source = _source(ctx, revision, author="original")
    decision = "rejected" if kind == "no_accepted" else "accepted"
    prior = _h_review_report(
        _initial(source, [_decision(decision=decision)]), _reviewer(ctx)
    )
    rescan = _source(
        ctx,
        revision if kind == "same_revision" else "b" * 40,
        finding_ids=("NEW",) if kind == "missing_new" else (),
        author="reviewer" if kind == "rescan_self" else "researcher",
    )
    args = _followup(prior["review_ref"], rescan)
    reviewer = _reviewer(ctx)
    if kind == "original_self":
        reviewer.agent_id = "original"
    if kind == "unknown_match":
        args["closure_reviews"][0].update(
            outcome="residual",
            current_finding_ids=["unknown"],
            next_step_guidance="Investigate.",
        )
    if kind == "duplicate_closure":
        args["closure_reviews"] *= 2
    if kind == "extra_closure":
        args["closure_reviews"].append(
            {**args["closure_reviews"][0], "finding_id": "EXTRA"}
        )
    before = list(reviewer.artifacts)
    with pytest.raises(ToolRuntimeError) as failure:
        _h_review_report(args, reviewer)
    assert reviewer.artifacts == before
    if kind in {"duplicate_closure", "extra_closure", "missing_new"}:
        expected = ["NEW"] if kind == "missing_new" else ["F-1"]
        received = {
            "duplicate_closure": ["F-1", "F-1"],
            "extra_closure": ["F-1", "EXTRA"],
            "missing_new": [],
        }[kind]
        feedback = action_result_to_tool_message(
            "review-failure",
            "security.review_report",
            ActionResult(
                command_id="review-failure",
                status="failed",
                error=ActionError(
                    code=failure.value.code,
                    message=failure.value.message,
                    details=failure.value.details,
                ),
            ),
        )
        assert json.loads(feedback.content)["error"]["details"] == {
            "expected_finding_ids": expected,
            "received_finding_ids": received,
        }


@pytest.mark.parametrize(
    "decision",
    [
        {"decision": "accepted"},
        {"decision": "rejected", "remediation_objective": "Forbidden"},
        {"decision": "needs_more_evidence"},
    ],
)
def test_decision_specific_schema_rejects_invalid_fields(decision):
    args = _initial("artifact://sha256/" + "a" * 64)
    args["finding_reviews"] = [
        {"finding_id": "F-1", "rationale": "Evidence.", **decision}
    ]
    with pytest.raises(ValidationError) as failure:
        SecurityReviewArgs.model_validate(args)
    feedback = action_result_to_tool_message(
        "review-failure",
        "security.review_report",
        ActionResult(
            command_id="review-failure",
            status="failed",
            error=ActionError(code="INVALID_ARGUMENT", message=str(failure.value)),
        ),
    )
    message = json.loads(feedback.content)["error"]["message"]
    assert (
        "accepted requires remediation_objective and verification_criteria; omit evidence_requests"
        in message
    )
    assert (
        "needs_more_evidence requires evidence_requests; omit remediation_objective and verification_criteria"
        in message
    )
    assert "rejected must omit all three fields" in message
    args["finding_reviews"] = [_decision(decision=decision["decision"])]
    assert SecurityReviewArgs.model_validate(args).root.finding_reviews


@pytest.mark.parametrize("outcome", ["residual", "not_reproduced"])
def test_followup_retains_nonresolved_guidance(audit_context, outcome):
    ctx, revision = audit_context
    prior = _h_review_report(_initial(_source(ctx, revision)), _reviewer(ctx))
    current_ids = ("CURRENT",) if outcome == "residual" else ()
    rescan = _source(ctx, "b" * 40, finding_ids=current_ids)
    args = _followup(prior["review_ref"], rescan)
    args["closure_reviews"][0].update(
        outcome=outcome,
        current_finding_ids=list(current_ids),
        next_step_guidance="Gather the missing evidence before a new repair decision.",
    )
    result = _h_review_report(args, _reviewer(ctx))
    assert result["review_status"] == outcome
    assert _read(ctx, result["review_ref"])["closure_reviews"][0]["next_step_guidance"]
    output = render_security_review(ctx.artifactctl, result["review_ref"])
    assert "Gather the missing evidence" in output
    assert output.count("Synthetic validation issue") == (
        2 if outcome == "residual" else 1
    )


@pytest.mark.parametrize("which", ["source", "prior", "rescan", "scan"])
def test_deleted_evidence_cannot_close_findings(audit_context, which):
    ctx, revision = audit_context
    source = _source(ctx, revision)
    prior = _h_review_report(_initial(source), _reviewer(ctx))["review_ref"]
    rescan = _source(ctx, "b" * 40, finding_ids=())
    ref = {
        "source": source,
        "prior": prior,
        "rescan": rescan,
        "scan": _read(ctx, source)["evidence_refs"][0],
    }[which]
    ctx.artifactctl.delete(ref)
    with pytest.raises(ToolRuntimeError):
        _h_review_report(_followup(prior, rescan), _reviewer(ctx))


def test_redaction_preserves_structural_runtime_identity(audit_context):
    ctx, revision = audit_context
    source = _source(ctx, revision)
    reviewer = _reviewer(ctx)
    reviewer.agent_id = "sk-" + "b" * 36
    result = _h_review_report(_initial(source), reviewer)
    assert _read(ctx, result["review_ref"])["reviewer_agent_id"] == reviewer.agent_id


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(summary="x" * 4001),
        lambda p: p.update(extra="not a contract field"),
        lambda p: p.update(finding_reviews=[_decision()] * 201),
        lambda p: p["finding_reviews"][0].update(proof="reproduced"),
        lambda p: p["finding_reviews"][0].update(verification_criteria=[]),
        lambda p: p["finding_reviews"][0].update(evidence_requests=["not allowed"]),
        lambda p: p["finding_reviews"][0].update(rationale="x" * 3001),
    ],
)
def test_review_input_bounds(change):
    args = _initial("artifact://sha256/" + "a" * 64)
    change(args)
    with pytest.raises(ValidationError):
        SecurityReviewArgs.model_validate(args)


def test_redaction_expansion_returns_typed_error_without_publication(audit_context):
    ctx, revision = audit_context
    args = _initial(_source(ctx, revision))
    args["finding_reviews"][0]["rationale"] = "x" * 2992 + " token=a"
    reviewer = _reviewer(ctx)
    with pytest.raises(ToolRuntimeError, match="shorten the prose") as failure:
        _h_review_report(args, reviewer)
    assert failure.value.code == "INVALID_ARGUMENT"
    assert reviewer.artifacts == []


@pytest.fixture
def linked_followup(audit_context, tmp_path):
    from tests.task.test_lifecycle import _manager
    from tests.tools.security.test_schedule import admission

    ctx, revision = audit_context
    source = _source(ctx, revision)
    prior = _h_review_report(_initial(source), _reviewer(ctx))["review_ref"]
    rescan = _source(ctx, "b" * 40, finding_ids=())
    manager = _manager(tmp_path)
    scheduled = manager.schedule_user_task(
        name="source scan",
        instruction="scan",
        agent_id="researcher",
        schedule={"kind": "every", "every_ms": 60000},
        security_scan=admission(ctx.workspace).model_dump(mode="json"),
    )
    task_id = scheduled["record"].task_id
    manager.record_scheduled_outcome(
        cron_job_id=scheduled["job"]["job_id"],
        run={
            "run_id": "rescan-run",
            "state": "finished",
            "attempts": 1,
            "output": {
                "security_scan": {
                    "status": "completed",
                    "job_id": scheduled["job"]["job_id"],
                    "run_id": "rescan-run",
                    "report_ref": rescan,
                    "revision": "b" * 40,
                }
            },
        },
    )
    manager.mutate_task_metadata(
        task_id=task_id,
        mutate=lambda metadata: {
            **metadata,
            "security_repair": {
                "run_id": "repair-run",
                "review_ref": prior,
                "finding_id": "F-1",
            },
        },
    )
    try:
        yield (
            _reviewer(ctx, task_manager=manager),
            _followup(prior, rescan, source_task_id=task_id),
        )
    finally:
        manager.close()


def test_followup_links_exact_source_and_preserves_prior_review(linked_followup):
    ctx, args = linked_followup
    prior = ctx.artifactctl.read_bytes(args["prior_review_ref"])
    result = _h_review_report(args, ctx)
    record = ctx.task_manager.get_task(args["source_task_id"])
    assert record.metadata["security_repair"] == {
        "run_id": "repair-run",
        "review_ref": args["prior_review_ref"],
        "finding_id": "F-1",
        "follow_up_review_ref": result["review_ref"],
        "rescan_report_ref": args["rescan_report_ref"],
        "finding_outcome": "resolved",
    }
    assert ctx.artifactctl.read_bytes(args["prior_review_ref"]) == prior
    assert (
        result["review_ref"].rsplit("/", 1)[1]
        in ctx.artifactctl.index.active_reference_shas()
    )


@pytest.mark.parametrize(
    "invalid",
    [
        "missing_task",
        "missing_manager",
        "wrong_review",
        "wrong_rescan",
        "failed_latest",
        "stale_completed_run",
        "wrong_finding",
    ],
)
def test_followup_refuses_mismatched_source_without_publishing(
    linked_followup, invalid
):
    ctx, args = linked_followup
    manager = ctx.task_manager
    task_id = args["source_task_id"]
    metadata = manager.get_task(task_id).metadata
    if invalid == "missing_task":
        args["source_task_id"] = "missing-task"
    elif invalid == "missing_manager":
        ctx.task_manager = None
    elif invalid == "wrong_review":
        metadata["security_repair"]["review_ref"] = "cas://sha256/" + "a" * 64
    elif invalid == "wrong_rescan":
        metadata["security_scan"]["last_attempt"]["report_ref"] = (
            "cas://sha256/" + "c" * 64
        )
    elif invalid == "failed_latest":
        metadata["security_scan"]["last_attempt"]["status"] = "failed"
    elif invalid == "stale_completed_run":
        metadata["security_scan"]["completed_run_id"] = "other-run"
    else:
        metadata["security_repair"]["finding_id"] = "other-finding"
    manager.mutate_task_metadata(task_id=task_id, mutate=lambda _: metadata)
    before = manager.get_task(task_id).metadata
    with pytest.raises(ToolRuntimeError) as failure:
        _h_review_report(args, ctx)
    assert failure.value.code == "POLICY_DENIED"
    assert ctx.artifacts == []
    assert manager.get_task(task_id).metadata == before
