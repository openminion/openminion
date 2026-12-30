"""Publish independent decisions over immutable source-security reports."""

import hashlib
import re
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, cast

from pydantic import ValidationError

from openminion.base.redaction import redact_mapping, redact_sensitive_text
from openminion.base.time import utc_now_iso
from openminion.modules.artifact.control import ArtifactCtl
from openminion.modules.artifact.errors import ArtifactCtlError
from openminion.modules.artifact.models import ArtifactMeta
from openminion.modules.telemetry.usage import usage_event_session_id
from openminion.modules.tool.errors import ToolRuntimeError
from openminion.modules.tool import RuntimeContext
from openminion.modules.task import TaskLifecycleRecord, TaskLifecycleState, TaskManager
from openminion.modules.task.project.models import (
    ProjectCheckpoint,
    SecurityRepairContext,
)
from openminion.modules.task.project.policy import repository_project_launch_approved
from openminion.modules.task.project.verification import (
    security_repair_file_identity,
    verified_project_checks,
)

from .interfaces import TOOL_SECURITY_PUBLISH_REPORT, TOOL_SECURITY_REVIEW_REPORT
from .schemas import (
    SecurityAuditFinding,
    SecurityAuditReport,
)
from .review_schemas import (
    SecurityFindingDecision,
    SecurityFindingReview,
    SecurityFollowUpReviewArgs,
    SecurityInitialReviewArgs,
    SecurityRemediationFinding,
    SecurityRepairSelection,
)

if TYPE_CHECKING:
    from .schedule import SourceScanAdmission


def _repair_schedule(
    selection: SecurityRepairSelection, manager: TaskManager, env: Any
) -> tuple["SourceScanAdmission", str, dict[str, Any]]:
    from .schedule import (
        SourceScanAdmission,
        admission_fingerprint,
        configured_admission,
    )

    record = manager.get_task(selection.source_task_id)
    if record is None or not record.cron_job_id:
        raise ToolRuntimeError(
            "POLICY_DENIED", "repair requires a scheduled source task"
        )
    job = manager.get_scheduled_job(record.cron_job_id)
    if job is None or job["enabled"] or record.state != TaskLifecycleState.PAUSED:
        raise ToolRuntimeError("POLICY_DENIED", "source schedule must be paused")
    configured = configured_admission(agent_id=job["agent_id"], env=env)
    admitted = SourceScanAdmission.model_validate(job["payload"].get("security_scan"))
    if (
        configured != admitted
        or admitted.checks != ["code"]
        or admitted.agent_id != record.agent_id
        or record.metadata.get("security_scan_admission")
        != admission_fingerprint(admitted)
        or admitted.expires_at <= datetime.now(UTC)
    ):
        raise ToolRuntimeError(
            "POLICY_DENIED", "source scan admission changed or expired"
        )
    if manager.list_scheduled_runs(job_id=job["job_id"], states=["running"], limit=1):
        raise ToolRuntimeError("POLICY_DENIED", "source scan is still running")
    state = record.metadata.get("security_scan") or {}
    attempt = state.get("last_attempt") or {}
    if (
        state.get("status") != "completed"
        or attempt.get("status") != "completed"
        or not attempt.get("run_id")
        or attempt.get("run_id") != state.get("completed_run_id")
        or attempt.get("job_id") != job["job_id"]
        or attempt.get("report_ref") != state.get("report_ref")
    ):
        raise ToolRuntimeError(
            "POLICY_DENIED", "repair requires the latest complete scan"
        )
    return admitted, job["job_id"], attempt


def _repair_worktree(
    root: Path, repository: Path, base: str, paths: tuple[str, ...]
) -> dict[str, str]:
    from .plugin import _git_output
    from .schedule import clean_revision

    if (
        repository == root
        or root in repository.parents
        or clean_revision(repository) != base
        or _git_output(
            repository, "rev-parse", "--path-format=absolute", "--git-common-dir"
        )
        != _git_output(root, "rev-parse", "--path-format=absolute", "--git-common-dir")
    ):
        raise ToolRuntimeError(
            "POLICY_DENIED", "repair requires a separate worktree at the reviewed base"
        )
    tracked = set(_git_output(repository, "ls-files", "-z").split("\0")) - {""}
    if len(paths) != len(set(paths)):
        raise ToolRuntimeError("INVALID_ARGUMENT", "repair write paths must be unique")
    for name in paths:
        path = PurePosixPath(name)
        target = repository / name
        if (
            path.is_absolute()
            or ".." in path.parts
            or str(path) != name
            or any(char in name for char in "*?[]\\")
            or name not in tracked
            or not target.is_file()
            or target.resolve() != target
        ):
            raise ToolRuntimeError(
                "POLICY_DENIED", "repair write paths must name exact tracked files"
            )
    return {
        name: security_repair_file_identity(repository / name)
        for name in sorted(tracked - set(paths))
    }


def validate_security_repair(
    selection: SecurityRepairSelection,
    *,
    manager: TaskManager,
    ctl: ArtifactCtl,
    repository: Path,
    agent_id: str,
    env: Any,
) -> SecurityRepairContext:
    from .schedule import clean_revision, report_dependencies

    if not agent_id:
        raise ToolRuntimeError(
            "POLICY_DENIED", "repair requires an operator-selected agent"
        )
    admission, job_id, attempt = _repair_schedule(selection, manager, env)
    content, meta = _read_review_artifact(
        ctl, selection.review_ref, TOOL_SECURITY_REVIEW_REPORT
    )
    review = SecurityFindingReview.model_validate_json(content)
    report, author = _read_source_report(
        ctl, review.source_report_ref, review.reviewer_agent_id
    )
    root = admission.root.resolve()
    base = clean_revision(root)
    if (
        review.review_kind != "initial"
        or (
            review.reviewer_agent_id,
            review.reviewer_session_id,
            review.reviewer_trace_id,
        )
        != (meta.agent_id, meta.session_id, meta.trace_id)
        or review.report_author_agent_id != author.agent_id
        or author.agent_id != admission.agent_id
        or review.source_report_ref != attempt.get("report_ref")
        or review.scope != report.scope
        or review.assessment_id != report.assessment_id
        or report.scope.target_revision != base
        or attempt.get("revision") != base
        or (root / report.scope.target).resolve() != root
        or report.scope.requested_checks != admission.checks
    ):
        raise ToolRuntimeError(
            "POLICY_DENIED", "review does not match the current scheduled source"
        )
    findings = _candidate_findings(report)
    _exact_review_ids(
        [item.finding_id for item in review.finding_reviews], set(findings)
    )
    accepted = _accepted_brief(findings, review.finding_reviews)
    finding = next(
        (item for item in accepted if item.finding_id == selection.finding_id), None
    )
    if (
        finding is None
        or not finding.locations
        or not {item.path for item in finding.locations} <= set(selection.write_paths)
    ):
        raise ToolRuntimeError(
            "POLICY_DENIED", "repair scope must cover one accepted finding"
        )
    repository = repository.resolve()
    protected = _repair_worktree(root, repository, base, selection.write_paths)
    _, refs = report_dependencies(
        ctl, review.source_report_ref, agent_id=admission.agent_id
    )
    return SecurityRepairContext(
        source_task_id=selection.source_task_id,
        source_job_id=job_id,
        source_run_id=attempt["run_id"],
        report_ref=review.source_report_ref,
        review_ref=selection.review_ref,
        finding_id=selection.finding_id,
        source_root=str(root),
        base_revision=base,
        config_fingerprint=admission.config_fingerprint,
        repository=str(repository),
        write_paths=selection.write_paths,
        protected_files=protected,
        evidence_refs=tuple(dict.fromkeys([selection.review_ref, *refs])),
        remediation_objective=finding.remediation_objective,
        verification_criteria=tuple(finding.verification_criteria),
    )


def _read_review_artifact(
    ctl: ArtifactCtl, ref: str, producer: str
) -> tuple[bytes, ArtifactMeta]:
    try:
        meta = ctl.get(ref)
        provenance = meta.meta_json or {}
        if (
            meta.deleted_at
            or not meta.agent_id
            or not meta.session_id
            or not meta.trace_id
            or provenance.get("runtime_bridge") != "RuntimeContext.write_artifact"
            or provenance.get("tool_name") != producer
        ):
            raise ToolRuntimeError(
                "INVALID_ARGUMENT", "review evidence has invalid provenance"
            )
        content = ctl.read_bytes(meta.sha256)
        if hashlib.sha256(content).hexdigest() != meta.sha256:
            raise ToolRuntimeError(
                "INVALID_ARGUMENT", "review artifact digest mismatch"
            )
        return content, meta
    except (ArtifactCtlError, OSError) as exc:
        raise ToolRuntimeError(
            "INVALID_ARGUMENT", "review evidence is unavailable"
        ) from exc


def _field(lines: list[str], label: str, value: str | None) -> None:
    if not value:
        return
    # Keep arbitrary report prose inside a single Markdown code span.
    text = "".join(c if c.isprintable() else " " for c in value)
    text, _ = redact_sensitive_text(text)
    fence = "`" * (1 + max(map(len, re.findall(r"`+", text)), default=0))
    lines.append(f"- **{label}** {fence} {text} {fence}")


def _coverage(lines: list[str], report: SecurityAuditReport) -> None:
    _field(lines, "Coverage", report.execution_status)
    _field(lines, "Source summary", report.summary)
    _field(lines, "Source limitations", report.limitations)
    for check in report.checks:
        status = (
            f"{check.status}, {check.returned_findings}/{check.total_findings} returned"
        )
        if check.truncated:
            status += ", truncated"
        if check.error:
            status += f", {check.error.code}"
        _field(lines, check.check, status)
        _field(lines, "Check evidence", check.evidence_ref)


def _finding_details(
    lines: list[str], detail: SecurityAuditFinding | SecurityRemediationFinding
) -> None:
    _field(lines, "Title", detail.title)
    _field(lines, "Severity", detail.severity)
    _field(lines, "Confidence", detail.confidence)
    for loc in detail.locations:
        path = loc.path
        if loc.line:
            path += f":{loc.line}"
        if loc.end_line:
            path += f"-{loc.end_line}"
        _field(lines, "Location", path)
    if isinstance(detail, SecurityAuditFinding):
        _field(lines, "Description", detail.description)
        _field(lines, "Impact", detail.impact)
    _field(lines, "Evidence", detail.evidence_summary)
    _field(lines, "Evidence reference", detail.evidence_ref)


_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}
_SUMMARY_NOTICE = (
    "Source evidence only. Runtime behavior is unverified. "
    "Review the omitted scope and limitations privately before sharing counts."
)


def _summary_coverage(report: SecurityAuditReport | None) -> str:
    if report is None:
        return "- Report unavailable"
    lines = [f"- Coverage: {report.execution_status}"]
    for check in report.checks:
        returned = f"{check.returned_findings}/{check.total_findings} returned"
        limit = "truncated: yes" if check.truncated else "truncated: no"
        lines.append(f"- {check.check}: {check.status}, {returned}, {limit}")
    return "\n".join(lines)


def render_security_report(
    ctl: ArtifactCtl, report_ref: str, *, summary: bool = False
) -> str:
    content, meta = _read_review_artifact(ctl, report_ref, TOOL_SECURITY_PUBLISH_REPORT)
    report = SecurityAuditReport.model_validate_json(content)
    lines = ["# Source security report — unreviewed", ""]
    if summary:
        counts = Counter(item.disposition for item in report.findings)
        lines.extend([_SUMMARY_NOTICE, "", _summary_coverage(report)])
        lines.append(
            f"- Report findings: {counts['candidate']} candidate, {counts['rejected']} rejected"
        )
        return "\n".join(lines)
    _field(lines, "Report", meta.to_ref().ref)
    _field(lines, "Revision", report.scope.target_revision)
    _coverage(lines, report)
    if not report.findings:
        lines.extend(["", "No findings recorded within this coverage."])
    for item in sorted(
        report.findings, key=lambda f: _SEVERITY_ORDER.get(f.severity.lower(), 4)
    ):
        finding_id, _ = redact_sensitive_text(item.finding_id)
        lines.extend(["", f"## Finding {finding_id} — {item.disposition}", ""])
        _finding_details(lines, item)
        if item.disposition == "candidate":
            _field(lines, "Unreviewed recommendation", item.recommendation)
    return "\n".join(lines)


def _linked_report(
    ctl: ArtifactCtl, ref: str, review: SecurityFindingReview
) -> SecurityAuditReport | None:
    try:
        content, meta = _read_review_artifact(ctl, ref, TOOL_SECURITY_PUBLISH_REPORT)
    except ToolRuntimeError:
        # A retained review remains readable after its source report expires.
        return None
    report = SecurityAuditReport.model_validate_json(content)
    if ref == review.source_report_ref:
        matches = (
            report.assessment_id == review.assessment_id
            and report.scope == review.scope
            and meta.agent_id == review.report_author_agent_id
        )
    else:
        matches = (
            report.scope.target == review.scope.target
            and report.scope.target_revision == review.rescan_revision
            and set(report.scope.requested_checks) == set(review.scope.requested_checks)
        )
    if not matches or meta.agent_id == review.reviewer_agent_id:
        raise ToolRuntimeError("INVALID_ARGUMENT", "review source mismatch")
    return report


def _read_finding_review(
    ctl: ArtifactCtl, review_ref: str
) -> tuple[SecurityFindingReview, ArtifactMeta]:
    content, meta = _read_review_artifact(ctl, review_ref, TOOL_SECURITY_REVIEW_REPORT)
    review = SecurityFindingReview.model_validate_json(content)
    if (
        review.reviewer_agent_id,
        review.reviewer_session_id,
        review.reviewer_trace_id,
    ) != (meta.agent_id, meta.session_id, meta.trace_id):
        raise ToolRuntimeError("INVALID_ARGUMENT", "review identity mismatch")
    return review, meta


def _project_verification(
    lines: list[str],
    checkpoint: ProjectCheckpoint,
    review: SecurityFindingReview,
    review_ref: str,
) -> None:
    run = checkpoint.project_run
    selectors = run.execution_selectors
    reviews = checkpoint.payload.get("security_reviews")
    sessions = {
        usage_event_session_id(
            {
                "session_id": run.session_id,
                "metadata": {"conversation_id": run.project_run_id},
            }
        )
    }
    if selectors.turn_target == "focus":
        sessions.add(
            usage_event_session_id({"session_id": run.session_id, "target": "focus"})
        )
    if (
        not isinstance(reviews, dict)
        or reviews.get(review_ref) != review.source_report_ref
        or selectors.agent_id != review.reviewer_agent_id
        or review.reviewer_session_id not in sessions
        or review.review_kind != "initial"
        or review.scope.target != "."
        or not repository_project_launch_approved(checkpoint)
    ):
        raise ToolRuntimeError("INVALID_ARGUMENT", "project does not match this review")

    check_refs = verified_project_checks(
        checkpoint, revision=review.scope.target_revision
    )
    if not check_refs:
        raise ToolRuntimeError("INVALID_ARGUMENT", "project checks were not verified")

    lines.extend(
        [
            "",
            "## Project verification",
            "",
            "Project checks passed. The cycle ended with a clean workspace at the reviewed revision.",
        ]
    )
    _field(lines, "Project", run.project_run_id)
    _field(lines, "Launch approval", run.operator_decision_log_ref)
    _field(lines, "Checkpoint", checkpoint.checkpoint_id)
    for ref in check_refs:
        _field(lines, "Check", ref)


def render_security_review_summary(ctl: ArtifactCtl, review_ref: str) -> str:
    review, _ = _read_finding_review(ctl, review_ref)
    original = _linked_report(ctl, review.source_report_ref, review)
    title = f"# Source security review — {review.review_kind}, {review.review_status}"
    lines = [title, _SUMMARY_NOTICE, "## Original source", _summary_coverage(original)]
    decisions = review.finding_reviews
    heading = "Decisions"
    if review.rescan_report_ref:
        rescan = _linked_report(ctl, review.rescan_report_ref, review)
        lines.extend(["## Rescan", _summary_coverage(rescan)])
        outcomes = Counter(item.outcome for item in review.closure_reviews)
        lines.append(
            f"- Prior outcomes: {outcomes['resolved']} resolved, "
            f"{outcomes['residual']} residual, {outcomes['not_reproduced']} not reproduced"
        )
        decisions = review.new_finding_reviews
        heading = "New decisions"
    counts = Counter(item.decision for item in decisions)
    lines.append(
        f"- {heading}: {counts['accepted']} accepted, {counts['rejected']} rejected, "
        f"{counts['needs_more_evidence']} pending evidence"
    )
    return "\n\n".join(lines)


def render_security_review(
    ctl: ArtifactCtl, review_ref: str, *, project: ProjectCheckpoint | None = None
) -> str:
    review, meta = _read_finding_review(ctl, review_ref)
    lines = [
        f"# Source security review — {review.review_status}",
        "",
        "Source-only assessment. Acceptance records a reviewer decision. Runtime reproduction is unverified.",
        "",
    ]
    _field(lines, "Summary", review.summary)
    _field(lines, "Limitations", review.limitations)
    _field(lines, "Review", meta.to_ref().ref)
    _field(lines, "Prior review", review.prior_review_ref)
    lines.extend(["", "## Original source", ""])
    _field(lines, "Original report", review.source_report_ref)
    _field(lines, "Original revision", review.scope.target_revision)
    original = _linked_report(ctl, review.source_report_ref, review)
    if original:
        _coverage(lines, original)
    else:
        lines.append(
            "- Original report unavailable. Showing saved review details only."
        )
    if project is not None:
        if original is None:
            raise ToolRuntimeError(
                "INVALID_ARGUMENT", "project review source unavailable"
            )
        _project_verification(lines, project, review, review_ref)
    previous = _candidate_findings(original) if original else {}
    details: dict[str, SecurityAuditFinding | SecurityRemediationFinding] = {
        item.finding_id: item for item in review.remediation_brief
    }
    if review.rescan_report_ref:
        lines.extend(["", "## Rescan", ""])
        _field(lines, "Rescan report", review.rescan_report_ref)
        _field(lines, "Rescan revision", review.rescan_revision)
        current = _linked_report(ctl, review.rescan_report_ref, review)
        details = {}
        if current:
            _coverage(lines, current)
            details.update(_candidate_findings(current))
        else:
            lines.append(
                "- Rescan report unavailable. Showing saved review details only."
            )
    else:
        details.update(previous)

    for closure in review.closure_reviews:
        finding_id, _ = redact_sensitive_text(closure.finding_id)
        lines.extend(["", f"## Prior finding {finding_id} — {closure.outcome}", ""])
        if closure.finding_id in previous:
            _finding_details(lines, previous[closure.finding_id])
        _field(lines, "Rationale", closure.rationale)
        for current_id in closure.current_finding_ids:
            _field(lines, "Current finding", current_id)
            if current_id in details:
                _finding_details(lines, details[current_id])
        _field(lines, "Next step", closure.next_step_guidance)

    def priority(decision: SecurityFindingDecision) -> tuple[bool, int]:
        finding = details.get(decision.finding_id)
        severity = finding.severity.lower() if finding else ""
        return decision.decision != "accepted", _SEVERITY_ORDER.get(severity, 4)

    heading = "New finding" if review.review_kind == "follow_up" else "Finding"
    for item in sorted(
        review.finding_reviews + review.new_finding_reviews, key=priority
    ):
        finding_id, _ = redact_sensitive_text(item.finding_id)
        lines.extend(["", f"## {heading} {finding_id} — {item.decision}", ""])
        _field(
            lines,
            "Proof",
            "source_only" if item.decision == "accepted" else "unverified",
        )
        if detail := details.get(item.finding_id):
            _finding_details(lines, detail)
        _field(lines, "Rationale", item.rationale)
        _field(lines, "Suggested fix", item.remediation_objective)
        for criterion in item.verification_criteria or ():
            _field(lines, "Verify", criterion)
        for request in item.evidence_requests or ():
            _field(lines, "Evidence needed", request)
    return "\n".join(lines)


def _read_source_report(
    ctl: ArtifactCtl, ref: str, reviewer: str
) -> tuple[SecurityAuditReport, ArtifactMeta]:
    content, meta = _read_review_artifact(ctl, ref, TOOL_SECURITY_PUBLISH_REPORT)
    report = SecurityAuditReport.model_validate_json(content)
    if meta.agent_id == reviewer:
        raise ToolRuntimeError(
            "POLICY_DENIED", "a report author cannot review their report"
        )
    checks = report.checks
    if (
        report.execution_status != "completed"
        or len(checks) != len(report.scope.requested_checks)
        or {check.check for check in checks} != set(report.scope.requested_checks)
        or any(
            check.status != "completed" or check.truncated or check.error is not None
            for check in checks
        )
    ):
        raise ToolRuntimeError(
            "INVALID_ARGUMENT", "review requires complete untruncated checks"
        )
    for evidence_ref in report.evidence_refs:
        try:
            if ctl.get(evidence_ref).deleted_at:
                raise ToolRuntimeError("INVALID_ARGUMENT", "source evidence is deleted")
            ctl.read_bytes(evidence_ref)
        except (ArtifactCtlError, OSError) as exc:
            raise ToolRuntimeError(
                "INVALID_ARGUMENT", "source evidence is unavailable"
            ) from exc
    return report, meta


def _exact_review_ids(actual: list[str], expected: set[str]) -> None:
    if len(actual) != len(expected) or set(actual) != expected:
        raise ToolRuntimeError(
            "INVALID_ARGUMENT",
            "review decisions must cover each required finding exactly once",
            details={
                "expected_finding_ids": sorted(expected),
                "received_finding_ids": actual,
            },
        )


def _candidate_findings(report: SecurityAuditReport) -> dict[str, SecurityAuditFinding]:
    return {
        finding.finding_id: finding
        for finding in report.findings
        if finding.disposition == "candidate"
    }


def _accepted_brief(
    findings: dict[str, SecurityAuditFinding], decisions: list[SecurityFindingDecision]
) -> list[SecurityRemediationFinding]:
    return [
        SecurityRemediationFinding(
            **findings[item.finding_id].model_dump(
                include={
                    "finding_id",
                    "title",
                    "category",
                    "severity",
                    "confidence",
                    "locations",
                    "evidence_ref",
                    "scanner_finding_ids",
                    "evidence_summary",
                }
            ),
            remediation_objective=cast(str, item.remediation_objective),
            verification_criteria=cast(list[str], item.verification_criteria),
        )
        for item in decisions
        if item.decision == "accepted"
    ]


def _evidence_response(
    ctl: ArtifactCtl,
    prior_ref: str,
    report: SecurityAuditReport,
    author: str | None,
    reviewer: str,
    responses: list[SecurityFindingDecision],
) -> list[SecurityFindingDecision]:
    prior, _ = _read_finding_review(ctl, prior_ref)
    if prior.review_kind != "initial" or prior.prior_review_ref:
        raise ToolRuntimeError(
            "INVALID_ARGUMENT", "only one evidence response is allowed per review chain"
        )
    original, meta = _read_source_report(ctl, prior.source_report_ref, reviewer)
    if (
        prior.reviewer_agent_id != reviewer
        or prior.report_author_agent_id != author
        or meta.agent_id != author
        or prior.assessment_id != original.assessment_id
        or prior.scope != original.scope
        or report.scope != original.scope
    ):
        raise ToolRuntimeError(
            "INVALID_ARGUMENT", "evidence response changed reviewer, author or source"
        )
    previous = _candidate_findings(original)
    current = _candidate_findings(report)
    _exact_review_ids(
        [item.finding_id for item in prior.finding_reviews], set(previous)
    )
    pending = {
        item.finding_id
        for item in prior.finding_reviews
        if item.decision == "needs_more_evidence"
    }
    _exact_review_ids([item.finding_id for item in responses], pending)
    if current.keys() != previous.keys():
        raise ToolRuntimeError(
            "INVALID_ARGUMENT", "evidence response changed candidates"
        )
    for finding_id, before in previous.items():
        after = current[finding_id]
        if finding_id in pending:
            evidence = after.evidence_ref or after.evidence_summary.strip()
            if not evidence or evidence == (
                before.evidence_ref or before.evidence_summary.strip()
            ):
                raise ToolRuntimeError(
                    "INVALID_ARGUMENT", "pending finding requires new evidence"
                )
            before = before.model_copy(
                update={
                    "evidence_summary": after.evidence_summary,
                    "evidence_ref": after.evidence_ref,
                }
            )
        if before != after:
            raise ToolRuntimeError(
                "INVALID_ARGUMENT", "evidence response changed the finding"
            )
    updated = {item.finding_id: item for item in responses}
    return [updated.get(item.finding_id, item) for item in prior.finding_reviews]


def _initial_review(
    args: SecurityInitialReviewArgs, ctl: ArtifactCtl, reviewer: str
) -> dict[str, Any]:
    report, meta = _read_source_report(ctl, args.report_ref, reviewer)
    candidates = _candidate_findings(report)
    if not candidates:
        raise ToolRuntimeError("INVALID_ARGUMENT", "report has no candidates to review")
    decisions = args.finding_reviews
    refs = [args.report_ref, *report.evidence_refs]
    if args.prior_review_ref:
        decisions = _evidence_response(
            ctl, args.prior_review_ref, report, meta.agent_id, reviewer, decisions
        )
        refs.append(args.prior_review_ref)
    else:
        _exact_review_ids([item.finding_id for item in decisions], set(candidates))
    statuses = {item.decision for item in decisions}
    return {
        "source_report_ref": args.report_ref,
        "assessment_id": report.assessment_id,
        "scope": report.scope,
        "report_author_agent_id": meta.agent_id,
        "review_status": next(iter(statuses)) if len(statuses) == 1 else "mixed",
        "prior_review_ref": args.prior_review_ref,
        "finding_reviews": decisions,
        "evidence_refs": refs,
        "remediation_brief": _accepted_brief(candidates, decisions),
    }


def _matching_rescan(
    original: SecurityAuditReport, current: SecurityAuditReport
) -> None:
    if (
        original.scope.target != current.scope.target
        or original.scope.target_revision.lower()
        == current.scope.target_revision.lower()
        or set(original.scope.requested_checks) != set(current.scope.requested_checks)
    ):
        raise ToolRuntimeError(
            "INVALID_ARGUMENT", "rescan target, revision, or check set is incompatible"
        )
    previous = {check.check: check for check in original.checks}
    for check in current.checks:
        old = previous[check.check]
        if (
            check.tool_id != old.tool_id
            or check.scanner != old.scanner
            or check.scanner_version != old.scanner_version
            or check.configuration_identity != old.configuration_identity
        ):
            raise ToolRuntimeError(
                "INVALID_ARGUMENT", "rescan scanner configuration is incompatible"
            )


def _follow_up_review(
    args: SecurityFollowUpReviewArgs, ctl: ArtifactCtl, reviewer: str
) -> dict[str, Any]:
    prior, _ = _read_finding_review(ctl, args.prior_review_ref)
    if prior.review_kind != "initial":
        raise ToolRuntimeError(
            "INVALID_ARGUMENT", "follow-up requires an initial review"
        )
    original, author = _read_source_report(ctl, prior.source_report_ref, reviewer)
    current, _ = _read_source_report(ctl, args.rescan_report_ref, reviewer)
    _matching_rescan(original, current)
    accepted = {
        item.finding_id for item in prior.finding_reviews if item.decision == "accepted"
    }
    if not accepted:
        raise ToolRuntimeError(
            "INVALID_ARGUMENT", "prior review has no accepted findings"
        )
    _exact_review_ids([item.finding_id for item in args.closure_reviews], accepted)
    current_candidates = set(_candidate_findings(current))
    matched = {
        finding_id
        for item in args.closure_reviews
        for finding_id in item.current_finding_ids
    }
    if not matched <= current_candidates:
        raise ToolRuntimeError(
            "INVALID_ARGUMENT", "closure cites an unknown current candidate"
        )
    _exact_review_ids(
        [item.finding_id for item in args.new_finding_reviews],
        current_candidates - matched,
    )
    statuses = {item.outcome for item in args.closure_reviews}
    actionable = any(item.decision != "rejected" for item in args.new_finding_reviews)
    return {
        "source_report_ref": prior.source_report_ref,
        "assessment_id": original.assessment_id,
        "scope": original.scope,
        "report_author_agent_id": author.agent_id,
        "review_status": next(iter(statuses))
        if len(statuses) == 1 and not actionable
        else "mixed",
        "closure_reviews": args.closure_reviews,
        "new_finding_reviews": args.new_finding_reviews,
        "prior_review_ref": args.prior_review_ref,
        "rescan_report_ref": args.rescan_report_ref,
        "rescan_revision": current.scope.target_revision,
        "evidence_refs": list(
            dict.fromkeys(
                [
                    args.prior_review_ref,
                    prior.source_report_ref,
                    args.rescan_report_ref,
                    *original.evidence_refs,
                    *current.evidence_refs,
                ]
            )
        ),
    }


def _redact_review_prose(report: SecurityFindingReview) -> SecurityFindingReview:
    payload = report.model_dump(mode="json", exclude_none=True)
    prose, count = redact_mapping(
        {"summary": payload["summary"], "limitations": payload["limitations"]}
    )
    payload.update(prose)
    for section in (
        "finding_reviews",
        "closure_reviews",
        "new_finding_reviews",
        "remediation_brief",
    ):
        for item in payload[section]:
            prose, redacted = redact_mapping(
                {
                    key: item[key]
                    for key in (
                        "rationale",
                        "remediation_objective",
                        "verification_criteria",
                        "evidence_requests",
                        "next_step_guidance",
                    )
                    if key in item
                }
            )
            item.update(prose)
            count += redacted
    try:
        report = SecurityFindingReview.model_validate(
            {**payload, "redaction_count": count}
        )
    except ValidationError as exc:
        raise ToolRuntimeError(
            "INVALID_ARGUMENT",
            "redacted review exceeds field limits; shorten the prose",
        ) from exc
    return report


def _follow_up_source(
    args: SecurityFollowUpReviewArgs, ctx: RuntimeContext
) -> TaskLifecycleRecord:
    record = (
        ctx.task_manager.get_task(args.source_task_id)
        if ctx.task_manager is not None
        else None
    )
    if record is None or not record.cron_job_id:
        raise ToolRuntimeError("POLICY_DENIED", "follow-up source task is unavailable")
    _validate_follow_up_link(record.metadata, args)
    return record


def _validate_follow_up_link(
    metadata: dict[str, Any], args: SecurityFollowUpReviewArgs
) -> None:
    repair = metadata.get("security_repair") or {}
    scan = metadata.get("security_scan") or {}
    attempt = scan.get("last_attempt") or {}
    if (
        repair.get("review_ref") != args.prior_review_ref
        or scan.get("status") != "completed"
        or attempt.get("status") != "completed"
        or attempt.get("run_id") != scan.get("completed_run_id")
        or attempt.get("report_ref") != args.rescan_report_ref
        or repair.get("finding_id")
        not in {item.finding_id for item in args.closure_reviews}
    ):
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "follow-up does not match the source repair and latest rescan",
        )


def _link_follow_up(
    args: SecurityFollowUpReviewArgs, ctx: RuntimeContext, ref: str
) -> None:
    record = _follow_up_source(args, ctx)

    def link(metadata: dict[str, Any]) -> dict[str, Any]:
        _validate_follow_up_link(metadata, args)
        repair = metadata["security_repair"]
        outcome = next(
            item.outcome
            for item in args.closure_reviews
            if item.finding_id == repair["finding_id"]
        )
        return {
            **metadata,
            "security_repair": {
                **repair,
                "follow_up_review_ref": ref,
                "rescan_report_ref": args.rescan_report_ref,
                "finding_outcome": outcome,
            },
        }

    ctx.task_manager.mutate_task_metadata(task_id=record.task_id, mutate=link)
    ctx.artifactctl.ref_add(
        "collection", "security-schedule:" + record.cron_job_id, ref
    )


def publish_security_review(
    args: SecurityInitialReviewArgs | SecurityFollowUpReviewArgs, *, ctx: RuntimeContext
) -> dict[str, Any]:
    if ctx.permission_mode != "readonly":
        raise ToolRuntimeError(
            "POLICY_DENIED", "security review requires readonly permission"
        )
    if not ctx.agent_id or not ctx.session_id or not ctx.trace_id:
        raise ToolRuntimeError(
            "POLICY_DENIED",
            "security review requires runtime agent, session and trace identity",
        )
    if ctx.artifactctl is None:
        raise ToolRuntimeError(
            "INTERNAL_ERROR", "security review requires canonical artifact storage"
        )
    if isinstance(args, SecurityFollowUpReviewArgs) and args.source_task_id is not None:
        _follow_up_source(args, ctx)
    try:
        values = (
            _initial_review(args, ctx.artifactctl, ctx.agent_id)
            if isinstance(args, SecurityInitialReviewArgs)
            else _follow_up_review(args, ctx.artifactctl, ctx.agent_id)
        )
    except ValidationError as exc:
        raise ToolRuntimeError(
            "INVALID_ARGUMENT", "review evidence has an invalid schema"
        ) from exc
    report = SecurityFindingReview(
        review_id=uuid.uuid4().hex,
        review_kind=args.review_kind,
        created_at=utc_now_iso(),
        reviewer_agent_id=ctx.agent_id,
        reviewer_session_id=ctx.session_id,
        reviewer_trace_id=ctx.trace_id,
        summary=args.summary,
        limitations=args.limitations,
        redaction_count=0,
        **values,
    )
    report = _redact_review_prose(report)
    artifact = ctx.write_artifact(
        f"security/review-{report.review_id}.json",
        report.model_dump_json(exclude_none=True, indent=2).encode(),
        "application/json",
        durable=True,
    )
    if artifact.canonical_ref is None:
        raise ToolRuntimeError(
            "INTERNAL_ERROR",
            "security review publication requires a canonical artifact",
        )
    if isinstance(args, SecurityFollowUpReviewArgs) and args.source_task_id is not None:
        _link_follow_up(args, ctx, artifact.canonical_ref)
    return {
        "ok": True,
        "review_id": report.review_id,
        "schema_version": report.schema_version,
        "review_kind": report.review_kind,
        "review_status": report.review_status,
        "finding_count": len(report.finding_reviews)
        + len(report.closure_reviews)
        + len(report.new_finding_reviews),
        "accepted_count": sum(
            item.decision == "accepted"
            for item in (*report.finding_reviews, *report.new_finding_reviews)
        ),
        "redaction_count": report.redaction_count,
        "review_ref": artifact.canonical_ref,
        "source_report_ref": report.source_report_ref,
        "target_revision": report.scope.target_revision,
        "remediation_brief": [
            item.model_dump(mode="json", exclude_none=True)
            for item in report.remediation_brief
        ],
        "artifact_ref": artifact.canonical_ref,
        "artifact_refs": [artifact.canonical_ref],
        "content": f"Published security review with status={report.review_status}",
    }
