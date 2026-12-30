from __future__ import annotations

import shlex
import hashlib
import shutil
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from openminion.base.redaction import redact_sensitive_text
from openminion.modules.task.autonomy import (
    AutonomyProofPacket,
    AutonomyRun,
    AutonomyRunStatus,
    AutonomyRunStore,
    TestEvidence,
    TestEvidenceStatus,
    VerificationWaiver,
    build_local_workspace_ref,
    build_terminal_proof_packet,
    now_ms,
)

from .models import (
    ProjectCheckpoint,
    ProjectRun,
    ProjectVerificationState,
    SecurityRepairContext,
)

if TYPE_CHECKING:
    from .turn import ProjectTurnResult
from openminion.modules.task.constants import (
    DEFAULT_PROJECT_VERIFICATION_TIMEOUT_SECONDS,
    PROJECT_VERIFICATION_OUTPUT_SUMMARY_MAX_CHARS,
)


class ProjectVerificationDomain(StrEnum):
    CODING = "coding"
    RESEARCH = "research"
    OPERATIONS = "operations"
    CROSS_APPLICATION = "cross_application"


class ProjectDomainVerificationStatus(StrEnum):
    VERIFIED = "verified"
    PARTIAL = "partial"
    BLOCKED = "blocked"
    NEEDS_USER = "needs_user"
    FAILED = "failed"


class ProjectDomainVerificationContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: ProjectVerificationDomain
    required_evidence_kinds: tuple[str, ...] = Field(min_length=1)
    verifier_ref: str = Field(min_length=1)


class ProjectDomainVerificationEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: ProjectVerificationDomain
    evidence_kinds: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    unsupported_reason: str | None = None
    needs_user_reason: str | None = None
    malformed: bool = False
    prose_only_completion: bool = False
    verifier_failed: bool = False

    @model_validator(mode="after")
    def _require_evidence_refs(self) -> "ProjectDomainVerificationEvidence":
        if self.evidence_kinds and not self.evidence_refs:
            raise ValueError(
                "evidence_refs are required when evidence_kinds are present"
            )
        return self


class ProjectVerificationClosure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: ProjectVerificationDomain
    status: ProjectDomainVerificationStatus
    reason: str
    evidence_refs: tuple[str, ...] = ()
    missing_evidence_kinds: tuple[str, ...] = ()


def security_repair_file_identity(path: Path) -> str:
    if path.is_symlink():
        content = b"link:" + str(path.readlink()).encode()
    else:
        content = str(path.stat().st_mode & 0o111).encode() + b":" + path.read_bytes()
    return hashlib.sha256(content).hexdigest()


def check_security_repair_files(
    context: SecurityRepairContext, workspace: Path
) -> None:
    for name, identity in context.protected_files.items():
        path = workspace / name
        if (
            not path.exists() and not path.is_symlink()
        ) or security_repair_file_identity(path) != identity:
            raise ValueError(f"security repair changed protected input: {name}")
    for arguments in (
        ("diff", "--name-only", "--no-renames", "-z", context.base_revision),
        ("ls-files", "--others", "--exclude-standard", "-z"),
    ):
        result = subprocess.run(
            ("git", "-C", str(workspace), *arguments),
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        changed = set(result.stdout.split("\0")) - {""}
        if changed - set(context.write_paths):
            raise ValueError("security repair changed paths outside approved scope")


def run_security_repair_baseline(
    context: SecurityRepairContext,
    commands: tuple[str, ...],
    *,
    timeout_seconds: int,
) -> tuple[TestEvidence, ...]:
    if not commands:
        raise ValueError("security repair requires a reproducing verifier")
    workspace = Path(context.repository)
    check_security_repair_files(context, workspace)
    evidence = run_project_verification_commands(
        commands,
        workspace=workspace,
        timeout_seconds=timeout_seconds,
    )
    check_security_repair_files(context, workspace)
    return evidence


def check_security_repair_baseline(checkpoint: ProjectCheckpoint) -> None:
    evidence = tuple(
        TestEvidence.model_validate(item)
        for item in cast(
            list[object], checkpoint.payload.get("security_repair_baseline", ())
        )
    )
    commands = checkpoint.project_run.execution_selectors.verification_commands
    if (
        not evidence
        or tuple(
            tuple(shlex.split(item.command))
            if isinstance(item.command, str)
            else item.command
            for item in evidence
        )
        != tuple(tuple(shlex.split(command)) for command in commands)
        or any(item.exit_code is None or item.exit_code < 0 for item in evidence)
        or not any(
            item.exit_code is not None and item.exit_code > 0 for item in evidence
        )
    ):
        raise ValueError(
            "security repair requires retained failing-before verification"
        )


def evaluate_project_verification_closure(
    contract: ProjectDomainVerificationContract,
    evidence: ProjectDomainVerificationEvidence,
) -> ProjectVerificationClosure:
    if evidence.domain != contract.domain:
        raise ValueError("verification evidence domain must match contract domain")
    if evidence.malformed or evidence.prose_only_completion:
        return ProjectVerificationClosure(
            domain=contract.domain,
            status=ProjectDomainVerificationStatus.FAILED,
            reason="malformed_or_prose_only_evidence",
            evidence_refs=evidence.evidence_refs,
        )
    if evidence.verifier_failed:
        return ProjectVerificationClosure(
            domain=contract.domain,
            status=ProjectDomainVerificationStatus.FAILED,
            reason="verifier_failed",
            evidence_refs=evidence.evidence_refs,
        )
    unsupported_reason = (evidence.unsupported_reason or "").strip()
    if unsupported_reason:
        return ProjectVerificationClosure(
            domain=contract.domain,
            status=ProjectDomainVerificationStatus.BLOCKED,
            reason=f"unsupported_verification:{unsupported_reason}",
            evidence_refs=evidence.evidence_refs,
        )
    needs_user_reason = (evidence.needs_user_reason or "").strip()
    if needs_user_reason:
        return ProjectVerificationClosure(
            domain=contract.domain,
            status=ProjectDomainVerificationStatus.NEEDS_USER,
            reason=f"needs_user:{needs_user_reason}",
            evidence_refs=evidence.evidence_refs,
        )

    missing = tuple(
        kind
        for kind in contract.required_evidence_kinds
        if kind not in set(evidence.evidence_kinds)
    )
    if missing:
        return ProjectVerificationClosure(
            domain=contract.domain,
            status=ProjectDomainVerificationStatus.PARTIAL,
            reason="missing_required_evidence",
            evidence_refs=evidence.evidence_refs,
            missing_evidence_kinds=missing,
        )
    return ProjectVerificationClosure(
        domain=contract.domain,
        status=ProjectDomainVerificationStatus.VERIFIED,
        reason="required_evidence_present",
        evidence_refs=evidence.evidence_refs,
    )


def evaluate_project_turn_verification(
    run: AutonomyRun,
    turn: ProjectTurnResult,
    verification: tuple[TestEvidence, ...],
) -> ProjectVerificationClosure:
    from .progress import AutonomyLoopConditionKind

    if (
        turn.condition == AutonomyLoopConditionKind.WAITING
        and turn.pending_confirmation_command_id
    ):
        return ProjectVerificationClosure(
            domain=ProjectVerificationDomain(
                run.execution_selectors.verification_domain
            ),
            status=ProjectDomainVerificationStatus.NEEDS_USER,
            reason="needs_user:pending_confirmation",
            evidence_refs=turn.evidence_refs,
        )
    passed = bool(verification) and all(
        item.status == TestEvidenceStatus.PASSED for item in verification
    )
    evidence_kinds = tuple(turn.evidence_kinds)
    waiver_reason = str(
        run.execution_selectors.verification_waiver_reason or ""
    ).strip()
    if waiver_reason:
        evidence_kinds = (*evidence_kinds, "waiver")
        verification_refs: tuple[str, ...] = (f"waiver:{run.run_id}",)
    else:
        verification_refs = ()
    if passed and "verification" not in evidence_kinds:
        evidence_kinds = (*evidence_kinds, "verification")
    if (
        any(
            item.status == TestEvidenceStatus.PASSED
            and (
                tuple(shlex.split(item.command))
                if isinstance(item.command, str)
                else tuple(item.command)
            )
            == ("git", "status")
            for item in verification
        )
        and "repository_status" not in evidence_kinds
    ):
        evidence_kinds = (*evidence_kinds, "repository_status")
    verification_refs += tuple(
        f"command:{index}:{item.status.value}"
        for index, item in enumerate(verification, start=1)
    )
    selectors = run.execution_selectors
    return evaluate_project_verification_closure(
        ProjectDomainVerificationContract(
            domain=ProjectVerificationDomain(selectors.verification_domain),
            required_evidence_kinds=selectors.required_evidence_kinds,
            verifier_ref=selectors.verifier_ref,
        ),
        ProjectDomainVerificationEvidence(
            domain=ProjectVerificationDomain(selectors.verification_domain),
            evidence_kinds=evidence_kinds,
            evidence_refs=tuple(
                dict.fromkeys((*turn.evidence_refs, *verification_refs))
            ),
            verifier_failed=(
                not waiver_reason
                and any(
                    item.status == TestEvidenceStatus.FAILED for item in verification
                )
            ),
        ),
    )


def project_verification_refs(
    cycle_id: str, checks: tuple[TestEvidence, ...]
) -> tuple[str, ...]:
    return tuple(
        f"verification:{cycle_id}:{index}:{item.status.value}"
        for index, item in enumerate(checks, start=1)
    )


def verified_project_checks(
    checkpoint: ProjectCheckpoint, *, revision: str
) -> tuple[str, ...]:
    from .turn import approved_project_objective

    run = checkpoint.project_run
    commands = run.execution_selectors.verification_commands
    checks = tuple(
        TestEvidence.model_validate(item)
        for item in cast(list[object], checkpoint.payload.get("verification", ()))
    )
    if (
        run.status != AutonomyRunStatus.COMPLETED
        or run.verification_state != ProjectVerificationState.VERIFIED
        or approved_project_objective(checkpoint).get("verification") != list(commands)
        or len(checks) != len(commands)
    ):
        return ()
    for check, command in zip(checks, commands, strict=True):
        if (
            check.status != TestEvidenceStatus.PASSED
            or check.exit_code != 0
            or run.workspace_ref
            != f"local:{check.cwd_ref}#commit={revision};dirty=clean"
            or check.command != tuple(shlex.split(command))
        ):
            return ()
    refs = project_verification_refs(checkpoint.checkpoint_id, checks)
    return refs if set(refs).issubset(run.verifier_refs) else ()


def build_project_terminal_proof(
    run: AutonomyRun,
    *,
    verification: tuple[TestEvidence, ...],
    cycle_summaries: tuple[str, ...],
    artifact_refs: tuple[str, ...] = (),
) -> AutonomyProofPacket:
    waiver_reason = str(
        run.execution_selectors.verification_waiver_reason or ""
    ).strip()
    waiver = (
        VerificationWaiver(reason=waiver_reason, recorded_at_ms=run.updated_at_ms)
        if waiver_reason
        else None
    )
    if waiver is not None:
        validation_summary = "Project verification was explicitly waived."
    elif verification and all(
        item.status == TestEvidenceStatus.PASSED for item in verification
    ):
        validation_summary = "Project verification commands passed."
    else:
        validation_summary = "Project closed without verified completion."
    return build_terminal_proof_packet(
        run,
        validation_summary=validation_summary,
        final_operator_summary=run.operator_summary or "Autonomy project closed.",
        cycle_summaries=cycle_summaries,
        tests_run=verification,
        artifact_refs=artifact_refs,
        verification_waiver=waiver,
    )


def write_project_terminal_proof(
    store: AutonomyRunStore,
    run: AutonomyRun,
    project_run: ProjectRun,
    *,
    verification: tuple[TestEvidence, ...],
    cycle_summaries: tuple[str, ...],
    workspace: Path,
) -> AutonomyRun:
    proof_run = run.model_copy(
        update={"workspace_ref": build_local_workspace_ref(workspace)}
    )
    store.write_proof_packet(
        build_project_terminal_proof(
            proof_run,
            verification=verification,
            cycle_summaries=cycle_summaries,
            artifact_refs=project_run.artifact_refs,
        )
    )
    return run.model_copy(
        update={"proof_packet_ref": store.require(run.run_id).proof_packet_ref}
    )


def validate_project_verifier(
    commands: tuple[str, ...],
    *,
    workspace: Path,
    required: bool,
) -> None:
    if not workspace.is_dir():
        raise ValueError(f"project workspace is not a directory: {workspace}")
    if required and not commands:
        raise ValueError("project verification commands are required")
    for command in commands:
        try:
            argv = tuple(shlex.split(command))
        except ValueError as exc:
            raise ValueError(
                f"verification command could not be parsed: {exc}"
            ) from exc
        if not argv:
            raise ValueError("verification command must not be empty")
        executable = Path(argv[0]).expanduser()
        if executable.is_absolute() or len(executable.parts) > 1:
            candidate = (
                executable if executable.is_absolute() else workspace / executable
            )
            if not candidate.is_file():
                raise ValueError(f"verification executable is unavailable: {argv[0]}")
        elif shutil.which(argv[0]) is None:
            raise ValueError(f"verification executable is unavailable: {argv[0]}")


_before_verifier: ContextVar[Callable[[], ProjectCheckpoint] | None] = ContextVar(
    "before_project_verifier", default=None
)


@contextmanager
def project_verification_scope(
    check: Callable[[], ProjectCheckpoint],
) -> Iterator[None]:
    token = _before_verifier.set(check)
    try:
        yield
    finally:
        _before_verifier.reset(token)


def run_project_verification_commands(
    commands: tuple[str, ...],
    *,
    workspace: Path,
    timeout_seconds: int = DEFAULT_PROJECT_VERIFICATION_TIMEOUT_SECONDS,
) -> tuple[TestEvidence, ...]:
    results = []
    check = _before_verifier.get()
    for command in commands:
        if check is not None:
            check()
        results.append(
            _run_project_verification(
                command,
                workspace=workspace,
                timeout_seconds=timeout_seconds,
            )
        )
    return tuple(results)


def _run_project_verification(
    command: str,
    *,
    workspace: Path,
    timeout_seconds: int,
) -> TestEvidence:
    started = now_ms()
    argv = tuple(shlex.split(command))
    try:
        completed = subprocess.run(
            argv,
            cwd=workspace,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return TestEvidence(
            command=argv,
            cwd_ref=str(workspace),
            started_at_ms=started,
            ended_at_ms=now_ms(),
            exit_code=None,
            status=TestEvidenceStatus.FAILED,
            summary=f"verification command failed to run: {type(exc).__name__}",
        )
    output, _ = redact_sensitive_text(str(completed.stdout or "").strip())
    if len(output) > PROJECT_VERIFICATION_OUTPUT_SUMMARY_MAX_CHARS:
        output = output[-PROJECT_VERIFICATION_OUTPUT_SUMMARY_MAX_CHARS:].lstrip()
    passed = completed.returncode == 0
    return TestEvidence(
        command=argv,
        cwd_ref=str(workspace),
        started_at_ms=started,
        ended_at_ms=now_ms(),
        exit_code=completed.returncode,
        passed=1 if passed else 0,
        failed=0 if passed else 1,
        status=TestEvidenceStatus.PASSED if passed else TestEvidenceStatus.FAILED,
        summary=output
        or (
            "verification command passed"
            if passed
            else f"verification command failed with exit code {completed.returncode}"
        ),
    )


__all__ = [
    "ProjectDomainVerificationContract",
    "ProjectDomainVerificationEvidence",
    "ProjectDomainVerificationStatus",
    "ProjectVerificationClosure",
    "ProjectVerificationDomain",
    "build_project_terminal_proof",
    "evaluate_project_turn_verification",
    "evaluate_project_verification_closure",
    "run_project_verification_commands",
    "validate_project_verifier",
    "write_project_terminal_proof",
]
