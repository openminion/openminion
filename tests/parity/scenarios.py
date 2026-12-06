"""Shared session scenario and snapshot comparison for the parity harness."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

from tests.parity.drivers import (
    MessageObservation,
    ParityDriver,
    SessionSummaryObservation,
    TurnObservation,
    UnsupportedSurface,
)
from tests.parity.normalize import (
    content_hash,
    normalize_role,
    normalize_run_state,
    normalize_session_ids,
)

SESSION_ID = "parity-session"
PROMPT = "hello"


@dataclass(frozen=True)
class RawSessionSnapshot:
    """Raw observations collected from one driver."""

    turns: tuple[TurnObservation, ...]
    messages: tuple[MessageObservation, ...]
    session_count: int | None
    session_summary: SessionSummaryObservation | None


@dataclass(frozen=True)
class NormalizedTurn:
    """One turn after id, role and volatile normalization."""

    ok: bool
    session_id: str
    agent: str
    run_state: str
    text_hash: str


@dataclass(frozen=True)
class NormalizedMessage:
    """One message after id, role and volatile normalization."""

    session_id: str
    role: str
    content_hash: str


@dataclass(frozen=True)
class NormalizedSnapshot:
    """The comparable state of one surface for the shared scenario."""

    turns: tuple[NormalizedTurn, ...]
    messages: tuple[NormalizedMessage, ...]
    session_count: int | None
    session_summary: dict[str, object] | None


@dataclass(frozen=True)
class SnapshotDifference:
    """One mismatch between the reference surface and another surface."""

    driver: str
    path: str
    reference: object
    actual: object


def collect_session_snapshot(driver: ParityDriver) -> RawSessionSnapshot:
    """Run the shared session scenario through one driver."""
    with driver:
        first_turn = driver.run_turn(PROMPT, session_id=SESSION_ID)
        second_turn = driver.run_turn(PROMPT, session_id=SESSION_ID)
        messages = tuple(driver.messages(SESSION_ID))
        session_count = _optional_call(driver.session_count)
        session_summary = _optional_call(lambda: driver.session_summary(SESSION_ID))
    return RawSessionSnapshot(
        turns=(first_turn, second_turn),
        messages=messages,
        session_count=session_count,
        session_summary=session_summary,
    )


def _optional_call(call: Any) -> Any:
    try:
        return call()
    except UnsupportedSurface:
        return None


def normalize_session_snapshot(raw: RawSessionSnapshot) -> NormalizedSnapshot:
    """Map one raw snapshot onto the comparable surface-independent shape."""
    session_ids = normalize_session_ids(
        [turn.session_id for turn in raw.turns]
        + [message.session_id for message in raw.messages]
    )
    turns = tuple(
        NormalizedTurn(
            ok=turn.ok,
            session_id=session_ids.get(turn.session_id, ""),
            agent=turn.agent.strip(),
            run_state=normalize_run_state(turn.run_state),
            text_hash=content_hash(turn.final_text),
        )
        for turn in raw.turns
    )
    messages = tuple(
        NormalizedMessage(
            session_id=session_ids.get(message.session_id, ""),
            role=normalize_role(message.role),
            content_hash=content_hash(message.content),
        )
        for message in raw.messages
    )
    summary = None
    if raw.session_summary is not None:
        summary = {
            "session_id": session_ids.get(raw.session_summary.session_id, ""),
            "status": raw.session_summary.status.strip(),
            "agent": raw.session_summary.agent.strip(),
            "message_count": raw.session_summary.message_count,
        }
    return NormalizedSnapshot(
        turns=turns,
        messages=messages,
        session_count=raw.session_count,
        session_summary=summary,
    )


def compare_normalized_snapshots(
    snapshots: Mapping[str, NormalizedSnapshot],
) -> list[SnapshotDifference]:
    """Compare every non-reference surface with the reference snapshot."""
    names = sorted(snapshots)
    reference_name = "cli" if "cli" in snapshots else names[0]
    reference = snapshots[reference_name]
    differences: list[SnapshotDifference] = []
    for name in names:
        if name == reference_name:
            continue
        reference_payload = asdict(reference)
        candidate_payload = asdict(snapshots[name])
        for field in ("session_count", "session_summary"):
            if (
                reference_payload.get(field) is None
                or candidate_payload.get(field) is None
            ):
                reference_payload.pop(field, None)
                candidate_payload.pop(field, None)
        _compare_value(
            reference_payload,
            candidate_payload,
            driver=name,
            path="",
            out=differences,
        )
    return differences


def _compare_value(
    reference: object,
    actual: object,
    *,
    driver: str,
    path: str,
    out: list[SnapshotDifference],
) -> None:
    if isinstance(reference, dict) and isinstance(actual, dict):
        for key in sorted(set(reference) | set(actual)):
            _compare_value(
                reference.get(key),
                actual.get(key),
                driver=driver,
                path=f"{path}.{key}" if path else key,
                out=out,
            )
        return
    if isinstance(reference, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(reference) != len(actual):
            out.append(
                SnapshotDifference(
                    driver=driver,
                    path=f"{path}.length",
                    reference=len(reference),
                    actual=len(actual),
                )
            )
            return
        for index, (ref_item, actual_item) in enumerate(zip(reference, actual)):
            _compare_value(
                ref_item,
                actual_item,
                driver=driver,
                path=f"{path}[{index}]",
                out=out,
            )
        return
    if reference != actual:
        out.append(
            SnapshotDifference(
                driver=driver,
                path=path,
                reference=reference,
                actual=actual,
            )
        )


def unavailable_facts(
    snapshots: Mapping[str, NormalizedSnapshot],
) -> dict[str, tuple[str, ...]]:
    """Return per-driver facts a surface does not expose for comparison."""
    missing: dict[str, tuple[str, ...]] = {}
    for name, snapshot in snapshots.items():
        fields = tuple(
            field
            for field in ("session_count", "session_summary")
            if getattr(snapshot, field) is None
        )
        if fields:
            missing[name] = fields
    return missing


def mutate_snapshot(
    snapshot: NormalizedSnapshot,
    *,
    content_hash_override: str,
) -> NormalizedSnapshot:
    """Return a copy with one message hash changed, for the negative control."""
    messages = list(snapshot.messages)
    if not messages:
        raise ValueError("negative control needs at least one message")
    messages[0] = replace(messages[0], content_hash=content_hash_override)
    return replace(snapshot, messages=tuple(messages))
