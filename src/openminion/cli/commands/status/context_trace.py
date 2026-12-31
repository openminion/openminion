from typing import Any

from openminion.cli.commands.status.session_store import (
    build_status_session_store,
    resolve_status_session_id,
)
from openminion.cli.status.models import (
    build_memory_context_review,
    render_memory_context_review,
)
from openminion.cli.presentation.json_output import print_json_payload
from openminion.modules.context.trace_inspection import (
    ContextTraceLookupError,
    list_context_traces,
)


def run_context_trace_status(args: Any, *, config: Any) -> int:
    session_id = str(getattr(args, "session_id", "") or "").strip()
    turn_id = str(getattr(args, "turn_id", "") or "").strip() or None
    limit = max(1, int(getattr(args, "limit", 50) or 50))
    store = build_status_session_store(args, config)
    resolved_session_id = session_id
    try:
        resolved_session_id = resolve_status_session_id(store, session_id)
        payload = {
            "ok": True,
            **list_context_traces(
                store,
                session_id=resolved_session_id,
                turn_id=turn_id,
                limit=limit,
            ),
        }
        payload["session_id"] = session_id
    except ContextTraceLookupError as exc:
        message = str(exc)
        if resolved_session_id != session_id and resolved_session_id in message:
            message = message.replace(resolved_session_id, session_id)
        payload = {
            "ok": False,
            "code": exc.code,
            "message": message,
            "details": {"session_id": session_id, "turn_id": turn_id},
        }
        if getattr(args, "json", False):
            print_json_payload(payload)
        else:
            print(f"status context-trace: {exc.code} session={session_id}")
            print(f"- message: {message}")
        return 1
    finally:
        store.close()

    review = None
    if getattr(args, "review", False):
        review = build_memory_context_review(
            payload,
            canary_path=getattr(args, "canary", None),
            calibration_path=getattr(args, "calibration", None),
            artifacts_dir=getattr(args, "artifacts_dir", None),
        )
    if getattr(args, "json", False):
        if review is not None:
            payload["review"] = review.to_dict()
        print_json_payload(payload)
        return 0
    if review is not None:
        print(render_memory_context_review(review))
        return 0
    _print_context_trace_status(payload)
    return 0


def _print_context_trace_status(payload: dict[str, Any]) -> None:
    traces = list(payload.get("traces", []) or [])
    print(
        "status context-trace: "
        f"session={payload.get('session_id', '')} count={len(traces)}"
    )
    for item in traces:
        trace = dict(item.get("decision_trace", {}) or {})
        decisions = list(trace.get("decisions", []) or [])
        print(
            "- trace: "
            f"event_id={item.get('event_id', '') or '-'} "
            f"turn={trace.get('turn_id', '') or '-'} "
            f"pack={trace.get('pack_version', '') or '-'} "
            f"status={trace.get('persistence_status', '') or '-'} "
            f"decisions={len(decisions)} "
            f"truncated={trace.get('truncated', False)}"
        )
        for decision in decisions[:5]:
            print(
                "  - decision: "
                f"segment={decision.get('segment_id', '')} "
                f"bucket={decision.get('bucket', '')} "
                f"action={decision.get('action', '')} "
                f"reason={decision.get('reason_code', '')}"
            )


__all__ = ["run_context_trace_status"]
