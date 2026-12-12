"""Live turn-control routes for state, pause, resume and redirect."""

from __future__ import annotations

import re
from typing import Any, cast
from urllib.parse import unquote

from openminion.api.operations import turn_control

from .contracts import APIRouteContext, RouteResult

_LOOKUP_RE = re.compile(r"/v1/turns/([^/]+)")
_ACTION_RE = re.compile(r"/v1/turns/([^/]+)/(pause|resume|redirect)")


def handle_request(
    ctx: APIRouteContext,
    *,
    method_name: str,
    path: str,
    body: dict[str, Any] | None,
    query: str | None,
) -> RouteResult | None:
    del query
    if method_name == "GET" and (lookup := _LOOKUP_RE.fullmatch(path)) is not None:
        return cast(
            RouteResult,
            turn_control.turn_state(
                ctx,
                path=path,
                trace_id=unquote(lookup.group(1)),
            ),
        )
    if method_name != "POST":
        return None
    action_match = _ACTION_RE.fullmatch(path)
    if action_match is None:
        return None
    trace_id = unquote(action_match.group(1))
    action = action_match.group(2)
    if action == "redirect":
        return cast(
            RouteResult,
            turn_control.redirect_turn(ctx, path=path, trace_id=trace_id, body=body),
        )
    if action == "resume":
        return cast(
            RouteResult,
            turn_control.resume_turn(ctx, path=path, trace_id=trace_id, body=body),
        )
    return cast(
        RouteResult,
        turn_control.pause_turn(ctx, path=path, trace_id=trace_id, body=body),
    )


__all__ = ["handle_request"]
