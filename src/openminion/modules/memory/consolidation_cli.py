"""Manual memory-consolidation command for the memctl control surface."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn

import typer

from openminion.base.config import ConfigError
from openminion.base.config.manager import ConfigManagerError
from openminion.cli.config import load_cli_config
from openminion.modules.llm.errors import LLMCtlError
from openminion.modules.memory.config import load_config
from openminion.modules.memory.diagnostics.operability import serialize_for_json
from openminion.modules.memory.errors import StoreReadError

if TYPE_CHECKING:
    from openminion.modules.llm import RuntimeLLMHandle
    from openminion.modules.memory.runtime.consolidation.coordinator import (
        ConsolidationConfig,
        ConsolidationCycleResult,
    )
    from openminion.modules.memory.runtime.consolidation.eligibility import (
        EligibilityResult,
    )

ServiceFactory = Callable[[str | None, typer.Context], Any]

MANUAL_TURN_ID = "manual"
_FORCEABLE_GATES = frozenset({"IDLE_GATE_NOT_MET", "RATE_LIMIT_INSUFFICIENT"})
_COMMAND_ERRORS = (
    LLMCtlError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
    sqlite3.Error,
)
_LOGGER = logging.getLogger(__name__)


def _abort_command(message: str, code: int) -> NoReturn:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code)


def _require_text(value: str, option: str) -> str:
    normalized = str(value or "").strip()
    if not normalized:
        _abort_command(f"{option} must be non-empty", 2)
    return normalized


def _selected_model(config: Any, explicit_model: str | None) -> str | None:
    if explicit_model is not None:
        normalized = explicit_model.strip()
        if not normalized:
            _abort_command("--model must be non-empty", 2)
        return normalized
    configured = str(config.consolidation.consolidation_model or "").strip()
    return configured or None


def _cycle_config(config: Any, selected_model: str | None) -> ConsolidationConfig:
    from openminion.modules.memory.runtime.consolidation.coordinator import (
        ConsolidationConfig as CycleConfig,
    )

    return CycleConfig(
        recent_rollout_limit=config.consolidation.recent_rollout_limit,
        idle_seconds_before_eligible=(
            config.consolidation.idle_seconds_before_eligible
        ),
        min_rate_limit_remaining_percent=(
            config.consolidation.min_rate_limit_remaining_percent
        ),
        consolidation_model=selected_model,
    )


def _cycle_facts(
    result: ConsolidationCycleResult,
    *,
    session_id: str,
    agent_id: str,
    target_scope: str,
    turn_id: str,
    model_name: str | None,
    force: bool,
    gate_bypassed_reason: str | None,
) -> dict[str, Any]:
    payload = asdict(result)
    payload.update(
        {
            "session_id": session_id,
            "agent_id": agent_id,
            "target_scope": target_scope,
            "turn_id": turn_id,
            "model": model_name,
            "force": force,
            "gate_bypassed_reason": gate_bypassed_reason,
            "manual_marker": "in-memory",
            "manual_gating": "fresh-in-memory",
            "rate_limit_probe": "unavailable",
            "maintenance_path": "unchanged",
        }
    )
    return payload


def _render_human(facts: dict[str, Any]) -> None:
    typer.echo(f"Consolidation: {facts['reason_code']}")
    typer.echo(f"  session: {facts['session_id']}")
    typer.echo(f"  agent: {facts['agent_id']}")
    typer.echo(f"  target_scope: {facts['target_scope']}")
    typer.echo(f"  turn_id: {facts['turn_id']}")
    typer.echo(f"  model: {facts['model'] or 'not resolved (no eligible work)'}")
    gate_bypassed = facts.get("gate_bypassed_reason")
    if gate_bypassed:
        typer.echo(
            "  force: bypassed manual idle/rate-limit gate "
            f"({gate_bypassed}; no live rate-limit probe)"
        )
    elif facts.get("force"):
        typer.echo("  force: no manual idle/rate-limit bypass was needed")
    typer.echo(f"  eligibility: {facts['eligibility_reason_code']}")
    typer.echo(
        "  gating: manual only; fresh in-memory working state; no live rate-limit probe"
    )

    write_result = facts.get("write_result") or {}
    if write_result:
        typer.echo(
            "  writes: "
            f"promoted={write_result.get('promoted_count', 0)} "
            f"kept={write_result.get('kept_count', 0)} "
            f"discarded={write_result.get('discarded_count', 0)} "
            f"deferred={write_result.get('deferred_count', 0)}"
        )
        for error in list(write_result.get("errors") or []):
            typer.echo(f"  write error: {error}", err=True)
    if facts["reason_code"] == "NO_RECENT_ROLLOUT":
        typer.echo(
            "  no proposed candidates for "
            f"session={facts['session_id']} agent={facts['agent_id']}"
        )
    if facts["reason_code"] in _FORCEABLE_GATES:
        typer.echo(
            "  hint: rerun with --force to bypass the manual idle/rate-limit "
            "gate; manual runs have no live rate-limit probe"
        )
    if facts.get("marker_result"):
        typer.echo(
            "  manual marker: in-memory only (not durable); "
            "maintenance/cron path unchanged"
        )
    else:
        typer.echo("  manual marker: not recorded; maintenance/cron path unchanged")


def _forced_config(cycle_config: ConsolidationConfig) -> ConsolidationConfig:
    return replace(
        cycle_config,
        idle_seconds_before_eligible=0,
        min_rate_limit_remaining_percent=0,
    )


def _admit_manual_run(
    service: Any,
    state: SimpleNamespace,
    cycle_config: ConsolidationConfig,
    *,
    force: bool,
) -> tuple[EligibilityResult, ConsolidationConfig, str | None]:
    """Return the preflight decision; no model handle exists at this point.

    The cycle re-checks eligibility when it runs, so this decision only says
    whether a model is needed, never that the cycle will be admitted.
    """
    from openminion.modules.memory.runtime.consolidation.eligibility import (
        ConsolidationEligibilityChecker,
    )

    checker = ConsolidationEligibilityChecker(
        service,
        working_state_probe=lambda _session_id, _agent_id: state,
    )
    now = datetime.now(timezone.utc)
    decision = checker.is_eligible(
        session_id=state.session_id,
        agent_id=state.agent_id,
        config=cycle_config,
        now=now,
    )
    if decision.is_eligible or not force:
        return decision, cycle_config, None
    if str(decision.reason_code) not in _FORCEABLE_GATES:
        return decision, cycle_config, None
    forced_config = _forced_config(cycle_config)
    forced = checker.is_eligible(
        session_id=state.session_id,
        agent_id=state.agent_id,
        config=forced_config,
        now=now,
    )
    return forced, forced_config, str(decision.reason_code)


def _execute_manual(
    *,
    service_factory: ServiceFactory,
    ctx: typer.Context,
    db: str | None,
    session: str,
    agent: str,
    scope: str,
    turn: str,
    model: str | None,
    force: bool,
) -> tuple[dict[str, Any], int]:
    try:
        config = load_config(env=dict(os.environ))
    except _COMMAND_ERRORS as exc:
        _abort_command(f"cannot load memory config: {exc}", 1)
    selected_model = _selected_model(config, model)

    try:
        base_config = load_cli_config()
    except (ConfigManagerError, ConfigError) as exc:
        _abort_command(f"cannot load configuration: {exc}", 1)

    cycle_config = _cycle_config(config, selected_model)
    try:
        service = service_factory(db, ctx)
    except _COMMAND_ERRORS as exc:
        _abort_command(f"memory store unavailable: {exc}", 1)

    state = SimpleNamespace(
        session_id=session,
        agent_id=agent,
        module_state={},
    )
    from openminion.modules.memory.runtime.consolidation.coordinator import (
        ConsolidationCycleResult as CycleResult,
    )

    try:
        decision, run_config, gate_bypassed_reason = _admit_manual_run(
            service, state, cycle_config, force=force
        )
    except StoreReadError as exc:
        _abort_command(f"memory store read failed [{exc.code}]: {exc}", 1)
    except _COMMAND_ERRORS as exc:
        _abort_command(f"consolidation cycle failed: {exc}", 1)

    if not decision.is_eligible:
        result = CycleResult(
            applied=False,
            reason_code=decision.reason_code,
            eligibility_reason_code=decision.reason_code,
            state_hash=decision.state_hash,
        )
        return (
            _cycle_facts(
                result,
                session_id=session,
                agent_id=agent,
                target_scope=scope,
                turn_id=turn,
                model_name=selected_model,
                force=force,
                gate_bypassed_reason=gate_bypassed_reason,
            ),
            1,
        )

    return _run_admitted_cycle(
        service=service,
        state=state,
        base_config=base_config,
        selected_model=selected_model,
        run_config=run_config,
        session_id=session,
        agent_id=agent,
        target_scope=scope,
        turn_id=turn,
        force=force,
        gate_bypassed_reason=gate_bypassed_reason,
    )


def _run_admitted_cycle(
    *,
    service: Any,
    state: SimpleNamespace,
    base_config: Any,
    selected_model: str | None,
    run_config: ConsolidationConfig,
    session_id: str,
    agent_id: str,
    target_scope: str,
    turn_id: str,
    force: bool,
    gate_bypassed_reason: str | None,
) -> tuple[dict[str, Any], int]:
    from openminion.modules.memory.runtime.consolidation.coordinator import (
        run_consolidation_cycle,
    )

    handle: RuntimeLLMHandle | None = None
    try:
        from openminion.modules.llm.providers.factory import build_runtime_llm_handle

        try:
            handle = build_runtime_llm_handle(base_config, _LOGGER)
        except _COMMAND_ERRORS as exc:
            _abort_command(f"consolidation model unavailable: {exc}", 2)
        model_name = selected_model or str(handle.model or "").strip()
        if not model_name:
            _abort_command(
                "no consolidation model configured; pass --model or configure "
                "consolidation.consolidation_model",
                2,
            )

        try:
            result = run_consolidation_cycle(
                service,
                working_state=state,
                primary_model_handle=handle,
                config=run_config,
                target_scope=target_scope,
                turn_id=turn_id,
            )
            # The candidate can change after the preflight admitted it; --force
            # applies to the cycle's own admission, as it did before preflight.
            if (
                force
                and gate_bypassed_reason is None
                and str(result.reason_code) in _FORCEABLE_GATES
            ):
                gate_bypassed_reason = str(result.reason_code)
                result = run_consolidation_cycle(
                    service,
                    working_state=state,
                    primary_model_handle=handle,
                    config=_forced_config(run_config),
                    target_scope=target_scope,
                    turn_id=turn_id,
                )
        except StoreReadError as exc:
            _abort_command(f"memory store read failed [{exc.code}]: {exc}", 1)
        except _COMMAND_ERRORS as exc:
            _abort_command(f"consolidation cycle failed: {exc}", 1)

        code = 0 if str(result.reason_code) in {"OK", "ALREADY_CONSOLIDATED"} else 1
        return (
            _cycle_facts(
                result,
                session_id=session_id,
                agent_id=agent_id,
                target_scope=target_scope,
                turn_id=turn_id,
                model_name=model_name,
                force=force,
                gate_bypassed_reason=gate_bypassed_reason,
            ),
            code,
        )
    finally:
        if handle is not None:
            handle.close()


def register_consolidate_command(
    app: typer.Typer,
    *,
    service_factory: ServiceFactory,
) -> None:
    """Register `memctl consolidate` on the canonical memory CLI."""

    @app.command("consolidate")
    def consolidate_command(
        ctx: typer.Context,
        session_id: str = typer.Option(..., "--session-id"),
        agent_id: str = typer.Option(..., "--agent-id"),
        target_scope: str = typer.Option(..., "--target-scope"),
        turn_id: str = typer.Option(MANUAL_TURN_ID, "--turn-id"),
        model: str | None = typer.Option(None, "--model"),
        force: bool = typer.Option(False, "--force"),
        json_out: bool = typer.Option(False, "--json"),
        db: str | None = typer.Option(None, "--db"),
    ) -> None:
        """Run one manual memory-consolidation cycle.

        Manual runs are independent: each invocation uses a fresh in-memory
        working state, so repeated runs re-read the store and
        ALREADY_CONSOLIDATED is not a cross-invocation outcome. No live
        rate-limit probe is supplied, so the rate gate treats remaining budget
        as 100 percent and only the idle gate can block. `--force` bypasses the
        manual idle/rate thresholds and says so. Partial writes leave the
        in-memory marker unrecorded for the next run. Concurrent runs are not
        serialized end to end. The scheduled task.consolidate_memory path is
        separate and unchanged.
        """
        session = _require_text(session_id, "--session-id")
        agent = _require_text(agent_id, "--agent-id")
        scope = _require_text(target_scope, "--target-scope")
        turn = _require_text(turn_id, "--turn-id")
        expected_scope = f"agent:{agent}"
        if scope != expected_scope:
            _abort_command(
                f"--target-scope must be {expected_scope!r} for this agent "
                f"(got {scope!r})",
                2,
            )
        facts, code = _execute_manual(
            service_factory=service_factory,
            ctx=ctx,
            db=db,
            session=session,
            agent=agent,
            scope=scope,
            turn=turn,
            model=model,
            force=force,
        )
        if json_out:
            typer.echo(json.dumps(serialize_for_json(facts), default=str))
        else:
            _render_human(facts)
        if code:
            raise typer.Exit(code)


__all__ = ["MANUAL_TURN_ID", "register_consolidate_command"]
