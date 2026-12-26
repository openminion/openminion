from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

from openminion.modules.telemetry.trace.turn_cost import TurnCostEnvelope
from openminion.modules.telemetry.usage import (
    TOKEN_USAGE_ROLLUP_SCHEMA_VERSION,
    TokenUsageRecord,
    TokenUsageRollupPayload,
    TokenUsageSummary,
    summary_to_json_payload,
)
from openminion.modules.telemetry.usage.contracts import (
    TokenTotalSource,
    TokenUsageAdvisoryPayload,
    TokenUsageRollupCoveragePayload,
    TokenUsageRollupEfficiencyPayload,
    TokenUsageRollupTotalsPayload,
    TokenUsageSessionTrendPayload,
)
from openminion.modules.telemetry.usage.coverage import TokenUsageDimensionCoverage
from openminion.modules.telemetry.usage.token_usage import (
    SURFACE_CONTEXT_BUCKET,
    SURFACE_CONTEXT_PACK,
    SURFACE_LLM_TOTAL,
)
from .provider_coverage import format_provider_coverage, provider_coverage_payload
from .token_costs import (
    format_cost_totals,
    format_optional_cost_usd,
    token_cost_rollup,
)


@dataclass(frozen=True)
class Advisory:
    code: str
    message: str

    def as_payload(self) -> TokenUsageAdvisoryPayload:
        return {"code": self.code, "message": self.message}


def _record_tokens(record: TokenUsageRecord) -> int:
    return int(
        record.total_tokens
        + record.input_tokens
        + record.output_tokens
        + record.reasoning_tokens
        + record.cache_read_tokens
        + record.cache_write_tokens
        + record.estimated_tokens
        + record.saved_tokens
    )


def _format_token_count(value: int) -> str:
    return f"{int(value):,}"


def _format_delta(value: int | None) -> str:
    return "-" if value is None else f"{value:+,}"


def _ratio_bps(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        return 0
    return round((max(0, numerator) * 10_000) / denominator)


def _format_ratio_bps(value: int) -> str:
    return f"{int(value) / 100:.0f}%"


def _top_llm_total(summary: TokenUsageSummary) -> tuple[str, int] | None:
    grouped: dict[tuple[str, str], int] = defaultdict(int)
    for record in summary.records:
        if record.surface != SURFACE_LLM_TOTAL:
            continue
        key = (record.provider or "-", record.model or "-")
        grouped[key] += record.total_tokens
    if not grouped:
        return None
    (provider, model), tokens = max(grouped.items(), key=lambda item: item[1])
    return f"{provider}/{model}", tokens


def _summary_visible_tokens(summary: TokenUsageSummary) -> int:
    return int(
        summary.total_provider_tokens
        + summary.total_derived_tokens
        + summary.totals_by_surface.get(SURFACE_CONTEXT_PACK, 0)
    )


def _summary_llm_tokens(summary: TokenUsageSummary) -> int:
    return int(summary.total_provider_tokens + summary.total_derived_tokens)


def _yes_no_unknown(value: bool | None) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "unknown"


def _format_ranked_totals(label: str, totals: Mapping[str, int]) -> str:
    if not totals:
        return f"{label}: -"
    parts = [
        f"{name or '-'}={_format_token_count(tokens)}"
        for name, tokens in sorted(
            totals.items(), key=lambda item: item[1], reverse=True
        )
        if tokens
    ]
    return f"{label}: " + (", ".join(parts) if parts else "-")


def _add_advisory(advisories: list[Advisory], code: str, message: str) -> None:
    if not any(advisory.code == code for advisory in advisories):
        advisories.append(Advisory(code=code, message=message))


def _format_turn_cost(cost: TurnCostEnvelope | None) -> list[str]:
    if cost is None:
        return []
    parts = [
        f"provider_calls={cost.provider_calls_total}",
        f"post_delivery={cost.provider_calls_post_delivery}",
        f"retries={cost.provider_retries}",
        f"tools={cost.invoked_tool_count}",
        f"duplicate_tools={cost.duplicate_tool_calls}",
        f"policy_denials={cost.policy_denials}",
        f"latency_ms={cost.total_wall_ms if cost.total_wall_ms is not None else '-'}",
        f"success={_yes_no_unknown(cost.task_success)}",
        f"truthful={_yes_no_unknown(cost.final_truthful)}",
    ]
    if cost.call_purposes:
        parts.append("purposes=" + ",".join(cost.call_purposes))
    return ["outcome: " + " ".join(parts)]


def _add_cost_advisories(
    advisories: list[Advisory], cost: TurnCostEnvelope | None
) -> None:
    if cost is None:
        return
    if cost.provider_retries:
        _add_advisory(
            advisories,
            "provider_retry_friction",
            "provider retries increased token friction for this run",
        )
    if cost.provider_calls_post_delivery:
        _add_advisory(
            advisories,
            "post_delivery_calls",
            "post-delivery calls exist; verify they are intentional auxiliary work",
        )
    if cost.duplicate_tool_calls:
        _add_advisory(
            advisories,
            "duplicate_tool_calls",
            "duplicate tool calls detected; inspect tool-loop planning",
        )
    if cost.policy_denials:
        _add_advisory(
            advisories,
            "policy_denial_friction",
            "policy denials consumed turn work; inspect approval/tool policy inputs",
        )
    if cost.task_success is False or cost.final_truthful is False:
        _add_advisory(
            advisories,
            "negative_outcome_tokens",
            "token spend ended with a negative outcome signal; review this run",
        )


def _summary_advisories(
    summary: TokenUsageSummary,
    *,
    cost: TurnCostEnvelope | None = None,
) -> list[Advisory]:
    advisories: list[Advisory] = []
    coverage = summary.coverage
    llm_calls = coverage.llm_call_events
    if coverage.unmetered_llm_call_events:
        _add_advisory(
            advisories,
            "unmetered_llm_calls",
            "some completed or failed LLM events have no usage payload",
        )
    if not summary.complete:
        _add_advisory(
            advisories,
            "event_window_limited",
            "read a larger event window; this report is limited by --event-limit",
        )
    if llm_calls:
        if coverage.provider_identified_llm_call_events < llm_calls:
            _add_advisory(
                advisories,
                "missing_provider_identity",
                "fill provider identity on llm.call.completed events",
            )
        if coverage.model_identified_llm_call_events < llm_calls:
            _add_advisory(
                advisories,
                "missing_model_identity",
                "fill model identity on llm.call.completed events",
            )
        if coverage.total_tokens.missing or coverage.total_tokens.invalid:
            _add_advisory(
                advisories,
                "derived_total_tokens",
                "prefer provider total_tokens; derived totals are less authoritative",
            )
        if coverage.input_tokens.missing or coverage.output_tokens.missing:
            _add_advisory(
                advisories,
                "missing_token_splits",
                "emit both input and output token fields for split analysis",
            )
    if summary.source_event_count:
        if coverage.run_id_present_events < summary.source_event_count:
            _add_advisory(
                advisories,
                "missing_run_correlation",
                "attach run_id to usage-producing events",
            )
        if coverage.llm_call_id_present_events < summary.source_event_count:
            _add_advisory(
                advisories,
                "missing_call_correlation",
                "attach llm_call_id so context/cache facts correlate to calls",
            )
    context_tokens = summary.totals_by_surface.get(SURFACE_CONTEXT_PACK, 0)
    llm_tokens = summary.total_provider_tokens + summary.total_derived_tokens
    if context_tokens and context_tokens >= max(1, llm_tokens):
        _add_advisory(
            advisories,
            "context_dominates",
            "context packing is a major token driver; inspect context buckets first",
        )
    if summary.total_cache_write_tokens and not summary.total_cache_read_tokens:
        _add_advisory(
            advisories,
            "cache_write_without_read",
            "cache writes are present without cache reads; check cache reuse",
        )
    _add_cost_advisories(advisories, cost)
    return advisories


def _format_recommendations(
    summary: TokenUsageSummary,
    *,
    cost: TurnCostEnvelope | None = None,
) -> list[str]:
    return _format_advisories(_summary_advisories(summary, cost=cost))


def _format_coverage_health(summary: TokenUsageSummary) -> list[str]:
    coverage = summary.coverage
    if not summary.source_event_count and not coverage.observed_llm_call_events:
        return []
    parts = []
    if coverage.observed_llm_call_events:
        llm_calls = coverage.llm_call_events
        parts.extend(
            [
                f"llm_events={coverage.observed_llm_call_events}",
                f"metered={llm_calls}/{coverage.observed_llm_call_events}",
                f"unmetered={coverage.unmetered_llm_call_events}",
            ]
        )
        if llm_calls:
            parts.extend(
                [
                    f"provider={coverage.provider_identified_llm_call_events}/{llm_calls}",
                    f"model={coverage.model_identified_llm_call_events}/{llm_calls}",
                ]
            )
    if summary.source_event_count:
        parts.extend(
            [
                f"usage_events={summary.source_event_count}",
                f"run_id={coverage.run_id_present_events}/{summary.source_event_count}",
                f"trace_id={coverage.trace_id_present_events}/{summary.source_event_count}",
                "llm_call_id="
                f"{coverage.llm_call_id_present_events}/{summary.source_event_count}",
            ]
        )
    return ["coverage health: " + " ".join(parts)]


def _summary_has_warning(summary: TokenUsageSummary) -> bool:
    return not summary.records or bool(_summary_advisories(summary))


def _filter_warning_summaries(
    summaries: tuple[TokenUsageSummary, ...],
) -> tuple[TokenUsageSummary, ...]:
    return tuple(summary for summary in summaries if _summary_has_warning(summary))


def _format_warning_sessions(summaries: tuple[TokenUsageSummary, ...]) -> list[str]:
    warning_parts = []
    for summary in summaries:
        codes = _summary_advisory_codes(summary)
        if codes:
            warning_parts.append(f"{summary.session_id}=" + ",".join(codes))
    if not warning_parts:
        return []
    return ["warning sessions: " + "; ".join(warning_parts[:5])]


def _summary_advisory_codes(summary: TokenUsageSummary) -> list[str]:
    codes = [advisory.code for advisory in _summary_advisories(summary)]
    if not summary.records:
        codes.append("no_usage_events")
    return codes


def _format_drilldowns(summaries: tuple[TokenUsageSummary, ...]) -> list[str]:
    top_sessions = sorted(
        (
            (summary.session_id, _summary_llm_tokens(summary))
            for summary in summaries
            if summary.records
        ),
        key=lambda item: item[1],
        reverse=True,
    )[:3]
    if not top_sessions:
        return []
    commands = [
        f"`openminion status tokens --session-id {session_id}`"
        for session_id, _tokens in top_sessions
    ]
    return ["drilldown: " + " | ".join(commands)]


def _rollup_coverage_health(summaries: tuple[TokenUsageSummary, ...]) -> list[str]:
    source_events = sum(summary.source_event_count for summary in summaries)
    llm_calls = sum(summary.coverage.llm_call_events for summary in summaries)
    observed_llm_calls = sum(
        summary.coverage.observed_llm_call_events for summary in summaries
    )
    unmetered_llm_calls = sum(
        summary.coverage.unmetered_llm_call_events for summary in summaries
    )
    if not source_events and not observed_llm_calls:
        return []
    provider_ids = sum(
        summary.coverage.provider_identified_llm_call_events for summary in summaries
    )
    model_ids = sum(
        summary.coverage.model_identified_llm_call_events for summary in summaries
    )
    run_ids = sum(summary.coverage.run_id_present_events for summary in summaries)
    trace_ids = sum(summary.coverage.trace_id_present_events for summary in summaries)
    call_ids = sum(summary.coverage.llm_call_id_present_events for summary in summaries)
    parts = []
    if observed_llm_calls:
        parts.extend(
            [
                f"llm_events={observed_llm_calls}",
                f"metered={llm_calls}/{observed_llm_calls}",
                f"unmetered={unmetered_llm_calls}",
            ]
        )
        if llm_calls:
            parts.extend(
                [
                    f"provider={provider_ids}/{llm_calls}",
                    f"model={model_ids}/{llm_calls}",
                ]
            )
    if source_events:
        parts.extend(
            [
                f"usage_events={source_events}",
                f"run_id={run_ids}/{source_events}",
                f"trace_id={trace_ids}/{source_events}",
                f"llm_call_id={call_ids}/{source_events}",
            ]
        )
    return ["coverage health: " + " ".join(parts)]


def _rollup_advisories(summaries: tuple[TokenUsageSummary, ...]) -> list[Advisory]:
    advisories: list[Advisory] = []
    empty = sum(1 for summary in summaries if not summary.records)
    incomplete = sum(1 for summary in summaries if not summary.complete)
    derived = sum(summary.total_derived_tokens for summary in summaries)
    context = sum(
        summary.totals_by_surface.get(SURFACE_CONTEXT_PACK, 0) for summary in summaries
    )
    llm = sum(
        summary.total_provider_tokens + summary.total_derived_tokens
        for summary in summaries
    )
    cache_read = sum(summary.total_cache_read_tokens for summary in summaries)
    cache_write = sum(summary.total_cache_write_tokens for summary in summaries)
    missing_provider = sum(
        summary.coverage.llm_call_events
        - summary.coverage.provider_identified_llm_call_events
        for summary in summaries
    )
    missing_model = sum(
        summary.coverage.llm_call_events
        - summary.coverage.model_identified_llm_call_events
        for summary in summaries
    )
    source_events = sum(summary.source_event_count for summary in summaries)
    run_ids = sum(summary.coverage.run_id_present_events for summary in summaries)
    call_ids = sum(summary.coverage.llm_call_id_present_events for summary in summaries)
    unmetered_calls = sum(
        summary.coverage.unmetered_llm_call_events for summary in summaries
    )
    if empty:
        _add_advisory(
            advisories,
            "no_usage_events",
            f"{empty} recent session(s) have no usage events",
        )
    if incomplete:
        _add_advisory(
            advisories,
            "event_window_limited",
            f"{incomplete} recent session(s) were limited by --event-limit",
        )
    if unmetered_calls:
        _add_advisory(
            advisories,
            "unmetered_llm_calls",
            f"{unmetered_calls} completed or failed LLM event(s) have no usage payload",
        )
    if derived:
        _add_advisory(
            advisories,
            "derived_total_tokens",
            "derived totals exist; improve provider usage emitters",
        )
    if missing_provider or missing_model:
        _add_advisory(
            advisories,
            "missing_provider_or_model_identity",
            "some LLM events lack provider/model identity",
        )
    if source_events and run_ids < source_events:
        _add_advisory(
            advisories,
            "missing_run_correlation",
            "some usage events lack run_id correlation",
        )
    if source_events and call_ids < source_events:
        _add_advisory(
            advisories,
            "missing_call_correlation",
            "some usage events lack llm_call_id correlation",
        )
    if context and context >= max(1, llm):
        _add_advisory(
            advisories,
            "context_dominates",
            "context packing dominates recent usage; inspect bucket totals",
        )
    if cache_write and not cache_read:
        _add_advisory(
            advisories,
            "cache_write_without_read",
            "cache writes appear without reads across recent sessions",
        )
    return advisories


def _format_advisories(advisories: list[Advisory]) -> list[str]:
    if not advisories:
        return ["recommendations: no immediate token telemetry gaps detected"]
    return [
        "recommendations: "
        + "; ".join(f"[{advisory.code}] {advisory.message}" for advisory in advisories)
    ]


def _advisory_payload(
    advisories: list[Advisory],
) -> list[TokenUsageAdvisoryPayload]:
    return [advisory.as_payload() for advisory in advisories]


def _rollup_efficiency_payload(
    summaries: tuple[TokenUsageSummary, ...],
) -> TokenUsageRollupEfficiencyPayload:
    provider_tokens = sum(summary.total_provider_tokens for summary in summaries)
    derived_tokens = sum(summary.total_derived_tokens for summary in summaries)
    context_tokens = sum(
        summary.totals_by_surface.get(SURFACE_CONTEXT_PACK, 0) for summary in summaries
    )
    cache_read_tokens = sum(summary.total_cache_read_tokens for summary in summaries)
    cache_write_tokens = sum(summary.total_cache_write_tokens for summary in summaries)
    llm_tokens = provider_tokens + derived_tokens
    visible_tokens = llm_tokens + context_tokens
    return {
        "llm_tokens": llm_tokens,
        "context_estimated_tokens": context_tokens,
        "total_visible_tokens": visible_tokens,
        "provider_total_ratio_bps": _ratio_bps(provider_tokens, llm_tokens),
        "derived_total_ratio_bps": _ratio_bps(derived_tokens, llm_tokens),
        "context_share_bps": _ratio_bps(context_tokens, visible_tokens),
        "cache_read_to_write_bps": _ratio_bps(cache_read_tokens, cache_write_tokens),
    }


def _format_rollup_efficiency(
    summaries: tuple[TokenUsageSummary, ...],
) -> list[str]:
    efficiency = _rollup_efficiency_payload(summaries)
    if not efficiency["total_visible_tokens"]:
        return []
    return [
        "efficiency: "
        f"llm={_format_token_count(efficiency['llm_tokens'])} "
        "context_estimated="
        f"{_format_token_count(efficiency['context_estimated_tokens'])} "
        f"provider_total={_format_ratio_bps(efficiency['provider_total_ratio_bps'])} "
        f"derived_total={_format_ratio_bps(efficiency['derived_total_ratio_bps'])} "
        f"context_share={_format_ratio_bps(efficiency['context_share_bps'])} "
        "cache_read/write="
        f"{_format_ratio_bps(efficiency['cache_read_to_write_bps'])}"
    ]


def _observed_at(ref: object | None) -> str:
    return str(getattr(ref, "observed_at", "") or "").strip()


def _session_trend_payload(
    summaries: tuple[TokenUsageSummary, ...],
) -> list[TokenUsageSessionTrendPayload]:
    trends: list[TokenUsageSessionTrendPayload] = []
    for index, summary in enumerate(summaries):
        context_tokens = summary.totals_by_surface.get(SURFACE_CONTEXT_PACK, 0)
        previous = summaries[index + 1] if index + 1 < len(summaries) else None
        trends.append(
            {
                "session_id": summary.session_id,
                "complete": summary.complete,
                "first_observed_at": _observed_at(summary.first_source_event),
                "last_observed_at": _observed_at(summary.last_source_event),
                "provider_tokens": summary.total_provider_tokens,
                "derived_tokens": summary.total_derived_tokens,
                "context_estimated_tokens": context_tokens,
                "cache_read_tokens": summary.total_cache_read_tokens,
                "cache_write_tokens": summary.total_cache_write_tokens,
                "reasoning_tokens": summary.total_reasoning_tokens,
                "llm_tokens": (
                    summary.total_provider_tokens + summary.total_derived_tokens
                ),
                "total_visible_tokens": _summary_visible_tokens(summary),
                "provider_cost_usd": (
                    summary.total_provider_cost_usd
                    if summary.has_provider_cost
                    else None
                ),
                "estimated_cost_usd": (
                    summary.total_estimated_cost_usd
                    if summary.has_estimated_cost
                    else None
                ),
                "provider_token_delta": (
                    summary.total_provider_tokens - previous.total_provider_tokens
                    if previous is not None
                    else None
                ),
                "llm_token_delta": (
                    summary.total_provider_tokens
                    + summary.total_derived_tokens
                    - previous.total_provider_tokens
                    - previous.total_derived_tokens
                    if previous is not None
                    else None
                ),
                "visible_token_delta": (
                    _summary_visible_tokens(summary) - _summary_visible_tokens(previous)
                    if previous is not None
                    else None
                ),
                "advisory_codes": _summary_advisory_codes(summary),
            }
        )
    return trends


def _format_session_trends(summaries: tuple[TokenUsageSummary, ...]) -> list[str]:
    trends = _session_trend_payload(summaries)
    if not trends:
        return []
    parts = []
    for trend in trends[:5]:
        segments = [
            f"provider:{_format_token_count(trend['provider_tokens'])}",
            f"derived:{_format_token_count(trend['derived_tokens'])}",
            f"context:{_format_token_count(trend['context_estimated_tokens'])}",
            f"llm_delta:{_format_delta(trend['llm_token_delta'])}",
        ]
        if (
            trend["provider_cost_usd"] is not None
            or trend["estimated_cost_usd"] is not None
        ):
            segments.append(
                "cost:"
                f"{format_optional_cost_usd(trend['provider_cost_usd'])}/"
                f"{format_optional_cost_usd(trend['estimated_cost_usd'])}"
            )
        if trend["cache_read_tokens"] or trend["cache_write_tokens"]:
            segments.append(
                "cache:"
                f"{_format_token_count(trend['cache_read_tokens'])}/"
                f"{_format_token_count(trend['cache_write_tokens'])}"
            )
        if trend["reasoning_tokens"]:
            segments.append(
                f"reasoning:{_format_token_count(trend['reasoning_tokens'])}"
            )
        if trend["advisory_codes"]:
            segments.append("warnings:" + ",".join(trend["advisory_codes"][:3]))
        parts.append(f"{trend['session_id']}=" + " ".join(segments))
    return ["session trends: " + "; ".join(parts)]


def _format_observation_window(items: tuple[TokenUsageSummary, ...]) -> list[str]:
    values = []
    for summary in items:
        for ref in (summary.first_source_event, summary.last_source_event):
            try:
                value = datetime.fromisoformat(_observed_at(ref).replace("Z", "+00:00"))
            except ValueError:
                continue
            if value.tzinfo is None:
                value = value.replace(tzinfo=UTC)
            values.append(value.astimezone(UTC).isoformat())
    return (
        [f"observation window (UTC): {min(values)} to {max(values)}"] if values else []
    )


def _rollup_totals_payload(
    summaries: tuple[TokenUsageSummary, ...],
) -> TokenUsageRollupTotalsPayload:
    return {
        "provider_tokens": sum(summary.total_provider_tokens for summary in summaries),
        "derived_tokens": sum(summary.total_derived_tokens for summary in summaries),
        "context_estimated_tokens": sum(
            summary.totals_by_surface.get(SURFACE_CONTEXT_PACK, 0)
            for summary in summaries
        ),
        "cache_read_tokens": sum(
            summary.total_cache_read_tokens for summary in summaries
        ),
        "cache_write_tokens": sum(
            summary.total_cache_write_tokens for summary in summaries
        ),
        "reasoning_tokens": sum(
            summary.total_reasoning_tokens for summary in summaries
        ),
    }


def _rollup_coverage_payload(
    summaries: tuple[TokenUsageSummary, ...],
) -> TokenUsageRollupCoveragePayload:
    return {
        "source_event_count": sum(summary.source_event_count for summary in summaries),
        "llm_call_events": sum(
            summary.coverage.llm_call_events for summary in summaries
        ),
        "observed_llm_call_events": sum(
            summary.coverage.observed_llm_call_events for summary in summaries
        ),
        "unmetered_llm_call_events": sum(
            summary.coverage.unmetered_llm_call_events for summary in summaries
        ),
        "failed_llm_call_events": sum(
            summary.coverage.failed_llm_call_events for summary in summaries
        ),
        "provider_identified_llm_call_events": sum(
            summary.coverage.provider_identified_llm_call_events
            for summary in summaries
        ),
        "model_identified_llm_call_events": sum(
            summary.coverage.model_identified_llm_call_events for summary in summaries
        ),
        "run_id_present_events": sum(
            summary.coverage.run_id_present_events for summary in summaries
        ),
        "trace_id_present_events": sum(
            summary.coverage.trace_id_present_events for summary in summaries
        ),
        "llm_call_id_present_events": sum(
            summary.coverage.llm_call_id_present_events for summary in summaries
        ),
    }


def prepare_token_rollup(
    summaries: tuple[TokenUsageSummary, ...],
    *,
    only_warnings: bool = False,
) -> tuple[TokenUsageSummary, ...]:
    if not only_warnings:
        return summaries
    return _filter_warning_summaries(summaries)


def _format_insights(summary: TokenUsageSummary) -> list[str]:
    if not summary.records:
        return []
    lines: list[str] = []
    top = _top_llm_total(summary)
    top_segment = f"top_model={top[0]} {_format_token_count(top[1])}" if top else ""
    context_estimated = summary.totals_by_surface.get(SURFACE_CONTEXT_PACK, 0)
    segments = [
        top_segment,
        f"provider_total={_format_token_count(summary.total_provider_tokens)}",
        f"derived_total={_format_token_count(summary.total_derived_tokens)}",
        f"context_estimated={_format_token_count(context_estimated)}",
        f"cache_read={_format_token_count(summary.total_cache_read_tokens)}",
        f"cache_write={_format_token_count(summary.total_cache_write_tokens)}",
        f"reasoning={_format_token_count(summary.total_reasoning_tokens)}",
    ]
    lines.append("insights: " + " ".join(segment for segment in segments if segment))
    surface_totals = {
        surface: tokens
        for surface, tokens in summary.totals_by_surface.items()
        if surface != SURFACE_CONTEXT_BUCKET
    }
    lines.append(_format_ranked_totals("by surface", surface_totals))
    context_buckets = summary.totals_by_context_bucket
    if context_buckets:
        lines.append(_format_ranked_totals("context buckets", context_buckets))
    return lines


def format_token_rollup(
    summaries: tuple[TokenUsageSummary, ...],
    *,
    input_session_count: int | None = None,
    only_warnings: bool = False,
    agent_id: str = "",
) -> str:
    if not summaries:
        if only_warnings and input_session_count is not None:
            return (
                "status tokens: "
                f"recent_sessions={input_session_count} "
                + (f"agent={agent_id} " if agent_id else "")
                + "with_warnings=0\n"
                "recommendations: no immediate token telemetry gaps detected"
            )
        return (
            f"no sessions found for agent {agent_id}"
            if agent_id
            else "no sessions found"
        )
    token_summaries = tuple(summary for summary in summaries if summary.records)
    totals = _rollup_totals_payload(token_summaries)
    costs = token_cost_rollup(token_summaries)
    lines = [
        (
            "status tokens: "
            f"recent_sessions={len(summaries)} "
            + (f"agent={agent_id} " if agent_id else "")
            + f"with_usage={len(token_summaries)} "
            + (
                f"filtered=warnings input_sessions={input_session_count} "
                if only_warnings and input_session_count is not None
                else ""
            )
            + f"complete={'yes' if all(summary.complete for summary in summaries) else 'no'}"
        ),
        "totals: "
        f"provider={_format_token_count(totals['provider_tokens'])} "
        f"derived={_format_token_count(totals['derived_tokens'])} "
        f"context_estimated={_format_token_count(totals['context_estimated_tokens'])} "
        f"cache_read={_format_token_count(totals['cache_read_tokens'])} "
        f"cache_write={_format_token_count(totals['cache_write_tokens'])} "
        f"reasoning={_format_token_count(totals['reasoning_tokens'])} "
        + format_cost_totals(
            costs["provider_cost_usd"],
            costs["estimated_cost_usd"],
        ),
    ]
    surface_totals: dict[str, int] = defaultdict(int)
    context_buckets: dict[str, int] = defaultdict(int)
    model_totals: dict[str, int] = defaultdict(int)
    for summary in token_summaries:
        for surface, tokens in summary.totals_by_surface.items():
            if surface != SURFACE_CONTEXT_BUCKET:
                surface_totals[surface] += tokens
        for bucket, tokens in summary.totals_by_context_bucket.items():
            context_buckets[bucket] += tokens
        for record in summary.records:
            if record.surface == SURFACE_LLM_TOTAL:
                model_totals[f"{record.provider or '-'}/{record.model or '-'}"] += (
                    record.total_tokens
                )
    lines.append(_format_ranked_totals("by model", model_totals))
    lines.append(_format_ranked_totals("by surface", surface_totals))
    if context_buckets:
        lines.append(_format_ranked_totals("context buckets", context_buckets))
    lines.extend(_format_rollup_efficiency(token_summaries))
    lines.extend(_format_observation_window(token_summaries))
    lines.extend(_format_session_trends(token_summaries))
    top_sessions = sorted(
        (
            (summary.session_id, _summary_llm_tokens(summary))
            for summary in token_summaries
        ),
        key=lambda item: item[1],
        reverse=True,
    )[:5]
    if top_sessions:
        lines.append(
            "top sessions: "
            + ", ".join(
                f"{session_id}={_format_token_count(tokens)}"
                for session_id, tokens in top_sessions
            )
        )
    lines.extend(format_provider_coverage(token_summaries))
    lines.extend(_rollup_coverage_health(summaries))
    lines.extend(_format_warning_sessions(summaries))
    lines.extend(_format_advisories(_rollup_advisories(summaries)))
    lines.extend(_format_drilldowns(token_summaries))
    lines.append(
        "next: use `--session-id <session-id>` or `--run-id <run-id>` to drill in, "
        "or `--json` for raw session envelopes."
    )
    return "\n".join(lines)


def token_rollup_json_payload(
    summaries: tuple[TokenUsageSummary, ...],
    *,
    input_session_count: int | None = None,
    only_warnings: bool = False,
    agent_id: str = "",
) -> TokenUsageRollupPayload:
    advisories = _rollup_advisories(summaries)
    return {
        "schema_version": TOKEN_USAGE_ROLLUP_SCHEMA_VERSION,
        "session_count": len(summaries),
        "input_session_count": (
            input_session_count if input_session_count is not None else len(summaries)
        ),
        "only_warnings": only_warnings,
        "agent_id": agent_id,
        "complete": all(summary.complete for summary in summaries),
        "totals": _rollup_totals_payload(summaries),
        "costs": token_cost_rollup(summaries),
        "coverage": _rollup_coverage_payload(summaries),
        "provider_coverage": provider_coverage_payload(summaries),
        "efficiency": _rollup_efficiency_payload(summaries),
        "session_trends": _session_trend_payload(summaries),
        "advisories": _advisory_payload(advisories),
        "summaries": [summary_to_json_payload(summary) for summary in summaries],
    }


def _format_usage_breakdown(summary: TokenUsageSummary) -> list[str]:
    grouped: dict[tuple[str, str, str, str, TokenTotalSource], int] = defaultdict(int)
    for record in summary.records:
        group_key = (
            record.provider or "-",
            record.model or "-",
            record.surface or "unknown",
            record.bucket,
            record.total_source,
        )
        grouped[group_key] += _record_tokens(record)
    lines = ["breakdown:"] if grouped else []
    for key, tokens in sorted(grouped.items(), key=lambda item: item[1], reverse=True):
        provider, model, surface, bucket, total_source = key
        details = f"provider={provider} model={model} surface={surface} tokens={tokens}"
        if bucket:
            details += f" bucket={bucket}"
        if total_source:
            details += f" total_source={total_source}"
        lines.append(f"- {details}")
    return lines


def format_token_summary(
    summary: TokenUsageSummary,
    *,
    cost: TurnCostEnvelope | None = None,
) -> str:
    run_label = f" run={summary.run_id}" if summary.run_id else ""
    lines = [
        "status tokens: "
        f"session={summary.session_id}{run_label} "
        f"complete={'yes' if summary.complete else 'no'} "
        f"events={summary.source_event_count} records={summary.records_emitted}",
    ]
    if not summary.records:
        lines.append("no token usage events")
        lines.append("next: run a model turn if no recorded model event is shown below")
    else:
        lines.append(
            "totals: "
            f"provider={summary.total_provider_tokens} "
            f"derived={summary.total_derived_tokens} "
            f"input={summary.total_input_tokens} "
            f"output={summary.total_output_tokens} "
            f"cache_read={summary.total_cache_read_tokens} "
            f"cache_write={summary.total_cache_write_tokens} "
            + format_cost_totals(
                summary.total_provider_cost_usd if summary.has_provider_cost else None,
                summary.total_estimated_cost_usd
                if summary.has_estimated_cost
                else None,
            )
        )
        lines.extend(_format_insights(summary))
        lines.extend(_format_turn_cost(cost))
    if summary.records or summary.coverage.observed_llm_call_events:
        lines.extend(_format_recommendations(summary, cost=cost))
    lines.extend(_format_usage_breakdown(summary))
    coverage = summary.coverage
    if coverage.observed_llm_call_events:
        llm_calls = coverage.llm_call_events
        coverage_line = (
            "coverage: "
            f"llm_events={coverage.observed_llm_call_events} "
            f"metered={llm_calls} "
            f"unmetered={coverage.unmetered_llm_call_events} "
            f"failed={coverage.failed_llm_call_events}"
        )
        dimensions: tuple[tuple[str, TokenUsageDimensionCoverage], ...] = ()
        if llm_calls:
            dimensions = (
                ("input", coverage.input_tokens),
                ("output", coverage.output_tokens),
                ("total", coverage.total_tokens),
                ("cache_read", coverage.cache_read_tokens),
                ("cache_write", coverage.cache_write_tokens),
            )
            coverage_line += (
                f" provider={coverage.provider_identified_llm_call_events}/{llm_calls} "
                f"model={coverage.model_identified_llm_call_events}/{llm_calls} "
                + " ".join(
                    f"{name}={dimension.reported}/{dimension.total}"
                    for name, dimension in dimensions
                )
            )
        lines.append(coverage_line)
        invalid = [
            f"{name}={dimension.invalid}"
            for name, dimension in dimensions
            if dimension.invalid
        ]
        if invalid:
            lines.append("invalid usage fields: " + " ".join(invalid))
    if summary.source_event_count:
        lines.append(
            "correlation: "
            f"run_id={coverage.run_id_present_events}/{summary.source_event_count} "
            f"trace_id={coverage.trace_id_present_events}/{summary.source_event_count} "
            "llm_call_id="
            f"{coverage.llm_call_id_present_events}/{summary.source_event_count}"
        )
    lines.extend(_format_coverage_health(summary))
    if not summary.complete:
        lines.append(
            "incomplete: "
            f"event_limit={summary.event_limit} events_scanned={summary.events_scanned}"
        )
    if not summary.run_id:
        lines.append(
            "next: add `--run-id <run-id>` for one run, or `--json` for the raw "
            "openminion.token_usage.v1 envelope."
        )
    return "\n".join(lines)


__all__ = [
    "format_token_rollup",
    "format_token_summary",
    "prepare_token_rollup",
    "token_rollup_json_payload",
]
