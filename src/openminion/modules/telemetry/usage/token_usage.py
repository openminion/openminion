"""Detailed token usage records derived from typed session events."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import math
from typing import Any

from .contracts import (
    TOKEN_TOTAL_SOURCES,
    TOKEN_USAGE_SCHEMA_VERSION,
    TOTAL_SOURCE_DERIVED,
    TOTAL_SOURCE_PROVIDER,
    TokenTotalSource,
    TokenCostSource,
    TokenUsageEventRefPayload,
    TokenUsageExportPayload,
    TokenUsageRecordPayload,
)
from .coverage import (
    CACHE_READ_TOKEN_KEYS,
    CACHE_WRITE_TOKEN_KEYS,
    INPUT_TOKEN_KEYS,
    OUTPUT_TOKEN_KEYS,
    REASONING_TOKEN_KEYS,
    TOTAL_TOKEN_KEYS,
    TokenUsageCoverage,
    explicit_total_source,
    observed_token_value,
)
from .constants import LLM_USAGE_EVENT_TYPES
from .types import coerce_non_negative_int

SURFACE_LLM_TOTAL = "llm_total"
SURFACE_LLM_PROMPT = "llm_prompt"
SURFACE_LLM_OUTPUT = "llm_output"
SURFACE_LLM_REASONING = "llm_reasoning"
SURFACE_LLM_CACHE_READ = "llm_cache_read"
SURFACE_LLM_CACHE_WRITE = "llm_cache_write"
SURFACE_LLM_CACHE_DIAGNOSTIC = "llm_cache_diagnostic"
SURFACE_CONTEXT_PACK = "context_pack"
SURFACE_CONTEXT_BUCKET = "context_bucket"

TOKEN_USAGE_SURFACES = frozenset(
    {
        SURFACE_LLM_TOTAL,
        SURFACE_LLM_PROMPT,
        SURFACE_LLM_OUTPUT,
        SURFACE_LLM_REASONING,
        SURFACE_LLM_CACHE_READ,
        SURFACE_LLM_CACHE_WRITE,
        SURFACE_LLM_CACHE_DIAGNOSTIC,
        SURFACE_CONTEXT_PACK,
        SURFACE_CONTEXT_BUCKET,
    }
)

_ESTIMATED_TOKEN_KEYS = ("estimated_tokens", "used_tokens", "total_used_tokens")
_CAP_TOKEN_KEYS = ("cap_tokens", "total_cap_tokens")
_TOKEN_FIELD_NAMES = (
    "total_tokens",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "estimated_tokens",
    "cap_tokens",
    "saved_tokens",
)
_RECORD_TEXT_FIELD_NAMES = (
    "session_id",
    "run_id",
    "turn_id",
    "trace_id",
    "llm_call_id",
    "purpose",
    "prompt_context_id",
    "provider",
    "model",
    "surface",
    "bucket",
    "source_event_type",
    "source_event_id",
    "observed_at",
    "original_ref",
    "policy",
    "prompt_cache_key",
    "static_prefix_hash",
    "cost_source",
)


def _first_token_int(payload: Mapping[str, Any], keys: tuple[str, ...]) -> int:
    return observed_token_value(payload, keys).value


def _optional_non_negative_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def _optional_positive_int(value: Any) -> int | None:
    normalized = _optional_non_negative_int(value)
    return normalized if normalized is not None and normalized > 0 else None


def _optional_non_negative_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        normalized = float(value)
    except (TypeError, ValueError):
        return None
    return normalized if normalized >= 0 and math.isfinite(normalized) else None


def _text(payload: Mapping[str, Any], key: str) -> str:
    return str(payload.get(key, "") or "").strip()


def _event_payload(event: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = event.get("payload")
    return payload if isinstance(payload, Mapping) else {}


def _event_text(event: Mapping[str, Any], key: str) -> str:
    return str(event.get(key, "") or "").strip()


def _first_event_text(event: Mapping[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = _event_text(event, key)
        if value:
            return value
    return ""


def _optional_event_sequence(event: Mapping[str, Any]) -> int | None:
    if "seq" not in event or event.get("seq") is None:
        return None
    return _optional_non_negative_int(event["seq"])


def _optional_bool(payload: Mapping[str, Any], key: str) -> bool | None:
    value = payload.get(key)
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    return None


@dataclass(frozen=True)
class TokenUsageEventRef:
    sequence: int | None = None
    observed_at: str = ""
    event_type: str = ""
    event_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "sequence",
            _optional_non_negative_int(self.sequence),
        )
        for field_name in ("observed_at", "event_type", "event_id"):
            object.__setattr__(
                self,
                field_name,
                str(getattr(self, field_name) or "").strip(),
            )

    def as_payload(self) -> TokenUsageEventRefPayload:
        payload: TokenUsageEventRefPayload = {}
        if self.sequence is not None:
            payload["sequence"] = self.sequence
        if self.observed_at:
            payload["observed_at"] = self.observed_at
        if self.event_type:
            payload["event_type"] = self.event_type
        if self.event_id:
            payload["event_id"] = self.event_id
        return payload


def event_ref_from_session_event(event: Mapping[str, Any]) -> TokenUsageEventRef:
    return TokenUsageEventRef(
        sequence=_optional_event_sequence(event),
        observed_at=_first_event_text(event, ("timestamp", "created_at", "ts")),
        event_type=_event_text(event, "event_type"),
        event_id=_first_event_text(event, ("event_id", "id")),
    )


def sort_session_events(
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    def _key(item: tuple[int, dict[str, Any]]) -> tuple[Any, ...]:
        index, event = item
        ref = event_ref_from_session_event(event)
        if ref.sequence is not None:
            return (0, ref.sequence, ref.observed_at, ref.event_id, index)
        if ref.observed_at:
            return (1, ref.observed_at, ref.event_id, index)
        if ref.event_id:
            return (2, ref.event_id, index)
        return (3, index)

    return [event for _, event in sorted(enumerate(events), key=_key)]


@dataclass(frozen=True)
class TokenUsageRecord:
    session_id: str
    run_id: str = ""
    turn_id: str = ""
    trace_id: str = ""
    llm_call_id: str = ""
    purpose: str = ""
    prompt_context_id: str = ""
    provider: str = ""
    model: str = ""
    surface: str = ""
    bucket: str = ""
    source_event_type: str = ""
    source_event_id: str = ""
    source_event_sequence: int | None = None
    observed_at: str = ""
    total_tokens: int = 0
    total_source: TokenTotalSource = ""
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    estimated_tokens: int = 0
    cap_tokens: int = 0
    saved_tokens: int = 0
    original_ref: str = ""
    policy: str = ""
    estimated: bool = False
    prompt_cache_key: str = ""
    static_prefix_hash: str = ""
    cache_hit: bool | None = None
    cost_usd: float = 0.0
    cost_source: TokenCostSource = ""

    def __post_init__(self) -> None:
        for field_name in _RECORD_TEXT_FIELD_NAMES:
            object.__setattr__(
                self,
                field_name,
                str(getattr(self, field_name) or "").strip(),
            )
        for field_name in _TOKEN_FIELD_NAMES:
            object.__setattr__(
                self,
                field_name,
                coerce_non_negative_int(getattr(self, field_name)),
            )
        normalized_source = str(self.total_source or "").strip()
        object.__setattr__(
            self,
            "total_source",
            normalized_source if normalized_source in TOKEN_TOTAL_SOURCES else "",
        )
        object.__setattr__(
            self,
            "source_event_sequence",
            _optional_non_negative_int(self.source_event_sequence),
        )
        object.__setattr__(
            self,
            "estimated",
            self.estimated if isinstance(self.estimated, bool) else False,
        )
        object.__setattr__(
            self,
            "cache_hit",
            self.cache_hit if isinstance(self.cache_hit, bool) else None,
        )
        normalized_cost = _optional_non_negative_float(self.cost_usd)
        object.__setattr__(self, "cost_usd", normalized_cost or 0.0)
        if normalized_cost is None or self.cost_source not in {"provider", "estimated"}:
            object.__setattr__(self, "cost_source", "")
            object.__setattr__(self, "cost_usd", 0.0)

    @property
    def has_tokens(self) -> bool:
        return any(
            (
                self.input_tokens,
                self.total_tokens,
                self.output_tokens,
                self.reasoning_tokens,
                self.cache_read_tokens,
                self.cache_write_tokens,
                self.estimated_tokens,
                self.saved_tokens,
                self.cost_usd,
            )
        )

    def as_payload(self) -> TokenUsageRecordPayload:
        return {
            "session_id": self.session_id,
            "run_id": self.run_id,
            "turn_id": self.turn_id,
            "trace_id": self.trace_id,
            "llm_call_id": self.llm_call_id,
            "purpose": self.purpose,
            "prompt_context_id": self.prompt_context_id,
            "provider": self.provider,
            "model": self.model,
            "surface": self.surface,
            "bucket": self.bucket,
            "source_event_type": self.source_event_type,
            "source_event_id": self.source_event_id,
            "source_event_sequence": self.source_event_sequence,
            "observed_at": self.observed_at,
            "total_tokens": self.total_tokens,
            "total_source": self.total_source,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "estimated_tokens": self.estimated_tokens,
            "cap_tokens": self.cap_tokens,
            "saved_tokens": self.saved_tokens,
            "original_ref": self.original_ref,
            "policy": self.policy,
            "estimated": self.estimated,
            "prompt_cache_key": self.prompt_cache_key,
            "static_prefix_hash": self.static_prefix_hash,
            "cache_hit": self.cache_hit,
            "cost_usd": self.cost_usd,
            "cost_source": self.cost_source,
        }


@dataclass(frozen=True)
class TokenUsageSummary:
    session_id: str
    run_id: str = ""
    records: tuple[TokenUsageRecord, ...] = ()
    complete: bool = True
    source_event_count: int = 0
    events_scanned: int = 0
    event_limit: int | None = None
    first_source_event: TokenUsageEventRef | None = None
    last_source_event: TokenUsageEventRef | None = None
    coverage: TokenUsageCoverage = field(default_factory=TokenUsageCoverage)

    def __post_init__(self) -> None:
        object.__setattr__(self, "session_id", str(self.session_id or "").strip())
        object.__setattr__(self, "run_id", str(self.run_id or "").strip())
        object.__setattr__(self, "records", tuple(self.records))
        for field_name in ("source_event_count", "events_scanned"):
            object.__setattr__(
                self,
                field_name,
                coerce_non_negative_int(getattr(self, field_name)),
            )
        object.__setattr__(
            self,
            "event_limit",
            _optional_positive_int(self.event_limit),
        )
        object.__setattr__(
            self,
            "complete",
            self.complete if isinstance(self.complete, bool) else False,
        )

    @property
    def total_provider_tokens(self) -> int:
        return sum(
            record.total_tokens
            for record in self.records
            if record.surface == SURFACE_LLM_TOTAL
            and record.total_source == TOTAL_SOURCE_PROVIDER
        )

    @property
    def total_derived_tokens(self) -> int:
        return sum(
            record.total_tokens
            for record in self.records
            if record.surface == SURFACE_LLM_TOTAL
            and record.total_source == TOTAL_SOURCE_DERIVED
        )

    @property
    def total_input_tokens(self) -> int:
        return sum(record.input_tokens for record in self.records)

    @property
    def total_output_tokens(self) -> int:
        return sum(record.output_tokens for record in self.records)

    @property
    def total_reasoning_tokens(self) -> int:
        return sum(
            record.reasoning_tokens
            for record in self.records
            if record.surface == SURFACE_LLM_REASONING
        )

    @property
    def total_cache_read_tokens(self) -> int:
        return sum(
            record.cache_read_tokens
            for record in self.records
            if record.surface == SURFACE_LLM_CACHE_READ
        )

    @property
    def total_cache_write_tokens(self) -> int:
        return sum(
            record.cache_write_tokens
            for record in self.records
            if record.surface == SURFACE_LLM_CACHE_WRITE
        )

    @property
    def records_emitted(self) -> int:
        return len(self.records)

    @property
    def total_estimated_tokens(self) -> int:
        return sum(record.estimated_tokens for record in self.records)

    @property
    def total_saved_tokens(self) -> int:
        return sum(record.saved_tokens for record in self.records)

    @property
    def total_provider_cost_usd(self) -> float:
        return round(
            sum(
                record.cost_usd
                for record in self.records
                if record.cost_source == "provider"
            ),
            12,
        )

    @property
    def has_provider_cost(self) -> bool:
        return any(record.cost_source == "provider" for record in self.records)

    @property
    def total_estimated_cost_usd(self) -> float:
        return round(
            sum(
                record.cost_usd
                for record in self.records
                if record.cost_source == "estimated"
            ),
            12,
        )

    @property
    def has_estimated_cost(self) -> bool:
        return any(record.cost_source == "estimated" for record in self.records)

    @property
    def totals_by_surface(self) -> dict[str, int]:
        totals: dict[str, int] = defaultdict(int)
        for record in self.records:
            totals[record.surface] += _record_total(record)
        return dict(totals)

    @property
    def totals_by_context_bucket(self) -> dict[str, int]:
        totals: dict[str, int] = defaultdict(int)
        for record in self.records:
            if record.surface == SURFACE_CONTEXT_BUCKET and record.bucket:
                totals[record.bucket] += record.estimated_tokens
        return dict(totals)

    def as_payload(self) -> TokenUsageExportPayload:
        return {
            "schema_version": TOKEN_USAGE_SCHEMA_VERSION,
            "session_id": self.session_id,
            "run_id": self.run_id,
            "complete": self.complete,
            "source_event_count": self.source_event_count,
            "records_emitted": self.records_emitted,
            "events_scanned": self.events_scanned,
            "event_limit": self.event_limit,
            "source_event_range": {
                "first": self.first_source_event.as_payload()
                if self.first_source_event is not None
                else None,
                "last": self.last_source_event.as_payload()
                if self.last_source_event is not None
                else None,
            },
            "coverage": self.coverage.as_payload(),
            "records": [record.as_payload() for record in self.records],
            "totals": {
                "provider_tokens": self.total_provider_tokens,
                "derived_tokens": self.total_derived_tokens,
                "input_tokens": self.total_input_tokens,
                "output_tokens": self.total_output_tokens,
                "reasoning_tokens": self.total_reasoning_tokens,
                "cache_read_tokens": self.total_cache_read_tokens,
                "cache_write_tokens": self.total_cache_write_tokens,
                "estimated_tokens": self.total_estimated_tokens,
                "saved_tokens": self.total_saved_tokens,
            },
            "costs": {
                "provider_cost_usd": (
                    self.total_provider_cost_usd if self.has_provider_cost else None
                ),
                "estimated_cost_usd": (
                    self.total_estimated_cost_usd if self.has_estimated_cost else None
                ),
            },
            "totals_by_surface": self.totals_by_surface,
            "totals_by_context_bucket": self.totals_by_context_bucket,
        }


def records_from_session_event(
    event: Mapping[str, Any],
    *,
    session_id: str,
) -> tuple[TokenUsageRecord, ...]:
    event_type = _event_text(event, "event_type")
    if event_type in LLM_USAGE_EVENT_TYPES:
        return _records_from_llm_event(event, session_id=session_id)
    if event_type == "context.manifest.created":
        return _records_from_context_manifest(event, session_id=session_id)
    if event_type == "llm.cache.metrics":
        return _records_from_cache_metrics(event, session_id=session_id)
    return ()


def summary_to_json_payload(summary: TokenUsageSummary) -> TokenUsageExportPayload:
    return summary.as_payload()


def _records_from_llm_event(
    event: Mapping[str, Any],
    *,
    session_id: str,
) -> tuple[TokenUsageRecord, ...]:
    payload = _event_payload(event)
    usage = payload.get("usage")
    if not isinstance(usage, Mapping):
        return ()
    base = _base_record(event, payload, session_id=session_id)
    input_tokens = _first_token_int(usage, INPUT_TOKEN_KEYS)
    output_tokens = _first_token_int(usage, OUTPUT_TOKEN_KEYS)
    reasoning_tokens = _first_token_int(usage, REASONING_TOKEN_KEYS)
    observed_total = observed_token_value(usage, TOTAL_TOKEN_KEYS)
    total_source = explicit_total_source(usage)
    total_tokens = observed_total.value
    if observed_total.state == "reported":
        total_source = total_source or TOTAL_SOURCE_PROVIDER
    else:
        total_tokens = input_tokens + output_tokens
        total_source = TOTAL_SOURCE_DERIVED if total_tokens > 0 else ""
    cost_usd, cost_source = _cost_from_payload(payload)
    records = (
        _record_with_tokens(
            base,
            surface=SURFACE_LLM_TOTAL,
            total_tokens=total_tokens,
            total_source=total_source,
            cost_usd=cost_usd,
            cost_source=cost_source,
        ),
        _record_with_tokens(
            base,
            surface=SURFACE_LLM_PROMPT,
            input_tokens=input_tokens,
        ),
        _record_with_tokens(
            base,
            surface=SURFACE_LLM_OUTPUT,
            output_tokens=output_tokens,
        ),
        _record_with_tokens(
            base,
            surface=SURFACE_LLM_REASONING,
            reasoning_tokens=reasoning_tokens,
        ),
        _record_with_tokens(
            base,
            surface=SURFACE_LLM_CACHE_READ,
            cache_read_tokens=_first_token_int(usage, CACHE_READ_TOKEN_KEYS),
        ),
        _record_with_tokens(
            base,
            surface=SURFACE_LLM_CACHE_WRITE,
            cache_write_tokens=_first_token_int(usage, CACHE_WRITE_TOKEN_KEYS),
        ),
    )
    return tuple(
        record for record in records if record.has_tokens or record.cost_source
    )


def _cost_from_payload(payload: Mapping[str, Any]) -> tuple[float, TokenCostSource]:
    source = str(payload.get("cost_source") or "").strip()
    if source in {"provider", "estimated"}:
        cost = _optional_non_negative_float(payload.get("cost_usd"))
        return (cost, source) if cost is not None else (0.0, "")
    if payload.get("estimated_cost_usd") is not None:
        cost = _optional_non_negative_float(payload.get("estimated_cost_usd"))
        return (cost, "estimated") if cost is not None else (0.0, "")
    return 0.0, ""


def _records_from_context_manifest(
    event: Mapping[str, Any],
    *,
    session_id: str,
) -> tuple[TokenUsageRecord, ...]:
    payload = _event_payload(event)
    base = _base_record(event, payload, session_id=session_id)
    records: list[TokenUsageRecord] = []
    pack_tokens = _first_token_int(payload, _ESTIMATED_TOKEN_KEYS)
    if pack_tokens > 0:
        records.append(
            _record_with_tokens(
                base,
                surface=SURFACE_CONTEXT_PACK,
                estimated_tokens=pack_tokens,
                cap_tokens=_first_token_int(payload, _CAP_TOKEN_KEYS),
                estimated=True,
                policy=_text(payload, "pack_policy_used"),
            )
        )
    for bucket_name, bucket_payload in _iter_bucket_payloads(payload):
        bucket_tokens = _first_token_int(bucket_payload, _ESTIMATED_TOKEN_KEYS)
        if bucket_tokens <= 0:
            continue
        records.append(
            _record_with_tokens(
                base,
                surface=SURFACE_CONTEXT_BUCKET,
                bucket=bucket_name,
                estimated_tokens=bucket_tokens,
                cap_tokens=_first_token_int(bucket_payload, _CAP_TOKEN_KEYS),
                estimated=True,
                policy=_text(payload, "pack_policy_used"),
            )
        )
    return tuple(records)


def _records_from_cache_metrics(
    event: Mapping[str, Any],
    *,
    session_id: str,
) -> tuple[TokenUsageRecord, ...]:
    payload = _event_payload(event)
    cached_tokens = _first_token_int(payload, CACHE_READ_TOKEN_KEYS)
    if cached_tokens <= 0:
        return ()
    return (
        _record_with_tokens(
            _base_record(event, payload, session_id=session_id),
            surface=SURFACE_LLM_CACHE_DIAGNOSTIC,
            cache_read_tokens=cached_tokens,
        ),
    )


def _base_record(
    event: Mapping[str, Any],
    payload: Mapping[str, Any],
    *,
    session_id: str,
) -> TokenUsageRecord:
    return TokenUsageRecord(
        session_id=session_id,
        run_id=_text(payload, "run_id"),
        turn_id=_text(payload, "turn_id"),
        trace_id=_event_text(event, "trace_id"),
        llm_call_id=_text(payload, "llm_call_id"),
        purpose=_text(payload, "purpose"),
        prompt_context_id=_text(payload, "prompt_context_id"),
        provider=_text(payload, "provider"),
        model=_text(payload, "model"),
        source_event_type=_event_text(event, "event_type"),
        source_event_id=_first_event_text(event, ("event_id", "id")),
        source_event_sequence=_optional_event_sequence(event),
        observed_at=_first_event_text(event, ("timestamp", "created_at", "ts")),
        prompt_cache_key=_text(payload, "prompt_cache_key"),
        static_prefix_hash=_text(payload, "static_prefix_hash"),
        cache_hit=_optional_bool(payload, "cache_hit"),
    )


def _record_with_tokens(
    base: TokenUsageRecord,
    *,
    surface: str,
    bucket: str = "",
    total_tokens: int = 0,
    total_source: TokenTotalSource = "",
    input_tokens: int = 0,
    output_tokens: int = 0,
    reasoning_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    estimated_tokens: int = 0,
    cap_tokens: int = 0,
    saved_tokens: int = 0,
    policy: str = "",
    estimated: bool = False,
    cost_usd: float = 0.0,
    cost_source: TokenCostSource = "",
) -> TokenUsageRecord:
    return replace(
        base,
        surface=surface,
        bucket=bucket,
        total_tokens=total_tokens,
        total_source=total_source,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        estimated_tokens=estimated_tokens,
        cap_tokens=cap_tokens,
        saved_tokens=saved_tokens,
        policy=policy,
        estimated=estimated,
        cost_usd=cost_usd,
        cost_source=cost_source,
    )


def _iter_bucket_payloads(
    payload: Mapping[str, Any],
) -> tuple[tuple[str, Mapping[str, Any]], ...]:
    raw_buckets = payload.get("token_budget_buckets")
    if raw_buckets is None:
        raw_buckets = payload.get("buckets")
    if isinstance(raw_buckets, Mapping):
        return tuple(
            (str(name), item)
            for name, item in raw_buckets.items()
            if isinstance(item, Mapping)
        )
    if isinstance(raw_buckets, (list, tuple)):
        items: list[tuple[str, Mapping[str, Any]]] = []
        for item in raw_buckets:
            if not isinstance(item, Mapping):
                continue
            name = str(item.get("name") or item.get("bucket") or "").strip()
            if name:
                items.append((name, item))
        return tuple(items)
    return ()


def _record_total(record: TokenUsageRecord) -> int:
    return (
        record.total_tokens
        + record.input_tokens
        + record.output_tokens
        + record.reasoning_tokens
        + record.cache_read_tokens
        + record.cache_write_tokens
        + record.estimated_tokens
        + record.saved_tokens
    )
