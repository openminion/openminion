from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic.json_schema import SkipJsonSchema

from .state.action import MemoryUseRef


class PostCompletionCritique(BaseModel):
    """Typed model-authored critique linked to one completed intent."""

    model_config = ConfigDict(extra="forbid")

    intent_id: str = Field(min_length=1)
    summary: Annotated[str, Field(min_length=1, max_length=200)]
    lessons: list[Annotated[str, Field(min_length=1, max_length=120)]] = Field(
        default_factory=list
    )
    next_time_action: Annotated[str | None, Field(max_length=120)] = None


class ReviewFact(BaseModel):
    """Review summary facts."""

    model_config = ConfigDict(extra="forbid")

    invoked: bool = False
    findings_count: int = Field(default=0, ge=0)
    severity: Literal["ok", "warn", "block", "unavailable"] = "unavailable"


class VerificationFact(BaseModel):
    """Verification summary facts."""

    model_config = ConfigDict(extra="forbid")

    signal: Literal["tests", "types", "build", "user", "unavailable"] = "unavailable"
    exit_code: int | None = None
    ok: bool = True
    probed_tool: str = ""


class PlanReconciliationFact(BaseModel):
    """Plan reconciliation summary facts."""

    model_config = ConfigDict(extra="forbid")

    state: Literal["complete", "incomplete"] = "complete"
    unreconciled_items: int = Field(default=0, ge=0)
    unreconciled_step_ids: tuple[str, ...] = Field(default_factory=tuple)


class ClosureJudgment(BaseModel):
    model_config = ConfigDict(extra="ignore")

    satisfied: bool
    reason: str = ""
    next_action: Literal["close", "continue", "replan"]
    final_answer: str | None = None
    memory_use_refs: list[MemoryUseRef] = Field(default_factory=list)
    mutation_claimed: bool = False
    post_completion_critique: PostCompletionCritique | None = None
    plan_reconciliation: SkipJsonSchema[PlanReconciliationFact | None] = None
    verification: SkipJsonSchema[VerificationFact | None] = None
    review: SkipJsonSchema[ReviewFact | None] = None


_CRITIQUE_DECLARED_FIELDS = frozenset(PostCompletionCritique.model_fields)


def _format_critique_rejection(errors: list[Any]) -> str:
    entries: list[str] = []
    for err in errors:
        sub_loc = tuple(err.get("loc", ()))[1:]
        if not sub_loc:
            field = "<root>"
        elif isinstance(sub_loc[0], str) and sub_loc[0] in _CRITIQUE_DECLARED_FIELDS:
            field = sub_loc[0]
        else:
            field = "<unknown_field>"
        entries.append(f"{field}:{err['type']}")
    return "; ".join(dict.fromkeys(entries))


def validate_closure_judgment_with_optional_critique(
    payload: Any,
) -> tuple[ClosureJudgment, str | None]:
    """Validate ClosureJudgment strictly while discarding only an invalid optional critique."""
    try:
        return ClosureJudgment.model_validate(payload), None
    except ValidationError as exc:
        if not isinstance(payload, dict):
            raise
        critique = payload.get("post_completion_critique")
        if critique is None or isinstance(critique, PostCompletionCritique):
            raise
        all_errors = exc.errors()
        critique_errors = [
            err
            for err in all_errors
            if err.get("loc") and err["loc"][0] == "post_completion_critique"
        ]
        if not critique_errors or len(critique_errors) != len(all_errors):
            raise
        cleaned = dict(payload)
        cleaned["post_completion_critique"] = None
        judgment = ClosureJudgment.model_validate(cleaned)
        return judgment, _format_critique_rejection(critique_errors)
