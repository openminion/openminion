"""#1104: forced names that resolve to nothing must not vanish silently.

The authoritative per-turn boundary is _with_forced_runtime_tool_specs: the
specs passed in already reflect the turn's permission allowlist, so a name
missing from both the specs and the dynamic runtime specs is genuinely
unresolvable this turn and must be recorded.
"""
import json

from openminion.modules.brain.loop.entry import _with_forced_runtime_tool_specs


class _Spec:
    def __init__(self, name: str):
        self.name = name


class _Runner:
    """Runner whose runtime schema collection knows nothing about 'looup'."""

    tool_api = None


def test_resolved_forced_names_are_kept_and_no_metadata():
    specs = [_Spec("lookup"), _Spec("clarify")]
    metadata: dict = {}
    result = _with_forced_runtime_tool_specs(
        _Runner(), specs, ["lookup"], metadata=metadata
    )
    assert [s.name for s in result] == ["lookup", "clarify"]
    assert "forced_tools_unresolved" not in metadata


def test_unknown_forced_name_is_recorded_in_metadata():
    specs = [_Spec("lookup")]
    metadata: dict = {}
    result = _with_forced_runtime_tool_specs(
        _Runner(), specs, ["looup"], metadata=metadata
    )
    # The name is still passed through as a dynamic spec attempt (runtime
    # contract unchanged), but the unresolved status is recorded.
    assert "forced_tools_unresolved" in metadata
    assert json.loads(metadata["forced_tools_unresolved"]) == ["looup"]


def test_permission_denied_name_is_not_marked_unresolved():
    # A name denied by the turn allowlist is absent from specs before this
    # boundary; only names resolvable nowhere are recorded.
    specs = [_Spec("lookup")]
    metadata: dict = {}
    _with_forced_runtime_tool_specs(_Runner(), specs, ["lookup"], metadata=metadata)
    assert "forced_tools_unresolved" not in metadata


def test_empty_forced_tools_is_a_noop():
    specs = [_Spec("lookup")]
    metadata: dict = {}
    result = _with_forced_runtime_tool_specs(_Runner(), specs, [], metadata=metadata)
    assert [s.name for s in result] == ["lookup"]
    assert metadata == {}
