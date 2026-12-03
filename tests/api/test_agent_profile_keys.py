"""Profiles are selected by their key in ``agents``, not by ``name`` (#922)."""

import pytest

from openminion import Agent, APIRuntime
from openminion.base.config import (
    AgentProfileConfig,
    OpenMinionConfig,
    UnknownProfileError,
    save_config,
)


def _runtime(tmp_path, names: dict[str, str]) -> APIRuntime:
    config = OpenMinionConfig()
    config.agents = {
        key: AgentProfileConfig(name=name, provider="echo", default_channel="console")
        for key, name in names.items()
    }
    config.default_agent = "main"
    config.runtime.log_level = "ERROR"
    config.storage.path = str(tmp_path / "state.db")
    config_path = tmp_path / "agents.json"
    save_config(config, str(config_path))
    return APIRuntime.from_config_path(
        str(config_path), home_root=tmp_path, data_root=tmp_path / "data"
    )


@pytest.fixture
def two_profiles(tmp_path):
    runtime = _runtime(tmp_path, {"main": "Release Bot", "helper": "Helper Bot"})
    try:
        yield runtime
    finally:
        runtime.close()


@pytest.mark.parametrize("timeout_seconds", [None, 30])
@pytest.mark.parametrize(
    ("agent_id", "display_name"), [(None, "Release Bot"), ("helper", "Helper Bot")]
)
def test_run_selects_profile_by_key_when_name_differs(
    two_profiles, agent_id, display_name, timeout_seconds
):
    kwargs = {"timeout_seconds": timeout_seconds} if timeout_seconds else {}
    with Agent(runtime=two_profiles, agent_id=agent_id) as agent:
        result = agent.run("hello", **kwargs)

    assert result.run_state == "completed"
    assert result.text.startswith(f"{display_name}: ")


def test_default_profile_reuses_the_service_built_at_startup(two_profiles):
    default_service = two_profiles.resolve_agent_service()

    assert two_profiles.resolve_agent_service("main") is default_service
    assert two_profiles.resolve_agent_service("helper") is not default_service


def test_display_name_equal_to_another_key_keeps_its_own_profile(tmp_path):
    runtime = _runtime(tmp_path, {"main": "helper", "helper": "Helper Bot"})
    try:
        with Agent(runtime=runtime) as default_agent:
            default_reply = default_agent.run("hello")
        with Agent(runtime=runtime, agent_id="helper") as helper_agent:
            helper_reply = helper_agent.run("hello")
    finally:
        runtime.close()

    assert default_reply.text == "helper: hello"
    assert helper_reply.text == "Helper Bot: hello"


@pytest.mark.parametrize("agent_id", [None, "helper"])
def test_run_stream_selects_profile_by_key_when_name_differs(two_profiles, agent_id):
    events: list[object] = []
    with Agent(runtime=two_profiles, agent_id=agent_id) as agent:
        result = agent.run_stream("hello", on_delta=events.append)

    expected = "Helper Bot" if agent_id else "Release Bot"
    assert result.run_state == "completed"
    assert result.text == f"{expected}: hello"


def test_unknown_key_and_display_name_are_refused(two_profiles):
    for agent_id in ("missing", "Release Bot"):
        with (
            pytest.raises(UnknownProfileError),
            Agent(runtime=two_profiles, agent_id=agent_id) as agent,
        ):
            agent.run("hello")
