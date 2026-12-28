from __future__ import annotations

import asyncio
import json
import logging
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from openminion.base.channel import ChannelRegistry
from openminion.base.config import OpenMinionConfig
from openminion.base.config.action_policy import ACTION_POLICY_SESSION_OVERRIDE_KEY
from openminion.modules.brain.adapters.context.bridges.session import (
    BridgeSessionClient,
)
from openminion.modules.brain.constants import (
    RESPOND_KIND_POLICY_CONFIRMATION_PROMPT,
    SESSION_EVENT_POLICY_CONFIRMATION_PROMPT,
)
from openminion.modules.brain.loop.tools.transcript import (
    persist_requested_tool_calls,
    persist_terminal_tool_result,
    replay_tool_messages,
)
from openminion.modules.brain.schemas import ActionResult, ArtifactRef
from openminion.modules.llm.schemas import ToolCall
from openminion.services.agent import AgentService
from openminion.modules.context.slices import (
    RuntimeMappedSessionClient,
    build_session_slice_from_runtime_store,
)
from openminion.modules.context.contracts import PluginRegistry as ContextPluginRegistry
from openminion.modules.context.memory_client import ContextMemoryClientAdapter
from openminion.modules.context.pack.finalize import selected_memory_record_ids
from openminion.modules.context.schemas import (
    BuildConstraints,
    BuildPackRequest,
    IdentitySnippet,
    SessionSlice,
)
from openminion.modules.context.service import ContextCtlService
from openminion.modules.memory.config import from_base_config
from openminion.modules.memory.service import MemoryService
from openminion.modules.memory.storage.sqlite.store import SQLiteMemoryStore
from openminion.modules.policy.models import PolicyConfig
from openminion.modules.policy.runtime.service import PolicyCtl
from openminion.modules.brain.adapters.session import SessctlAdapter
from openminion.modules.brain.adapters.retrieve.runtime import RetrievectlAdapter
from openminion.modules.retrieve.config import load_config as load_retrieve_config
from openminion.modules.retrieve.runtime.retrieve import RetrieveCtl
from openminion.modules.storage.runtime.migrations import migrate_database
from openminion.modules.storage.runtime.idempotency_store import IdempotencyStore
from openminion.modules.storage.runtime.session_store import SessionStore
from openminion.modules.storage.runtime.sqlite import connect_database
from openminion.services.agent.memory.gateway_adapter import MemoryServiceGatewayAdapter
from openminion.services.brain.service import BrainBridgeService
from openminion.services.context.session import SessionContextService
from openminion.services.context.adapter import CompactedEpisodeRetriever
from openminion.services.gateway import GatewayService
from openminion.services.runtime.plugins import PluginRegistry
from tests._csc_fixtures import _csc_install_default_agent
from tests.policy.test_policy_service import _ctx, _invocation
from tests.services.gateway._gateway_service_support import (
    _CaptureProvider,
    _SinkChannel,
)


def _memory_runtime(memory_path, tmp_path):
    config = from_base_config(
        base_config=OpenMinionConfig(),
        home_root=tmp_path / "home",
        data_root=tmp_path / "data",
    )
    config = replace(
        config,
        candidate_learning=replace(
            config.candidate_learning,
            auto_extract_enabled=False,
        ),
    )
    service = MemoryService(store=SQLiteMemoryStore(memory_path))
    adapter = MemoryServiceGatewayAdapter(
        service,
        agent_id="continuity-agent",
        project_id="project-1",
        memory_config=config,
        capsule_max_chars=700,
    )
    return service, adapter


def _gateway_runtime(connection, sessions, *, brain_path=None):
    config = OpenMinionConfig()
    _csc_install_default_agent(config, name="main")
    provider = _CaptureProvider()
    plugins = PluginRegistry([])
    logger = logging.getLogger("openminion.tests.continuity.agent")
    if brain_path:
        agent = BrainBridgeService(
            config,
            plugins,
            provider,
            logger,
            db_path=str(brain_path),
            workspace_root=str(brain_path.parent),
            home_root=brain_path.parent,
            data_root=brain_path.parent / "data",
        )
    else:
        agent = AgentService(config, plugins, provider, logger)
    gateway = GatewayService(
        agent=agent,
        channels=ChannelRegistry([_SinkChannel()]),
        logger=logging.getLogger("openminion.tests.continuity.gateway"),
        sessions=sessions,
        idempotency=IdempotencyStore(connection),
        agent_id="main",
        history_limit=1,
        session_context=SessionContextService(
            sessions,
            keep_recent_messages=1,
            archive_enabled=False,
        ),
    )
    return gateway, provider


class _ContextIdentity:
    contract_version = "v1"

    def render(self, *, agent_id, purpose, max_tokens, provider_pref=None):
        del purpose, max_tokens, provider_pref
        return IdentitySnippet(
            agent_id=agent_id,
            profile_version="test:v1",
            render_version="test:v1",
            text="Continuity test identity",
        )


class _ContextSession:
    contract_version = "v1"

    def get_slice(self, *, session_id, purpose, limits):
        del purpose, limits
        return SessionSlice(
            session_id=session_id,
            slice_version="test:v1",
            summary_short="",
            total_turn_count=1,
        )


class _ContextArtifacts:
    contract_version = "v1"

    def query_digests(self, *, session_id, agent_id, query, limit):
        del session_id, agent_id, query, limit
        return []


def test_objective_correction_and_bounded_context_survive_three_processes(
    tmp_path,
) -> None:
    session_path = tmp_path / "runtime.db"
    memory_path = tmp_path / "memory.db"
    migrate_database(session_path)

    connection = connect_database(session_path)
    first_store = SessionStore(connection)
    session = first_store.resolve_session(
        agent_id="continuity-agent",
        channel="console",
        target="project-1",
        session_id="session-1",
        metadata={"project_id": "project-1", "task_id": "task-1"},
    )
    for index in range(12):
        first_store.append_message(
            session_id=session.id,
            role="inbound" if index % 2 == 0 else "outbound",
            body=f"context pressure message {index}",
        )
    context = first_store.ensure_session_context(session_id=session.id)
    first_store.update_session_context(
        session_id=session.id,
        summary_short="Objective: ship service. Criterion: use verified deployment region.",
        rolling_summary="Research and implement the service without losing criteria.",
        version=context.version + 1,
    )
    first_memory, _first_adapter = _memory_runtime(memory_path, tmp_path)
    first_memory.write_record(
        scope="project:project-1",
        record_type="fact",
        title="Deployment region",
        content="The deployment region is us-west-2.",
        tags=["deployment"],
    )
    first_memory.write_record(
        scope="project:project-1",
        record_type="fact",
        title="Distractor",
        content="The documentation theme uses blue headings.",
        tags=["docs"],
    )
    connection.close()

    connection = connect_database(session_path)
    second_store = SessionStore(connection)
    resumed = second_store.resolve_session(
        agent_id="continuity-agent",
        channel="console",
        target="project-1",
        session_id="session-1",
    )
    assert resumed.id == session.id
    assert resumed.metadata == {"project_id": "project-1", "task_id": "task-1"}
    second_store.append_message(
        session_id=resumed.id,
        role="inbound",
        body="Correction: deployment region is us-east-1, not us-west-2.",
    )
    second_store.append_event(
        session_id=resumed.id,
        event_type="session.compaction.archive",
        payload={"relative_path": "archive/session-1-chunk-1.jsonl"},
    )
    second_memory, _second_adapter = _memory_runtime(memory_path, tmp_path)
    second_memory.write_record(
        scope="project:project-1",
        record_type="correction",
        title="Corrected deployment region",
        content="Use us-east-1 for deployment; us-west-2 is obsolete.",
        tags=["deployment", "correction"],
    )
    connection.close()

    connection = connect_database(session_path)
    third_store = SessionStore(connection)
    restored = third_store.get_session("session-1")
    assert restored is not None
    assert restored.metadata["task_id"] == "task-1"
    context_slice = build_session_slice_from_runtime_store(
        store=third_store,
        session_id=restored.id,
        limits={"recent_turn_limit": 2, "tool_events_limit": 2},
    )
    _third_memory, third_adapter = _memory_runtime(memory_path, tmp_path)
    recalled, metadata = third_adapter.build_context_with_metadata(
        session_id=restored.id,
        user_message="Which deployment region should the service use?",
    )
    connection.close()

    assert context_slice.summary_short.startswith("Objective: ship service")
    assert len(context_slice.recent_turns) <= 2
    assert "archive/session-1-chunk-1.jsonl" in context_slice.archive_refs
    assert len(recalled) <= 700
    assert "Use us-east-1 for deployment" in recalled
    if "The deployment region is us-west-2" in recalled:
        assert recalled.index("Use us-east-1") < recalled.index("us-west-2")
    if "blue headings" in recalled:
        assert recalled.index("Use us-east-1") < recalled.index("blue headings")
    assert metadata["memory_envelope_limit_chars"] == "700"


def test_contextctl_continuity_query_retrieves_seeded_durable_record(tmp_path) -> None:
    memory, adapter = _memory_runtime(tmp_path / "memory.db", tmp_path)
    record_id = memory.write_record(
        scope="project:project-1",
        record_type="fact",
        title="Release target",
        content="Deploy release alpha through the canary environment.",
        confidence=0.9,
        tags=["release"],
    )
    context = ContextCtlService(
        identityctl=_ContextIdentity(),
        sessctl=_ContextSession(),
        memctl=ContextMemoryClientAdapter(adapter),
        artifactctl=_ContextArtifacts(),
    )

    pack = context.build_pack(
        BuildPackRequest(
            session_id="continuity-session",
            agent_id="continuity-agent",
            purpose="act",
            query="continue",
            continuity_query="deploy release alpha",
        )
    )

    assert record_id in selected_memory_record_ids(pack.context_manifest)
    assert "Deploy release alpha" in "\n".join(
        segment.content for segment in pack.segments
    )


def test_contextctl_recalls_old_compacted_episode_after_restart(tmp_path) -> None:
    session_path = tmp_path / "runtime.db"
    migrate_database(session_path)
    connection = connect_database(session_path)
    sessions = SessionStore(connection)
    session = sessions.resolve_session(
        agent_id="continuity-agent",
        channel="console",
        target="project-1",
        session_id="session-old",
    )
    for role, body, metadata in (
        ("inbound", "Same-session continuity marker saffron comet: request.", {}),
        (
            "outbound",
            "Private saffron comet: confirmation.",
            {"respond_kind": RESPOND_KIND_POLICY_CONFIRMATION_PROMPT},
        ),
        (
            "event",
            "Private saffron comet: policy event.",
            {"event_type": SESSION_EVENT_POLICY_CONFIRMATION_PROMPT},
        ),
        ("outbound", "Same-session continuity marker saffron comet: response.", {}),
        ("inbound", "Same-session continuity marker saffron comet: follow-up.", {}),
        ("outbound", "Same-session continuity marker saffron comet: recorded.", {}),
    ):
        sessions.append_message(
            session_id=session.id,
            role=role,
            body=body,
            metadata=metadata,
        )
    old_timestamp = "2025-01-01T00:00:00+00:00"
    connection.execute(
        "UPDATE messages SET created_at = ? WHERE session_id = ?",
        (old_timestamp, session.id),
    )
    connection.commit()

    retrieve_config = load_retrieve_config(home_root=tmp_path)
    retrieve_ctl = RetrieveCtl(retrieve_config)
    context_service = SessionContextService(
        sessions,
        keep_recent_messages=2,
        max_compact_per_turn=50,
        retrieve_ctl=retrieve_ctl,
    )
    compacted = context_service.compact_session(session_id=session.id)
    assert compacted.compacted_count == 4
    retrieve_ctl.ingest_source(
        source_type="episode",
        source_ref="session:foreign#rowid:1-2",
        text="Foreign-only marker saffron comet must stay isolated.",
        scope="session:foreign",
        tags=["session", "compact"],
        created_at=old_timestamp,
    )
    retrieve_ctl.close()
    connection.close()

    restarted_retrieve_ctl = RetrieveCtl(retrieve_config)
    try:
        ordinary = restarted_retrieve_ctl.retrieve(
            query="saffron comet",
            purpose="act",
            scope={"session_id": session.id},
            k=10,
            strategy="contextual",
            filters={
                "scope_keys": [f"session:{session.id}"],
                "types": ["episode"],
                "time_window_hours": 168,
            },
        )
        assert ordinary == []

        registry = ContextPluginRegistry()
        registry.register_retriever(
            CompactedEpisodeRetriever(RetrievectlAdapter(restarted_retrieve_ctl))
        )
        memory, memory_adapter = _memory_runtime(tmp_path / "memory.db", tmp_path)
        context = ContextCtlService(
            identityctl=_ContextIdentity(),
            sessctl=_ContextSession(),
            memctl=ContextMemoryClientAdapter(memory_adapter),
            artifactctl=_ContextArtifacts(),
            plugin_registry=registry,
        )

        pack = context.build_pack(
            BuildPackRequest(
                session_id=session.id,
                agent_id="continuity-agent",
                purpose="act",
                query="continue",
                continuity_query="saffron comet",
            )
        )
        rendered = "\n".join(segment.content for segment in pack.segments)
        assert "Same-session continuity marker saffron comet" in rendered
        assert "Private saffron comet" not in rendered
        assert "Foreign-only marker" not in rendered
        assert pack.token_budget_report is not None
        assert not pack.token_budget_report.over_budget
        memory.close()
    finally:
        restarted_retrieve_ctl.close()


@pytest.mark.parametrize(
    ("role", "metadata"),
    [
        ("outbound", {"respond_kind": RESPOND_KIND_POLICY_CONFIRMATION_PROMPT}),
        ("event", {"event_type": SESSION_EVENT_POLICY_CONFIRMATION_PROMPT}),
    ],
)
def test_confirmation_stays_in_archive_not_reopened_context(tmp_path, role, metadata):
    path = tmp_path / "runtime.db"
    migrate_database(path)
    with closing(connect_database(path)) as connection:
        store = SessionStore(connection)
        session = store.resolve_session(
            agent_id="main", channel="console", target="focus"
        )
        service = SessionContextService(
            store, keep_recent_messages=2, archive_root=tmp_path
        )
        rows = [
            store.append_message(
                session_id=session.id, role=kind, body=body, metadata=meta
            )
            for kind, body, meta in (
                ("inbound", "start", {}),
                ("outbound", "Confirm ordinary?", {}),
                (role, "Confirm archived?", metadata),
                ("inbound", "continue", {}),
                (role, "Confirm recent?", metadata),
            )
        ]
        checkpoint, count = service.build_summary_checkpoint(session_id=session.id)
        assert count == len(rows) and "Confirm archived?" not in checkpoint
        result = service.compact_session(session_id=session.id, force=True)
        assert result.compacted_count == 3
        archive = (tmp_path / result.archive_relative_path).read_text().splitlines()
        assert [json.loads(line)["id"] for line in archive] == [
            row.id for row in rows[:3]
        ]

    with closing(connect_database(path)) as connection:
        store = SessionStore(connection)
        context = store.get_session_context(session_id=session.id)
        assert context.compacted_message_count == 3
        assert context.compacted_until_rowid == rows[2].rowid
        assert context.compacted_until_message_id == rows[2].id
        assert "Confirm ordinary?" in context.rolling_summary
        assert "Confirm archived?" not in context.rolling_summary
        restored = build_session_slice_from_runtime_store(
            store=store, session_id=session.id, limits={"recent_turn_limit": 1}
        )
        assert [turn.content for turn in restored.recent_turns] == ["continue"]
        wide = build_session_slice_from_runtime_store(
            store=store, session_id=session.id, limits={}
        )
        assert wide.recent_turns == restored.recent_turns
        history = SessionContextService(store).build_history(
            session_id=session.id, channel="console", target="focus", recent_limit=1
        )
        assert [message.body for message in history[1:]] == ["continue"]


def test_close_keeps_recent_tail_after_confirmation_only_compaction(tmp_path):
    path = tmp_path / "runtime.db"
    migrate_database(path)
    with closing(connect_database(path)) as connection:
        store = SessionStore(connection)
        session = store.resolve_session(
            agent_id="main", channel="console", target="focus"
        )
        prompt = store.append_message(
            session_id=session.id,
            role="outbound",
            body="Confirm action?",
            metadata={"respond_kind": RESPOND_KIND_POLICY_CONFIRMATION_PROMPT},
        )
        store.append_message(session_id=session.id, role="inbound", body="Continue.")
        service = SessionContextService(
            store, keep_recent_messages=1, archive_root=tmp_path
        )
        result = service.on_session_close(session_id=session.id)
        archive = (tmp_path / result.archive_relative_path).read_text().splitlines()
        assert [json.loads(line)["id"] for line in archive] == [prompt.id]
        assert result.compacted_count == 1

    with closing(connect_database(path)) as connection:
        store = SessionStore(connection)
        context = store.get_session_context(session_id=session.id)
        assert context.compacted_message_count == 1
        assert context.compacted_until_rowid == prompt.rowid
        assert not context.rolling_summary
        restored = build_session_slice_from_runtime_store(
            store=store, session_id=session.id, limits={}
        )
        assert [turn.content for turn in restored.recent_turns] == ["Continue."]


def _record_region_read(sessions, session_id, region):
    ctx = SimpleNamespace(
        session_api=sessions, state=SimpleNamespace(session_id=session_id)
    )
    state = SimpleNamespace(scratchpad={})
    call = ToolCall(
        id=f"read-{region}", name="file.read", arguments={"path": "region.json"}
    )
    persist_requested_tool_calls(
        ctx, loop_state=state, turn_scope_id=call.id, tool_calls=[call]
    )
    persist_terminal_tool_result(
        ctx,
        loop_state=state,
        turn_scope_id=call.id,
        tool_call=call,
        action_result=ActionResult(
            command_id=call.id,
            status="success",
            summary="Read region.json",
            outputs={"region": region},
            artifact_refs=[ArtifactRef(ref=f"artifact:{region}")],
        ),
    )


@pytest.mark.parametrize("summary_max_chars", [8000, 256])
@pytest.mark.parametrize("contextctl", [False, True])
def test_current_session_work_after_forced_compaction(
    tmp_path, monkeypatch, summary_max_chars, contextctl
):
    monkeypatch.setenv("CONTEXTCTL_GATEWAY_ENABLED", str(contextctl).lower())
    monkeypatch.setenv("OPENMINION_IDENTITY_ROOT", str(tmp_path / "identity"))
    path = tmp_path / "runtime.db"
    migrate_database(path)
    policy_path = tmp_path / "policy.db"
    config = PolicyConfig(mode="enforce")
    ctx = {**_ctx(), "agent_id": "main"}
    session_id = ctx["session_id"]
    conversation_id = f"focus-{session_id}"
    brain_path = tmp_path / "sessions.db"
    brain_id = f"{session_id}::conv:{conversation_id}"
    plan = {
        "plan_id": "migration",
        "objective": "Migrate Atlas",
        "criterion_ids": ["preserve-api-v3"],
        "steps": [
            {
                "step_id": "region",
                "description": "Check region",
                "status": "completed",
                "output_summary": "artifact:west-17",
            },
            *[
                {
                    "step_id": f"check-{i}",
                    "description": "Validate a prior deployment component",
                    "status": "completed",
                }
                for i in range(20)
            ],
            {
                "step_id": "build-61",
                "description": "Check build",
                "status": "blocked",
                "blocker_details": "Missing fixture",
            },
            {"step_id": "deploy", "description": "Release", "depends_on": ["build-61"]},
        ],
    }
    with closing(SessctlAdapter(brain_path)) as sessions:
        _record_region_read(sessions, brain_id, "west-17")
        sessions.append_event(brain_id, "task_plan.declared", {"plan": plan})
        sessions.append_event(
            "foreign", "task_plan.declared", {"plan": {**plan, "objective": "foreign"}}
        )
    invocation = _invocation()
    with closing(PolicyCtl.with_sqlite(policy_path, config=config)) as policy:
        grant = policy.create_grant_from_confirmation(
            invocation=invocation, ctx=ctx, action="allow_session_exact"
        )
        assert policy.check(invocation, ctx).decision == "ALLOW"
        assert policy.revoke_grant(grant)

    with closing(connect_database(path)) as connection:
        store = SessionStore(connection)
        store.resolve_session(
            agent_id="main",
            channel="console",
            target="focus",
            session_id=session_id,
            metadata={ACTION_POLICY_SESSION_OVERRIDE_KEY: "ask"},
        )
        for index in range(10):
            store.append_message(
                session_id=session_id,
                conversation_id=conversation_id,
                role="inbound" if index % 2 == 0 else "outbound",
                body=f"Progress {index}: " + "x" * 80,
            )
        service = SessionContextService(
            store,
            keep_recent_messages=2,
            summary_max_chars=summary_max_chars,
            archive_root=tmp_path,
        )
        result = service.compact_session(session_id=session_id, force=True)
        assert result.compacted_count == 8
        assert (
            len(store.get_session_context(session_id=session_id).rolling_summary)
            <= summary_max_chars
        )

    memory, adapter = _memory_runtime(tmp_path / "memory.db", tmp_path)
    with closing(SessctlAdapter(brain_path)) as sessions, closing(memory):
        context = ContextCtlService(
            identityctl=_ContextIdentity(),
            sessctl=BridgeSessionClient(sessions),
            memctl=ContextMemoryClientAdapter(adapter),
            artifactctl=_ContextArtifacts(),
        )
        request = BuildPackRequest(
            session_id=brain_id,
            agent_id="main",
            purpose="act",
            query="Continue.",
            constraints=BuildConstraints(canonical_tool_replay=True),
        )
        before = context.build_pack(request)
        assert any("artifact:west-17" in m.content for m in before.messages)
        _record_region_read(sessions, brain_id, "east-42")
        plan["steps"][0]["output_summary"] = "artifact:east-42"
        sessions.append_event(brain_id, "task_plan.revised", {"plan": plan})
        pack = context.build_pack(request)
        assert not pack.token_budget_report.over_budget
        replay = replay_tool_messages(sessions, brain_id)
        assert [
            m.tool_output["outputs"]["region"] for m in replay if m.role == "tool"
        ] == ["west-17", "east-42"]
        assert [
            event["refs"]["artifact_refs"]
            for event in sessions.get_tool_transcript(brain_id)["events"]
            if event["event_type"] == "tool.call.completed"
        ] == [["artifact:west-17"], ["artifact:east-42"]]
        assert not any(segment.id.startswith("toolsum:") for segment in pack.segments)
        act = "\n".join(message.content for message in pack.messages)

    with closing(connect_database(path)) as connection:
        store = SessionStore(connection)
        gateway, provider = _gateway_runtime(connection, store, brain_path=brain_path)
        with closing(gateway._agent), closing(gateway):
            asyncio.run(
                gateway.run_once(
                    channel="console",
                    target="focus",
                    message="Continue.",
                    session_id=session_id,
                    inbound_metadata={"conversation_id": conversation_id},
                    deliver=False,
                )
            )
        captured = provider.requests[0]
        focus = "\n".join(
            [captured.system_prompt, *(m.content for m in captured.history)]
        )
    with closing(PolicyCtl.with_sqlite(policy_path, config=config)) as policy:
        assert policy.check(invocation, ctx).decision == "REQUIRE_CONFIRM"
    for text in (act, focus):
        assert "Migrate Atlas" in text and "preserve-api-v3" in text
        assert 'depends_on=["build-61"]' in text and "Missing fixture" in text
        assert "artifact:east-42" in text and "artifact:west-17" not in text
        assert grant not in text and "foreign" not in text
    assert result.archive_relative_path in focus
    assert "Session action policy: ask" in focus
    assert "not current authorization" in focus


def test_compacted_action_policy_refreshes_without_session_event(tmp_path):
    path = tmp_path / "runtime.db"
    migrate_database(path)
    memory, adapter = _memory_runtime(tmp_path / "memory.db", tmp_path)
    with closing(connect_database(path)) as connection, closing(memory):
        store = SessionStore(connection)
        session = store.resolve_session(
            agent_id="main",
            channel="console",
            target="focus",
            metadata={ACTION_POLICY_SESSION_OVERRIDE_KEY: "bypass"},
        )
        for body in ("Begin", "Continue"):
            store.append_message(session_id=session.id, role="inbound", body=body)
        SessionContextService(store, keep_recent_messages=1).compact_session(
            session_id=session.id, force=True
        )
        context = ContextCtlService(
            identityctl=_ContextIdentity(),
            sessctl=RuntimeMappedSessionClient(store=store),
            memctl=ContextMemoryClientAdapter(adapter),
            artifactctl=_ContextArtifacts(),
        )
        request = BuildPackRequest(
            session_id=session.id, agent_id="main", purpose="act", query="Continue."
        )
        before = context.build_pack(request)
        assert any(
            "Session action policy: bypass" in m.content for m in before.messages
        )
        store.update_session_metadata(
            session_id=session.id, patch={ACTION_POLICY_SESSION_OVERRIDE_KEY: "ask"}
        )
        after = context.build_pack(request)
        text = "\n".join(message.content for message in after.messages)
        assert "Session action policy: ask" in text and "bypass" not in text


def test_focus_compacted_history_survives_restart_for_brain_request(tmp_path) -> None:
    session_path = tmp_path / "runtime.db"
    migrate_database(session_path)
    focus_id = "focus-session-1"

    connection = connect_database(session_path)
    store = SessionStore(connection)
    session = store.resolve_session(
        agent_id="main",
        channel="console",
        target="focus",
        session_id="session-1",
    )
    for role, body in (
        ("inbound", "Objective: finish the deployment migration."),
        ("outbound", "Constraint: preserve the public API."),
        ("inbound", "Use the linked tool result before continuing."),
        ("outbound", "Tool result artifact: deployment-plan.json"),
        ("inbound", "Continue after restart."),
    ):
        store.append_message(
            session_id=session.id,
            conversation_id=focus_id,
            role=role,
            body=body,
        )
    SessionContextService(
        store,
        keep_recent_messages=1,
        max_compact_per_turn=20,
        archive_enabled=False,
    ).compact_session(session_id=session.id)
    connection.close()

    connection = connect_database(session_path)
    restored_store = SessionStore(connection)
    gateway, provider = _gateway_runtime(connection, restored_store)
    asyncio.run(
        gateway.run_once(
            channel="console",
            target="focus",
            message="Continue after restart.",
            session_id=session.id,
            inbound_metadata={"conversation_id": focus_id},
            deliver=False,
        )
    )
    connection.close()

    request_context = "\n".join(
        message.content for message in provider.requests[-1].history
    )
    assert request_context.count("finish the deployment migration") == 1
    assert request_context.count("preserve the public API") == 1
    assert request_context.count("deployment-plan.json") == 1


def test_repeated_compaction_preserves_edges_and_recent_correction_after_restart(
    tmp_path,
) -> None:
    session_path = tmp_path / "runtime.db"
    migrate_database(session_path)

    connection = connect_database(session_path)
    store = SessionStore(connection)
    session = store.resolve_session(
        agent_id="main",
        channel="console",
        target="focus",
        session_id="long-continuity-session",
        metadata={"project_id": "project-1", "task_id": "task-1"},
    )
    service = SessionContextService(
        store,
        keep_recent_messages=2,
        max_compact_per_turn=20,
        summary_max_chars=256,
        archive_root=tmp_path / "archives",
    )

    for batch in range(6):
        compacted_user = (
            "OBJECTIVE-ALPHA preserve the public API " + ("a" * 120)
            if batch == 0
            else f"progress-{batch:03d} " + ("p" * 120)
        )
        compacted_assistant = (
            "LATEST-PROGRESS-079 " + ("z" * 120)
            if batch == 5
            else f"ack-{batch:03d} " + ("q" * 120)
        )
        for role, body in (
            ("inbound", compacted_user),
            ("outbound", compacted_assistant),
            ("inbound", f"recent-user-{batch}"),
            ("outbound", f"recent-assistant-{batch}"),
        ):
            store.append_message(session_id=session.id, role=role, body=body)
        result = service.compact_session(session_id=session.id)
        assert result.compacted_count >= 2

    store.append_message(
        session_id=session.id,
        role="inbound",
        body="Correction: deploy to us-east-1, not us-west-2.",
    )
    store.append_message(
        session_id=session.id,
        role="outbound",
        body="Acknowledged current deployment correction.",
    )
    connection.close()

    connection = connect_database(session_path)
    restored_store = SessionStore(connection)
    restored = restored_store.get_session("long-continuity-session")
    assert restored is not None
    assert restored.metadata == {"project_id": "project-1", "task_id": "task-1"}
    restored_service = SessionContextService(
        restored_store,
        keep_recent_messages=2,
        summary_max_chars=256,
        archive_root=tmp_path / "archives",
    )
    history = restored_service.build_history(
        session_id=restored.id,
        channel="console",
        target="focus",
        recent_limit=2,
    )
    context_slice = build_session_slice_from_runtime_store(
        store=restored_store,
        session_id=restored.id,
        limits={"recent_turn_limit": 2, "tool_events_limit": 2},
    )
    connection.close()

    assert "OBJECTIVE-ALPHA" in context_slice.summary_long
    assert "LATEST-PROGRESS-079" in context_slice.summary_long
    assert len(context_slice.summary_long) <= 256
    assert len(context_slice.recent_turns) == 2
    assert context_slice.recent_turns[0].content.startswith("Correction:")
    assert context_slice.archive_refs
    assert "OBJECTIVE-ALPHA" in history[0].body
    assert "LATEST-PROGRESS-079" in history[0].body
    assert history[-2].body.startswith("Correction:")


def test_foreign_tail_preserves_canonical_focus_compaction(tmp_path):
    path = tmp_path / "runtime.db"
    migrate_database(path)
    with closing(connect_database(path)) as connection:
        store = SessionStore(connection)
        session = store.resolve_session(
            agent_id="main", channel="console", target="focus"
        )
        for body in ("Canonical objective.", "Canonical tail."):
            store.append_message(
                session_id=session.id,
                conversation_id=f"focus-{session.id}",
                role="inbound",
                body=body,
            )
        result = SessionContextService(
            store, keep_recent_messages=1, archive_root=tmp_path
        ).compact_session(session_id=session.id)
        store.append_message(
            session_id=session.id,
            conversation_id="foreign-conversation",
            role="inbound",
            body="Foreign tail.",
        )
        store.append_event(
            session_id=session.id,
            event_type="tool.call",
            payload={"tool_name": "read", "summary": "Foreign result."},
        )

    with closing(connect_database(path)) as connection:
        restored = build_session_slice_from_runtime_store(
            store=SessionStore(connection), session_id=session.id, limits={}
        )
        assert [turn.content for turn in restored.recent_turns] == ["Canonical tail."]
        assert "Canonical objective." in restored.summary_short
        assert restored.archive_refs == [result.archive_relative_path]
        assert not restored.recent_tool_events


@pytest.mark.parametrize("contextctl", [False, True])
def test_gateway_rejects_mixed_focus_compaction_summary(
    tmp_path, monkeypatch, contextctl
) -> None:
    monkeypatch.setenv("CONTEXTCTL_GATEWAY_ENABLED", str(contextctl).lower())
    monkeypatch.setenv("OPENMINION_IDENTITY_ROOT", str(tmp_path / "identity"))
    session_path = tmp_path / "runtime.db"
    migrate_database(session_path)
    connection = connect_database(session_path)
    store = SessionStore(connection)
    session = store.resolve_session(
        agent_id="main",
        channel="console",
        target="focus",
        session_id="mixed-session",
    )
    store.add_pin(session_id=session.id, source="user", text="Mixed room pin")
    store.append_message(
        session_id=session.id,
        conversation_id="focus-mixed-session",
        role="inbound",
        body="Canonical objective must not escape a mixed summary.",
    )
    store.append_message(
        session_id=session.id,
        conversation_id="foreign-conversation",
        role="outbound",
        body="Foreign room fact must stay isolated.",
    )
    store.append_message(
        session_id=session.id,
        conversation_id="focus-mixed-session",
        role="inbound",
        body="Canonical recent tail.",
    )
    SessionContextService(
        store,
        keep_recent_messages=1,
        max_compact_per_turn=20,
        archive_enabled=False,
    ).compact_session(session_id=session.id)
    if contextctl:
        memory, adapter = _memory_runtime(tmp_path / "memory.db", tmp_path)
        with closing(memory):
            context = ContextCtlService(
                identityctl=_ContextIdentity(),
                sessctl=RuntimeMappedSessionClient(store=store),
                memctl=ContextMemoryClientAdapter(adapter),
                artifactctl=_ContextArtifacts(),
            )
            request = BuildPackRequest(
                session_id=session.id, agent_id="main", purpose="act", query="Continue."
            )
            first = context.build_pack(request)
            assert any("Canonical recent tail" in m.content for m in first.messages)
            store.append_message(
                session_id=session.id,
                conversation_id="focus-mixed-session",
                role="outbound",
                body="Fresh scoped update.",
            )
            store.append_event(
                session_id=session.id, event_type="response.persisted", payload={}
            )
            second = context.build_pack(request)
            assert any("Fresh scoped update." in m.content for m in second.messages)
    gateway, provider = _gateway_runtime(connection, store)

    asyncio.run(
        gateway.run_once(
            channel="console",
            target="focus",
            message="Continue safely.",
            session_id=session.id,
            inbound_metadata={"conversation_id": "focus-mixed-session"},
            deliver=False,
        )
    )
    captured = provider.requests[-1]
    request_context = "\n".join(
        [captured.system_prompt, *(m.content for m in captured.history)]
    )
    gateway.close()
    connection.close()

    assert "Canonical objective must not escape" not in request_context
    assert "Foreign room fact" not in request_context
    assert "Mixed room pin" not in request_context
