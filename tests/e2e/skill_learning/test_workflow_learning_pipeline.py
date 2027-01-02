"""Deterministic learning review, admission, persisted reuse, and rollback."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from openminion.modules.artifact.control import ArtifactCtl
from openminion.modules.brain.adapters.tool import ToolAdapter
from openminion.modules.brain.bootstrap.skill.hints import resolve_skill_hints
from openminion.modules.skill.errors import SkillError
from openminion.modules.skill.learning import (
    ReplayEvaluationResult,
    ReplayProof,
    SkillExecutionTrustRecord,
    WorkflowShapeMiner,
    apply_proposal_with_replay,
    bundle_from_autonomy_proof_packet,
    promote_execution_trust,
    record_learned_skill_reuse,
    record_skill_run_outcome,
    stage_shape_as_skill_proposal,
)
from openminion.modules.skill.learning.replay import proposal_draft_hash
from openminion.modules.skill.learning.proposer import stage_authored_skill_proposal
from openminion.modules.skill.learning.runtime import observe_runtime_workflow
from openminion.modules.skill.proposal.base import SkillProposalDraft, SkillProcedure
from openminion.modules.skill.proposal.catalog import (
    SkillEmergenceReviewGateError,
    prepare_emergent_skill,
)
from openminion.modules.skill.interfaces import SkillIngestAuthority
from openminion.modules.skill.proposal.queue import (
    PROPOSAL_QUEUE_STATE_PENDING,
    create_proposal,
    get_proposal,
    record_proposal_review,
    record_replay_proof,
)
from openminion.modules.skill.storage import SQLiteSkillStore
from openminion.modules.skill.runtime.skill import Skill

pytestmark = pytest.mark.e2e


def _store(tmp_path: Path) -> SQLiteSkillStore:
    return SQLiteSkillStore(tmp_path / ".openminion" / "skill.db", wal=False)


def _proof(run_id: str) -> dict[str, object]:
    return {
        "run_id": run_id,
        "status": "completed",
        "started_at_ms": 1,
        "ended_at_ms": 2,
        "artifact_refs": (f"artifact://{run_id}.md",),
        "commands_run": (
            {
                "command": ("python", "-m", "pytest", "tests/skill"),
                "cwd_ref": "workspace",
                "started_at_ms": 1,
                "ended_at_ms": 2,
                "exit_code": 0,
                "status": "succeeded",
                "summary": "ran focused tests",
            },
        ),
        "tests_run": (
            {
                "command": ("pytest", "tests/skill"),
                "cwd_ref": "workspace",
                "started_at_ms": 2,
                "ended_at_ms": 3,
                "exit_code": 0,
                "passed": 12,
                "failed": 0,
                "skipped": 0,
                "status": "passed",
                "summary": "passed",
            },
        ),
        "validation_summary": "passed",
        "final_operator_summary": "workflow succeeded",
    }


def _exercise_reviewed_repair(
    skill: Skill,
    skill_id: str,
    version_hash: str,
    target: Path,
    session_id: str,
    *,
    approve: bool,
) -> None:
    source = f"def {target.stem}(value):\n    return None\n"
    target.write_text(source, encoding="utf-8")
    with closing(
        ToolAdapter(workspace_root=target.parent, agent_id="agent-1", skill_api=skill)
    ) as adapter:
        selected = adapter.execute(
            command={
                "tool_name": "skill.get",
                "args": {"skill_id": skill_id, "version_hash": version_hash},
            },
            session_id=session_id,
            trace_id=f"{session_id}-get",
        )
        assert selected["status"] == "success", selected
        outputs = selected["outputs"]
        package = outputs["skill"]
        assert package["skill_id"] == skill_id
        assert package["version_hash"] == version_hash
        assert package["tools"] == ["file.read", "file.write"]
        assert "Replace 'return None' with 'return value'." in outputs["snippet"]
        current = adapter.execute(
            command={"tool_name": "file.read", "args": {"path": target.name}},
            session_id=session_id,
            trace_id=f"{session_id}-read",
        )
        assert current["status"] == "success"
        content = current["outputs"]["content"]
        approval = MagicMock(return_value=approve)
        adapter.set_approval_callback(approval)
        result = adapter.execute(
            command={
                "tool_name": "file.write",
                "args": {
                    "path": target.name,
                    "content": content.replace("return None", "return value"),
                },
            },
            session_id=session_id,
            trace_id=f"{session_id}-write",
        )
        assert approval.call_count == 1, result
        assert approval.call_args.args[0] == "file.write"
        assert approval.call_args.args[1]["path"] == target.name
        if approve:
            assert result["status"] == "success"
            assert target.read_text(encoding="utf-8") == (
                f"def {target.stem}(value):\n    return value\n"
            )
        else:
            assert result["error"]["code"] == "POLICY_DENIED"
            assert target.read_text(encoding="utf-8") == source


@pytest.mark.parametrize("authored", [False, True])
def test_observe_to_apply_to_reuse_to_downgrade(tmp_path: Path, authored: bool) -> None:
    bundles = [
        bundle_from_autonomy_proof_packet(
            _proof("run-1"),
            intent_category="test cleanup",
            capability_category="cleanup",
            strategy_id="test cleanup",
            tool_names=["exec"],
        ),
        bundle_from_autonomy_proof_packet(
            _proof("run-2"),
            intent_category="test cleanup",
            capability_category="cleanup",
            strategy_id="test cleanup",
            tool_names=["exec"],
        ),
    ]
    shape = WorkflowShapeMiner().skill_ready_shapes(bundles)[0]
    store = _store(tmp_path)
    try:
        if authored:
            for index in range(2):
                observation = observe_runtime_workflow(
                    store,
                    agent_id="agent-1",
                    source_run_ref=f"run-{index}",
                    intent_category="modify",
                    capability_category="code",
                    tool_names=["file.read", "file.write"],
                )
            result = stage_authored_skill_proposal(
                store=store,
                agent_id="agent-1",
                shape_id=observation.shape_id,
                draft=SkillProposalDraft(
                    name="local-repair-workflow",
                    short_description="Repair local defects and verify the regression.",
                    risk_class="medium",
                    tools=["file.read", "file.write"],
                    procedure=SkillProcedure(
                        when_to_use=["A local identity function returns None."],
                        do_not_use=["Do not apply to remote services."],
                        steps=["Replace 'return None' with 'return value'."],
                        validation=["Check the function name is unchanged."],
                    ),
                ),
            )
        else:
            result = stage_shape_as_skill_proposal(
                shape,
                store=store,
                current_catalog=[],
            )
        assert result.status == "staged"
        assert result.proposal is not None
        assert result.queue_record["queue_state"] == PROPOSAL_QUEUE_STATE_PENDING

        # Re-creating the same proposal is idempotent and stays pending.
        create_proposal(store, result.proposal)
        review = record_proposal_review(
            store,
            proposal_id=result.proposal.proposal_id,
            reviewer_id="operator-e2e",
            review_policy_id="workflow_learning_review",
            criterion_decisions=[
                {
                    "criterion_id": "fit",
                    "status": "accepted",
                    "comment": "recurring workflow evidence is sufficient",
                }
            ],
        )
        if authored:
            changed = result.proposal.proposed_skill_definition.model_copy(deep=True)
            assert changed.procedure is not None
            changed.procedure.steps = ["Replace 'return None' with 'return False'."]
            with pytest.raises(SkillEmergenceReviewGateError, match="matching review"):
                prepare_emergent_skill(
                    review, skill_definition=changed, proposal=result.proposal
                )
            _, evaluated_package = prepare_emergent_skill(
                review,
                skill_definition=result.proposal.proposed_skill_definition,
                proposal=result.proposal,
            )
        proof = ReplayProof(
            proof_id="replay-proof-1",
            proposal_id=result.proposal.proposal_id,
            shape_id=result.proposal.source_task_shape_ref,
            candidate_hash=proposal_draft_hash(result.proposal),
            evaluator_id="workflow-evaluator",
            result_ref="replay:passed",
            status="passed",
            evidence_refs=["replay:passed"],
        )
        evaluation = ReplayEvaluationResult.model_validate(
            proof.model_dump(exclude={"result_ref"})
        )
        with ArtifactCtl(
            {
                "blob_store": {"root_dir": str(tmp_path / ".openminion/artifacts")},
                "index": {
                    "sqlite_path": str(tmp_path / ".openminion/artifacts/index.db")
                },
                "views": {"auto_generate": []},
            }
        ) as artifactctl:
            result_ref = artifactctl.ingest_bytes(
                evaluation.model_dump_json().encode(),
                mime="application/json",
                agent_id=evaluation.evaluator_id,
            ).ref
            proof = ReplayProof.model_validate(
                record_replay_proof(
                    store,
                    proposal_id=result.proposal.proposal_id,
                    result_ref=result_ref,
                    artifactctl=artifactctl,
                )
            )
        addition = apply_proposal_with_replay(
            store,
            proposal_id=result.proposal.proposal_id,
            current_catalog=[],
            replay_proof=proof,
        )
        assert addition.added_skill_id.startswith("emergent.")
        if authored:
            assert addition.version_hash == evaluated_package.version_hash

        config = {
            "skill": {
                "sqlite_path": str(tmp_path / ".openminion" / "skill.db"),
                "blob_root": str(tmp_path / ".openminion" / "blob"),
                "fallback_root": str(tmp_path / ".openminion" / "fallback"),
                "wal": False,
            }
        }
        authority = SkillIngestAuthority.local_operator(
            surface="test", principal_id="operator-e2e"
        )
        skill = Skill(config)
        try:
            assert skill.catalog_summaries("agent-1") == []
            admitted = skill.admit_skill_version(
                skill_id=addition.added_skill_id,
                version_hash=addition.version_hash,
                expected_active_version_hash=None,
                target_status="verified",
                reason="reviewed workflow",
                authority=authority,
            )
            assert admitted["active_version_hash"] == addition.version_hash
            if authored:
                assert skill.catalog_summaries("other-agent") == []
                _exercise_reviewed_repair(
                    skill,
                    addition.added_skill_id,
                    addition.version_hash,
                    tmp_path / "original.py",
                    "session-1",
                    approve=True,
                )

            package = skill.get_skill(addition.added_skill_id, addition.version_hash)
            updated_markdown = f"""---
id: {addition.added_skill_id}
name: {package.name}
description: Updated learned workflow candidate
---

# Summary

Updated learned workflow candidate.

# Procedure

1. Run the updated learned workflow.

# Verification

- Confirm the focused checks pass.
"""
            updated_skill_id, updated_version_hash, _ = skill.ingest_text(
                package.name,
                updated_markdown,
                authority=authority,
                scope="agent" if authored else "global",
                agent_id="agent-1" if authored else None,
            )
            assert updated_skill_id == addition.added_skill_id
            skill.admit_skill_version(
                skill_id=updated_skill_id,
                version_hash=updated_version_hash,
                expected_active_version_hash=addition.version_hash,
                target_status="verified",
                reason="exercise learned workflow replacement",
                authority=authority,
            )
            with pytest.raises(SkillError, match="Skill not found"):
                skill.get_runtime_skill(
                    updated_skill_id, addition.version_hash, agent_id="agent-1"
                )
            rolled_back = skill.rollback_skill_version(
                skill_id=updated_skill_id,
                to_version_hash=addition.version_hash,
                expected_active_version_hash=updated_version_hash,
                reason="restore proved learned workflow",
                authority=authority,
            )
            assert rolled_back["active_version_hash"] == addition.version_hash
            with pytest.raises(SkillError, match="Skill not found"):
                skill.get_runtime_skill(
                    updated_skill_id, updated_version_hash, agent_id="agent-1"
                )
        finally:
            skill.close()

        skill = Skill(config)
        try:
            child = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    _REOPEN_AND_USE_SKILL,
                    json.dumps(config),
                    addition.added_skill_id,
                    addition.version_hash,
                    package.name,
                ],
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True,
                text=True,
                check=True,
            )
            child_result = json.loads(child.stdout)
            assert child_result["skill_id"] == addition.added_skill_id
            assert child_result["version_hash"] == addition.version_hash
            if authored:
                snippet = child_result["snippet"]
                assert "Replace 'return None' with 'return value'." in snippet
                assert "Check the function name is unchanged." in snippet
                assert "Do not apply to remote services." in snippet

            runner = MagicMock()
            runner.skill_api = skill
            runner.profile = SimpleNamespace(
                skill=addition.added_skill_id,
                skill_catalog=[],
                llm_profiles=SimpleNamespace(
                    act_model="", summarize_model="test-model"
                ),
            )
            runner.session_api.get_slice.return_value = {
                "recent_turns": [],
                "open_tasks": [],
                "recent_tool_events": [],
                "summary_short": "",
            }
            state = SimpleNamespace(
                agent_id="agent-1",
                session_id="session-2",
                trace_id="trace-2",
                active_skill_id=None,
                active_skill_version_hash=None,
                resolved_skill_ids=[],
                resolved_skill_versions={},
                session_skill_loaded=[],
                session_skill_unloaded=[],
                skill_selection_mode=None,
            )
            hints = resolve_skill_hints(
                runner,
                intent="Repair the identity function in fresh.py",
                purpose="plan",
                state=state,
                logger=MagicMock(),
            )
            assert hints["skill_id"] == addition.added_skill_id
            assert hints["skill_version_hash"] == addition.version_hash
            assert state.active_skill_version_hash == addition.version_hash
            runner.llm_api.call_structured.assert_not_called()
            if authored:
                _exercise_reviewed_repair(
                    skill,
                    hints["skill_id"],
                    hints["skill_version_hash"],
                    tmp_path / "denied.py",
                    "session-denied",
                    approve=False,
                )
                _exercise_reviewed_repair(
                    skill,
                    hints["skill_id"],
                    hints["skill_version_hash"],
                    tmp_path / "fresh.py",
                    state.session_id,
                    approve=True,
                )
            run_id = record_learned_skill_reuse(
                skill,
                session_id=state.session_id,
                agent_id=state.agent_id,
                skill_id=hints["skill_id"],
                version_hash=hints["skill_version_hash"],
                evidence_refs=[proof.result_ref],
            )
            with sqlite3.connect(tmp_path / ".openminion" / "skill.db") as conn:
                persisted = conn.execute(
                    "SELECT session_id, skill_id, version_hash, outcome "
                    "FROM skill_runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
            assert persisted == (
                "session-2",
                addition.added_skill_id,
                addition.version_hash,
                "success",
            )
        finally:
            skill.close()

        trust = SkillExecutionTrustRecord(
            skill_id=addition.added_skill_id,
            shape_id=result.shape_id,
            trust_state="catalog_applied",
        )
        trust = promote_execution_trust(trust, "suggest_only")
        trust = record_skill_run_outcome(trust, outcome="success", evidence_ref=run_id)
        trust = promote_execution_trust(trust, "trusted_for_manual")
        trust = record_skill_run_outcome(
            trust, outcome="fail", evidence_ref="run-fail-1"
        )
        trust = record_skill_run_outcome(
            trust, outcome="fail", evidence_ref="run-fail-2"
        )

        assert trust.trust_state == "execution_downgraded"
        applied = get_proposal(store, proposal_id=result.proposal.proposal_id)
        assert applied is not None
        assert applied["applied_addition"]["added_skill_id"] == addition.added_skill_id
    finally:
        store.close()


_REOPEN_AND_USE_SKILL = """
import json
import sys

from openminion.modules.skill.runtime.skill import Skill

config = json.loads(sys.argv[1])
skill_id = sys.argv[2]
version_hash = sys.argv[3]
skill_name = sys.argv[4]
skill = Skill(config)
try:
    match = skill.match(f"use {skill_name} skill", None, "agent-1", k=1)[0]
    assert match.skill_id == skill_id
    assert match.version_hash == version_hash
    run_id = skill.log_run(
        session_id="separate-process-session",
        agent_id="agent-1",
        skill_id=match.skill_id,
        version_hash=match.version_hash,
        used_for="plan",
        outcome="success",
        evidence_refs=["separate-process-reuse"],
    )
    print(json.dumps({
        "run_id": run_id,
        "skill_id": match.skill_id,
        "version_hash": match.version_hash,
        "snippet": skill.render_snippet(
            skill_id, version_hash, "act", 2000, agent_id="agent-1"
        )[0],
    }, sort_keys=True))
finally:
    skill.close()
""".strip()
