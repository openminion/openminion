"""Offline repository guidance in the packed development context."""

from contextlib import closing
from pathlib import Path

import pytest

from openminion.cli.interactive.project_context import (
    build_project_context_metadata,
    resolve_project_context,
)
from openminion.modules.context.schemas import BuildConstraints, BuildPackRequest
from openminion.modules.context.service import ContextCtlService
from openminion.modules.skill.runtime.skill import Skill
from openminion.services.agent.context.runtime import _append_project_context_block
from tests.e2e.test_blockchain_development import _context, _read
from tests.skill.admission_helpers import ingest_file_and_admit
from tests.skill.test_sample_skills import _cfg
from tests.skill.test_skill_preroute_to_context import (
    _ArtifactClient,
    _IdentityClient,
    _MemoryClient,
    _SessionClient,
)


@pytest.mark.parametrize(
    ("directory", "manifest", "command"),
    [
        ("modules/vault", "foundry.toml", "forge test --offline"),
        ("renamed/units/core", "tides.plan", "tidesc check --frozen"),
    ],
)
def test_development_guidance_reaches_context(tmp_path, directory, manifest, command):
    root = tmp_path / "checkout"
    project = root / directory
    source = project / "src"
    source.mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "AGENTS.md").write_text("Run the unrelated root target.")
    (project / "AGENTS.md").write_text(f"Read {manifest}. Verify with {command}.")
    (project / manifest).write_text('[profile.default]\nsrc = "src"\n')
    query = f"Reproduce the failing contract test under {directory} without deploying."
    skills = Path(__file__).resolve().parents[2] / "docs/skills"
    with closing(Skill(_cfg(tmp_path))) as ctl:
        for name in ("blockchain-evm", "blockchain-development"):
            ingest_file_and_admit(ctl, skills / name / "SKILL.md", name=name)
        match = ctl.match(query, None, "developer", k=1)[0]
        assert match.skill_id == "blockchain-development"
        context = ContextCtlService(
            identityctl=_IdentityClient(),
            sessctl=_SessionClient(),
            memctl=_MemoryClient(),
            artifactctl=_ArtifactClient(),
            skillctl=ctl,
        )
        pack = context.build_pack(
            BuildPackRequest(
                session_id="offline",
                agent_id="developer",
                purpose="act",
                query=query,
                gateway_system_context=_append_project_context_block(
                    system_prompt="",
                    inbound_metadata=build_project_context_metadata(
                        resolve_project_context(source)
                    ),
                ),
                constraints=BuildConstraints(
                    skill_id=match.skill_id, skill_version_hash=match.version_hash
                ),
            )
        )
    rendered = "\n".join(str(message.content) for message in pack.messages)
    assert f"Read {manifest}. Verify with {command}." in rendered
    assert 'src = "src"' in _read(_context(project), manifest)
    assert "unrelated root target" not in rendered
    assert "missing compiler and required version; do not install" in rendered
    assert "credential-free isolation" in rendered
    assert "Rerun the original command and neighboring tests" in rendered
    assert "blockchain.send_transaction" not in rendered
