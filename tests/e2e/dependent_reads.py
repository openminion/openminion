from __future__ import annotations

from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
from unittest.mock import patch

from tests.helpers.runtime_roots import RUNTIME_ROOT_ENV_VARS, isolate_runtime_roots

if __name__ == "__main__" and not all(
    os.environ.get(key) for key in RUNTIME_ROOT_ENV_VARS
):
    isolate_runtime_roots(prefix="openminion-dependent-reads-")

from openminion.base.config import OpenMinionConfig, save_config
from openminion.modules.brain.adapters.tool.runtime import ToolAdapter
from openminion.modules.brain.loop.tools import engine
from openminion.modules.brain.schemas import FinalizationStatus
from openminion.modules.llm.providers.base import ProviderRequest, ProviderResponse
from openminion.modules.llm.runtime.client import LLMClient
from openminion.modules.llm.schemas import LLMResponse, ToolCall
from openminion.modules.session.storage.sqlite_store import SQLiteSessionStore
from openminion.modules.tool.contracts import ProviderToolCall
from openminion.services.brain.client import OpenMinionLLMClient
from tests._csc_fixtures import _csc_install_default_agent

PROMPT = "Read a.txt before b.txt."
SUCCESS = "Both reads succeeded."
FAILURE = "The first read failed. Can you provide a.txt?"
LOCAL_FILES = {
    "domain": "general",
    "time_sensitive": False,
    "needs_live_data": False,
    "needs_sources": False,
    "needs_exact_date": False,
    "answer_mode": "local_only",
}


def configure(root: Path) -> Path:
    workspace = root / "workspace"
    workspace.mkdir()
    (workspace / "a.txt").write_text("alpha")
    (workspace / "b.txt").write_text("bravo")
    config = OpenMinionConfig()
    _csc_install_default_agent(config, name="agent:default", provider="echo")
    config.runtime.tool_workspace_root = str(workspace)
    config.runtime.log_level = "ERROR"
    config.storage.path = str(root / "data/state/openminion.db")
    path = root / "config.json"
    save_config(config, str(path))
    return path


@contextmanager
def observe_reads(root: Path):
    trace = root / "observations.jsonl"
    trace.touch()

    def record(*event):
        with trace.open("a") as stream:
            stream.write(json.dumps(event) + "\n")

    answer = ""
    invoke_provider = OpenMinionLLMClient.agenerate

    async def reply(self, request: ProviderRequest) -> ProviderResponse:
        nonlocal answer
        purpose = request.metadata["purpose"]
        record("model", purpose)
        if purpose == "reflect":
            return _structured(
                session_id=self._session_id, agent_id="agent:default", items=[]
            )
        if purpose == "freshness_classify":
            return _structured(
                intent="read_files",
                reason="Local files",
                confidence=1.0,
                **LOCAL_FILES,
            )
        if purpose == "judge":
            return _structured(
                satisfied=answer == SUCCESS,
                reason=answer,
                next_action="close" if answer == SUCCESS else "continue",
                final_answer=answer,
            )
        if purpose == "act":
            results = [
                (message.tool_call_id, message.tool_status)
                for message in request.history
                if message.role == "tool"
            ]
            record("results", results)
            succeeded = results == [("Y", "success"), ("X", "success")]
            answer = SUCCESS if succeeded else FAILURE
            trailer = FinalizationStatus(
                status="final_answer" if succeeded else "blocked",
                reasoning=answer,
                blocking_reason="" if succeeded else answer,
            ).model_dump_json()
            return ProviderResponse(
                text=f"{answer}\n<finalization_status>{trailer}</finalization_status>",
                model="local",
            )
        assert purpose == "entry", purpose
        if answer == FAILURE:
            return ProviderResponse(
                model="local",
                text="",
                tool_calls=[
                    ProviderToolCall(
                        id="ask",
                        name="clarify",
                        arguments={"question": FAILURE, "freshness": LOCAL_FILES},
                    )
                ],
            )
        response = LLMResponse(
            ok=True,
            provider="fixture",
            model="local",
            finish_reason="tool_calls",
            tool_calls=[
                ToolCall(
                    id="Y",
                    name="file.read",
                    arguments={"path": "b.txt"},
                    depends_on=["X"],
                ),
                ToolCall(id="X", name="file.read", arguments={"path": "a.txt"}),
            ],
        )
        with patch.object(LLMClient, "complete", return_value=response):
            return await invoke_provider(self, request)

    persist = engine.persist_requested_tool_calls
    execute = ToolAdapter.execute

    def requested(loop_ctx, *, tool_calls, **kwargs):
        calls = [(call.id, call.depends_on) for call in tool_calls]
        record("batch", loop_ctx.state.session_id, calls)
        return persist(loop_ctx, tool_calls=tool_calls, **kwargs)

    def invoke(self, *, command, **kwargs):
        path = command["args"].get("path")
        record("invoke", command["tool_name"], path)
        result = execute(self, command=command, **kwargs)
        record("return", path)
        return result

    with (
        patch.object(OpenMinionLLMClient, "agenerate", reply),
        patch.object(engine, "persist_requested_tool_calls", requested),
        patch.object(ToolAdapter, "execute", invoke),
    ):
        yield


def _structured(**fields) -> ProviderResponse:
    return ProviderResponse(
        model="local",
        text="",
        tool_calls=[
            ProviderToolCall(id="output", name="submit_output", arguments=fields)
        ],
    )


def assert_reads(root: Path, *, missing: bool) -> None:
    with (root / "observations.jsonl").open() as stream:
        events = [json.loads(line) for line in stream]
    batches = [event for event in events if event[0] == "batch"]
    assert len(batches) == 1, events
    _, session_id, calls = batches[0]
    assert calls == [["Y", ["X"]], ["X", []]]
    with closing(SQLiteSessionStore(root / "data/state/brain/sessions.db")) as store:
        transcript = store.get_tool_transcript(session_id)
    requests = []
    terminals = []
    contents = []
    for event in transcript["events"]:
        payload = event["payload"]
        if event["event_type"] == "tool.call.requested":
            assert payload["canonical_name"] == "file.read"
            path = payload["sanitized_normalized_arguments"]["path"]
            requests.append((payload["call_id"], path, payload["depends_on"]))
        else:
            error = payload.get("error", {}).get("code")
            terminals.append((payload["call_id"], payload["status"], error))
            if event["event_type"] == "tool.call.completed":
                contents.append(payload["output"]["outputs"]["content"])
    assert requests == [("Y", "b.txt", ["X"]), ("X", "a.txt", [])]
    reads = [event for event in events if event[0] in {"invoke", "return"}]
    expected = [["invoke", "file.read", "a.txt"], ["return", "a.txt"]]
    if not missing:
        expected.extend([["invoke", "file.read", "b.txt"], ["return", "b.txt"]])
    assert reads == expected, (reads, terminals)
    assert contents == ([] if missing else ["alpha", "bravo"])
    if missing:
        assert terminals == [
            ("X", "error", "NOT_FOUND"),
            ("Y", "error", "DEPENDENCY_FAILED"),
        ]
    else:
        assert terminals == [("X", "success", None), ("Y", "success", None)]
    status = "error" if missing else "success"
    assert [event[1] for event in events if event[0] == "results"] == [
        [["Y", status], ["X", status]]
    ]


if __name__ == "__main__":
    from openminion.cli.main import entrypoint

    with observe_reads(Path(os.environ["OPENMINION_DATA_ROOT"]).parent):
        raise SystemExit(entrypoint())
