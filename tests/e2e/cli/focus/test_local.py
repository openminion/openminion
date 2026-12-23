from __future__ import annotations

import json
from pathlib import Path
import re
import shlex
import time

import pytest

from tests.e2e import dependent_reads
from tests.e2e.cli.focus.harness import FocusProbe, FocusScenario, PtySession
from tests.e2e.cli.focus.harness.assertions import visible_text
from tests.e2e.cli.focus.harness.artifacts import artifact_root, write_transcript
from tests.e2e.runners.run_cli_focus_e2e import suite_names

pytestmark = [pytest.mark.e2e, pytest.mark.timeout(120)]


def _occupied_rows(session: PtySession) -> tuple[str, ...]:
    rows = session.screen_lines
    last = max(index for index, row in enumerate(rows) if row)
    return rows[: last + 1]


def _assert_inline_composer(
    screen_rows: tuple[str, ...], cursor: tuple[int, int]
) -> tuple[str, ...]:
    last = max(index for index, row in enumerate(screen_rows) if row)
    rows = screen_rows[: last + 1]
    assert rows[-1].startswith("◆ "), "\n".join(rows)
    assert rows[-2].startswith("❯ "), "\n".join(rows)
    assert cursor[0] == len(rows) - 1
    return rows


def _assert_flow_layout(session: PtySession, *, rows: int) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        screen_rows, cursor = session.screen_snapshot
        last = max((i for i, row in enumerate(screen_rows) if row), default=-1)
        occupied_rows = screen_rows[: last + 1]
        if (
            len(screen_rows) == rows
            and len(occupied_rows) >= 2
            and occupied_rows[-1].startswith("◆ ")
            and occupied_rows[-2].startswith("❯ ")
            and cursor[0] == len(occupied_rows) - 1
        ):
            break
        time.sleep(0.05)
    # Validate the accepted frame; another read can consume the next repaint's erase.
    assert len(screen_rows) == rows
    _assert_inline_composer(screen_rows, cursor)
    assert "cursor position requests" not in session.visible_transcript


def test_focus_artifact_root_isolates_pytest_runs(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("OPENMINION_CLI_FOCUS_E2E_ARTIFACT_ROOT", raising=False)

    first = artifact_root(tmp_path.parent / "run-a" / tmp_path.name)
    second = artifact_root(tmp_path.parent / "run-b" / tmp_path.name)

    assert first != second


def test_focus_pty_launches_and_handles_help(
    focus_probe: FocusProbe,
    tmp_path,
) -> None:
    with focus_probe.session() as session:
        focus_probe.wait_ready(session)
        transcript = focus_probe.run_slash(session, "/help", marker="/exit")
        write_transcript(artifact_root(tmp_path), "local-help", transcript)


@pytest.fixture
def read_probe(tmp_path, python_bin, openminion_root, framework_root) -> FocusProbe:
    return FocusProbe(
        python_bin=python_bin,
        openminion_root=openminion_root,
        framework_root=framework_root,
        data_root=tmp_path / "data",
        config_path=dependent_reads.configure(tmp_path),
        agent_id="agent:default",
        workdir=tmp_path / "workspace",
        session_id="dependent-reads",
        entrypoint_module=dependent_reads.__name__,
        allow_unsandboxed_exec=False,
    )


@pytest.mark.parametrize("missing", [False, True], ids=["success", "missing"])
def test_focus_pty_dependent_reads(
    read_probe: FocusProbe, tmp_path, missing: bool
) -> None:
    if missing:
        (read_probe.workdir / "a.txt").unlink()
    scenario = FocusScenario("dependent-reads", dependent_reads.PROMPT, timeout=30)
    with read_probe.session() as session:
        read_probe.wait_ready(session)
        transcript = read_probe.run_turn(session, scenario)
    expected = dependent_reads.FAILURE if missing else dependent_reads.SUCCESS
    assert expected in transcript
    if missing:
        assert dependent_reads.SUCCESS not in transcript
    dependent_reads.assert_reads(tmp_path, missing=missing)


def test_focus_pty_read_inventory(read_probe: FocusProbe, tmp_path) -> None:
    with read_probe.session() as session:
        read_probe.wait_ready(session)
        inventory = read_probe.run_slash(session, "/tools", marker="file.read")
    tools = visible_text(inventory)
    assert re.search(r"file\.read\s+│ enabled", tools)
    assert set(re.findall(r"graph\.\w+", tools)) == {
        "graph.neighborhood",
        "graph.query",
        "graph.refresh",
    }
    assert not (tmp_path / "observations.jsonl").read_text()


def test_focus_pty_shows_observation_only_learning_handoff(
    focus_probe: FocusProbe, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openminion.modules.skill.runtime.skill import Skill

    env = focus_probe.environment()
    monkeypatch.setenv("OPENMINION_HOME", env["OPENMINION_HOME"])
    monkeypatch.setenv("OPENMINION_DATA_ROOT", env["OPENMINION_DATA_ROOT"])
    skill = Skill(focus_probe.config_path, home_root=Path(env["OPENMINION_HOME"]))
    try:
        skill.config.runtime_workflow_observation_enabled = True
        skill.observe_workflow(
            agent_id=focus_probe.agent_id,
            source_run_ref="fixture:focus-observation-only",
            intent_category="modify",
            capability_category="code",
            tool_names=["file.write", "exec.run"],
        )
    finally:
        skill.close()

    with focus_probe.session(rows=45, cols=360) as session:
        focus_probe.wait_ready(session)
        transcript = focus_probe.run_slash(
            session, "/skills", marker="learning-observation-list"
        )
        write_transcript(artifact_root(tmp_path), "observation-only", transcript)
    assert "observations       1" in transcript
    assert "authoring ready    0" in transcript
    assert "--data-root" in transcript
    assert str(focus_probe.data_root) in transcript
    assert f"learning-observation-list --agent-id {focus_probe.agent_id}" in transcript


def test_focus_pty_handles_contextual_slash_help(
    focus_probe: FocusProbe,
    tmp_path,
) -> None:
    transcripts: list[str] = []
    with focus_probe.session(rows=34, cols=80) as session:
        focus_probe.wait_ready(session)
        global_help = focus_probe.run_slash(session, "/help", marker="Use /help")
        long_help = focus_probe.run_slash(
            session, "/help context-review", marker="[artifacts=<dir>]"
        )
        transcripts.extend((global_help, long_help))
        for command, marker in (
            ("/help agents", "Alias: /agent"),
            ("/help agent", "Alias: /agent"),
            ("/help /agent", "Agent selection:"),
            ("/agents ?", "/agents <agent-id-or-label>"),
            ("/agents --help", "/agents <agent-id-or-label>"),
            ("/agent --help", "List configured agents"),
            ("/help new", "/new session"),
            ("/help new session", "/help <command>"),
            ("/clear ?", "Clear chat history"),
            (
                "/review --help",
                "Run structural checks on the current or supplied diff",
            ),
            ("/exit --help", "Exit the interactive CLI"),
            ("/help statsu", "Did you mean /status?"),
            ("/status", "Status:"),
        ):
            transcripts.append(focus_probe.run_slash(session, command, marker=marker))

    output = visible_text("\n".join(transcripts))
    assert "\n               /agent)" in visible_text(global_help)
    assert "\n    [artifacts=<dir>]" in visible_text(long_help)
    assert "/agents <agent-id-or-label>" in output
    assert "Alias: /agent" in output
    assert "--profile" in output
    assert "/new session" in output
    assert "(/agents: none found)" not in output
    assert "Unknown command: /statsu" in output
    write_transcript(
        artifact_root(tmp_path),
        "local-contextual-slash-help",
        "\n".join(transcripts),
    )


@pytest.mark.parametrize(
    ("rows", "cols"),
    [(18, 72), (24, 100), (42, 140)],
    ids=["compact", "standard", "wide"],
)
def test_focus_slash_completion_menu_shows_command_names_only(
    focus_probe: FocusProbe,
    rows: int,
    cols: int,
) -> None:
    with focus_probe.session(rows=rows, cols=cols) as session:
        focus_probe.wait_ready(session)
        session.send("/pro")

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            screen_rows = session.screen_lines
            if "❯ /pro" in screen_rows and any(
                row.strip() == "/project" for row in screen_rows
            ):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("filtered slash completion did not show /project")

        screen_rows = session.screen_lines
        occupied_rows = _occupied_rows(session)
        prompt_row = occupied_rows.index("❯ /pro") if "❯ /pro" in occupied_rows else -1
        footer_row = next(
            index for index, row in enumerate(occupied_rows) if row.startswith("◆ ")
        )
        assert 0 <= prompt_row < footer_row < rows, "\n".join(occupied_rows)
        assert session.cursor_state == (True, prompt_row + 1, len("❯ /pro") + 1)
        assert sum(row.strip() == "/project" for row in screen_rows) == 1
        assert not any(
            "Start, inspect, or control durable project work" in row
            for row in screen_rows
        )


def test_focus_full_slash_menu_preserves_visible_transcript(
    focus_probe: FocusProbe,
) -> None:
    environment = focus_probe.environment()
    environment["TERM_PROGRAM"] = "iTerm.app"
    environment["TERM"] = "screen.xterm-256color"
    with PtySession(
        argv=focus_probe.command(),
        cwd=focus_probe.openminion_root,
        env=environment,
        rows=53,
        cols=153,
    ) as session:
        focus_probe.wait_ready(session)
        startup_rows = _occupied_rows(session)
        session.send("/")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if any(row.strip() == "/agents" for row in session.screen_lines):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("startup slash menu did not open")
        assert startup_rows[:-2] == _occupied_rows(session)[: len(startup_rows) - 2]
        session.send("\x15")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if _occupied_rows(session)[-2].startswith("❯ Ask anything"):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("startup slash menu did not close")
        assert startup_rows[:-2] == _occupied_rows(session)[:-2]

        focus_probe.run_slash(session, "/help", marker="Use /help")
        session.send("/")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if any(row.strip() == "/agents" for row in session.screen_lines):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("full slash menu did not open")

        assert "❯ /" in _occupied_rows(session)
        session.send("\x1b[B" * 32)
        time.sleep(0.2)
        assert any(row.strip().startswith("/") for row in _occupied_rows(session))
        session.send("\x15")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if _occupied_rows(session)[-2].startswith("❯ Ask anything"):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("full slash menu did not close")
        assert any("Use /help <command>" in row for row in _occupied_rows(session))
        assert "\x1b[?1049h" not in session.transcript


def test_focus_submitted_input_remains_top_down_after_slash_menu(
    focus_probe: FocusProbe,
) -> None:
    # Empty-startup layout controls exclude repository-specific context notices.
    focus_probe = focus_probe.for_workdir(
        focus_probe.openminion_root, include_project_context=False
    )
    with focus_probe.session(rows=53, cols=153) as session:
        focus_probe.wait_ready(session)
        session.send("/")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if any(row.strip() == "/agents" for row in session.screen_lines):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("full slash menu did not open")
        session.send("\x15")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if _occupied_rows(session)[-2].startswith("❯ Ask anything"):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("full slash menu did not close")

        focus_probe._submit_composer_line(session, "hi")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if "❯ hi" in session.screen_lines:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("submitted input did not appear")
        rows = session.screen_lines
        tip_row = next(
            index for index, row in enumerate(rows) if row.startswith("Tip: ")
        )
        assert rows.index("❯ hi") == tip_row + 2

        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            rows = session.screen_lines
            if any("Done in" in row for row in rows):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("first reply did not complete")
        answer_row = next(
            index for index, row in enumerate(rows) if row.startswith("● ")
        )
        assert 0 < answer_row - rows.index("❯ hi") <= 4, "\n".join(rows)

        focus_probe._submit_composer_line(session, "second message")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            rows = session.screen_lines
            if "❯ second message" in rows:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("second submitted input did not appear")
        done_row = next(index for index, row in enumerate(rows) if "Done in" in row)
        assert 0 < rows.index("❯ second message") - done_row <= 4, "\n".join(rows)


def test_focus_pty_controls_durable_project(
    focus_probe: FocusProbe,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openminion.cli.commands.daemon import daemon_stop

    command = (
        "/project start --goal 'verify project controls' "
        f"--verify-command {shlex.quote(f'{focus_probe.python_bin} -c pass')}"
    )
    approval_events: list[dict[str, object]] = []
    try:
        with focus_probe.session() as session:
            focus_probe.wait_ready(session)
            launched = focus_probe.run_slash_turn(
                session,
                command,
                marker=r"Project queued:\s*awrk_[A-Za-z0-9]+",
                requires_approval=True,
                approval_events=approval_events,
            )
            assert [
                (event["action"], event["decision"]) for event in approval_events
            ] == [("project.start", "yes")]
            match = re.search(r"Project queued:\s*(awrk_[A-Za-z0-9]+)", launched)
            assert match is not None
            run_id = match.group(1)
            paused = focus_probe.run_slash_turn(
                session,
                f"/project pause {run_id}",
                marker=r"task_state: paused",
            )
            redirected = focus_probe.run_slash_turn(
                session,
                f"/project redirect {run_id} --direction 'finish the report first'",
                marker=r"direction_queued_for_next_cycle: finish the report first",
            )
            resumed = focus_probe.run_slash_turn(
                session,
                f"/project resume {run_id}",
                marker=r"task_state: active|status: running",
            )
            cancelled = focus_probe.run_slash_turn(
                session,
                f"/project cancel {run_id}",
                marker=r"cancelled",
            )
    finally:
        environment = focus_probe.environment()
        with monkeypatch.context() as context:
            for name, value in environment.items():
                context.setenv(name, value)
            daemon_stop(
                str(focus_probe.config_path),
                home_root=environment["OPENMINION_HOME"],
                data_root=environment["OPENMINION_DATA_ROOT"],
            )

    transcript = "\n".join((launched, paused, redirected, resumed, cancelled))
    assert run_id in transcript
    write_transcript(artifact_root(tmp_path), "local-project-controls", transcript)


def test_focus_pty_custom_help_is_metadata_only(
    focus_probe: FocusProbe,
    tmp_path,
) -> None:
    project = tmp_path / "custom-help-project"
    commands = project / ".openminion" / "commands"
    commands.mkdir(parents=True)
    (project / "secret.txt").write_text("SECRET BODY", encoding="utf-8")
    (commands / "sample.md").write_text(
        "---\n"
        "description: Run the sample workflow\n"
        "usage: /sample <topic>\n"
        "---\n"
        "Read @secret.txt, run !`touch help-side-effect`, then use $ARGUMENTS.",
        encoding="utf-8",
    )
    (commands / "agent.md").write_text(
        "---\ndescription: custom collision\n---\ncustom body",
        encoding="utf-8",
    )
    probe = focus_probe.for_workdir(project, include_project_context=False)

    with probe.session(rows=34, cols=100) as session:
        probe.wait_ready(session)
        custom = probe.run_slash(session, "/sample --help", marker="Source: project")
        global_help = probe.run_slash(
            session, "/help", marker="Run the sample workflow"
        )
        collision = probe.run_slash(
            session, "/help agent", marker="List configured agents"
        )

    custom_output = visible_text(custom)
    assert "/sample <topic>" in custom_output
    assert "SECRET BODY" not in custom_output
    assert not (project / "help-side-effect").exists()
    assert visible_text(global_help).count("/sample") == 1
    assert "custom collision" not in visible_text(global_help)
    assert "custom collision" not in visible_text(collision)
    write_transcript(
        artifact_root(tmp_path),
        "local-custom-slash-help",
        "\n".join((custom, global_help, collision)),
    )


def test_focus_pty_renders_durable_token_report(
    focus_probe: FocusProbe,
    tmp_path,
) -> None:
    with focus_probe.session() as session:
        focus_probe.wait_ready(session)
        transcript = focus_probe.run_slash(
            session,
            "/tokens",
            marker="Token usage",
        )
        assert "No recorded model events in this session yet." in transcript
        history = focus_probe.run_slash(
            session,
            "/tokens recent 3",
            marker="Token history",
        )
        assert "No recorded model events in the newest" in history
        telemetry = focus_probe.run_slash(
            session,
            "/telemetry",
            marker="Telemetry",
        )
        assert "No model runs in this session yet." in telemetry
        context = visible_text(
            focus_probe.run_slash(
                session,
                "/context",
                marker="Context usage:",
            )
        )
        assert "none observed in this terminal yet" in context
        assert "use /tokens for saved session totals" in context
        assert "grid" not in context
        write_transcript(artifact_root(tmp_path), "local-tokens", transcript)
        write_transcript(artifact_root(tmp_path), "local-token-history", history)
        write_transcript(artifact_root(tmp_path), "local-telemetry-empty", telemetry)
        write_transcript(artifact_root(tmp_path), "local-context-empty", context)


def test_focus_pty_inspects_telemetry_after_a_turn(
    focus_probe: FocusProbe,
    tmp_path,
) -> None:
    with focus_probe.session() as session:
        focus_probe.wait_ready(session)
        turn = focus_probe.run_turn(
            session,
            FocusScenario(
                scenario_id="local_telemetry",
                prompt="Reply with exactly: local telemetry check",
                expected_markers=("local telemetry check",),
                timeout=60,
            ),
        )
        events = visible_text(
            focus_probe.run_slash(
                session, "/telemetry events --limit 20", marker="telemetry events:"
            )
        )
        telemetry = visible_text(
            focus_probe.run_slash(session, "/telemetry", marker="latest invocation")
        )
        tokens = visible_text(
            focus_probe.run_slash(session, "/tokens", marker="Token usage")
        )
        history = visible_text(
            focus_probe.run_slash(session, "/tokens recent 3", marker="Token history")
        )

    assert "agent.invocation.completed" in events
    assert "status: completed" in telemetry
    assert "No recorded model events in this session yet." not in tokens
    assert "Model events:" in tokens
    assert "sessions with model events" in history
    write_transcript(
        artifact_root(tmp_path),
        "local-telemetry-post-turn",
        "\n".join((turn, events, telemetry, tokens, history)),
    )


def test_focus_pty_explains_exhausted_turn_limit(
    focus_probe: FocusProbe,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("OPENMINION_BRAIN_MAX_TICKS", "1")

    with focus_probe.session() as session:
        focus_probe.wait_ready(session)
        transcript = focus_probe.run_turn(
            session,
            FocusScenario(
                scenario_id="local_turn_limit",
                prompt="Reply with exactly: turn limit check",
                expected_markers=(
                    "Stopped: turn step limit reached (1/1)",
                    "Continue in a new turn to resume",
                ),
                timeout=60,
            ),
        )

    write_transcript(artifact_root(tmp_path), "local-turn-limit", transcript)


def test_focus_pty_status_reports_last_turn_timing(
    focus_probe: FocusProbe,
    tmp_path,
) -> None:
    with focus_probe.session() as session:
        focus_probe.wait_ready(session)
        turn = focus_probe.run_turn(
            session,
            FocusScenario(
                scenario_id="local_status_timing",
                prompt="Reply with exactly: timing check",
                expected_markers=("timing check",),
                timeout=60,
            ),
        )
        status = visible_text(
            focus_probe.run_slash(session, "/status", marker="Timing:")
        )

    assert "Status:" in status
    assert "Timing:" in status
    assert "Phases:" in status
    write_transcript(
        artifact_root(tmp_path),
        "local-status-timing",
        "\n".join((turn, status)),
    )


def test_focus_pty_runs_non_mutating_performance_commands(
    focus_probe: FocusProbe,
    tmp_path,
) -> None:
    with focus_probe.session() as session:
        focus_probe.wait_ready(session)
        transcripts = [
            focus_probe.run_slash(session, "/graph help", marker="Graph viewer:"),
            focus_probe.run_slash(session, "/browser status", marker="Browser:"),
            focus_probe.run_slash(session, "/telemetry invalid", marker="usage:"),
            focus_probe.run_slash(session, "/trace invalid", marker="usage:"),
            focus_probe.run_slash(session, "/context", marker="Context usage:"),
            focus_probe.run_slash(session, "/status", marker="Status:"),
        ]

    output = visible_text("\n".join(transcripts))
    for marker in (
        "Graph viewer:",
        "Browser:",
        "usage: /telemetry",
        "usage: /trace",
        "Context usage:",
        "Status:",
    ):
        assert marker in output
    write_transcript(
        artifact_root(tmp_path),
        "local-performance-command-journey",
        "\n".join(transcripts),
    )


def test_focus_pty_handles_advertised_slash_aliases(
    focus_probe: FocusProbe,
    tmp_path,
) -> None:
    with focus_probe.session() as session:
        focus_probe.wait_ready(session)
        focus_probe.run_slash(session, "/help", marker="Clear chat history")
        clear_offset = len(session.visible_transcript)
        session.type_line("/cls")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            screen = visible_text(session.screen_text)
            if "Clear chat history" not in screen and "Ask anything" in screen:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("/cls did not clear the visible command list")

        aliases = (
            ("/session", r"\bSession\b"),
            ("/agent", re.escape(focus_probe.agent_id)),
            ("/tool", r"\bweather\b"),
            ("/task", "Tasks"),
        )
        transcripts = [
            focus_probe.run_slash_turn(
                session,
                alias,
                marker=marker,
                timeout=15,
            )
            for alias, marker in aliases
        ]

    clear_transcript = session.visible_transcript[clear_offset:]
    assert "Unknown command:" not in clear_transcript
    assert all("Unknown command:" not in transcript for transcript in transcripts)
    assert "weather" in transcripts[2]
    write_transcript(
        artifact_root(tmp_path),
        "local-slash-aliases",
        "\n".join((clear_transcript, *transcripts)),
    )


def test_focus_pty_submits_after_composer_is_ready(
    focus_probe: FocusProbe,
    tmp_path,
) -> None:
    marker = "Command not found:"
    with focus_probe.session() as session:
        focus_probe.wait_ready(session)
        command = "!tsur-missing-command"
        offset = len(session.transcript)
        session.send(command)
        session.wait_for_after(re.escape(command), offset=offset, timeout=10)
        submit_offset = len(session.transcript)
        session.send("\r")
        transcript = session.wait_for_after(marker, offset=submit_offset, timeout=60)
        write_transcript(artifact_root(tmp_path), "local-submit", transcript)


def test_focus_pty_survives_resize_after_launch(
    focus_probe: FocusProbe,
    tmp_path,
) -> None:
    with focus_probe.session(rows=24, cols=100) as session:
        focus_probe.wait_ready(session)
        session.resize(rows=18, cols=72)
        transcript = focus_probe.run_slash(session, "/help", marker="/exit")
        write_transcript(artifact_root(tmp_path), "local-resize-help", transcript)


def test_focus_pty_keeps_top_down_transcript_with_inline_input_across_resize(
    focus_probe: FocusProbe,
) -> None:
    focus_probe = focus_probe.for_workdir(
        focus_probe.openminion_root, include_project_context=False
    )

    def assert_blank_row_after(
        screen_rows: tuple[str, ...],
        expected_line: str,
    ) -> None:
        row = max(
            index for index, line in enumerate(screen_rows) if line == expected_line
        )
        assert screen_rows[row + 1] == ""

    with focus_probe.session(rows=24, cols=100) as session:
        focus_probe.wait_ready(session)
        _assert_flow_layout(session, rows=24)
        assert_blank_row_after(
            session.screen_lines,
            "Tip: / for commands · @ to mention a file · keep typing while a turn runs",
        )

        focus_probe.run_turn(
            session,
            FocusScenario(
                scenario_id="local_inline_layout",
                prompt="Reply with exactly: footer layout check",
                expected_markers=("footer layout check",),
                timeout=60,
            ),
        )
        _assert_flow_layout(session, rows=24)
        screen_rows = session.screen_lines
        tip_row = screen_rows.index(
            "Tip: / for commands · @ to mention a file · keep typing while a turn runs"
        )
        startup_row = next(
            index for index, line in enumerate(screen_rows) if "OpenMinion CLI" in line
        )
        matching_rows = [
            index
            for index, line in enumerate(screen_rows)
            if "footer layout check" in line
        ]
        assert startup_row < tip_row < matching_rows[0]
        assert matching_rows[0] == tip_row + 2, "\n".join(
            f"{index}: {line!r}" for index, line in enumerate(screen_rows)
        )
        assert len(matching_rows) >= 2
        assert matching_rows[1] == matching_rows[0] + 2
        assert matching_rows[0] < matching_rows[1] < len(_occupied_rows(session)) - 2
        assert_blank_row_after(
            screen_rows,
            "❯ Reply with exactly: footer layout check",
        )

        focus_probe.run_slash(session, "/cost", marker="Cost")
        screen_rows = session.screen_lines
        first_response_row = next(
            index
            for index, line in enumerate(screen_rows)
            if index > matching_rows[0] and "footer layout check" in line
        )
        command_row = screen_rows.index("❯ /cost")
        cost_row = next(
            index
            for index, line in enumerate(screen_rows)
            if index > command_row and line.startswith("Cost")
        )
        assert (
            first_response_row
            < command_row
            < cost_row
            < len(_occupied_rows(session)) - 2
        )
        focus_probe.run_slash(session, "/queue", marker="No queued messages.")
        screen_rows = session.screen_lines
        assert any(line.startswith("Cost") for line in screen_rows)
        assert screen_rows.index("❯ /cost") < screen_rows.index("❯ /queue")

        session.send("typed-check")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if _occupied_rows(session)[-2] == "❯ typed-check":
                break
            time.sleep(0.05)
        else:
            raise AssertionError("typed input did not remain above the footer")
        _assert_flow_layout(session, rows=24)

        session.send("\x7f" * len("typed-check"))
        session.send("/")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if "/agents" in session.screen_text:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("slash completion menu did not open")
        assert "❯ /" in _occupied_rows(session)
        assert _occupied_rows(session)[-1].startswith("◆ ")

        session.send("\x7f")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if "/agents" not in session.screen_text:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("slash completion menu did not close cleanly")
        session.resize(rows=18, cols=72)
        _assert_flow_layout(session, rows=18)

        session.resize(rows=42, cols=120)
        _assert_flow_layout(session, rows=42)
        focus_probe.run_turn(
            session,
            FocusScenario(
                scenario_id="local_inline_layout_after_resize",
                prompt="Reply with exactly: second layout check",
                expected_markers=("second layout check",),
                timeout=60,
            ),
        )
        _assert_flow_layout(session, rows=42)
        screen_rows = session.screen_lines
        second_prompt_row = screen_rows.index(
            "❯ Reply with exactly: second layout check"
        )
        second_response_row = next(
            (
                index
                for index, line in enumerate(screen_rows)
                if index > second_prompt_row and "second layout check" in line
            ),
            None,
        )
        assert second_response_row is not None, "\n".join(screen_rows)
        assert second_response_row == second_prompt_row + 2
        assert second_response_row < len(screen_rows) - 2
        transcript = visible_text(session.visible_transcript)
        startup_offset = transcript.index("OpenMinion CLI")
        first_prompt_offset = transcript.index(
            "❯ Reply with exactly: footer layout check", startup_offset
        )
        first_response_offset = transcript.index(
            "footer layout check",
            first_prompt_offset + len("❯ Reply with exactly: footer layout check"),
        )
        second_prompt_offset = transcript.index(
            "❯ Reply with exactly: second layout check", first_response_offset
        )
        second_response_offset = transcript.index(
            "second layout check",
            second_prompt_offset + len("❯ Reply with exactly: second layout check"),
        )
        assert (
            startup_offset
            < first_prompt_offset
            < first_response_offset
            < second_prompt_offset
            < second_response_offset
        )
        assert_blank_row_after(
            screen_rows,
            "❯ Reply with exactly: second layout check",
        )


@pytest.mark.parametrize(
    "paste_mode",
    [
        "plain-lf",
        "plain-cr",
        "plain-crlf",
        "plain-cr-trailing",
        "plain-cr-fragmented",
        "plain-cr-fragmented-short",
        "bracketed",
    ],
)
def test_focus_pty_multiline_paste_waits_for_enter_and_submits_once(
    focus_probe: FocusProbe,
    paste_mode: str,
) -> None:
    short_draft = paste_mode == "plain-cr-fragmented-short"
    draft = (
        "Hi\n\nThere"
        if short_draft
        else (
            "This is an input-handling fixture; do not use tools.\n\n"
            "Reply with exactly: multiline paste complete"
        )
    )
    draft_marker = "There" if short_draft else "multiline paste complete"
    with focus_probe.session(rows=42, cols=100) as session:
        focus_probe.wait_ready(session)
        if paste_mode == "bracketed":
            session.send_bracketed_paste(draft)
        elif paste_mode == "plain-cr":
            session.send(draft.replace("\n", "\r"))
        elif paste_mode == "plain-crlf":
            session.send(draft.replace("\n", "\r\n"))
        elif paste_mode == "plain-cr-trailing":
            session.send(draft.replace("\n", "\r") + "\r")
        elif paste_mode in {"plain-cr-fragmented", "plain-cr-fragmented-short"}:
            for line in draft.split("\n"):
                session.send(line + "\r")
                time.sleep(0.01)
        else:
            session.send(draft)

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            rows = session.screen_lines
            if any(draft_marker in row for row in rows):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("multiline draft did not render\n" + "\n".join(rows))

        assert not any("Done in" in row for row in rows), "\n".join(rows)
        assert not any("Queued for next turn" in row for row in rows), "\n".join(rows)
        session.send("\r")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            rows = session.screen_lines
            if any("Done in" in row for row in rows):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("pasted prompt did not complete\n" + "\n".join(rows))

        assert sum("Done in" in row for row in rows) == 1, "\n".join(rows)
        assert not any("Queued for next turn" in row for row in rows), "\n".join(rows)
        _assert_inline_composer(*session.screen_snapshot)


@pytest.mark.parametrize("part_count", [18, 55])
def test_focus_pty_long_paste_keeps_transcript_top_down_and_composer_inline(
    focus_probe: FocusProbe,
    part_count: int,
) -> None:
    focus_probe = focus_probe.for_workdir(
        focus_probe.openminion_root, include_project_context=False
    )
    prompt = " ".join(
        ["A long request with several paragraphs follows."]
        + [
            f"Part {index:02d}: check the terminal layout."
            for index in range(1, part_count + 1)
        ]
        + ["Reply with exactly: long layout check"]
    )
    with focus_probe.session(rows=42, cols=100) as session:
        focus_probe.wait_ready(session)
        tip = (
            "Tip: / for commands · @ to mention a file · keep typing while a turn runs"
        )
        session.send_bracketed_paste(prompt)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            rows = session.screen_lines
            if any("long layout check" in row for row in rows):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("long draft did not render\n" + "\n".join(rows))
        if part_count == 18:
            assert tip in rows, "\n".join(rows)
        assert _occupied_rows(session)[-1].startswith("◆ "), "\n".join(rows)
        assert session.cursor_position[0] <= 41

        session.send("\r")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            rows = session.screen_lines
            if (
                any("long layout check" in row for row in rows)
                and any("Done in" in row for row in rows)
                and _occupied_rows(session)[-2].startswith("❯ Ask anything")
            ):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("long prompt did not complete")
        if part_count == 18:
            tip_row = rows.index(tip)
            assert rows[tip_row + 2].startswith("❯ A long request"), "\n".join(rows)
        _assert_inline_composer(*session.screen_snapshot)

        session.send_bracketed_paste(prompt)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if any("long layout check" in row for row in session.screen_lines[-12:]):
                break
            time.sleep(0.05)
        else:
            raise AssertionError("second long draft did not render")
        for height, width in ((36, 72), (42, 100)):
            session.resize(rows=height, cols=width)
            while True:
                rows, cursor = session.screen_snapshot
                footer = next((row for row in reversed(rows) if row), "")
                if footer.startswith("◆ ") or time.monotonic() >= deadline:
                    break
            assert footer.startswith("◆ "), "\n".join(rows)
            assert cursor[0] <= height - 1
        session.send("\x15")


def test_focus_probe_submits_large_single_line_prompt(
    focus_probe: FocusProbe,
) -> None:
    marker = "large single line complete"
    prompt = " ".join(
        [f"Requirement {index}: preserve this instruction." for index in range(80)]
        + [f"Reply with exactly: {marker}"]
    )
    assert "\n" not in prompt
    assert len(prompt) > 3000

    with focus_probe.session(rows=42, cols=100) as session:
        focus_probe.wait_ready(session)
        transcript = focus_probe.run_turn(
            session,
            FocusScenario(
                scenario_id="large-single-line-prompt",
                prompt=prompt,
                expected_markers=(marker,),
                timeout=60,
            ),
        )

    assert marker in visible_text(transcript)


def test_focus_pty_resets_inherited_terminal_viewport(
    focus_probe: FocusProbe,
) -> None:
    command = (
        "/bin/sh",
        "-c",
        'printf "\\033[5;20r\\033[?6h"; exec "$@"',
        "openminion-focus-dirty-terminal",
        *focus_probe.command(),
    )
    with PtySession(
        argv=command,
        cwd=focus_probe.openminion_root,
        env=focus_probe.environment(),
        rows=42,
        cols=120,
    ) as session:
        focus_probe.wait_ready(session)

        _assert_inline_composer(*session.screen_snapshot)
        assert session.cursor_state[0] is True


def test_focus_startup_notice_preserves_single_composer(
    focus_probe: FocusProbe,
) -> None:
    (focus_probe.data_root / "update-check.json").write_text(
        json.dumps({"checked_at": time.time(), "latest_version": "99.0.0"}),
        encoding="utf-8",
    )
    command = tuple(
        part for part in focus_probe.command() if part != "--no-update-check"
    )
    environment = focus_probe.environment()

    with PtySession(
        argv=command,
        cwd=focus_probe.openminion_root,
        env=environment,
        rows=42,
        cols=140,
    ) as session:
        focus_probe.wait_ready(session)
        time.sleep(0.2)
        assert "Update available!" not in session.transcript
        assert "cursor position requests" not in session.transcript
        assert session.transcript.count("Ask anything") == 1

        session.type_line("/status")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            screen = session.screen_text
            if "Update available!" in screen and screen.count("Ask anything") == 1:
                break
            time.sleep(0.05)

        screen = session.screen_text
        assert "Update available!" in screen
        assert "Local source checkout detected" in screen
        assert "pip install" not in screen
        assert screen.count("Ask anything") == 1


def test_focus_cost_output_preserves_single_inline_composer(
    focus_probe: FocusProbe,
) -> None:
    with focus_probe.session(rows=42, cols=140) as session:
        focus_probe.wait_ready(session)
        focus_probe.run_slash(
            session,
            "/cost",
            marker="Next: send a prompt, then run /cost.",
        )
        session.send("\r\r\r")
        time.sleep(0.5)

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            screen = session.screen_text
            if screen.count("Ask anything") == 1:
                break
            time.sleep(0.05)

        rows = session.screen_lines
        assert sum("Ask anything" in row for row in rows) == 1
        _assert_inline_composer(*session.screen_snapshot)


def test_focus_runner_exposes_tracker_suite_names() -> None:
    assert set(suite_names()) >= {
        "adversarial-local",
        "core",
        "tools",
        "approval",
        "codex-first-local",
        "matrix",
        "onboarding",
        "onboarding-live",
        "research",
        "coding",
        "long-running",
        "queued-input",
        "progress-visibility",
        "regression",
        "deep",
    }


def test_focus_probe_can_disable_project_context(
    focus_probe: FocusProbe,
    tmp_path,
) -> None:
    clean_probe = focus_probe.for_workdir(
        tmp_path,
        include_project_context=False,
    )

    assert "--no-context" in clean_probe.command()
    assert "--no-context" not in focus_probe.command()


def test_focus_probe_uses_test_scoped_session(focus_probe: FocusProbe) -> None:
    command = focus_probe.command()

    assert "focus" not in command
    session_flag = command.index("--session")
    assert command[session_flag + 1] == focus_probe.session_id
    assert focus_probe.session_id.startswith("focus-e2e-")
