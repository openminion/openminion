from __future__ import annotations

import io
import json
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError

import pytest

from openminion.modules.tool.errors import ToolRuntimeError
from openminion.tools.github.constants import (
    GITHUB_CHECK_FAILURE_LIMIT,
    GITHUB_CHECK_OUTPUT_MAX_CHARS,
    GITHUB_CHECK_RUNS_MAX_PAGES,
    GITHUB_CHECK_RUNS_PER_PAGE,
)
from openminion.tools.github.rest import GithubRestProvider


class _FakeResponse:
    def __init__(self, payload: str) -> None:
        self._payload = payload

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._payload.encode("utf-8")


def _check_run(
    name: str,
    *,
    status: str = "completed",
    conclusion: str | None = "success",
    output: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "conclusion": conclusion,
        "details_url": f"https://github.com/o/r/actions/runs/{name}",
        "output": output or {},
    }


def test_list_prs_maps_rest_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        captured["url"] = request.full_url
        captured["auth"] = request.headers.get("Authorization")
        captured["timeout"] = timeout
        return _FakeResponse(
            json.dumps(
                [
                    {
                        "number": 7,
                        "title": "Test PR",
                        "user": {"login": "alice"},
                        "head": {"sha": "abc1234", "ref": "feature"},
                        "base": {"ref": "main"},
                        "draft": False,
                        "labels": [{"name": "bug"}],
                        "comments": 1,
                        "review_comments": 2,
                        "html_url": "https://github.com/o/r/pull/7",
                    }
                ]
            )
        )

    monkeypatch.setattr("openminion.tools.github.rest.urlopen", fake_urlopen)

    provider = GithubRestProvider()
    result = provider.list_prs(
        args={"owner": "o", "repo": "r", "state": "open", "limit": 5},
        ctx=None,
    )

    assert result["ok"] is True
    assert (
        captured["url"]
        == "https://api.github.com/repos/o/r/pulls?state=open&per_page=5"
    )
    assert captured["auth"] == "Bearer test-token"
    assert captured["timeout"] == 30.0
    pr = result["data"]["open_prs"][0]
    assert pr["number"] == 7
    assert pr["head_sha"] == "abc1234"
    assert pr["labels"] == ["bug"]
    assert pr["comments_count"] == 3


def test_fetch_diff_truncates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        del request, timeout
        return _FakeResponse("a\nb\nc\n")

    monkeypatch.setattr("openminion.tools.github.rest.urlopen", fake_urlopen)

    provider = GithubRestProvider()
    result = provider.fetch_diff(
        args={"owner": "o", "repo": "r", "number": 1, "max_lines": 2},
        ctx=None,
    )

    assert result["ok"] is True
    assert result["data"]["diff"] == "a\nb"
    assert result["data"]["truncated"] is True
    assert result["data"]["line_count"] == 3


@pytest.mark.parametrize(
    ("combined", "runs", "expected", "overall", "missing"),
    [
        (
            {"state": "pending", "statuses": []},
            [_check_run("lint")],
            ["lint"],
            "success",
            [],
        ),
        (
            {"state": "success", "statuses": []},
            [_check_run("lint", status="in_progress", conclusion=None)],
            ["lint"],
            "pending",
            [],
        ),
        (
            {"state": "success", "statuses": []},
            [_check_run("lint", conclusion="failure")],
            ["lint"],
            "failure",
            [],
        ),
        (
            {"state": "success", "statuses": []},
            [
                _check_run("lint", conclusion="failure"),
                _check_run("test", status="queued", conclusion=None),
            ],
            ["lint", "test"],
            "failure",
            [],
        ),
        (
            {"state": "success", "statuses": []},
            [_check_run("lint")],
            ["lint", "test"],
            "pending",
            ["test"],
        ),
    ],
)
def test_fetch_checks_evaluates_explicit_expected_names(
    monkeypatch: pytest.MonkeyPatch,
    combined: dict[str, Any],
    runs: list[dict[str, Any]],
    expected: list[str],
    overall: str,
    missing: list[str],
) -> None:
    responses = iter([combined, {"total_count": len(runs), "check_runs": runs}])

    def fake_request_json(self: GithubRestProvider, **kwargs: Any) -> Any:
        del self, kwargs
        return next(responses)

    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request_json)

    result = GithubRestProvider().fetch_checks(
        args={
            "owner": "o",
            "repo": "r",
            "head_sha": "abc1234",
            "expected_checks": expected,
        },
        ctx=None,
    )

    assert result["data"]["overall_result"] == overall
    assert result["data"]["missing_expected_checks"] == missing


def test_fetch_checks_preserves_status_only_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter(
        [
            {"state": "failure", "statuses": [{"context": "legacy"}]},
            {"total_count": 1, "check_runs": [_check_run("lint")]},
        ]
    )

    def fake_request_json(self: GithubRestProvider, **kwargs: Any) -> Any:
        del self, kwargs
        return next(responses)

    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request_json)

    data = GithubRestProvider().fetch_checks(
        args={"owner": "o", "repo": "r", "head_sha": "abc1234"},
        ctx=None,
    )["data"]

    assert data["checks_status"] == "failing"
    assert data["state"] == "failure"
    assert data["statuses"] == [{"context": "legacy"}]
    assert data["overall_result"] == "failure"
    assert data["expected_checks"] == []


def test_fetch_checks_does_not_hide_failed_run_without_expected_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter(
        [
            {"state": "success", "statuses": []},
            {
                "total_count": 1,
                "check_runs": [_check_run("lint", conclusion="failure")],
            },
        ]
    )

    def fake_request_json(self: GithubRestProvider, **kwargs: Any) -> Any:
        del self, kwargs
        return next(responses)

    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request_json)

    data = GithubRestProvider().fetch_checks(
        args={"owner": "o", "repo": "r", "head_sha": "abc1234"},
        ctx=None,
    )["data"]

    assert data["overall_result"] == "failure"


def test_fetch_checks_paginates_at_exact_head_sha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[tuple[str, dict[str, str] | None]] = []
    first_page = [_check_run(f"check-{index}") for index in range(100)]

    def fake_request_json(
        self: GithubRestProvider,
        *,
        ctx: Any,
        path: str,
        query: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> Any:
        del self, ctx, kwargs
        requests.append((path, query))
        if path.endswith("/status"):
            return {"state": "success", "statuses": []}
        if query == {"per_page": str(GITHUB_CHECK_RUNS_PER_PAGE), "page": "1"}:
            return {"total_count": 101, "check_runs": first_page}
        return {"total_count": 101, "check_runs": [_check_run("final-check")]}

    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request_json)

    data = GithubRestProvider().fetch_checks(
        args={
            "owner": "o",
            "repo": "r",
            "head_sha": "abcdef1234567",
            "expected_checks": ["final-check"],
        },
        ctx=None,
    )["data"]

    assert data["overall_result"] == "success"
    assert len(data["check_runs"]) == 101
    assert data["check_runs_truncated"] is False
    assert requests == [
        ("/repos/o/r/commits/abcdef1234567/status", None),
        (
            "/repos/o/r/commits/abcdef1234567/check-runs",
            {"per_page": "100", "page": "1"},
        ),
        (
            "/repos/o/r/commits/abcdef1234567/check-runs",
            {"per_page": "100", "page": "2"},
        ),
    ]


def test_fetch_checks_stops_at_pagination_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    check_run_requests = 0

    def fake_request_json(
        self: GithubRestProvider,
        *,
        path: str,
        **kwargs: Any,
    ) -> Any:
        nonlocal check_run_requests
        del self, kwargs
        if path.endswith("/status"):
            return {"state": "success", "statuses": []}
        check_run_requests += 1
        return {
            "total_count": 1_000,
            "check_runs": [
                _check_run(f"page-{check_run_requests}-{index}")
                for index in range(GITHUB_CHECK_RUNS_PER_PAGE)
            ],
        }

    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request_json)

    data = GithubRestProvider().fetch_checks(
        args={"owner": "o", "repo": "r", "head_sha": "abc1234"},
        ctx=None,
    )["data"]

    assert check_run_requests == GITHUB_CHECK_RUNS_MAX_PAGES
    assert len(data["check_runs"]) == (
        GITHUB_CHECK_RUNS_MAX_PAGES * GITHUB_CHECK_RUNS_PER_PAGE
    )
    assert data["check_runs_truncated"] is True


def test_fetch_checks_bounds_failure_facts_and_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oversized = "x" * (GITHUB_CHECK_OUTPUT_MAX_CHARS + 25)
    runs = [
        _check_run(
            f"failed-{index}",
            conclusion="failure",
            output={"title": oversized, "summary": oversized, "text": oversized},
        )
        for index in range(GITHUB_CHECK_FAILURE_LIMIT + 1)
    ]
    responses = iter(
        [
            {"state": "success", "statuses": []},
            {"total_count": len(runs), "check_runs": runs},
        ]
    )

    def fake_request_json(self: GithubRestProvider, **kwargs: Any) -> Any:
        del self, kwargs
        return next(responses)

    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request_json)

    data = GithubRestProvider().fetch_checks(
        args={
            "owner": "o",
            "repo": "r",
            "head_sha": "abc1234",
            "expected_checks": ["failed-0"],
        },
        ctx=None,
    )["data"]

    assert data["overall_result"] == "failure"
    assert len(data["failure_facts"]) == GITHUB_CHECK_FAILURE_LIMIT
    assert data["failure_facts_truncated"] is True
    first = data["failure_facts"][0]
    assert first["name"] == "failed-0"
    assert first["conclusion"] == "failure"
    assert first["expected"] is True
    assert len(first["output_title"]) == GITHUB_CHECK_OUTPUT_MAX_CHARS
    assert len(first["output_summary"]) == GITHUB_CHECK_OUTPUT_MAX_CHARS
    assert len(first["output_text"]) == GITHUB_CHECK_OUTPUT_MAX_CHARS


def test_fetch_checks_rejects_malformed_check_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter(
        [
            {"state": "success", "statuses": []},
            {"total_count": 1, "check_runs": "not-a-list"},
        ]
    )

    def fake_request_json(self: GithubRestProvider, **kwargs: Any) -> Any:
        del self, kwargs
        return next(responses)

    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request_json)

    with pytest.raises(ToolRuntimeError) as exc:
        GithubRestProvider().fetch_checks(
            args={"owner": "o", "repo": "r", "head_sha": "abc1234"},
            ctx=None,
        )

    assert exc.value.code == "INVALID_RESPONSE"
    assert exc.value.details["reason_code"] == "github_response_shape_invalid"


@pytest.mark.parametrize("status", [401, 502])
def test_project_http_error_omits_response_body(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        raise HTTPError(
            request.full_url, status, "Error", None, io.BytesIO(b"private-body")
        )

    monkeypatch.setattr("openminion.tools.github.rest.urlopen", fake_urlopen)
    with pytest.raises(ToolRuntimeError) as exc:
        GithubRestProvider().read_update_pr(
            args={"owner": "openminion", "repo": "test-repo-for-agent", "number": 17},
            ctx=SimpleNamespace(project_task_id="task-1"),
        )
    assert exc.value.details["status_code"] == status
    assert "private-body" not in str(exc.value.details)


def test_auth_invalid_maps_401(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        del timeout
        raise HTTPError(
            url=request.full_url,
            code=401,
            msg="Unauthorized",
            hdrs=None,
            fp=io.BytesIO(b'{"message":"Bad credentials"}'),
        )

    monkeypatch.setattr("openminion.tools.github.rest.urlopen", fake_urlopen)

    provider = GithubRestProvider()
    with pytest.raises(ToolRuntimeError) as exc:
        provider.list_prs(args={"owner": "o", "repo": "r"}, ctx=None)

    assert exc.value.code == "AUTH_INVALID"
    assert exc.value.details.get("reason_code") == "github_pat_invalid"
    assert exc.value.details.get("status_code") == 401


def test_commit_files_policy_denied_skips_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    call_count = 0

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        nonlocal call_count
        del request, timeout
        call_count += 1
        return _FakeResponse("{}")

    monkeypatch.setattr("openminion.tools.github.rest.urlopen", fake_urlopen)

    provider = GithubRestProvider()
    with pytest.raises(ToolRuntimeError) as exc:
        provider.commit_files(
            args={
                "owner": "openminion",
                "repo": "test-repo-for-agent",
                "branch": "main",
                "base_branch": "main",
                "message": "smoke",
                "files": [{"path": ".openminion-smoke/test.md", "content": "x"}],
            },
            ctx=None,
        )

    assert exc.value.code == "POLICY_DENIED"
    assert exc.value.details.get("reason_code") == "POLICY_DENIED_DEFAULT_BRANCH"
    assert call_count == 0


def test_open_pr_policy_denied_skips_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    call_count = 0

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        nonlocal call_count
        del request, timeout
        call_count += 1
        return _FakeResponse("{}")

    monkeypatch.setattr("openminion.tools.github.rest.urlopen", fake_urlopen)

    provider = GithubRestProvider()
    with pytest.raises(ToolRuntimeError) as exc:
        provider.open_pr(
            args={
                "owner": "evil",
                "repo": "other-repo",
                "head": "openminion-smoke/x",
                "base": "main",
                "title": "smoke",
                "body": "body",
            },
            ctx=None,
        )

    assert exc.value.details.get("reason_code") == "POLICY_DENIED_REPO"
    assert call_count == 0


def test_post_pr_review_non_comment_denied_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    call_count = 0

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        nonlocal call_count
        del request, timeout
        call_count += 1
        return _FakeResponse("{}")

    monkeypatch.setattr("openminion.tools.github.rest.urlopen", fake_urlopen)

    provider = GithubRestProvider()
    with pytest.raises(ToolRuntimeError) as exc:
        provider.post_pr_review(
            args={
                "owner": "openminion",
                "repo": "test-repo-for-agent",
                "number": 1,
                "event": "APPROVE",
                "body": "nice",
            },
            ctx=None,
        )

    assert exc.value.details.get("reason_code") == "POLICY_DENIED_MERGE"
    assert call_count == 0


def test_commit_files_maps_git_data_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    requests: list[tuple[str, str, dict[str, Any] | None]] = []
    responses = iter(
        [
            {"ref": "refs/heads/main", "object": {"sha": "base-sha"}},
            None,
            {"tree": {"sha": "base-tree"}},
            {"sha": "new-tree"},
            {"sha": "new-commit"},
            {
                "ref": "refs/heads/openminion-smoke/test",
                "object": {"sha": "new-commit"},
            },
            {
                "ref": "refs/heads/openminion-smoke/test",
                "object": {"sha": "new-commit"},
            },
        ]
    )

    def fake_request_json(
        self: GithubRestProvider,
        *,
        ctx: Any,
        path: str,
        query: dict[str, str] | None = None,
        method: str = "GET",
        body: dict[str, Any] | None = None,
    ) -> Any:
        del ctx, query
        requests.append((method, path, body))
        return next(responses)

    def fake_request_json_or_none_on_404(
        self: GithubRestProvider,
        *,
        ctx: Any,
        path: str,
        query: dict[str, str] | None = None,
        method: str = "GET",
        body: dict[str, Any] | None = None,
    ) -> Any:
        del ctx, query, method, body
        requests.append(("GET", path, None))
        return None

    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request_json)
    monkeypatch.setattr(
        GithubRestProvider,
        "_request_json_or_none_on_404",
        fake_request_json_or_none_on_404,
    )

    provider = GithubRestProvider()
    result = provider.commit_files(
        args={
            "owner": "openminion",
            "repo": "test-repo-for-agent",
            "branch": "openminion-smoke/test",
            "base_branch": "main",
            "message": "smoke commit",
            "files": [{"path": ".openminion-smoke/test.md", "content": "hello\n"}],
        },
        ctx=None,
    )

    assert result["ok"] is True
    assert result["data"]["commit_sha"] == "new-commit"
    assert requests[0] == (
        "GET",
        "/repos/openminion/test-repo-for-agent/git/ref/heads/main",
        None,
    )
    assert requests[1] == (
        "GET",
        "/repos/openminion/test-repo-for-agent/git/ref/heads/openminion-smoke/test",
        None,
    )
    assert requests[2][0] == "POST"
    assert requests[2][1] == "/repos/openminion/test-repo-for-agent/git/refs"
    assert requests[2][2] == {
        "ref": "refs/heads/openminion-smoke/test",
        "sha": "base-sha",
    }
    assert requests[4][0] == "POST"
    assert requests[4][1] == "/repos/openminion/test-repo-for-agent/git/trees"
    assert requests[5][1] == "/repos/openminion/test-repo-for-agent/git/commits"
    assert requests[6] == (
        "PATCH",
        "/repos/openminion/test-repo-for-agent/git/refs/heads/openminion-smoke/test",
        {"sha": "new-commit", "force": False},
    )


@pytest.mark.parametrize("head_sha", [None, "abc1234"])
def test_open_pr_request_shape(
    monkeypatch: pytest.MonkeyPatch, head_sha: str | None
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    captured: list[tuple[str, str, dict[str, Any] | None]] = []

    def fake_request_json(
        self: GithubRestProvider,
        *,
        ctx: Any,
        path: str,
        query: dict[str, str] | None = None,
        method: str = "GET",
        body: dict[str, Any] | None = None,
    ) -> Any:
        del self, ctx, query
        captured.append((method, path, body))
        return {
            "number": 12,
            "html_url": "https://github.com/o/r/pull/12",
            "state": "open",
            "head": {"ref": "openminion-smoke/test", "sha": "abc1234"},
            "base": {"ref": "main"},
        }

    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request_json)

    provider = GithubRestProvider()
    result = provider.open_pr(
        args={
            "owner": "openminion",
            "repo": "test-repo-for-agent",
            "head": "openminion-smoke/test",
            "base": "main",
            "title": "Smoke PR",
            "body": "Created by smoke test.",
        },
        ctx=SimpleNamespace(github_open_pr_head_sha=head_sha) if head_sha else None,
    )

    assert result["data"].get("head_sha") == head_sha
    assert result["data"]["number"] == 12
    assert result["data"]["owner"] == "openminion"
    assert result["data"]["repo"] == "test-repo-for-agent"
    assert captured == [
        (
            "POST",
            "/repos/openminion/test-repo-for-agent/pulls",
            {
                "title": "Smoke PR",
                "body": "Created by smoke test.",
                "head": "openminion-smoke/test",
                "base": "main",
            },
        )
    ]


def test_open_draft_requires_observed_branch_and_revision(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    args = dict(
        owner="openminion",
        repo="test-repo-for-agent",
        head="openminion-smoke/test",
        base="main",
        title="Review",
        body="Evidence",
        draft=True,
    )
    row = dict(
        number=12,
        state="open",
        title="Review",
        body="Evidence",
        draft=True,
        head={"ref": args["head"], "sha": "abc1234"},
        base={"ref": "main"},
    )

    def request(self, *, body, **kwargs):
        assert body["draft"] is True
        return row

    monkeypatch.setattr(GithubRestProvider, "_request_json", request)
    provider = GithubRestProvider()
    ctx = SimpleNamespace(github_open_pr_head_sha="abc1234")
    result = provider.open_pr(args=args, ctx=ctx)
    assert result["data"]["draft"] is True
    assert result["data"]["body"] == args["body"]
    row["head"]["sha"] = "def5678"
    with pytest.raises(ToolRuntimeError, match="Unexpected draft"):
        provider.open_pr(args=args, ctx=ctx)


def test_update_pr_reads_open_pr_and_patches_only_requested_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[tuple[str, str, dict[str, Any] | None]] = []

    def fake_optional(self: GithubRestProvider, **kwargs: Any) -> Any:
        del self
        requests.append(("GET", kwargs["path"], None))
        return {
            "number": 17,
            "title": "Old title",
            "body": "Keep body",
            "state": "open",
            "head": {"sha": "abc1234"},
        }

    def fake_request(self: GithubRestProvider, **kwargs: Any) -> Any:
        del self
        requests.append((kwargs["method"], kwargs["path"], kwargs["body"]))
        return {
            "number": 17,
            "title": "New title",
            "body": "Keep body",
            "state": "open",
            "head": {"sha": "abc1234"},
        }

    monkeypatch.setattr(
        GithubRestProvider, "_request_json_or_none_on_404", fake_optional
    )
    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request)

    result = GithubRestProvider().update_pr(
        args={
            "owner": "openminion",
            "repo": "test-repo-for-agent",
            "number": 17,
            "title": "New title",
            "body": None,
        },
        ctx=None,
    )

    assert result["data"]["title"] == "New title"
    assert requests == [
        ("GET", "/repos/openminion/test-repo-for-agent/pulls/17", None),
        (
            "PATCH",
            "/repos/openminion/test-repo-for-agent/pulls/17",
            {"title": "New title"},
        ),
    ]


@pytest.mark.parametrize(
    ("row", "code", "reason"),
    [
        (None, "NOT_FOUND", "github_update_pr_not_found"),
        (
            {"number": 17, "state": "closed", "head": {"sha": "abc1234"}},
            "INVALID_REQUEST",
            "github_update_pr_not_open",
        ),
    ],
)
def test_update_pr_rejects_missing_or_closed_pr_before_patch(
    monkeypatch: pytest.MonkeyPatch,
    row: dict[str, Any] | None,
    code: str,
    reason: str,
) -> None:
    patch_calls = 0

    def fake_optional(self: GithubRestProvider, **kwargs: Any) -> Any:
        del self, kwargs
        return row

    def fail_patch(self: GithubRestProvider, **kwargs: Any) -> Any:
        nonlocal patch_calls
        del self, kwargs
        patch_calls += 1

    monkeypatch.setattr(
        GithubRestProvider, "_request_json_or_none_on_404", fake_optional
    )
    monkeypatch.setattr(GithubRestProvider, "_request_json", fail_patch)

    with pytest.raises(ToolRuntimeError) as exc:
        GithubRestProvider().update_pr(
            args={
                "owner": "openminion",
                "repo": "test-repo-for-agent",
                "number": 17,
                "title": "New title",
            },
            ctx=None,
        )

    assert exc.value.code == code
    assert exc.value.details["reason_code"] == reason
    assert patch_calls == 0


def _merge_context(*, allow_merge: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        agent_profile=SimpleNamespace(
            provider_config_overrides={
                "github": {
                    "allow_merge": allow_merge,
                    "allowed_repositories": [
                        "openminion/test-repo-for-agent",
                    ],
                }
            }
        )
    )


def _merge_args(**updates: Any) -> dict[str, Any]:
    return {
        "owner": "openminion",
        "repo": "test-repo-for-agent",
        "number": 17,
        "expected_head_sha": "abc1234",
        "merge_method": "squash",
        "expected_checks": ["lint", "tests"],
        **updates,
    }


@pytest.mark.parametrize(
    ("number", "head_sha"),
    [("17", "abc1234"), (17.5, "abc1234"), (True, "abc1234"), (17, True)],
)
@pytest.mark.parametrize(
    "read_pr", [GithubRestProvider.read_update_pr, GithubRestProvider.read_merge_pr]
)
def test_update_and_merge_pr_reject_invalid_readback_identity(
    monkeypatch: pytest.MonkeyPatch, read_pr: Any, number: Any, head_sha: Any
) -> None:
    provider = GithubRestProvider()
    args = {"owner": "openminion", "repo": "test-repo-for-agent", "number": 17}
    row = {"number": number, "state": "open", "head": {"sha": head_sha}}
    monkeypatch.setattr(provider, "_request_json_or_none_on_404", lambda **kw: row)

    with pytest.raises(ToolRuntimeError) as exc:
        read_pr(provider, args=args, ctx=_merge_context())
    assert exc.value.code == "INVALID_RESPONSE"


def test_merge_pr_rejects_boolean_readback_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = GithubRestProvider()
    row = {
        "number": 17,
        "state": "closed",
        "head": {"sha": "abc1234"},
        "merged": True,
        "merge_commit_sha": True,
    }
    monkeypatch.setattr(provider, "_request_json_or_none_on_404", lambda **kw: row)

    with pytest.raises(ToolRuntimeError) as exc:
        provider.read_merge_pr(args=_merge_args(), ctx=_merge_context())
    assert exc.value.code == "INVALID_RESPONSE"
    assert exc.value.details["reason_code"] == "github_merge_pr_result_incomplete"


def test_merge_pr_reads_exact_head_and_checks_before_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[tuple[str, str, dict[str, Any] | None]] = []

    def fake_optional(self: GithubRestProvider, **kwargs: Any) -> Any:
        del self
        requests.append(("GET", kwargs["path"], None))
        return {
            "number": 17,
            "state": "open",
            "head": {"sha": "abc1234"},
            "merged": False,
        }

    def fake_checks(self: GithubRestProvider, **kwargs: Any) -> dict[str, Any]:
        del self
        assert kwargs["args"] == {
            "owner": "openminion",
            "repo": "test-repo-for-agent",
            "head_sha": "abc1234",
            "expected_checks": ["lint", "tests"],
        }
        return {
            "ok": True,
            "data": {
                "head_sha": "abc1234",
                "expected_checks": ["lint", "tests"],
                "missing_expected_checks": [],
                "overall_result": "success",
            },
        }

    def fake_request(self: GithubRestProvider, **kwargs: Any) -> Any:
        del self
        requests.append((kwargs["method"], kwargs["path"], kwargs["body"]))
        return {"merged": True, "sha": "merge123", "message": "Merged"}

    monkeypatch.setattr(
        GithubRestProvider, "_request_json_or_none_on_404", fake_optional
    )
    monkeypatch.setattr(GithubRestProvider, "fetch_checks", fake_checks)
    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request)

    result = GithubRestProvider().merge_pr(
        args=_merge_args(),
        ctx=_merge_context(),
    )

    assert result["data"] == {
        "owner": "openminion",
        "repo": "test-repo-for-agent",
        "number": 17,
        "merged": True,
        "message": "Merged",
        "head_sha": "abc1234",
        "merge_method": "squash",
        "merge_commit_sha": "merge123",
    }
    assert requests == [
        ("GET", "/repos/openminion/test-repo-for-agent/pulls/17", None),
        (
            "PUT",
            "/repos/openminion/test-repo-for-agent/pulls/17/merge",
            {"sha": "abc1234", "merge_method": "squash"},
        ),
    ]


@pytest.mark.parametrize(
    ("args", "ctx", "reason"),
    [
        (_merge_args(), None, "POLICY_DENIED_MERGE"),
        (
            _merge_args(owner="other"),
            _merge_context(),
            "POLICY_DENIED_REPO",
        ),
    ],
)
def test_merge_pr_policy_denial_skips_network(
    monkeypatch: pytest.MonkeyPatch,
    args: dict[str, Any],
    ctx: Any,
    reason: str,
) -> None:
    calls = 0

    def fail_request(self: GithubRestProvider, **kwargs: Any) -> Any:
        nonlocal calls
        del self, kwargs
        calls += 1

    monkeypatch.setattr(
        GithubRestProvider, "_request_json_or_none_on_404", fail_request
    )
    with pytest.raises(ToolRuntimeError) as exc:
        GithubRestProvider().merge_pr(args=args, ctx=ctx)
    assert exc.value.code == "POLICY_DENIED"
    assert exc.value.details["reason_code"] == reason
    assert calls == 0


def test_merge_pr_reconciled_result_does_not_bypass_policy() -> None:
    ctx = SimpleNamespace(
        github_merge_pr_reconciled_result={"ok": True},
        agent_profile=SimpleNamespace(provider_config_overrides={}),
    )

    with pytest.raises(ToolRuntimeError) as exc:
        GithubRestProvider().merge_pr(args=_merge_args(), ctx=ctx)

    assert exc.value.code == "POLICY_DENIED"
    assert exc.value.details["reason_code"] == "POLICY_DENIED_MERGE"


@pytest.mark.parametrize(
    ("response", "code", "reason"),
    [
        (
            {"merged": False, "message": "Head changed"},
            "UPSTREAM_ERROR",
            "github_merge_pr_conflict",
        ),
        (
            {"merged": True, "sha": True},
            "INVALID_RESPONSE",
            "github_merge_pr_result_incomplete",
        ),
        ({"merged": True}, "INVALID_RESPONSE", "github_response_shape_invalid"),
        ({}, "INVALID_RESPONSE", "github_response_shape_invalid"),
        ({"merged": "false"}, "INVALID_RESPONSE", "github_response_shape_invalid"),
    ],
)
def test_merge_pr_rejects_conflict_or_invalid_commit(
    monkeypatch: pytest.MonkeyPatch,
    response: dict[str, Any],
    code: str,
    reason: str,
) -> None:
    monkeypatch.setattr(
        GithubRestProvider,
        "read_merge_pr",
        lambda self, **kwargs: {
            "ok": True,
            "data": {
                "owner": "openminion",
                "repo": "test-repo-for-agent",
                "number": 17,
                "state": "open",
                "merged": False,
                "head_sha": "abc1234",
            },
        },
    )
    monkeypatch.setattr(
        GithubRestProvider,
        "fetch_checks",
        lambda self, **kwargs: {
            "ok": True,
            "data": {
                "head_sha": "abc1234",
                "expected_checks": ["lint", "tests"],
                "missing_expected_checks": [],
                "overall_result": "success",
            },
        },
    )
    monkeypatch.setattr(
        GithubRestProvider,
        "_request_json",
        lambda self, **kwargs: response,
    )

    with pytest.raises(ToolRuntimeError) as exc:
        GithubRestProvider().merge_pr(args=_merge_args(), ctx=_merge_context())

    assert exc.value.code == code
    assert exc.value.details["reason_code"] == reason


@pytest.mark.parametrize(
    ("numbers", "stale_count", "expected"),
    [
        pytest.param([12], 0, 12, id="exact"),
        pytest.param([12], 1, 12, id="one-exact"),
        pytest.param([], 1, None, id="stale"),
        pytest.param([], 0, None, id="absent"),
        pytest.param([17, 18], 0, None, id="multiple"),
        pytest.param([18, 17], 0, None, id="reversed"),
        pytest.param([17], 99, None, id="full-page"),
        pytest.param([True], 0, None, id="boolean"),
        pytest.param([0], 0, None, id="zero"),
        pytest.param([-1], 0, None, id="negative"),
        pytest.param(["17"], 0, None, id="numeric-text"),
        pytest.param(["bad"], 0, None, id="text"),
    ],
)
def test_find_open_pr_matches_exact_head_sha(
    monkeypatch: pytest.MonkeyPatch,
    numbers: list[Any],
    stale_count: int,
    expected: int | None,
) -> None:
    captured: dict[str, Any] = {}

    def row(number: Any, sha: str) -> dict[str, Any]:
        return {
            "number": number,
            "html_url": (
                f"https://github.com/openminion/test-repo-for-agent/pull/{number}"
            ),
            "state": "open",
            "head": {"ref": "openminion-smoke/test", "sha": sha},
            "base": {"ref": "main"},
        }

    def fake_request_json(
        self: GithubRestProvider,
        *,
        ctx: Any,
        path: str,
        query: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> Any:
        del self, ctx, kwargs
        captured.update(path=path, query=query)
        return [row(number, "abc1234") for number in numbers] + [
            row(100 + i, "def5678") for i in range(stale_count)
        ]

    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request_json)

    result = GithubRestProvider().find_open_pr(
        args={
            "owner": "openminion",
            "repo": "test-repo-for-agent",
            "head": "openminion-smoke/test",
            "base": "main",
        },
        ctx=None,
        head_sha="abc1234",
    )

    if expected is None:
        assert result is None
    else:
        assert result is not None
        assert result["data"]["number"] == expected
        assert result["data"]["owner"] == "openminion"
        assert result["data"]["repo"] == "test-repo-for-agent"
        assert result["data"]["head_sha"] == "abc1234"
    assert captured == {
        "path": "/repos/openminion/test-repo-for-agent/pulls",
        "query": {
            "state": "all",
            "head": "openminion:openminion-smoke/test",
            "base": "main",
            "per_page": "100",
        },
    }


def test_find_open_pr_rejects_incomplete_second_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = {
        "owner": "openminion",
        "repo": "test-repo-for-agent",
        "head": "openminion-smoke/test",
        "base": "main",
    }
    head = {"ref": args["head"]}
    base = {"ref": args["base"]}
    rows = [
        {"number": 17, "head": {**head, "sha": "abc1234"}, "base": base},
        {"number": 18, "head": head, "base": base},
    ]
    monkeypatch.setattr(GithubRestProvider, "_request_json", lambda self, **kw: rows)
    with pytest.raises(ToolRuntimeError) as exc:
        GithubRestProvider().find_open_pr(args=args, ctx=None, head_sha="abc1234")
    assert exc.value.code == "INVALID_RESPONSE"


def test_post_comment_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    captured: list[tuple[str, str, dict[str, Any] | None]] = []
    responses = iter(
        [
            {"head": {"ref": "openminion-smoke/pr-1"}},
            {
                "id": 77,
                "html_url": "https://github.com/o/r/issues/1#issuecomment-77",
                "body": "hello",
            },
        ]
    )

    def fake_request_json(
        self: GithubRestProvider,
        *,
        ctx: Any,
        path: str,
        query: dict[str, str] | None = None,
        method: str = "GET",
        body: dict[str, Any] | None = None,
    ) -> Any:
        del self, ctx, query
        captured.append((method, path, body))
        return next(responses)

    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request_json)

    provider = GithubRestProvider()
    result = provider.post_pr_comment(
        args={
            "owner": "openminion",
            "repo": "test-repo-for-agent",
            "number": 1,
            "body": "hello",
        },
        ctx=None,
    )

    assert result["data"]["id"] == 77
    assert captured == [
        ("GET", "/repos/openminion/test-repo-for-agent/pulls/1", None),
        (
            "POST",
            "/repos/openminion/test-repo-for-agent/issues/1/comments",
            {"body": "hello"},
        ),
    ]


def test_post_review_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    captured: list[tuple[str, str, dict[str, Any] | None]] = []
    responses = iter(
        [
            {"head": {"ref": "openminion-smoke/pr-1"}},
            {
                "id": 88,
                "html_url": "https://github.com/o/r/pull/1#pullrequestreview-88",
                "body": "hello",
                "state": "COMMENTED",
            },
        ]
    )

    def fake_request_json(
        self: GithubRestProvider,
        *,
        ctx: Any,
        path: str,
        query: dict[str, str] | None = None,
        method: str = "GET",
        body: dict[str, Any] | None = None,
    ) -> Any:
        del self, ctx, query
        captured.append((method, path, body))
        return next(responses)

    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request_json)

    provider = GithubRestProvider()
    result = provider.post_pr_review(
        args={
            "owner": "openminion",
            "repo": "test-repo-for-agent",
            "number": 1,
            "event": "COMMENT",
            "body": "hello",
        },
        ctx=None,
    )

    assert result["data"]["id"] == 88
    assert captured == [
        ("GET", "/repos/openminion/test-repo-for-agent/pulls/1", None),
        (
            "POST",
            "/repos/openminion/test-repo-for-agent/pulls/1/reviews",
            {"event": "COMMENT", "body": "hello"},
        ),
    ]


def test_open_pr_denies_disallowed_base_branch_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    call_count = 0

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        nonlocal call_count
        del request, timeout
        call_count += 1
        return _FakeResponse("{}")

    monkeypatch.setattr("openminion.tools.github.rest.urlopen", fake_urlopen)

    provider = GithubRestProvider()
    with pytest.raises(ToolRuntimeError) as exc:
        provider.open_pr(
            args={
                "owner": "openminion",
                "repo": "test-repo-for-agent",
                "head": "openminion-smoke/x",
                "base": "release/v1",
                "title": "smoke",
                "body": "body",
            },
            ctx=None,
        )

    assert exc.value.code == "POLICY_DENIED"
    assert exc.value.details.get("reason_code") == "POLICY_DENIED_BASE_BRANCH"
    assert exc.value.details.get("base_branch") == "release/v1"
    assert call_count == 0


def test_post_pr_review_denies_disallowed_pr_head_after_read_no_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    captured: list[tuple[str, str, dict[str, Any] | None]] = []
    responses = iter([{"head": {"ref": "feature/not-smoke"}}])

    def fake_request_json(
        self: GithubRestProvider,
        *,
        ctx: Any,
        path: str,
        query: dict[str, str] | None = None,
        method: str = "GET",
        body: dict[str, Any] | None = None,
    ) -> Any:
        del self, ctx, query
        captured.append((method, path, body))
        return next(responses)

    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request_json)

    provider = GithubRestProvider()
    with pytest.raises(ToolRuntimeError) as exc:
        provider.post_pr_review(
            args={
                "owner": "openminion",
                "repo": "test-repo-for-agent",
                "number": 42,
                "event": "COMMENT",
                "body": "hi",
            },
            ctx=None,
        )

    assert exc.value.code == "POLICY_DENIED"
    assert exc.value.details.get("reason_code") == "POLICY_DENIED_PR_HEAD"
    assert exc.value.details.get("head_ref") == "feature/not-smoke"
    # Exactly one GET (the head-ref lookup), no POST mutation.
    assert captured == [
        ("GET", "/repos/openminion/test-repo-for-agent/pulls/42", None),
    ]


def test_post_pr_comment_denies_disallowed_pr_head_after_read_no_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    captured: list[tuple[str, str, dict[str, Any] | None]] = []
    responses = iter([{"head": {"ref": "feature/not-smoke"}}])

    def fake_request_json(
        self: GithubRestProvider,
        *,
        ctx: Any,
        path: str,
        query: dict[str, str] | None = None,
        method: str = "GET",
        body: dict[str, Any] | None = None,
    ) -> Any:
        del self, ctx, query
        captured.append((method, path, body))
        return next(responses)

    monkeypatch.setattr(GithubRestProvider, "_request_json", fake_request_json)

    provider = GithubRestProvider()
    with pytest.raises(ToolRuntimeError) as exc:
        provider.post_pr_comment(
            args={
                "owner": "openminion",
                "repo": "test-repo-for-agent",
                "number": 42,
                "body": "hi",
            },
            ctx=None,
        )

    assert exc.value.code == "POLICY_DENIED"
    assert exc.value.details.get("reason_code") == "POLICY_DENIED_PR_HEAD"
    assert exc.value.details.get("head_ref") == "feature/not-smoke"
    assert captured == [
        ("GET", "/repos/openminion/test-repo-for-agent/pulls/42", None),
    ]
