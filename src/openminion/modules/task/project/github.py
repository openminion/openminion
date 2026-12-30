from __future__ import annotations

import json
import re
from collections.abc import Mapping
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from openminion.tools.github.constants import (
    DEFAULT_GITHUB_PROVIDER_ID,
    GITHUB_MERGE_METHODS,
)
from openminion.tools.github.interfaces import (
    TOOL_GITHUB_CREATE_RELEASE,
    TOOL_GITHUB_DISPATCH_WORKFLOW,
    TOOL_GITHUB_MERGE_PR,
    TOOL_GITHUB_OPEN_PR,
    TOOL_GITHUB_UPDATE_PR,
)
from openminion.tools.github.pull_requests import valid_pr_number
from openminion.tools.github.releases import valid_release_id
from openminion.tools.github.workflows import valid_workflow_run_ids

if TYPE_CHECKING:
    from .effects import ProjectEffectRecord


def github_effect_id(tool_name: str, key: str) -> str:
    if tool_name not in (TOOL_GITHUB_OPEN_PR, TOOL_GITHUB_UPDATE_PR):
        key = sha256(key.encode()).hexdigest()
    return f"effect:{tool_name}:{key}"


def open_pr_display_id(effect_id: str, scope: str | None = None) -> str:
    prefix = f"effect:{TOOL_GITHUB_OPEN_PR}:"
    key = effect_id.removeprefix(prefix)
    if key == effect_id or key == scope:
        return effect_id
    return f"{prefix}sha256:{sha256(key.encode()).hexdigest()}"


def github_open_pr_action_scope(
    *,
    owner: str,
    repo: str,
    head: str,
    base: str,
    head_sha: str,
    draft: bool = False,
    title: str = "",
    body: str = "",
) -> str:
    scope = f"repository={owner}/{repo};head={head};base={base};head_sha={head_sha}"
    if not draft:
        return scope
    digest = sha256(json.dumps([title, body]).encode()).hexdigest()
    return f"{scope};draft_sha256={digest}"


def open_pr_receipt_scope(receipt: Mapping[str, Any]) -> str:
    return github_open_pr_action_scope(
        owner=receipt["owner"],
        repo=receipt["repo"],
        head=receipt["head"],
        base=receipt["base"],
        head_sha=receipt["head_sha"],
        draft=receipt.get("draft", False),
        title=receipt.get("title", ""),
        body=receipt.get("body", ""),
    )


def open_pr_preconditions(
    args: Mapping[str, Any], head_sha: str, scope: str
) -> tuple[str, ...]:
    return (
        f"github:repository:{args['owner']}/{args['repo']}",
        f"github:head:{args['head']}@{head_sha}",
        f"github:base:{args['base']}",
        *((scope,) if args.get("draft") else ()),
    )


def pull_result_ref(receipt: Mapping[str, Any]) -> str:
    return f"github:pull:{receipt['owner']}/{receipt['repo']}#{receipt['number']}"


def github_update_pr_action_scope(
    *,
    owner: str,
    repo: str,
    number: int,
    head_sha: str,
    title: str | None,
    body: str | None,
) -> str:
    update = {
        key: value
        for key, value in (("title", title), ("body", body))
        if value is not None
    }
    update_sha = sha256(
        json.dumps(update, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return (
        f"repository={owner}/{repo};pr={number};head_sha={head_sha};"
        f"update_sha256={update_sha}"
    )


def update_pr_preconditions(
    owner: str, repo: str, number: int, head_sha: str, scope: str
) -> tuple[str, ...]:
    return (
        f"github:repository:{owner}/{repo}",
        f"github:pull:{number}@{head_sha}",
        f"github:update:{scope.rsplit('=', 1)[-1]}",
    )


def github_merge_pr_action_scope(
    *,
    owner: str,
    repo: str,
    number: int,
    expected_head_sha: str,
    merge_method: str,
    expected_checks: list[str],
) -> str:
    checks_sha = sha256(
        json.dumps(sorted(expected_checks), separators=(",", ":")).encode()
    ).hexdigest()
    return _merge_pr_scope(
        owner, repo, number, expected_head_sha, merge_method, checks_sha
    )


def _merge_pr_scope(
    owner: str,
    repo: str,
    number: int,
    head_sha: str,
    merge_method: str,
    checks_sha: str,
) -> str:
    return (
        f"repository={owner}/{repo};pr={number};head_sha={head_sha};"
        f"merge_method={merge_method};checks_sha256={checks_sha}"
    )


def merge_pr_preconditions(
    owner: str, repo: str, number: int, head_sha: str, merge_method: str, scope: str
) -> tuple[str, ...]:
    return (
        f"github:repository:{owner}/{repo}",
        f"github:pull:{number}@{head_sha}",
        f"github:merge_method:{merge_method}",
        f"github:checks:{scope.rsplit('=', 1)[-1]}",
    )


def merge_pr_result_ref(receipt: Mapping[str, Any]) -> str:
    return f"{pull_result_ref(receipt)}@{receipt['merge_commit_sha']}"


def github_workflow_action_scope(args: Mapping[str, Any]) -> str:
    inputs_sha = sha256(
        json.dumps(
            dict(args.get("inputs") or {}), sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    return _workflow_scope(args, inputs_sha)


def _workflow_scope(args: Mapping[str, Any], inputs_sha: str) -> str:
    return (
        f"repository={args.get('owner')}/{args.get('repo')};"
        f"workflow={args.get('workflow')};ref={args.get('ref')};"
        f"request={args.get('request_id')};target={args.get('target')};"
        f"inputs_sha256={inputs_sha}"
    )


def workflow_preconditions(args: Mapping[str, Any], scope: str) -> tuple[str, ...]:
    refs = [
        f"github:repository:{args.get('owner')}/{args.get('repo')}",
        f"github:workflow:{args.get('workflow')}@{args.get('ref')}",
        f"github:workflow_request:{args.get('request_id')}",
        f"github:workflow_inputs:{scope.rsplit('=', 1)[-1]}",
    ]
    if args.get("target") == "pypi":
        refs.append("github:final_release_approval:pypi")
    return tuple(refs)


def workflow_result_ref(run_id: int) -> str:
    return f"github:workflow_run:{run_id}"


def exact_workflow_run(
    receipt: Mapping[str, Any], run: Mapping[str, Any], result_ref: str | None
) -> bool:
    run_id = receipt.get("run_id")
    return (
        receipt.get("match") == "exact"
        and receipt.get("truncated") is False
        and type(run_id) is int
        and valid_workflow_run_ids(run)
        and run.get("run_id") == run_id
        and result_ref == workflow_result_ref(run_id)
    )


def workflow_run_matches(run: Mapping[str, Any], args: Mapping[str, Any]) -> bool:
    return (
        run.get("request_id") == args["request_id"]
        and run.get("head_branch") == args["ref"]
        and run.get("event") == "workflow_dispatch"
    )


def github_release_action_scope(args: Mapping[str, Any]) -> str:
    content = {key: args.get(key) for key in ("title", "notes", "draft", "prerelease")}
    content_sha = sha256(
        json.dumps(content, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return (
        f"repository={args.get('owner')}/{args.get('repo')};tag={args.get('tag')};"
        f"commit_sha={args.get('expected_commit_sha')};content_sha256={content_sha}"
    )


def release_preconditions(args: Mapping[str, Any], scope: str) -> tuple[str, ...]:
    return (
        f"github:repository:{args.get('owner')}/{args.get('repo')}",
        f"github:tag:{args.get('tag')}@{args.get('expected_commit_sha')}",
        f"github:release:{scope.rsplit('=', 1)[-1]}",
    )


def release_result_ref(release_id: int) -> str:
    return f"github:release:{release_id}"


def _has_text(receipt: Mapping[str, Any], *fields: str) -> bool:
    return all(
        isinstance(receipt.get(field), str) and receipt[field].strip()
        for field in fields
    )


def _bound_digest(effect: ProjectEffectRecord) -> str | None:
    # Merge checks and workflow inputs survive only as the fourth precondition.
    if len(effect.precondition_refs) < 4:
        return None
    digest = effect.precondition_refs[3].rsplit(":", 1)[-1]
    return digest if re.fullmatch("[0-9a-f]{64}", digest) else None


def workflow_request_bound(
    effect: ProjectEffectRecord, receipt: Mapping[str, Any]
) -> bool:
    inputs_sha = _bound_digest(effect)
    return (
        inputs_sha is not None
        and _has_text(
            receipt, "owner", "repo", "workflow", "ref", "request_id", "target"
        )
        and effect.idempotency_key == _workflow_scope(receipt, inputs_sha)
        and effect.precondition_refs
        == workflow_preconditions(receipt, effect.idempotency_key)
    )


def github_success_consistent(effect: ProjectEffectRecord) -> bool:
    return effect.rollback_ref is None and effect.verification_refs in (
        (),
        (f"{effect.capability_ref}:readback",),
    )


def github_effect_confirmed(
    effect: ProjectEffectRecord, receipt: Mapping[str, Any]
) -> bool:
    tool = effect.capability_ref
    key = effect.idempotency_key
    if (
        not github_success_consistent(effect)
        or receipt.get("provider_id") != DEFAULT_GITHUB_PROVIDER_ID
        or effect.effect_id != github_effect_id(tool, key)
    ):
        return False
    if tool == TOOL_GITHUB_DISPATCH_WORKFLOW:
        run = receipt.get("run")
        return (
            workflow_request_bound(effect, receipt)
            and isinstance(run, Mapping)
            and exact_workflow_run(receipt, run, effect.result_ref)
            and workflow_run_matches(run, receipt)
        )
    if not _has_text(receipt, "owner", "repo"):
        return False
    if tool == TOOL_GITHUB_CREATE_RELEASE:
        if (
            not _has_text(receipt, "tag", "tag_sha", "title", "notes")
            or not isinstance(receipt.get("draft"), bool)
            or not isinstance(receipt.get("prerelease"), bool)
            or not valid_release_id(receipt.get("release_id"))
        ):
            return False
        release = {**receipt, "expected_commit_sha": receipt["tag_sha"]}
        return (
            key == github_release_action_scope(release)
            and effect.precondition_refs == release_preconditions(release, key)
            and effect.result_ref == release_result_ref(receipt["release_id"])
        )
    return _pull_confirmed(effect, receipt)


def _pull_confirmed(effect: ProjectEffectRecord, receipt: Mapping[str, Any]) -> bool:
    tool = effect.capability_ref
    key = effect.idempotency_key
    if not valid_pr_number(receipt.get("number")) or not _has_text(receipt, "head_sha"):
        return False
    owner, repo = receipt["owner"], receipt["repo"]
    number, head_sha = receipt["number"], receipt["head_sha"]
    if tool == TOOL_GITHUB_MERGE_PR:
        if not _has_text(receipt, "merge_method", "merge_commit_sha"):
            return False
        checks_sha = _bound_digest(effect)
        method = receipt["merge_method"]
        return (
            checks_sha is not None
            and method in GITHUB_MERGE_METHODS
            and receipt.get("merged") is True
            and key
            == _merge_pr_scope(owner, repo, number, head_sha, method, checks_sha)
            and effect.precondition_refs
            == merge_pr_preconditions(owner, repo, number, head_sha, method, key)
            and effect.result_ref == merge_pr_result_ref(receipt)
        )
    if effect.result_ref != pull_result_ref(receipt):
        return False
    if tool == TOOL_GITHUB_OPEN_PR:
        draft = receipt.get("draft", False)
        if not isinstance(draft, bool) or not _has_text(receipt, "head", "base"):
            return False
        if draft and (
            receipt.get("state") != "open" or not _has_text(receipt, "title", "body")
        ):
            return False
        if draft and key != open_pr_receipt_scope(receipt):
            return False
        return effect.precondition_refs == open_pr_preconditions(receipt, head_sha, key)
    if tool == TOOL_GITHUB_UPDATE_PR:
        if (
            receipt.get("state") != "open"
            or not _has_text(receipt, "html_url", "title")
            or not isinstance(receipt.get("body"), str)
            or effect.precondition_refs
            != update_pr_preconditions(owner, repo, number, head_sha, key)
        ):
            return False
        title, body = receipt["title"], receipt["body"]
        return any(
            key
            == github_update_pr_action_scope(
                owner=owner,
                repo=repo,
                number=number,
                head_sha=head_sha,
                title=new_title,
                body=new_body,
            )
            for new_title, new_body in ((title, None), (None, body), (title, body))
        )
    return False
