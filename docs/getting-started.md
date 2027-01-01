# OpenMinion Getting Started

Status: active
Last updated: 2026-11-21

Purpose: give users a working install and give contributors a package-local
bootstrap and execution summary for work inside the `openminion` repo.

## Quickstart for users

An installed package needs no manually managed virtualenv and no checkout:
`pipx` and `uv tool install` each place OpenMinion in an isolated environment of
their own. Run commands from the workspace you intend to work in.

```bash
pipx install openminion        # or: uv tool install openminion
openminion
```

The first bare launch enters setup only when no configuration resolves; an
existing config is reused and setup is skipped. Setup needs an interactive
terminal, and without one the command exits with its remediation line instead of
prompting. On the default root it writes `~/.openminion/agents.json`;
`--home-root` or `--config` changes that canonical path. After writing, the
setup doctor must pass, and the provider connection check is optional. Declining
that check still enters the interactive CLI with the connection untested. A
requested check that fails, cancellation, or `--no-chat` prevents entry;
cancelling exits 130. To upgrade later, use whichever tool installed it:

```bash
pipx upgrade openminion        # or: uv tool upgrade openminion
```

Everything below this point describes working inside a checkout. Skip to
[First run](#first-run) for the installed-package guidance, which does not
require any of it.

## Fast bootstrap (contributors)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make dev-install
make hooks-install
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1`, then run the same
`make` targets from an environment that provides GNU Make. For ordinary use,
`pipx install openminion` or `uv tool install openminion` avoids checkout
tooling entirely.

Keep `.venv` checkout-local when installing. `make dev-install` confirms that
OpenMinion imports from this checkout and repairs a stale editable binding. It
refuses to install through a `.venv` symlink so another worktree cannot silently
repoint the environment.

For a source-guaranteed developer launch, use `make run-local ARGS="..."` from
the package root. This places the current checkout's `src` first even if the
environment's editable package metadata points elsewhere:

```bash
make run-local ARGS='--dir "$PWD"'
```

If you are running the CLI locally, also set:

```bash
export OPENMINION_HOME=.
export OPENMINION_DATA_ROOT="$OPENMINION_HOME/.openminion"
```

## First run

For a public package install, prefer an isolated command-line installation:

```bash
pipx install openminion
# or: uv tool install openminion
```

Start with the bare command:

```bash
openminion --version
openminion --dir "$PWD"
```

When the normal default config already exists, this opens the default terminal
directly. When the default config is missing and a terminal is available,
OpenMinion launches setup, guides you through hosted, local, or import setup,
writes the canonical config at
`~/.openminion/agents.json` (or `<OPENMINION_HOME>/.openminion/agents.json`
when that root is set), runs `doctor`, and then enters the interactive CLI.
The hosted-provider connection check is recommended and selected by pressing
Enter; it sends one short request that may consume quota. The check displays
progress and elapsed time. Pressing Ctrl-C stops the foreground check without
retrying; the saved configuration remains available but unverified. A useful
first task is:

```text
List this workspace using the file tools.
```

A later bare launch reuses the same config and opens the terminal directly.

Direct `openminion mcp ...` commands use `./.openminion/agents.json` when
`--config` is omitted, matching the Python SDK's project-scoped default. Pass
`--config ~/.openminion/agents.json` to manage the interactive setup config
instead. Configuration-changing MCP commands report the exact `config_path`
they wrote.

An explicit `--dir` trusts that workspace for the current process. Without it,
an ordinary Git worktree is trusted, another directory starts Read only, and a
launch from your home directory or a filesystem root stops with `--dir PATH`
guidance. To use an existing sibling directory for the same interactive
process, add it explicitly:

```bash
openminion --dir "$PWD" --add-dir ../shared
```

`--add-dir` is repeatable and is not saved with the session. Restart with the
same option when you want the grant again. Default file access no longer
includes `~/projects` or `~/Downloads`; choose an explicit workspace, use
`--add-dir`, or configure the exact policy root you need.

Inside Focus, `/permissions` opens four session postures. Read only permits
only registered read-only tools and still blocks `exec.run`. Ask requests
approval for non-read effects. Workspace auto skips ordinary prompts only for
`file.write` and `file.edit` inside the allowed workspace. Full access skips
ordinary prompts after confirmation, but configured block/ask rules, selected
denies, workspace paths, host-execution enablement, exact financial, commerce,
blockchain, and operations authorization, and `project.start` confirmation
still apply. These controls are application policy, not an operating-system
sandbox. Use `/permissions grants` and `/permissions revoke <grant-id>` to
inspect or remove active session grants.

### Persistent action-policy defaults

The top-level `action_policy` is the default for every agent without its own
policy. Keep the normal policy-driven behavior with:

```json
{
  "action_policy": {
    "mode": "auto",
    "default_action": "require_confirm",
    "allow_read_only_without_prompt": true
  }
}
```

Set an agent-specific replacement under `agents.<id>.action_policy`:

```json
{
  "default_agent": "local-coder",
  "agents": {
    "local-coder": {
      "provider": "openai",
      "action_policy": {
        "mode": "bypass"
      }
    }
  }
}
```

`action_policy.mode = "bypass"` disables ordinary action-policy enforcement
for that agent. It does not set Focus Full access by itself because Full access
also sets the session tool permission mode. `permission_mode` is not a
supported field under `agents.<id>`.

For interactive use, open `/permissions`, select **Full access**, and return to
the same named session when you want to reuse the posture. For API-driven work,
combine the per-agent action policy above with a request/session input:

```json
{
  "agent_id": "local-coder",
  "session_id": "trusted-local-work",
  "permission_mode": "bypass",
  "message": "Run the requested local workflow."
}
```

These controls do not expose missing tools, enable host execution, widen
workspace roots, override explicit blocks, or replace exact one-time
authorization for financial, commerce, blockchain, and operations actions.

### Start a local human-plus-agents room

Use explicit root flags so the room and its telemetry stay under one chosen
runtime directory. Replace `writer` and `reviewer` with agent IDs from your
config:

```bash
runtime_root="$PWD/.openminion-room"
config_path="$HOME/.openminion/agents.json"
room_output="$(openminion \
  --home-root "$runtime_root/home" \
  --data-root "$runtime_root/data" \
  --config "$config_path" \
  room create \
  --name "Review room" \
  --human owner-local \
  --agent writer \
  --agent reviewer \
  --channel console \
  --target focus)"
room_id="$(printf '%s\n' "$room_output" | sed -n 's/^room=//p')"

openminion \
  --home-root "$runtime_root/home" \
  --data-root "$runtime_root/data" \
  --config "$config_path" \
  --agent writer \
  --session "$room_id" \
  --dir "$PWD"
```

Use `/participants`, `/status`, and `/sessions` to inspect the room. The local
owner can use `/invite`, `/kick`, `/activate`, and `/routing`; address one agent
with `@reviewer`, or select `broadcast` or `sequential` routing for both agents.

The first screen goes directly to the model provider. OpenAI, Anthropic,
OpenRouter, MiniMax, and local Ollama appear first; additional providers,
experimental endpoints, custom endpoints, and config import remain available
from the same menu.

Demo mode is not part of normal onboarding. It remains available through the
explicit `openminion --demo` development/test path, which applies to the bare
interactive launch only: it skips the setup checks and starts the interactive
session. Subcommands such as `openminion run` ignore `--demo` and keep the
configured provider. A non-interactive demo can also be created with
`openminion config init --provider echo`. It verifies
local configuration, storage, session, and CLI plumbing only; it does not call
a model. `openminion status readiness` therefore reports `overall=demo` for
that configuration instead of claiming provider readiness.

Setup shows the three identities that matter during first run:

1. provider, such as OpenAI, Anthropic, OpenRouter, Ollama, MiniMax,
   Kimi, Z.ai, DeepSeek, Qwen/DashScope, Gemini, xAI, Mistral, Together,
   Cerebras, Groq, Cortensor Portal, Cortensor Router, or a custom endpoint;
2. model id, such as `gpt-4.1-mini` or `MiniMax-M2.7`; and
3. API adapter, such as OpenAI-compatible or Anthropic-compatible.

For built-in providers, OpenMinion selects the API adapter automatically. The
adapter describes compatibility, not provider identity. MiniMax remains the
provider when it uses the OpenAI-compatible adapter.

Provider settings in `agents.json` have one edit location: the top-level
`providers` block. `openminion config init` writes `providers.<id>` once and
does not duplicate it under `system.providers`, so editing
`providers.openai.base_url` (or another field) takes effect on the next load.
Older configs that define only `system.providers` still load, and a config that
deliberately defines both blocks keeps the existing precedence (`system.providers`
wins); a save then writes the effective values back to the top-level block and
removes the duplicate mirror.

Environment credentials are preferred. For example, OpenAI setup reads
`OPENAI_API_KEY`; MiniMax setup reads `MINIMAX_API_KEY` while using the existing
OpenAI-compatible adapter. Compatibility does not imply a shared account or
credential; each provider still uses its own key. Interactive setup may
store a pasted key locally only after a hidden prompt, warning, and confirmation.
On POSIX systems, setup-owned config directories are tightened to owner-only
`0700`, and setup-created config files are owner-only `0600`.

The setup catalog is runtime-owned, so use the CLI instead of a copied provider
table when choosing or integrating a provider:

```bash
# Human-readable catalog
openminion setup --list-providers

# Stable machine-readable catalog for clients and scripts
openminion setup --list-providers --json
```

The JSON form reports each provider's ID, label, API format, credential environment
variable, credential requirement, default base URL, and ordered recommended
models. Listing providers does not make a provider request.

Cortensor Portal remains an experimental hosted path because current service
availability can be slow or unstable. Portal owns routing, quota, capacity,
and its internal request lifecycle. OpenMinion defaults its existing provider
timeout to 480 seconds; a larger configured
`timeout_seconds` value is preserved by the runtime. Current Portal support is
text, text streaming, native OpenAI tool calls, tool-result continuation, and
streamed tool-call deltas. OpenMinion preserves Portal tool-call IDs,
arguments, finish reasons, usage, and `X-Request-ID` correlation facts. Portal
requests are not automatically retried because resubmission is not yet
idempotent. Portal currently omits `X-Request-ID` from FastAPI `422` request
validation responses; OpenMinion cannot capture a header that is not present.

Run initial Portal acceptance serially. Two simultaneous requests assigned to
the same Cortensor session can currently surface
`router_v4_correlation_mismatch` as a `502 router_error`; OpenMinion reports
that failure without retrying it.

```bash
export CORTENSOR_API_KEY="..."
openminion setup --provider cortensor-portal --agent cortensor-portal --no-focus
```

The advanced direct Router path remains separate and keeps its Router session
semantics. Use the `cortensor-router` preset. The legacy setup ID `cortensor`
resolves only to this direct path.

```bash
openminion setup --provider cortensor-router --agent cortensor-router --no-focus
```

In Router completion mode, `providers.cortensor.session_id` defaults to `1`,
and `session_ids`, `dedicated_session_ids` and `ephemeral_session_ids` list
further pre-created sessions. The doctor check `provider.cortensor.session_id`
reads these configured values in that order, keeps each positive id once, and
fails only when none remain, so a default `1` and an explicit `1` pass alike.
The check does not establish that a session exists, belongs to you, or is
reachable.

The local `ollama` preset needs no credential and defaults to the local Ollama
endpoint.
After choosing the endpoint, setup can optionally list installed models from
Ollama. Declining or failing that check leaves manual model entry available.
`openminion status readiness` reports the configured Ollama path as
`unverified`; a saved config does not prove that the server or model responds.

`/v1/models` is useful for diagnostics, but it does not prove inference
readiness. Add `--check-provider` only when a quota-consuming text request is
authorized.

Unless a setup run says `live`, a checked-in model is only a recommended
fallback. Fixture-backed provider support means OpenMinion has local request and
configuration coverage; it is not a live account, billing, quota, or model
availability guarantee.

Commerce is currently a config-disabled local foundation. No production
provider can be enabled. See [Commerce Order Care](guides/commerce-order-care.md)
for the five-tool lifecycle, exact one-time approval boundaries, recovery,
handoff behavior, and the distinction between fixture, live-model, sandbox,
and production evidence.

To move an existing setup, export it without embedded secrets and import it on
the new machine:

```bash
openminion config export --out openminion-config.yaml
openminion setup
```

Choose **Import an existing OpenMinion config**, enter the exported path, and
confirm the redacted source/target summary. Imported values replace matching
fields while unrelated settings in an existing target config are preserved.
The standalone equivalent is:

```bash
openminion config import openminion-config.yaml
```

Add `--force` only when the imported file should replace, rather than merge
with, an existing config. Credentials are not included in a normal export, so
set the referenced provider environment variables on the destination machine.
Token limits, context budgets and credential environment-variable names remain
in the export; credential values, including authentication headers, do not.
See [turn budgets and token cost](turn-budgets.md) before changing limits to
address an early stop or an expensive turn.

File tools and Git path arguments resolve relative paths against the active
working directory when it is inside the workspace, otherwise against the workspace
root. Every path segment is retained: in workspace `/work/app`, `app/main.py`
means `/work/app/app/main.py`. Earlier versions stripped a leading segment equal
to the workspace directory name. To retain the old target, change that spelling
to `main.py` or use its explicit absolute path. Absolute paths still require
permission; relative paths cannot escape the workspace, including through symlinks.

A `file.read` includes `content_sha256` for the full UTF-8 text before newline
conversion or slicing. Local reads retain their existing universal-newline text
view; the fingerprint distinguishes the original LF, CRLF and CR bytes. In-memory
reads preserve the original newline characters. Complete local reads also include
an opaque `version`. For conditional overwrites, `file.write` accepts
`expected_content_sha256` (pass `content_sha256` from the read directly)
and `expected_version`. A mismatch returns
`PRECONDITION_FAILED` before truncation. Conditional append is rejected. Local
conditional replacement requires advisory file locking and fails closed when it
is unavailable; the locks coordinate participating writers, not arbitrary external
processes. The in-memory backend supports the content precondition.

The adaptive loop permits one identical safe read retry after a structured
transient failure. It can also retry an identical overwrite once after a complete,
same-path readback contradicts the acknowledged content, adding the content and
available version preconditions. Permissions and budgets are checked again.
Append, external effects and partial readbacks do not receive this recovery.

File tools preserve newline bytes outside edited spans and reject invalid UTF-8
content before modifying a file. `file.read_range` counts the actual file and
rejects a start beyond EOF. `file.search` supports search-root-relative globs
and marks incomplete results as truncated. `file.mkdir` creates one directory, and
creates missing parents only when `parents` is set; `file.copy` copies one file's
contents to a new path and refuses an existing destination unless `overwrite` is set,
with the refusal enforced when the destination is created. Both resolve through the
shared path policy before the backend, so a symlinked source is followed to its
target; neither tool adds a separate symlink policy.
`file.trash` uses the native trash facility through Send2Trash and never substitutes
permanent deletion. Native
file/directory recovery is verified on macOS; Windows and Linux recovery still
require platform-specific qualification. The memory backend rejects trash
without removing content because it has no recoverable trash facility.

Automation can use the same setup path without prompts:

```bash
openminion setup \
  --provider minimax \
  --model MiniMax-M2.7 \
  --agent minimax-m27 \
  --no-focus
```

Inside the interactive CLI, `/model` shows only models configured for the
active agent. A connection is the service and credential/endpoint route, while
the API format describes how OpenMinion talks to it. For example, MiniMax is
the connection and OpenAI-compatible is the API format.

```text
/model
/model use 2
/model default 2
/model add MiniMax-M2.7-highspeed
/model setup
```

`/model use <#>` changes the current session and is restored when that session
is resumed. `/model default <#>` updates the active agent's saved default.
`/model add <model>` adds a model to the current connection and selects it for
the session immediately; the agent default stays unchanged. `/model setup`
uses the same provider presets and config writer inside terminal Focus to add a
different connection, review it, save it, and use it without restarting.
`openminion setup` remains available for first-run and scripted setup.

For another OpenAI-compatible provider, choose the provider preset and model:

```bash
openminion setup \
  --provider qwen-dashscope \
  --model qwen3.7-plus \
  --agent qwen3.7-plus \
  --no-focus
```

The same pattern works for `kimi`, `zai`, `zai-coding`, and `deepseek` with
their own environment variables and model ids.

Non-interactive setup reads credentials from the provider's environment
variable and does not send a remote provider request by default. Add
`--check-provider` only when the run is allowed to make one bounded provider
request that may consume quota.

Custom endpoints are explicit:

```bash
openminion setup \
  --provider custom-openai-compatible \
  --api-format openai-compatible \
  --base-url https://example.test/v1 \
  --model provider-model-id \
  --agent custom-openai \
  --no-focus
```

Custom endpoints use either `custom-openai-compatible` or
`custom-anthropic-compatible`; both require an explicit API format, base URL,
and model ID.

## Project instructions and undo

The interactive CLI loads one project instruction file, not a hierarchy. It
searches from the working directory upward and uses the first matching
directory, checking `OPENMINION.md`, `AGENTS.md`, then `CLAUDE.md` there. Search
stops at the nearest Git repository or worktree marker. Outside Git, it can
continue into ancestor directories. Use `--no-context` to disable this loading.

Loaded instructions are cached and sent once per session. Starting a new session
reuses the cached contents; relaunch to load edits from disk. Files larger than
64 KiB are reduced to head and tail excerpts with a truncation marker, not a
strict 64-KiB final payload. This does not compose parent and child instructions
or enforce instructions as permissions.

Conversation `/undo` forks retained history into a new session. It does not
reverse file writes, commands or external actions. `/undo file <path>` instead
uses `git restore -- <path>` from the index, with no preview or confirmation;
it can discard unstaged edits, including edits made before the agent ran.
It is not a before-edit checkpoint. Keep human work committed or backed up and
use a separate disposable worktree for agent changes; do not use file undo on
human changes you need to preserve.

## Per-agent command access

Unsandboxed host execution remains disabled by default. A trusted local agent
profile can allow specific executables and opt into host execution without
changing other profiles:

```json
{
  "agents": {
    "local-docker": {
      "provider": "minimax",
      "command_policy": {
        "allow": ["docker"],
        "allow_host": true
      }
    }
  }
}
```

The executable must resolve from a trusted host directory. Existing dangerous
command approval rules still apply; this profile setting does not bypass them.
Executable names are exact; `"*"` is not a supported allow-all entry.
If no command sandbox is configured, `exec.run` returns
`SANDBOX_UNAVAILABLE` and recommends structured file tools, a configured
sandbox, or restarting with `--allow-unsandboxed-exec`. The flag runs commands
with the OpenMinion process's OS permissions; commands are not confined to the
workspace or added directories. Full access does not enable host execution.
A native local sandbox and approval-free command parity remain future work.

### Command consent and its limits

The registered command tool is `exec.run`. The retained legacy `cmd.run`
handler is not registered by the built-in runtime. A custom tool specification
does not establish the permissions of the registered tool.

An executable allowlist admits a program under the configured policy; it does
not establish that its arguments, scripts, imports or repository hooks are safe.
`exec.run` is declared dangerous, so an allowlist entry alone does not remove its
confirmation requirement. Dangerous-command patterns are an additional policy
check, not a complete command-language safety classifier. Confirmation does not
override explicit command denial or enable unsandboxed host execution.

| Caller | Confirmation boundary |
| --- | --- |
| Tool CLI | Schema and policy checks precede dispatch. Policy explanation and dry-run do not execute the command; they do not prove backend readiness. |
| Agent tool adapter in ask mode | For commands requiring consent, missing approval returns a confirmation request and refusal prevents dispatch. Bounded read-only commands and existing permission modes retain their separate contracts. |
| Direct tools API | The registered tool requires explicit confirmation. Treat that input as trusted caller consent, not a transferable durable grant or an authentication mechanism. |
| Published MCP tools | Publication does not grant confirmation. The published call context is unconfirmed, so a command needing confirmation returns an error. |
| Pre-turn routine | Including a tool in the routine's allowed list does not grant confirmation. |

For a confirmation-required foreground call, the inline approval shows the
prepared command, backend and local working directory. Execution rechecks current
denials and refuses changed command settings, provider, directory or environment.
Private preparation, rather than the redacted display, supplies execution inputs.
This does not freeze filesystem contents or establish that the command is safe.

Daytona consent binds the provider and workspace-creation settings. Its remote
directory is provider-assigned; the preview labels the local authorization path
separately. No remote workspace is allocated before consent. This does not bind
a particular remote allocation or the provider's inherited environment.

A delayed or restarted reply without retained preparation cannot authorize a
foreground command. Use a fresh inline confirmation callback or the existing
trusted direct-call confirmation route; replay metadata alone is insufficient.
Custom runners without preparation support refuse inline foreground consent.
Explicit broad permissions, trusted direct confirmation, background/PTY sessions
and security-lab authorization retain their existing contracts. See
[#1352](https://github.com/openminion/openminion/issues/1352).

Starting a process and sending later interactive input are different actions.
Process-session ownership checks do not prove that a one-shot approval covers
arbitrary future input. Managed `ops.command.run` uses its own reviewed-plan and
approval contract; see [System operations](system-operations.md).

## Read first

Before substantial code changes, read:

1. [`engineering-patterns.md`](engineering-patterns.md)
2. [`code-quality-enforcement.md`](code-quality-enforcement.md)
3. [`source-tree-owner-map.md`](source-tree-owner-map.md)
4. [`runtime-surfaces.md`](runtime-surfaces.md)

## Normal execution loop

1. Pick one focused change.
2. Implement code and docs together when the public surface changes.
3. Add or update tests for the behavior you changed.
4. Run focused validation while iterating.
5. Run `make lint` before calling the work ready.
6. Record validation commands in the PR description.

## Pull request shape

Preferred PR shape:

1. short, descriptive `<type>(<scope>): <summary>` title using the type that
   describes the landed change,
2. flat line-item bullets that summarize what changed,
3. plain `Validation` label followed by exact command bullets.

Example:

`feat(workspace): add package-local workspace sync helpers`

- add typed workspace sync planning
- add explicit apply/status helpers
- align public docs

Validation
- `make lint`
- `python -m pytest -q tests/<target>`

## Commit message shape

Use commit messages in the form:

1. `<type>(<scope>): <summary>`

Approved current types are:

1. `feat`
2. `fix`
3. `docs`
4. `refactor`
5. `test`
6. `chore`
7. `style`
8. `build`

Guidance:

1. include a scope by default in `openminion`,
2. choose a real owner scope such as `agent`, `api`, `cli`, `e2e`, `gateway`,
   `runtime`, `telemetry`, `tool`, or `tools`,
3. keep the summary specific to the landed change,
4. avoid vague subjects like `update`,
5. prefer the most specific truthful type; do not use `chore` when `docs`,
   `test`, `refactor`, or `build` is more accurate,
6. do not use local shorthand or planning labels as normal commit types.

## Boundary reminder

1. `README.md` is the package contract and install surface.
2. `API_COMPATIBILITY.md` is the public import/export promise.
3. `docs/` is the package-local public docs layer.
4. `tests/` and `scripts/` are important, but they are not public library API.
