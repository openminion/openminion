from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib
import io
import logging
import time
from dataclasses import dataclass
from getpass import getpass
from pathlib import Path
from textwrap import fill
from types import SimpleNamespace
from typing import Any

from openminion.base.config import OpenMinionConfig, resolve_config_path
from openminion.base.config.env import resolve_environment_config
from openminion.cli.config import resolve_cli_roots
from openminion.cli.commands.config import (
    load_config_import,
    resolve_config_import_path,
)
from openminion.cli.parser.flags import add_json_output_flag
from openminion.cli.presentation.json_output import print_json_payload
from openminion.modules.llm.setup_catalog import (
    ProviderSetupPreset,
    SetupCatalogError,
    first_screen_presets,
    get_setup_preset,
    list_setup_presets,
    more_screen_presets,
)
from openminion.modules.llm.errors import LLMCtlError
from openminion.services.bootstrap.provider_setup import (
    ProviderSetupError,
    ProviderSetupRequest,
    ProviderSetupResult,
    atomic_save_setup_config,
    build_provider_setup,
    save_provider_setup,
)


@dataclass(frozen=True)
class SetupSelection:
    label: str
    value: str


class SetupCancelledError(ProviderSetupError):
    pass


def _prompt_choice(prompt: str, options: dict[str, SetupSelection]) -> SetupSelection:
    while True:
        print(prompt)
        for key, selection in options.items():
            print(f"  {key}. {selection.label}")
        answer = str(input("> ") or "").strip()
        selection = options.get(answer)
        if selection is not None:
            return selection
        print(
            "Invalid selection. Choose one of: "
            + ", ".join(sorted(options.keys()))
            + "."
        )


def _prompt_text(prompt: str, *, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = str(input(f"{prompt}{suffix}: ") or "").strip()
    return value or default


def _prompt_required_text(prompt: str) -> str:
    while True:
        value = _prompt_text(prompt)
        if value:
            return value
        print("A value is required.")


def _prompt_secret(prompt: str) -> str:
    return str(getpass(f"{prompt}: ") or "").strip()


def _prompt_confirm(prompt: str, *, default: bool = False) -> bool:
    suffix = " [Y/n]" if default else " [y/N]"
    value = str(input(f"{prompt}{suffix}: ") or "").strip().lower()
    if not value:
        return default
    return value in {"y", "yes"}


def _run_wizard(
    args,
) -> tuple[OpenMinionConfig, Path, ProviderSetupPreset | None]:
    roots = resolve_cli_roots(
        config_path=getattr(args, "config", None),
        home_root=getattr(args, "home_root", None),
        data_root=getattr(args, "data_root", None),
    )
    agent_name = str(getattr(args, "agent", "") or "").strip() or "openminion"
    provider_arg = str(getattr(args, "provider", "") or "").strip()
    if provider_arg:
        result = _build_non_interactive_setup(args, roots=roots, agent_name=agent_name)
        saved_path = save_provider_setup(result)
        return result.config, saved_path, None

    preset = _prompt_setup_preset()
    if preset is None:
        config, saved_path = _run_import_wizard(args, roots=roots)
        return config, saved_path, None
    if preset.is_local:
        base_url = _prompt_text(
            "Ollama base URL",
            default=preset.default_base_url,
        )
    elif preset.requires_base_url:
        base_url = _prompt_required_text("Base URL")
    else:
        base_url = ""
    model = _prompt_model(preset, base_url=base_url)
    result = _build_interactive_setup(
        args,
        roots=roots,
        agent_name=agent_name,
        preset=preset,
        model=model,
        base_url=base_url,
    )

    _print_preview(result)
    if not _prompt_confirm("Save this configuration?", default=True):
        raise SetupCancelledError("Setup cancelled before writing config.")
    saved_path = save_provider_setup(result)
    return result.config, saved_path, result.preset


def _prompt_setup_preset() -> ProviderSetupPreset | None:
    while True:
        presets = first_screen_presets()
        options = {
            str(index): SetupSelection(
                label=f"{preset.display_label} ({preset.api_format_label})",
                value=preset.preset_id,
            )
            for index, preset in enumerate(presets, start=1)
        }
        options[str(len(options) + 1)] = SetupSelection(
            label="More providers or a custom endpoint",
            value="more",
        )
        options[str(len(options) + 1)] = SetupSelection(
            label="Import an existing OpenMinion config",
            value="import",
        )
        selection = _prompt_choice("Choose your model provider:", options)
        if selection.value == "import":
            return None
        if selection.value != "more":
            return get_setup_preset(selection.value)

        more = more_screen_presets()
        more_options = {
            str(index): SetupSelection(
                label=f"{preset.display_label} ({preset.api_format_label})",
                value=preset.preset_id,
            )
            for index, preset in enumerate(more, start=1)
        }
        more_options["b"] = SetupSelection(label="Back", value="back")
        more_options["c"] = SetupSelection(label="Cancel setup", value="cancel")
        more_selection = _prompt_choice(
            "Choose another provider or custom endpoint:",
            more_options,
        )
        if more_selection.value == "back":
            continue
        if more_selection.value == "cancel":
            raise SetupCancelledError("Setup cancelled before choosing provider.")
        return get_setup_preset(more_selection.value)


def _prompt_model(preset: ProviderSetupPreset, *, base_url: str = "") -> str:
    if preset.preset_id == "ollama" and _prompt_confirm(
        "List installed Ollama models from this endpoint?", default=False
    ):
        from openminion.modules.llm.providers.ollama.adapter import OllamaProvider

        try:
            installed = OllamaProvider().discover_models(base_url)
        except (LLMCtlError, OSError, RuntimeError, ValueError):
            print(
                "Could not list installed models from Ollama; enter a model id instead."
            )
        else:
            if installed:
                options = {
                    str(index): SetupSelection(label=name, value=name)
                    for index, name in enumerate(installed[:20], start=1)
                }
                options["c"] = SetupSelection(
                    label="Enter another model id", value="custom"
                )
                choice = _prompt_choice("Choose an installed model:", options)
                if choice.value != "custom":
                    return choice.value
            else:
                print("No installed models found; enter a model id instead.")
    if preset.discovery_posture == "manual":
        return _prompt_required_text("Model id")
    if len(preset.recommended_models) > 1:
        options = {
            str(index): SetupSelection(
                label=f"{model} (recommended)",
                value=model,
            )
            for index, model in enumerate(preset.recommended_models, start=1)
        }
        options["c"] = SetupSelection(label="Custom model id", value="custom")
        selection = _prompt_choice(
            "Choose a recommended model, or enter a custom model id:",
            options,
        )
        if selection.value == "custom":
            return _prompt_required_text("Model id")
        return selection.value
    return _prompt_text("Model", default=preset.recommended_models[0])


def _run_import_wizard(args, *, roots) -> tuple[OpenMinionConfig, Path]:
    target_path = resolve_config_path(
        getattr(args, "config", None),
        home_root=roots.home_root,
    )
    try:
        input_path = resolve_config_import_path(
            _prompt_required_text("OpenMinion config file"),
            home_root=roots.home_root,
        )
        config = load_config_import(
            input_path,
            target_path=target_path,
            home_root=roots.home_root,
            data_root=roots.data_root,
            merge_existing=True,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ProviderSetupError(str(exc)) from exc
    print("Import preview:")
    print(f"  source: {input_path}")
    print(f"  target: {target_path}")
    print(f"  agents: {len(config.agents)}")
    print(f"  default agent: {config.default_agent}")
    print("  existing config: unrelated settings are preserved")
    if not _prompt_confirm("Import this config?", default=True):
        raise SetupCancelledError("Setup cancelled before importing config.")
    return config, atomic_save_setup_config(config, target_path)


def _build_interactive_setup(
    args,
    *,
    roots,
    agent_name: str,
    preset: ProviderSetupPreset,
    model: str,
    base_url: str,
) -> ProviderSetupResult:
    env_snapshot = resolve_environment_config().snapshot()
    stored_api_key = ""
    allow_local = False
    env_has_key = bool(
        preset.credential_env and env_snapshot.get(preset.credential_env)
    )
    if preset.requires_credential and not env_has_key:
        print(
            f"No {preset.credential_env} environment variable was found. "
            "Environment variables remain preferable on shared machines."
        )
        if preset.setup_help_url:
            print(f"Get or manage a key: {preset.setup_help_url}")
        allow_local = _prompt_confirm(
            "Store a key in the owner-readable local OpenMinion config?",
            default=False,
        )
        if not allow_local:
            raise ProviderSetupError(
                f"Local key storage was not approved. Export {preset.credential_env} "
                "and rerun setup."
            )
        stored_api_key = _prompt_secret(f"{preset.display_label} API key")
        if not stored_api_key:
            raise ProviderSetupError(
                f"No credential was provided. Export {preset.credential_env} "
                "and rerun setup."
            )
    return build_provider_setup(
        ProviderSetupRequest(
            preset_id=preset.preset_id,
            agent_id=agent_name,
            model=model,
            base_url=base_url,
            stored_api_key=stored_api_key,
            allow_local_api_key=allow_local,
            config_path=getattr(args, "config", None),
            home_root=roots.home_root,
            data_root=roots.data_root,
            env=env_snapshot,
            add_model=bool(getattr(args, "add_model", False)),
            connection_id=str(getattr(args, "connection", "") or ""),
            supports_images=bool(getattr(args, "supports_images", False)),
            image_mode=str(getattr(args, "image_mode", "") or ""),
            image_reader_connection=str(
                getattr(args, "image_reader_connection", "") or ""
            ),
            image_reader_model=str(getattr(args, "image_reader_model", "") or ""),
            image_purpose=str(getattr(args, "image_purpose", "describe")),
        )
    )


def _build_non_interactive_setup(
    args, *, roots, agent_name: str
) -> ProviderSetupResult:
    preset_id = str(getattr(args, "provider", "") or "").strip()
    api_format = str(getattr(args, "api_format", "") or "").strip()
    custom_preset_by_format = {
        "openai-compatible": "custom-openai-compatible",
        "anthropic-compatible": "custom-anthropic-compatible",
    }
    if api_format:
        expected_preset = custom_preset_by_format.get(api_format)
        if expected_preset is None:
            raise ProviderSetupError(f"Unsupported API format {api_format!r}.")
        try:
            preset = get_setup_preset(preset_id)
        except SetupCatalogError as exc:
            raise ProviderSetupError(str(exc)) from exc
        if preset.preset_id in custom_preset_by_format.values():
            if preset.preset_id != expected_preset:
                raise ProviderSetupError(
                    f"--api-format {api_format!r} requires "
                    f"--provider {expected_preset!r}."
                )
        elif preset.api_format_id != api_format:
            raise ProviderSetupError(
                f"{preset.display_label} does not have an approved "
                f"{api_format!r} setup path in simple v1. Use "
                f"--provider {preset.preset_id!r} without --api-format for "
                f"{preset.api_format_id!r}, or use --provider "
                f"{expected_preset!r} with an explicit --base-url."
            )
    try:
        return build_provider_setup(
            ProviderSetupRequest(
                preset_id=preset_id,
                agent_id=agent_name,
                model=str(getattr(args, "model", "") or "").strip(),
                base_url=str(getattr(args, "base_url", "") or "").strip(),
                config_path=getattr(args, "config", None),
                home_root=roots.home_root,
                data_root=roots.data_root,
                env=resolve_environment_config().snapshot(),
                add_model=bool(getattr(args, "add_model", False)),
                connection_id=str(getattr(args, "connection", "") or ""),
                supports_images=bool(getattr(args, "supports_images", False)),
                image_mode=str(getattr(args, "image_mode", "") or ""),
                image_reader_connection=str(
                    getattr(args, "image_reader_connection", "") or ""
                ),
                image_reader_model=str(getattr(args, "image_reader_model", "") or ""),
                image_purpose=str(getattr(args, "image_purpose", "describe")),
            )
        )
    except SetupCatalogError as exc:
        raise ProviderSetupError(str(exc)) from exc


def _print_preview(result: ProviderSetupResult) -> None:
    print("Setup preview:")
    preview = result.preview
    print(f"  provider: {preview.display_label}")
    print(f"  model: {preview.model} [{preview.model_source}]")
    print(f"  API adapter: {preview.api_format_label}")
    print(f"  credential: {preview.credential}")
    print(f"  config target: {preview.config_path}")
    print(f"  agent: {preview.agent_id}")
    if preview.changes_agent_default:
        print("  default: use this model for the agent")
    else:
        print("  default: unchanged")
    if result.preset.requires_base_url:
        print(f"  base URL: {preview.base_url}")
    if preview.shared_adapter_isolated:
        print("  repair: existing agents remain unchanged")
    profile = result.config.agents[preview.agent_id]
    policy = profile.image_input
    print(f"  image input: {policy.mode if policy else 'disabled'}")
    if policy and policy.mode == "separate":
        print(
            f"  image reader: {policy.connection_id}/{policy.model} ({policy.purpose})"
        )
    connection = profile.model_connections.get(result.preset.preset_id, {})
    if connection.get("image_input", {}).get(preview.model) == "supported":
        print("  image capability: declared, not provider-verified")
    _print_capability_note(result.preset)


def _print_capability_note(preset: ProviderSetupPreset) -> None:
    if preset.preset_id == "cortensor-portal":
        print(
            fill(
                "  support: experimental hosted text, streaming, and native tool "
                "calls; Portal can be slow or unstable and requests do not "
                "automatically retry",
                width=80,
                subsequent_indent="    ",
            )
        )
    elif preset.preset_id == "cortensor-router":
        print("  support: advanced direct Router connection")


def _print_provider_listing() -> None:
    print("Supported setup providers:")
    for preset in list_setup_presets():
        base_url = preset.default_base_url or "custom --base-url required"
        credential = preset.credential_env or "not required"
        models = ", ".join(preset.recommended_models)
        print(f"\n{preset.preset_id}: {preset.display_label}")
        details = (
            ("API format", f"{preset.api_format_id} ({preset.api_format_label})"),
            ("Credential", credential),
            ("Endpoint", base_url),
            ("Recommended models", models),
        )
        for label, value in details:
            print(fill(f"  {label}: {value}", width=80, subsequent_indent="    "))
        _print_capability_note(preset)
    print()
    print(
        fill(
            "Custom endpoints: use --provider custom-openai-compatible or "
            "custom-anthropic-compatible with --api-format, --base-url, and "
            "--model.",
            width=80,
        )
    )


def _provider_listing_payload() -> dict[str, Any]:
    return {
        "providers": [
            {
                "id": preset.preset_id,
                "label": preset.display_label,
                "api_format": preset.api_format_id,
                "credential_env": preset.credential_env or None,
                "requires_credential": preset.requires_credential,
                "base_url": preset.default_base_url or None,
                "recommended_models": list(preset.recommended_models),
            }
            for preset in list_setup_presets()
        ]
    }


def _prompt_provider_check(preset: ProviderSetupPreset) -> bool:
    if preset.is_local:
        print(
            "Optional connection test: contacts Ollama and may load the selected model."
        )
        return _prompt_confirm("Test Ollama now?", default=True)
    print("Recommended connection test: sends one short request and may consume quota.")
    return _prompt_confirm(
        "Test this provider before entering OpenMinion?", default=True
    )


def _run_setup_doctor(*, config_path: Path) -> int:
    from openminion.cli.commands.doctor import run_doctor

    return _run_doctor_quietly(
        run_doctor,
        SimpleNamespace(
            config=str(config_path),
            check_turn=False,
            message="onboarding doctor",
            target="onboarding-setup",
            channel=None,
            json=False,
            skip_supervision=True,
            summary_only=True,
        ),
    )


def _run_setup_provider_check(*, config_path: Path) -> int:
    from openminion.cli.commands.doctor import run_doctor

    return _run_doctor_quietly(
        run_doctor,
        SimpleNamespace(
            config=str(config_path),
            check_turn=True,
            provider_check=True,
            message="Reply with exactly: openminion provider check ok",
            target="onboarding-provider-check",
            channel=None,
            json=False,
            skip_supervision=True,
            summary_only=True,
        ),
    )


def _run_doctor_quietly(run_doctor, args) -> int:
    previous_disable_level = logging.root.manager.disable
    output = io.StringIO()
    logging.disable(logging.INFO)
    try:
        with redirect_stdout(output), redirect_stderr(output):
            code = int(run_doctor(args) or 0)
    finally:
        logging.disable(previous_disable_level)
    if code != 0:
        print(output.getvalue().rstrip())
    return code


def _launch_post_setup_interactive(args, *, config_path: Path) -> int:
    from openminion.cli.commands.interactive import (
        reset_focus_viewport,
        run_interactive,
    )

    interactive_args = SimpleNamespace(
        config=str(config_path),
        home_root=getattr(args, "home_root", None),
        data_root=getattr(args, "data_root", None),
        agent=getattr(args, "agent", None),
        session=getattr(args, "session", None) or "onboarding-first-run",
        dir=getattr(args, "dir", None) or str(Path.cwd()),
        add_dir=list(getattr(args, "add_dir", []) or []),
        theme=getattr(args, "theme", None),
        color=getattr(args, "color", None),
        no_interactive=False,
        no_context=bool(getattr(args, "no_context", False)),
        no_update_check=bool(getattr(args, "no_update_check", False)),
        animation_provider=getattr(args, "animation_provider", None),
        animation=getattr(args, "animation", None),
        verbosity=getattr(args, "verbosity", None),
        progress=getattr(args, "progress", None),
        onboarding_checked=True,
    )
    reset_focus_viewport()
    return int(run_interactive(interactive_args) or 0)


_launch_post_setup_focus = _launch_post_setup_interactive


def _resolve_runtime_helper(name: str) -> Any:
    module = importlib.import_module("openminion.cli.commands.setup")
    return getattr(module, name)


def _reject_incompatible_model_flags(args: Any) -> bool:
    if not (
        getattr(args, "add_model", False) and getattr(args, "check_provider", False)
    ):
        return False
    print(
        "Setup failed: --check-provider cannot validate a non-default added "
        "model; select it in Focus to test it."
    )
    return True


def _check_provider_with_progress(config_path: Path) -> int:
    print("Checking provider connection; press Ctrl-C to cancel.")
    started = time.perf_counter()
    try:
        code = _resolve_runtime_helper("_run_setup_provider_check")(
            config_path=config_path
        )
    except (EOFError, KeyboardInterrupt):
        print(
            f"Setup cancelled after configuration was saved at {config_path}; "
            f"provider check ran for {time.perf_counter() - started:.1f}s; "
            "connection not tested."
        )
        return 130
    elapsed = time.perf_counter() - started
    if code != 0:
        print(
            f"Connection check failed after {elapsed:.1f}s; config was written but "
            "provider readiness is not claimed."
        )
        return code
    print(f"Connection check completed in {elapsed:.1f}s.")
    return 0


def run_setup(args) -> int:
    from openminion.base.config.core import resolve_default_agent_id

    if getattr(args, "json", False) and not getattr(args, "list_providers", False):
        print("Setup failed: --json requires --list-providers.")
        return 2
    if getattr(args, "list_providers", False):
        if getattr(args, "json", False):
            print_json_payload(_provider_listing_payload())
        else:
            _resolve_runtime_helper("_print_provider_listing")()
        return 0
    if _reject_incompatible_model_flags(args):
        return 2

    saved_path: Path | None = None
    try:
        config, saved_path, interactive_preset = _resolve_runtime_helper("_run_wizard")(
            args
        )
    except SetupCancelledError:
        print("Setup cancelled; configuration not written.")
        return 130
    except ProviderSetupError as exc:
        print(f"Setup failed: {exc}")
        return 2
    except (EOFError, KeyboardInterrupt):
        print("Setup cancelled; configuration not written.")
        return 130

    connection_state = "not tested"
    try:
        if config.runtime.demo_mode:
            mode = "demo"
        else:
            _default_agent_id = resolve_default_agent_id(config)
            mode = config.agents[_default_agent_id].provider
        if mode in {"demo", "echo"}:
            connection_state = "not applicable"
        provider_label = mode
        if interactive_preset is not None:
            provider_label = interactive_preset.display_label
        else:
            preset_id = str(getattr(args, "provider", "") or "").strip()
            if preset_id:
                provider_label = get_setup_preset(preset_id).display_label
        print(f"Configuration saved at {saved_path} (provider: {provider_label})")
        if preset_id := str(getattr(args, "provider", "") or "").strip():
            _print_capability_note(get_setup_preset(preset_id))

        doctor_code = _resolve_runtime_helper("_run_setup_doctor")(
            config_path=saved_path
        )
        if doctor_code != 0:
            print(
                "Setup validation failed. Fix the reported issues and rerun "
                "`openminion setup`."
            )
            return doctor_code

        add_model = bool(getattr(args, "add_model", False))
        provider_check_requested = bool(getattr(args, "check_provider", False))
        if not add_model and not provider_check_requested and interactive_preset:
            provider_check_requested = _prompt_provider_check(interactive_preset)
        if provider_check_requested:
            check_code = _check_provider_with_progress(saved_path)
            if check_code != 0:
                return check_code
            connection_state = "verified"

        if add_model:
            print("Added model not tested; select it in Focus to make a request.")
        elif connection_state == "not tested":
            print("Connection not tested; no provider request was made.")
        elif connection_state == "not applicable":
            print("Provider connection not applicable for this setup path.")
        else:
            print("Connection verified.")

        if getattr(args, "no_chat", False):
            print("Interactive launch skipped because it was disabled for this setup.")
            return 0

        if connection_state == "not tested":
            print("Entering OpenMinion with the untested connection by request...")
        else:
            print("Entering OpenMinion...")
        return _resolve_runtime_helper("_launch_post_setup_focus")(
            args, config_path=saved_path
        )
    except (EOFError, KeyboardInterrupt):
        print(
            f"Setup cancelled after configuration was saved at {saved_path}; "
            f"connection {connection_state}."
        )
        return 130


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    setup = subparsers.add_parser(
        "setup",
        help="Interactive first-run setup and validation",
    )
    setup.add_argument(
        "--no-chat",
        "--no-focus",
        dest="no_chat",
        action="store_true",
        help="Configure and validate only; do not launch the interactive CLI afterward",
    )
    setup.add_argument(
        "--agent",
        default=None,
        help="Agent id to configure for the first interactive session",
    )
    setup.add_argument(
        "--provider",
        default=None,
        help="Non-interactive provider preset id, for example openai or minimax",
    )
    setup.add_argument(
        "--list-providers",
        action="store_true",
        help="List setup provider presets and API formats without making network requests",
    )
    add_json_output_flag(setup)
    setup.add_argument(
        "--model",
        default=None,
        help="Non-interactive model id or interactive default model override",
    )
    setup.add_argument(
        "--add-model",
        action="store_true",
        help="Add the selected model to an agent without changing its default",
    )
    setup.add_argument(
        "--connection",
        default=None,
        help="Connection id used by /model (defaults to the provider preset id)",
    )
    setup.add_argument(
        "--base-url",
        default=None,
        help="Base URL for custom provider presets that require one",
    )
    setup.add_argument(
        "--api-format",
        choices=("openai-compatible", "anthropic-compatible"),
        default=None,
        help="Validate the API format of a matching custom provider preset",
    )
    setup.add_argument(
        "--check-provider",
        action="store_true",
        help="Authorize one bounded provider validation request after setup",
    )
    setup.add_argument(
        "--supports-images",
        action="store_true",
        help="Declare image support for the selected model (not a live verification)",
    )
    setup.add_argument(
        "--image-mode",
        choices=("native", "separate", "off"),
        help="Use the chat model or a separate model to read images",
    )
    setup.add_argument(
        "--image-reader-connection",
        default="",
        help="Existing image reader connection id",
    )
    setup.add_argument(
        "--image-reader-model", default="", help="Exact image reader model id"
    )
    setup.add_argument(
        "--image-purpose",
        choices=("describe", "text"),
        default="describe",
        help="Separate reader: visual context or text extraction",
    )
    setup.set_defaults(handler=run_setup, needs_app=False)
