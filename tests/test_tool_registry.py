import asyncio
import importlib
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import json
import os
import subprocess
import sys
import threading
import unittest
from unittest import mock

import pytest
from pydantic import BaseModel, ConfigDict

from openminion.modules.llm.providers.base import ProviderToolCall
from openminion.modules.tool.base import (
    Tool,
    ToolExecutionContext,
    ToolExecutionPolicy,
    ToolExecutionResult,
)
from openminion.modules.tool import (
    build_default_tool_registry,
    build_default_tool_registry_debug_report,
)
from openminion.modules.tool.registry import (
    ToolRegistry,
    _TEMPORARY_REGISTRATION_OWNER,
)
from openminion.modules.tool.registry.catalog import ToolSpec
from openminion.modules.tool.errors import ToolRuntimeError


class _EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str


class _PolicyTool(Tool):
    name = "policy_tool"
    description = "policy test tool"
    policy = ToolExecutionPolicy(
        required_scopes_all=("tool.execute", "tool.policy.run"),
        risk="high",
        budget_cost=3,
    )

    def execute(self, arguments, context: ToolExecutionContext) -> ToolExecutionResult:
        del arguments, context
        return ToolExecutionResult(
            tool_name=self.name, ok=True, content="ok", verified=True
        )


class _DagTool(Tool):
    name = "dag.echo"
    description = "dag test tool"
    execution_log: list[str] = []

    def execute(self, arguments, context: ToolExecutionContext) -> ToolExecutionResult:
        del context
        label = str((arguments or {}).get("label", "") or "")
        self.execution_log.append(label)
        if bool((arguments or {}).get("fail", False)):
            return ToolExecutionResult(
                tool_name=self.name,
                ok=False,
                content="",
                verified=False,
                error="forced failure",
                data={"error_code": "forced_failure"},
            )
        return ToolExecutionResult(
            tool_name=self.name,
            ok=True,
            content=label or "ok",
            verified=True,
        )


class _UnmappedTool(Tool):
    name = "custom.unmapped"
    description = "tool without canonical model binding"

    def execute(self, arguments, context: ToolExecutionContext) -> ToolExecutionResult:
        del arguments, context
        return ToolExecutionResult(
            tool_name=self.name, ok=True, content="ok", verified=True
        )


class _SidecarTool(Tool):
    name = "sidecar.test"
    description = "legacy tool with a managed sidecar"
    sidecar = "fake"

    def execute(self, arguments, context: ToolExecutionContext) -> ToolExecutionResult:
        del arguments, context
        return ToolExecutionResult(
            tool_name=self.name, ok=True, content="ready", verified=True
        )


class _WeatherCurrentTool(Tool):
    name = "weather"
    description = "weather current"
    parameters = {
        "type": "object",
        "properties": {"location": {"type": "string"}},
        "required": ["location"],
        "additionalProperties": False,
    }

    def execute(self, arguments, context: ToolExecutionContext) -> ToolExecutionResult:
        del context
        return ToolExecutionResult(
            tool_name=self.name,
            ok=True,
            content=f"weather:{arguments.get('location', '')}",
            verified=True,
        )


class _ConcurrentTool(Tool):
    description = "concurrency test tool"

    def __init__(self, name: str, barrier: threading.Barrier) -> None:
        self.name = name
        self._barrier = barrier

    def execute(self, arguments, context: ToolExecutionContext) -> ToolExecutionResult:
        del arguments, context
        self._barrier.wait(timeout=2)
        return ToolExecutionResult(
            tool_name=self.name,
            ok=True,
            content="ok",
            verified=True,
        )


class _RejectCanonicalNameSpec(ToolSpec):
    def __setattr__(self, name, value):
        if name == "name" and "name" in self.__dict__:
            raise RuntimeError("name is immutable")
        super().__setattr__(name, value)


class ToolRegistryTests(unittest.TestCase):
    def test_independent_tool_executions_do_not_share_registration_lock(self) -> None:
        barrier = threading.Barrier(2)
        registry = ToolRegistry(
            [
                _ConcurrentTool("concurrent.one", barrier),
                _ConcurrentTool("concurrent.two", barrier),
            ]
        )

        def run(name: str) -> ToolExecutionResult:
            batch = registry.execute_calls(
                [ProviderToolCall(name=name, arguments={})],
                context=ToolExecutionContext(
                    channel="console",
                    target="unit-test",
                    session_id=name,
                ),
            )
            return batch.results[0]

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(run, ("concurrent.one", "concurrent.two")))

        self.assertTrue(all(result.ok for result in results))

    def test_register_uses_trimmed_key_without_rewriting_spec_name(self) -> None:
        def handler(args, context):
            del args, context
            return {"ok": True}

        spec = ToolSpec(" custom.echo ", _EchoArgs, "READ_ONLY", handler)
        registry = ToolRegistry()

        registry.register(spec)

        self.assertIs(registry.get("custom.echo"), spec)
        self.assertEqual(spec.name, " custom.echo ")
        self.assertIs(spec.handler.__wrapped__, handler)

    def test_add_canonicalizes_name_and_preserves_explicit_categories(self) -> None:
        def handler(args, context):
            del args, context
            return {"ok": True}

        spec = ToolSpec(" custom.echo ", _EchoArgs, "READ_ONLY", handler)
        spec.primary_category = "custom"
        spec.secondary_categories = ("inspection",)
        registry = ToolRegistry()

        registry.add(spec)

        self.assertEqual(spec.name, "custom.echo")
        self.assertIs(spec.handler.__wrapped__, handler)
        self.assertEqual(registry.tools_by_category("custom"), ["custom.echo"])
        self.assertEqual(registry.tools_by_category("inspection"), ["custom.echo"])

    def test_add_preserves_mapped_and_inferred_categories(self) -> None:
        def handler(args, context):
            del args, context
            return {"ok": True}

        fixtures = (
            (" file.read ", "file.read", "file.read", ("file.list",)),
            (" custom.unmapped ", "custom.unmapped", "general_assistance", ()),
        )
        for raw_name, name, primary, secondary in fixtures:
            with self.subTest(name=name):
                registry = ToolRegistry()
                spec = ToolSpec(raw_name, _EchoArgs, "READ_ONLY", handler)

                registry.add(spec)

                self.assertEqual(spec.name, name)
                self.assertEqual(registry.tools_by_category(primary), [name])
                for category in secondary:
                    self.assertEqual(registry.tools_by_category(category), [name])

    def test_add_name_failure_does_not_commit_or_wrap_spec(self) -> None:
        def handler(args, context):
            del args, context
            return {"ok": True}

        spec = _RejectCanonicalNameSpec(" immutable ", _EchoArgs, "READ_ONLY", handler)
        registry = ToolRegistry()

        with self.assertRaisesRegex(RuntimeError, "name is immutable"):
            registry.add(spec)

        self.assertEqual(registry._tools, {})
        self.assertIs(spec.handler, handler)

    def test_add_wraps_handler_only_once(self) -> None:
        def handler(args, context):
            del args, context
            return {"ok": True}

        spec = ToolSpec("first", _EchoArgs, "READ_ONLY", handler)
        registry = ToolRegistry()
        registry.add(spec)
        wrapped = spec.handler

        registry.unregister("first")
        registry.add(spec)

        self.assertIs(spec.handler, wrapped)
        self.assertIs(spec.handler.__wrapped__, handler)

    def test_register_rejects_duplicate_tool_without_mutation(self) -> None:
        original = _PolicyTool()
        registry = ToolRegistry([original])
        categories_before = {
            name: set(tool_names)
            for name, tool_names in registry._category_index.items()
        }

        with self.assertRaises(ToolRuntimeError) as context:
            registry.register(_PolicyTool())

        self.assertEqual(context.exception.code, "INVALID_ARGUMENT")
        self.assertEqual(context.exception.details, {"tool": "policy_tool"})
        self.assertIs(registry.get("policy_tool"), original)
        self.assertEqual(registry._category_index, categories_before)

    def test_add_rejects_whitespace_variant_without_mutation(self) -> None:
        def handler(args, context):
            del args, context
            return {"ok": True}

        original = ToolSpec("same", _EchoArgs, "READ_ONLY", handler)
        registry = ToolRegistry()
        registry.add(original)
        categories_before = {
            name: set(tool_names)
            for name, tool_names in registry._category_index.items()
        }
        rejected = ToolSpec(" same ", _EchoArgs, "READ_ONLY", handler)

        with self.assertRaises(ToolRuntimeError):
            registry.add(rejected)

        self.assertIs(registry.get("same"), original)
        self.assertEqual(registry._category_index, categories_before)
        self.assertEqual(rejected.name, " same ")
        self.assertIs(rejected.handler, handler)

    def test_add_rejects_non_tool_spec(self) -> None:
        registry = ToolRegistry()

        with self.assertRaisesRegex(TypeError, "expected ToolSpec"):
            registry.add(_PolicyTool())

        self.assertEqual(registry._tools, {})

    def test_sidecar_autostart_requires_runtime_binding(self) -> None:
        registry = ToolRegistry()

        with self.assertRaisesRegex(
            ToolRuntimeError, "sidecar autostart is unavailable"
        ):
            registry.ensure_sidecar_autostart(name="pinchtab")

    def test_sidecar_autostart_delegates_to_runtime_binding(self) -> None:
        registry = ToolRegistry()
        calls: list[dict[str, object]] = []

        def autostart(**kwargs):
            calls.append(kwargs)
            return {"enabled": True, "source": "test"}

        registry.bind_sidecar_autostart(autostart)

        result = registry.ensure_sidecar_autostart(name="pinchtab")

        self.assertEqual(result, {"enabled": True, "source": "test"})
        self.assertEqual(calls, [{"name": "pinchtab"}])

    def test_legacy_tool_starts_managed_sidecar_before_execution(self) -> None:
        registry = ToolRegistry([_SidecarTool()])
        calls: list[str] = []

        def autostart(**kwargs):
            calls.append(str(kwargs["name"]))
            return {"enabled": True, "source": "test"}

        registry.bind_sidecar_autostart(autostart)

        batch = registry.execute_calls(
            [ProviderToolCall(name="sidecar.test", arguments={})],
            context=ToolExecutionContext(
                channel="console", target="test", session_id="sidecar-test"
            ),
        )

        self.assertTrue(batch.has_success)
        self.assertEqual(calls, ["fake"])

    def test_policy_for_known_tool_reads_execution_policy(self) -> None:
        registry = ToolRegistry([_PolicyTool()])
        policy = registry.policy_for("policy_tool")
        self.assertEqual(policy.tool_name, "policy_tool")
        self.assertEqual(
            policy.required_scopes_all, frozenset({"tool.execute", "tool.policy.run"})
        )
        self.assertEqual(policy.risk, "high")
        self.assertEqual(policy.budget_cost, 3)

    def test_policy_for_unknown_tool_returns_safe_default(self) -> None:
        registry = ToolRegistry([])
        policy = registry.policy_for("missing_tool")
        self.assertEqual(policy.tool_name, "missing_tool")
        self.assertEqual(policy.required_scopes_all, frozenset({"tool.execute"}))
        self.assertEqual(policy.risk, "medium")
        self.assertEqual(policy.budget_cost, 1)

    def test_default_registry_contains_local_ops_tools(self) -> None:
        registry = build_default_tool_registry()
        names = {spec.name for spec in registry.provider_specs()}
        self.assertIn("file.list_dir", names)
        self.assertIn("file.find", names)
        self.assertIn("file.read", names)
        self.assertIn("file.write", names)
        self.assertIn("exec.run", names)
        self.assertIn("exec.kill", names)
        self.assertIn("exec.poll", names)
        self.assertIn("fetch.get", names)
        self.assertIn("skill.ingest_url", names)
        self.assertIn("time.now", names)
        self.assertIn("time.convert", names)
        self.assertIn("time.diff", names)
        self.assertIn("location.get", names)

    def test_legacy_tavily_source_is_rejected_in_module_only_runtime(self) -> None:
        import openminion.modules.tool as tools_module

        with mock.patch.dict(
            os.environ,
            {
                "OPENMINION_MODULES_ONLY": "true",
                "OPENMINION_TAVILY_SOURCE": "legacy",
            },
            clear=False,
        ):
            tools_module = importlib.reload(tools_module)
            registry = tools_module.build_default_tool_registry()
            names = {spec.name for spec in registry.provider_specs()}
            self.assertIn("search.tavily.search", names)
            self.assertIn("search.serpapi.search", names)
            self.assertIn("search.firecrawl.search", names)
            self.assertIn("search.serper.search", names)
            self.assertIn("search.tinyfish.search", names)
            self.assertIn("search.duckduckgo.search", names)
        importlib.reload(tools_module)

    def test_module_registry_contains_module_search_without_legacy_alias(self) -> None:
        registry = build_default_tool_registry()
        names = {spec.name for spec in registry.provider_specs()}
        self.assertIn("search.tavily.search", names)
        self.assertIn("search.serpapi.search", names)
        self.assertIn("search.firecrawl.search", names)
        self.assertIn("search.serper.search", names)
        self.assertIn("search.tinyfish.search", names)
        self.assertIn("search.duckduckgo.search", names)
        self.assertNotIn("web.search", names)

    def test_default_bootstrap_registers_search_providers_in_order(self) -> None:
        from openminion.tools.search import plugin as search_plugin

        provider_registry = search_plugin.provider_registry()
        provider_registry._providers.clear()  # noqa: SLF001
        provider_registry._provider_order.clear()  # noqa: SLF001
        try:
            build_default_tool_registry()
            self.assertEqual(
                search_plugin.list_provider_ids(),
                (
                    "tavily",
                    "brave",
                    "serpapi",
                    "serper",
                    "tinyfish",
                    "firecrawl",
                    "duckduckgo",
                ),
            )
        finally:
            provider_registry._providers.clear()  # noqa: SLF001
            provider_registry._provider_order.clear()  # noqa: SLF001

    def test_model_provider_specs_fails_closed_when_canonical_exposure_empty(
        self,
    ) -> None:
        registry = ToolRegistry([_UnmappedTool()])
        with self.assertRaises(RuntimeError) as context:
            registry.model_provider_specs()
        self.assertIn("Canonical model tool exposure is empty", str(context.exception))

    def test_model_provider_specs_can_opt_in_to_legacy_fallback_via_env(self) -> None:
        registry = ToolRegistry([_UnmappedTool()])
        with mock.patch.dict(
            os.environ,
            {"OPENMINION_ALLOW_MODEL_EXPOSURE_PROVIDER_FALLBACK": "1"},
            clear=False,
        ):
            specs = registry.model_provider_specs()
        self.assertEqual(len(specs), 1)
        self.assertEqual(specs[0].name, "custom.unmapped")

    def test_execute_calls_supports_openminion_tool_toolspec(self) -> None:
        from openminion.modules.tool.registry import ToolSpec

        registry = ToolRegistry([])
        registry.add(
            ToolSpec(
                name="echo.toolspec",
                args_model=_EchoArgs,
                min_scope="READ_ONLY",
                handler=lambda args, _ctx: {
                    "ok": True,
                    "content": f"echo:{args['name']}",
                    "verified": True,
                    "data": {"name": args["name"]},
                },
            )
        )

        batch = registry.execute_calls(
            [ProviderToolCall(name="echo.toolspec", arguments={"name": "ok"})],
            context=ToolExecutionContext(
                channel="console", target="test", session_id="tests-toolspec"
            ),
        )
        self.assertEqual(len(batch.results), 1)
        self.assertTrue(batch.results[0].ok)
        self.assertEqual(batch.results[0].content, "echo:ok")
        self.assertEqual(batch.results[0].data.get("name"), "ok")

    def test_model_origin_disables_runtime_direct_for_unmapped_toolspec(self) -> None:
        from openminion.modules.tool.registry import ToolSpec

        registry = ToolRegistry([])
        registry.add(
            ToolSpec(
                name="echo.toolspec",
                args_model=_EchoArgs,
                min_scope="READ_ONLY",
                handler=lambda args, _ctx: {
                    "ok": True,
                    "content": f"echo:{args['name']}",
                    "verified": True,
                    "data": {"name": args["name"]},
                },
            )
        )
        batch = registry.execute_calls(
            [ProviderToolCall(name="echo.toolspec", arguments={"name": "ok"})],
            context=ToolExecutionContext(
                channel="console",
                target="test",
                session_id="tests-toolspec",
                metadata={"tool_call_origin": "model"},
            ),
        )
        self.assertEqual(len(batch.results), 1)
        self.assertFalse(batch.results[0].ok)
        self.assertIn("unknown tool", str(batch.results[0].error))

    def test_model_origin_can_explicitly_enable_runtime_direct(self) -> None:
        from openminion.modules.tool.registry import ToolSpec

        registry = ToolRegistry([])
        registry.add(
            ToolSpec(
                name="echo.toolspec",
                args_model=_EchoArgs,
                min_scope="READ_ONLY",
                handler=lambda args, _ctx: {
                    "ok": True,
                    "content": f"echo:{args['name']}",
                    "verified": True,
                    "data": {"name": args["name"]},
                },
            )
        )
        batch = registry.execute_calls(
            [ProviderToolCall(name="echo.toolspec", arguments={"name": "ok"})],
            context=ToolExecutionContext(
                channel="console",
                target="test",
                session_id="tests-toolspec",
                metadata={
                    "tool_call_origin": "model",
                    "allow_runtime_direct": "true",
                },
            ),
        )
        self.assertEqual(len(batch.results), 1)
        self.assertTrue(batch.results[0].ok)
        self.assertEqual(batch.results[0].content, "echo:ok")

    def test_model_origin_rejects_runtime_alias_even_when_binding_exists(self) -> None:
        from openminion.modules.tool.bootstrap import wire_default_tool_registry_manager

        wire_default_tool_registry_manager()
        registry = ToolRegistry([_WeatherCurrentTool()])
        batch = registry.execute_calls(
            [
                ProviderToolCall(
                    name="weather.openmeteo.current", arguments={"location": "sf"}
                )
            ],
            context=ToolExecutionContext(
                channel="console",
                target="test",
                session_id="tests-weather",
                metadata={"tool_call_origin": "model"},
            ),
        )
        self.assertEqual(len(batch.results), 1)
        self.assertFalse(batch.results[0].ok)
        self.assertIn("unknown tool", str(batch.results[0].error))

    def test_model_origin_accepts_canonical_model_tool_id(self) -> None:
        from openminion.modules.tool.bootstrap import wire_default_tool_registry_manager

        wire_default_tool_registry_manager()
        registry = ToolRegistry([_WeatherCurrentTool()])
        batch = registry.execute_calls(
            [ProviderToolCall(name="weather", arguments={"location": "sf"})],
            context=ToolExecutionContext(
                channel="console",
                target="test",
                session_id="tests-weather",
                metadata={"tool_call_origin": "model"},
            ),
        )
        self.assertEqual(len(batch.results), 1)
        self.assertTrue(batch.results[0].ok)
        self.assertEqual(batch.results[0].content, "weather:sf")

    def test_execute_calls_toolspec_validation_error_is_reported(self) -> None:
        from openminion.modules.tool.registry import ToolSpec

        registry = ToolRegistry([])
        registry.add(
            ToolSpec(
                name="echo.toolspec",
                args_model=_EchoArgs,
                min_scope="READ_ONLY",
                handler=lambda args, _ctx: {
                    "ok": True,
                    "content": f"echo:{args['name']}",
                },
            )
        )

        batch = registry.execute_calls(
            [ProviderToolCall(name="echo.toolspec", arguments={})],
            context=ToolExecutionContext(
                channel="console", target="test", session_id="tests-toolspec"
            ),
        )
        self.assertEqual(len(batch.results), 1)
        self.assertFalse(batch.results[0].ok)
        self.assertIn("invalid tool arguments", batch.results[0].error.lower())
        self.assertNotIn("openminion tools schema", batch.results[0].error)
        self.assertEqual(
            (batch.results[0].data or {}).get("error_code"), "invalid_arguments"
        )
        self.assertEqual(
            (batch.results[0].data or {}).get("reason_code"),
            "tool_arg_validation_failed",
        )

    def test_execute_calls_toolspec_decodes_declared_structured_fields(self) -> None:
        from pydantic import BaseModel

        from openminion.modules.tool.registry import ToolSpec

        class _StructuredArgs(BaseModel):
            options: dict[str, str]
            items: list[str]
            note: str

        registry = ToolRegistry([])
        registry.add(
            ToolSpec(
                name="structured.toolspec",
                args_model=_StructuredArgs,
                min_scope="READ_ONLY",
                handler=lambda args, _ctx: {
                    "ok": True,
                    "content": args["note"],
                    "data": args,
                },
            )
        )

        batch = registry.execute_calls(
            [
                ProviderToolCall(
                    name="structured.toolspec",
                    arguments={
                        "options": '{"mode":"safe"}',
                        "items": '["one","two"]',
                        "note": '["keep","as","text"]',
                    },
                )
            ],
            context=ToolExecutionContext(
                channel="console", target="test", session_id="tests-toolspec"
            ),
        )

        assert batch.results[0].ok is True
        assert batch.results[0].data["options"] == {"mode": "safe"}
        assert batch.results[0].data["items"] == ["one", "two"]
        assert batch.results[0].data["note"] == '["keep","as","text"]'

    def test_execute_calls_toolspec_decodes_union_structured_fields(self) -> None:
        from openminion.modules.tool.registry import ToolSpec
        from openminion.tools.security.schemas import SecurityReportPublishArgs

        registry = ToolRegistry([])
        registry.add(
            ToolSpec(
                name="security.publish_report",
                args_model=SecurityReportPublishArgs,
                min_scope="READ_ONLY",
                handler=lambda args, _ctx: {"ok": True, "data": args},
            )
        )
        evidence_ref = f"artifact://sha256/{'a' * 64}"
        batch = registry.execute_calls(
            [
                ProviderToolCall(
                    name="security.publish_report",
                    arguments={
                        "scope": (
                            '{"target":".","target_revision":"'
                            f"{'b' * 40}"
                            '","objective":"Audit source.",'
                            '"requested_checks":["code"]}'
                        ),
                        "check_evidence": (
                            f"[{json.dumps({'check': 'code', 'evidence_ref': evidence_ref})}]"
                        ),
                        "findings": "[]",
                        "summary": "Audit completed.",
                    },
                )
            ],
            context=ToolExecutionContext(
                channel="console", target="test", session_id="tests-toolspec"
            ),
        )

        assert batch.results[0].ok is True
        assert batch.results[0].data["scope"]["requested_checks"] == ["code"]
        assert (
            batch.results[0].data["check_evidence"][0]["evidence_ref"] == evidence_ref
        )

    def test_execute_calls_toolspec_non_object_arguments_report_contract_payload(
        self,
    ) -> None:
        from openminion.modules.tool.registry import ToolSpec

        registry = ToolRegistry([])
        registry.add(
            ToolSpec(
                name="echo.toolspec",
                args_model=_EchoArgs,
                min_scope="READ_ONLY",
                handler=lambda args, _ctx: {
                    "ok": True,
                    "content": f"echo:{args['name']}",
                },
            )
        )

        batch = registry.execute_calls(
            [ProviderToolCall(name="echo.toolspec", arguments="not-an-object")],
            context=ToolExecutionContext(
                channel="console", target="test", session_id="tests-toolspec"
            ),
        )
        self.assertEqual(len(batch.results), 1)
        self.assertFalse(batch.results[0].ok)
        self.assertIn("invalid tool arguments", batch.results[0].error.lower())
        self.assertEqual(
            (batch.results[0].data or {}).get("error_code"), "invalid_arguments"
        )
        self.assertEqual(
            (batch.results[0].data or {}).get("reason_code"),
            "tool_arg_validation_failed",
        )

    def test_provider_specs_include_toolspec_schema(self) -> None:
        from openminion.modules.tool.registry import ToolSpec

        registry = ToolRegistry([])
        registry.add(
            ToolSpec(
                name="echo.toolspec",
                args_model=_EchoArgs,
                min_scope="READ_ONLY",
                handler=lambda args, _ctx: {
                    "ok": True,
                    "content": f"echo:{args['name']}",
                },
            )
        )

        specs = {item.name: item for item in registry.provider_specs()}
        self.assertIn("echo.toolspec", specs)
        params = specs["echo.toolspec"].parameters
        self.assertIsInstance(params, dict)
        self.assertEqual(params.get("type"), "object")
        self.assertIn("name", (params.get("properties") or {}))

    def test_execute_calls_unwraps_nested_tool_envelope_arguments(self) -> None:
        from openminion.modules.tool.registry import ToolSpec

        registry = ToolRegistry([])
        registry.add(
            ToolSpec(
                name="echo.toolspec",
                args_model=_EchoArgs,
                min_scope="READ_ONLY",
                handler=lambda args, _ctx: {
                    "ok": True,
                    "content": f"echo:{args['name']}",
                },
            )
        )

        nested_call = ProviderToolCall(
            name="echo.toolspec",
            arguments={
                "name": "echo.toolspec",
                "arguments": {"name": "nested-ok"},
            },
        )
        batch = registry.execute_calls(
            [nested_call],
            context=ToolExecutionContext(
                channel="console", target="test", session_id="tests-toolspec"
            ),
        )
        self.assertEqual(len(batch.results), 1)
        self.assertTrue(batch.results[0].ok)
        self.assertEqual(batch.results[0].content, "echo:nested-ok")

    def test_execute_calls_honors_depends_on_ordering(self) -> None:
        _DagTool.execution_log = []
        registry = ToolRegistry([_DagTool()])
        batch = registry.execute_calls(
            [
                ProviderToolCall(
                    name="dag.echo",
                    id="c",
                    depends_on=["a", "b"],
                    arguments={"label": "c"},
                ),
                ProviderToolCall(name="dag.echo", id="a", arguments={"label": "a"}),
                ProviderToolCall(name="dag.echo", id="b", arguments={"label": "b"}),
            ],
            context=ToolExecutionContext(
                channel="console", target="test", session_id="tests-dag"
            ),
        )
        self.assertEqual(len(batch.results), 3)
        self.assertTrue(all(item.ok for item in batch.results))
        self.assertEqual(_DagTool.execution_log, ["a", "b", "c"])

    def test_execute_calls_depends_on_cycle_reports_error(self) -> None:
        _DagTool.execution_log = []
        registry = ToolRegistry([_DagTool()])
        batch = registry.execute_calls(
            [
                ProviderToolCall(
                    name="dag.echo",
                    id="a",
                    depends_on=["b"],
                    arguments={"label": "a"},
                ),
                ProviderToolCall(
                    name="dag.echo",
                    id="b",
                    depends_on=["a"],
                    arguments={"label": "b"},
                ),
            ],
            context=ToolExecutionContext(
                channel="console", target="test", session_id="tests-dag"
            ),
        )
        self.assertEqual(len(batch.results), 2)
        self.assertTrue(all(not item.ok for item in batch.results))
        self.assertTrue(
            all(
                (item.data or {}).get("reason_code") == "DEPENDENCY_CYCLE"
                for item in batch.results
            )
        )
        self.assertEqual(_DagTool.execution_log, [])

    def test_execute_calls_skips_when_dependency_failed(self) -> None:
        _DagTool.execution_log = []
        registry = ToolRegistry([_DagTool()])
        batch = registry.execute_calls(
            [
                ProviderToolCall(
                    name="dag.echo",
                    id="a",
                    arguments={"label": "a", "fail": True},
                ),
                ProviderToolCall(
                    name="dag.echo",
                    id="b",
                    depends_on=["a"],
                    arguments={"label": "b"},
                ),
            ],
            context=ToolExecutionContext(
                channel="console", target="test", session_id="tests-dag"
            ),
        )
        self.assertEqual(len(batch.results), 2)
        self.assertFalse(batch.results[0].ok)
        self.assertFalse(batch.results[1].ok)
        self.assertEqual(
            (batch.results[1].data or {}).get("reason_code"), "DEPENDENCY_FAILED"
        )
        self.assertIn("failed dependency", batch.results[1].error.lower())
        self.assertEqual(_DagTool.execution_log, ["a"])

    def test_execute_calls_rejects_duplicate_call_ids(self) -> None:

        _DagTool.execution_log = []
        registry = ToolRegistry([_DagTool()])
        batch = registry.execute_calls(
            [
                ProviderToolCall(
                    name="dag.echo",
                    id="dup",
                    arguments={"label": "first"},
                ),
                ProviderToolCall(
                    name="dag.echo",
                    id="dup",
                    arguments={"label": "second"},
                ),
            ],
            context=ToolExecutionContext(
                channel="console", target="test", session_id="tests-dag-dup"
            ),
        )
        self.assertEqual(len(batch.results), 2)

        self.assertTrue(batch.results[0].ok)
        self.assertEqual(batch.results[0].content, "first")

        duplicate_result = batch.results[1]
        self.assertFalse(duplicate_result.ok)
        duplicate_data = duplicate_result.data or {}
        self.assertEqual(duplicate_data.get("reason_code"), "DUPLICATE_CALL_ID")
        self.assertEqual(duplicate_data.get("error_code"), "invalid_dependency_graph")
        self.assertEqual(duplicate_data.get("duplicate_call_id"), "dup")
        self.assertIn("duplicate tool call id", duplicate_result.error.lower())

        self.assertEqual(_DagTool.execution_log, ["first"])

    def test_execute_calls_rejects_duplicate_call_ids_with_depends_on_present(
        self,
    ) -> None:
        _DagTool.execution_log = []
        registry = ToolRegistry([_DagTool()])
        batch = registry.execute_calls(
            [
                ProviderToolCall(
                    name="dag.echo",
                    id="dup",
                    arguments={"label": "first"},
                ),
                ProviderToolCall(
                    name="dag.echo",
                    id="dup",
                    depends_on=["dup"],
                    arguments={"label": "second"},
                ),
            ],
            context=ToolExecutionContext(
                channel="console", target="test", session_id="tests-dag-dup-dep"
            ),
        )
        self.assertEqual(len(batch.results), 2)
        self.assertTrue(batch.results[0].ok)
        self.assertFalse(batch.results[1].ok)
        duplicate_data = batch.results[1].data or {}
        self.assertEqual(duplicate_data.get("reason_code"), "DUPLICATE_CALL_ID")
        self.assertEqual(duplicate_data.get("error_code"), "invalid_dependency_graph")
        self.assertEqual(duplicate_data.get("duplicate_call_id"), "dup")
        self.assertEqual(_DagTool.execution_log, ["first"])


class BrowserPinchtabToolRegistryTests(unittest.TestCase):
    def test_browser_tool_available_in_registry(self) -> None:
        registry = build_default_tool_registry()
        names = {spec.name for spec in registry.provider_specs()}
        self.assertIn("browser", names)

    def test_browser_pinchtab_provider_registered(self) -> None:
        from openminion.tools.browser.tool import provider_registry

        build_default_tool_registry()
        providers = provider_registry().list_provider_ids()
        self.assertIn("pinchtab", providers)

    def test_browser_pinchtab_legacy_tools_not_registered_by_default(self) -> None:
        registry = build_default_tool_registry()
        names = {spec.name for spec in registry.provider_specs()}
        pinchtab_tools = [n for n in names if n.startswith("browser.pinchtab.")]
        self.assertEqual(pinchtab_tools, [])


class BrowserGenericToolRegistryTests(unittest.TestCase):
    def test_provider_neutral_browser_tool_registered_when_module_available(
        self,
    ) -> None:
        try:
            import openminion.tools.browser  # noqa: F401
        except ImportError:
            self.skipTest("openminion.tools.browser module not available")

        registry = build_default_tool_registry()
        names = {spec.name for spec in registry.provider_specs()}
        self.assertIn("browser", names)

    def test_provider_neutral_browser_daemon_ensure_accepts_playwright_provider(
        self,
    ) -> None:
        try:
            import openminion.tools.browser  # noqa: F401
            import openminion.tools.browser.providers.playwright  # noqa: F401
        except ImportError:
            self.skipTest("browser tool modules not available")

        script = """
import json
from openminion.modules.tool import build_default_tool_registry
from openminion.modules.tool.base import ToolExecutionContext

registry = build_default_tool_registry()
tool = registry.get("browser")
result = tool.execute(
    {"op": "daemon.ensure", "provider": "playwright"},
    ToolExecutionContext(channel="test", target="test"),
)
print(json.dumps({"ok": result.ok, "error": result.error, "data": result.data}))
"""
        env = dict(os.environ)
        env["PYTHONPATH"] = "src"
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=os.getcwd(),
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        lines = [line for line in completed.stdout.splitlines() if line.strip()]
        self.assertTrue(lines)
        payload = json.loads(lines[-1])
        self.assertNotIn("TypeError", str(payload.get("error", "")))
        self.assertNotIn("takes 1 positional argument", str(payload.get("error", "")))


class BrowserPlaywrightToolRegistryTests(unittest.TestCase):
    def test_browser_playwright_legacy_tools_not_registered(self) -> None:
        registry = build_default_tool_registry()
        names = {spec.name for spec in registry.provider_specs()}
        playwright_tools = [n for n in names if n.startswith("browser.playwright.")]
        self.assertEqual(
            playwright_tools,
            [],
            "browser.playwright.* tools should not be model-facing",
        )

    def test_browser_playwright_provider_registered_with_browser_core(self) -> None:
        from openminion.tools.browser.tool import provider_registry

        build_default_tool_registry()
        providers = provider_registry().list_provider_ids()
        self.assertIn("playwright", providers)

    def test_browser_tools_are_indexed_under_browser_category(self) -> None:
        registry = build_default_tool_registry()
        browser_tools = registry.tools_by_category("browser")
        self.assertIn("browser", browser_tools)


class ReactionsToolRegistryTests(unittest.TestCase):
    def test_reactions_tools_available_in_registry(self) -> None:
        try:
            import openminion.tools.reaction  # noqa: F401
        except ImportError:
            self.skipTest("openminion.tools.reaction module not available")

        registry = build_default_tool_registry()
        names = {spec.name for spec in registry.provider_specs()}
        self.assertIn("reactions.set", names)
        self.assertIn("reactions.list", names)


def test_registration_debug_report_ok_semantics_match_required_failures() -> None:
    report = build_default_tool_registry_debug_report()
    required_failures = list(report.get("required_failures", []) or [])
    assert report.get("ok") is (len(required_failures) == 0)


def test_registration_debug_report_contract_shape() -> None:
    report = build_default_tool_registry_debug_report()

    assert "bootstrap_records" in report
    assert "required_failures" in report
    assert "registry_snapshot" in report

    records = list(report.get("bootstrap_records", []) or [])
    assert records
    first_record = records[0]
    for key in (
        "kind",
        "module_name",
        "label",
        "required",
        "gate",
        "enabled",
        "status",
        "added_runtime_tools",
        "error",
    ):
        assert key in first_record

    snapshot = report["registry_snapshot"]
    manager = snapshot.get("manager", {})
    for key in (
        "runtime_tool_count",
        "model_provider_spec_count",
        "runtime_tools",
        "untracked_runtime_tools",
    ):
        assert key in snapshot
    for key in (
        "runtime_binding_count",
        "unresolved_runtime_binding_ids",
        "runtime_bindings",
    ):
        assert key in manager


def test_temporary_registration_scope_preserves_cross_thread_isolation() -> None:
    registry = ToolRegistry()
    started = threading.Event()
    finished = threading.Event()

    def unrelated_read() -> dict[str, object]:
        started.set()
        result = registry.list()
        finished.set()
        return result

    pool = ThreadPoolExecutor(max_workers=2)
    try:
        with registry.temporary_registration_scope():
            owner = pool.submit(copy_context().run, registry.list)
            assert owner.result(timeout=1) == {}
            unrelated = pool.submit(unrelated_read)
            assert started.wait(timeout=1)
            assert not finished.wait(timeout=0.05)
        assert unrelated.result(timeout=1) == {}
    finally:
        pool.shutdown(wait=True)


@pytest.mark.parametrize(
    ("inherited", "acquired", "unwind", "marker_failure"),
    [
        (False, True, None, None),
        (False, True, asyncio.CancelledError, None),
        (True, True, None, None),
        (True, True, RuntimeError, None),
        (True, False, None, None),
        (False, True, None, "set"),
        (False, True, None, "reset"),
    ],
)
def test_temporary_registration_scope_requires_lock_ownership(
    inherited, acquired, unwind, marker_failure, monkeypatch
):
    class FiniteLock:
        def __init__(self):
            self.requests = []
            self.releases = 0

        def acquire(self, blocking=True):
            self.requests.append(blocking)
            return acquired

        def release(self):
            self.releases += 1

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, *_args):
            self.release()

    marker_error = KeyboardInterrupt(f"marker {marker_failure} interrupted")

    class FiniteMarker:
        def get(self):
            return _TEMPORARY_REGISTRATION_OWNER.get()

        def set(self, owner):
            if marker_failure == "set":
                raise marker_error
            return _TEMPORARY_REGISTRATION_OWNER.set(owner)

        def reset(self, token):
            if marker_failure == "reset":
                raise marker_error
            _TEMPORARY_REGISTRATION_OWNER.reset(token)

    registry = ToolRegistry()
    lock = FiniteLock()
    registry._temporary_registration_lock = lock
    previous = id(registry) if inherited else None
    token = _TEMPORARY_REGISTRATION_OWNER.set(previous)
    monkeypatch.setattr(
        "openminion.modules.tool.registry._TEMPORARY_REGISTRATION_OWNER", FiniteMarker()
    )
    entered = []
    try:

        def enter_scope():
            with registry.temporary_registration_scope():
                entered.append(True)
                assert _TEMPORARY_REGISTRATION_OWNER.get() == id(registry)
                if unwind is not None:
                    raise unwind("scope unwound")

        if marker_failure is not None:
            with pytest.raises(KeyboardInterrupt) as exc_info:
                enter_scope()
            assert exc_info.value is marker_error
        elif not acquired:
            with pytest.raises(RuntimeError, match="cross-thread.*separate runtime"):
                enter_scope()
        elif unwind is not None:
            with pytest.raises(unwind, match="scope unwound"):
                enter_scope()
        else:
            enter_scope()
        assert entered == ([] if not acquired or marker_failure == "set" else [True])
        assert lock.requests == [not inherited]
        assert lock.releases == int(acquired)
        if marker_failure == "set":
            assert registry._tools == {}, "marker setup failure left registered tools"
        expected_owner = id(registry) if marker_failure == "reset" else previous
        assert _TEMPORARY_REGISTRATION_OWNER.get() == expected_owner
    finally:
        _TEMPORARY_REGISTRATION_OWNER.reset(token)
