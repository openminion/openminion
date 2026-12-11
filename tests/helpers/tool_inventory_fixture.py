"""Real tool registrations for tool inventory metadata controls."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from openminion.modules.tool.base import (
    Tool,
    ToolExecutionContext,
    ToolExecutionPolicy,
    ToolExecutionResult,
)
from openminion.modules.tool.contracts import (
    ModelToolDef,
    RuntimeBindingDef,
    ToolBindingManifest,
)
from openminion.modules.tool.registry import ToolRegistry
from openminion.modules.tool.registry.catalog import ToolSpec
from openminion.modules.tool.runtime.manager import ToolRegistryManager

MODEL_WRITE = "plugin.inventory.write"
MODEL_INSPECT = "plugin.inventory.inspect"
RUNTIME_WRITE = "inventory_write"
RUNTIME_INSPECT = "inventory_inspect"


class _Args(BaseModel):
    value: str = ""


class _InspectTool(Tool):
    name = RUNTIME_INSPECT
    description = "Inspect inventory metadata"
    policy = ToolExecutionPolicy(risk="low", budget_cost=2)

    def execute(
        self, arguments: dict[str, Any], context: ToolExecutionContext
    ) -> ToolExecutionResult:
        del arguments, context
        return ToolExecutionResult(tool_name=self.name, ok=True, content="ok")


def build_inventory_registry() -> ToolRegistry:
    manager = ToolRegistryManager()
    manager.register_manifest(
        ToolBindingManifest(
            module_id="inventory_metadata",
            model_tools=(
                ModelToolDef(MODEL_WRITE, "Write inventory metadata", {}),
                ModelToolDef(MODEL_INSPECT, "Inspect inventory metadata", {}),
            ),
            runtime_bindings=(
                RuntimeBindingDef(
                    "runtime.plugin.inventory.write", MODEL_WRITE, (RUNTIME_WRITE,)
                ),
                RuntimeBindingDef(
                    "runtime.plugin.inventory.inspect",
                    MODEL_INSPECT,
                    (RUNTIME_INSPECT,),
                ),
            ),
        )
    )
    manager.compile()
    registry = ToolRegistry()
    registry.bind_registry_manager(manager)
    registry.add(
        ToolSpec(
            name=RUNTIME_WRITE,
            args_model=_Args,
            min_scope="WRITE_SAFE",
            handler=lambda _args, _ctx: {},
            description="Write inventory metadata",
            dangerous=True,
            idempotent=False,
            sandbox_kind="process",
        )
    )
    registry.register(_InspectTool())
    return registry
