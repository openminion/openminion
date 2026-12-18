from typing import Any


def create_safety_adapter(mode: str = "auto", *, audit_log: Any | None = None) -> Any:
    del mode
    from openminion.modules.brain.runtime.safety import SafetyService

    return SafetyService(audit_log=audit_log)
