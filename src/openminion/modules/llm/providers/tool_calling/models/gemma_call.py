import json
import re
from typing import Any, Iterable

from openminion.modules.llm.config import resolve_model_family
from openminion.modules.llm.providers.base import ProviderToolCall
from openminion.modules.llm.providers.tool_calling.base import (
    ERROR_INVALID_TOOL_ARGUMENTS,
    ToolCallParseError,
    ToolCallParseResult,
)
from openminion.modules.llm.providers.tool_calling.contracts import (
    _normalize_allowed_tool_names,
    _resolve_allowed_tool_name,
)

# Contract for Gemma 4 text tool calls (shape taken from google/gemma-4-31b-it
# replies captured in #1141). A reply that starts with Gemma call syntax is owned
# by this parser: it is promoted only if the whole reply is one or more calls,
#   [<|tool_call>]call:NAME{key: value, ...}[<tool_call|>]
#   [<|tool_call>]call:NAME(key=value, ...)[<tool_call|>]
# with both wrapper markers or neither. Otherwise it is rejected with an error so
# no later fallback parser promotes a fragment of it. Values are JSON numbers,
# true/false/null, lists, nested objects or strings: "..." (JSON escapes),
# '...' (JSON escapes plus \') or <|"|>...<|"|> (literal).
_GEMMA_WRAP_OPEN = "<|tool_call>"
_GEMMA_WRAP_CLOSE = "<tool_call|>"
_GEMMA_QUOTE_TOKEN = '<|"|>'
_GEMMA_MAX_DEPTH = 32
_GEMMA_CALL_NAME_RE = re.compile(r"call:([\w.\-]+)")
_GEMMA_LEADING_CALL_RE = re.compile(r"\s*(?:<\|tool_call>\s*)?call:([\w.\-]+)\s*[{(]")
_GEMMA_KEY_RE = re.compile(r"[A-Za-z_][\w.\-]*")
_GEMMA_NUMBER_RE = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")
_GEMMA_LITERALS: dict[str, Any] = {"true": True, "false": False, "null": None}
_GEMMA_CLOSERS = {"{": "}", "(": ")"}


def is_gemma_model(model_name: str | None, model_family: str = "") -> bool:
    from openminion.modules.llm.providers.behavior.constants import (
        GEMMA_MODEL_FAMILY,
    )

    family: str = model_family or resolve_model_family(str(model_name or ""))
    return family == str(GEMMA_MODEL_FAMILY)


def starts_with_gemma_call(text: str) -> bool:
    return _GEMMA_LEADING_CALL_RE.match(text) is not None


class _GemmaCallError(ValueError):
    pass


class _GemmaCallReader:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.depth = 0

    def _skip_ws(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def _startswith(self, token: str) -> bool:
        return self.text.startswith(token, self.pos)

    def _expect(self, token: str) -> None:
        self._skip_ws()
        if not self._startswith(token):
            raise _GemmaCallError(f"expected {token!r}")
        self.pos += len(token)

    def read_calls(self) -> list[tuple[str, dict[str, Any]]]:
        calls = []
        self._skip_ws()
        while self.pos < len(self.text):
            wrapped = self._startswith(_GEMMA_WRAP_OPEN)
            if wrapped:
                self.pos += len(_GEMMA_WRAP_OPEN)
                self._skip_ws()
            match = _GEMMA_CALL_NAME_RE.match(self.text, self.pos)
            if match is None:
                raise _GemmaCallError("expected call:NAME")
            self.pos = match.end()
            self._skip_ws()
            opener = self.text[self.pos : self.pos + 1]
            if opener not in _GEMMA_CLOSERS:
                raise _GemmaCallError("expected '{' or '('")
            calls.append((match.group(1), self._read_mapping(opener)))
            if wrapped:
                self._expect(_GEMMA_WRAP_CLOSE)
            self._skip_ws()
        if not calls:
            raise _GemmaCallError("no call")
        return calls

    def _read_mapping(self, opener: str) -> dict[str, Any]:
        closer = _GEMMA_CLOSERS[opener]
        separator = ":" if opener == "{" else "="
        self.pos += 1
        result: dict[str, Any] = {}
        self._skip_ws()
        if self._startswith(closer):
            self.pos += 1
            return result
        while True:
            key = self._read_key()
            if key in result:
                raise _GemmaCallError(f"duplicate key {key!r}")
            self._expect(separator)
            result[key] = self._read_value()
            self._skip_ws()
            if self._startswith(closer):
                self.pos += 1
                return result
            self._expect(",")

    def _read_list(self) -> list[Any]:
        self.pos += 1
        result: list[Any] = []
        self._skip_ws()
        if self._startswith("]"):
            self.pos += 1
            return result
        while True:
            result.append(self._read_value())
            self._skip_ws()
            if self._startswith("]"):
                self.pos += 1
                return result
            self._expect(",")

    def _read_key(self) -> str:
        self._skip_ws()
        if self._starts_string():
            return self._read_string()
        match = _GEMMA_KEY_RE.match(self.text, self.pos)
        if match is None:
            raise _GemmaCallError("expected key")
        self.pos = match.end()
        return match.group(0)

    def _read_value(self) -> Any:
        self._skip_ws()
        if self._startswith("{") or self._startswith("["):
            self.depth += 1
            if self.depth > _GEMMA_MAX_DEPTH:
                raise _GemmaCallError("nesting too deep")
            value = (
                self._read_mapping("{") if self._startswith("{") else self._read_list()
            )
            self.depth -= 1
            return value
        if self._starts_string():
            return self._read_string()
        number = _GEMMA_NUMBER_RE.match(self.text, self.pos)
        if number is not None:
            self.pos = number.end()
            try:
                return json.loads(number.group(0))
            except ValueError as exc:
                raise _GemmaCallError("number out of range") from exc
        for literal, value in _GEMMA_LITERALS.items():
            if self._startswith(literal):
                self.pos += len(literal)
                return value
        raise _GemmaCallError("expected value")

    def _starts_string(self) -> bool:
        return any(map(self._startswith, (_GEMMA_QUOTE_TOKEN, '"', "'")))

    def _read_string(self) -> str:
        if self._startswith(_GEMMA_QUOTE_TOKEN):
            start = self.pos + len(_GEMMA_QUOTE_TOKEN)
            end = self.text.find(_GEMMA_QUOTE_TOKEN, start)
            if end < 0:
                raise _GemmaCallError("unterminated string")
            self.pos = end + len(_GEMMA_QUOTE_TOKEN)
            return self.text[start:end]
        quote = self.text[self.pos]
        self.pos += 1
        body: list[str] = []
        while self.pos < len(self.text):
            char = self.text[self.pos]
            self.pos += 1
            if char == quote:
                try:
                    return str(json.loads('"' + "".join(body) + '"'))
                except json.JSONDecodeError as exc:
                    raise _GemmaCallError("invalid string escape") from exc
            if char == "\\" and self.pos < len(self.text):
                escaped = self.text[self.pos]
                self.pos += 1
                body.append("'" if quote == escaped == "'" else "\\" + escaped)
            elif char == '"':
                body.append('\\"')
            else:
                body.append(char)
        raise _GemmaCallError("unterminated string")


class GemmaCallToolCallParser:
    name = "gemma_call"

    def parse_text(
        self,
        text: str,
        *,
        allowed_tool_names: Iterable[str] | None = None,
    ) -> ToolCallParseResult:
        leading = _GEMMA_LEADING_CALL_RE.match(text)
        if leading is None:
            return ToolCallParseResult()
        metadata: dict[str, Any] = {
            "fallback_parse_mode": self.name,
            "fallback_tool_name_raw": leading.group(1),
        }
        try:
            calls = _GemmaCallReader(text).read_calls()
        except _GemmaCallError as exc:
            return _rejected(metadata, "malformed_json_args", str(exc))

        allowed = _normalize_allowed_tool_names(allowed_tool_names)
        parsed: list[ProviderToolCall] = []
        for name, args in calls:
            resolved_name = _resolve_allowed_tool_name(
                name,
                allowed_tool_names=allowed,
                arguments=args,
            )
            if not resolved_name:
                return _rejected(metadata, "tool_not_allowed", name)
            parsed.append(
                ProviderToolCall(
                    id="",
                    name=resolved_name,
                    arguments=args,
                    source="fallback",
                )
            )
        metadata["fallback_tool_name_normalized"] = parsed[0].name
        return ToolCallParseResult(calls=parsed, metadata=metadata)


def _rejected(
    metadata: dict[str, Any], reason: str, detail: str
) -> ToolCallParseResult:
    metadata["fallback_rejected_reason"] = reason
    return ToolCallParseResult(
        errors=[
            ToolCallParseError(
                code=ERROR_INVALID_TOOL_ARGUMENTS,
                message=f"rejected Gemma tool call: {detail}",
            )
        ],
        metadata=metadata,
    )
