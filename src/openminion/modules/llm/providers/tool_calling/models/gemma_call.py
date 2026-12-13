import re
from typing import Any, Iterable

from openminion.modules.llm.providers.base import ProviderToolCall
from openminion.modules.llm.providers.tool_calling.base import ToolCallParseResult
from openminion.modules.llm.providers.tool_calling.contracts import (
    _normalize_allowed_tool_names,
    _resolve_allowed_tool_name,
)

# Gemma 4 writes text tool calls as `<|tool_call>call:NAME{key:value,...}<tool_call|>`;
# strings may be wrapped in `<|"|>` tokens, or in plain quotes once decoded.
_GEMMA_WRAPPED_CALL_RE = re.compile(r"<\|tool_call>\s*call:(?P<name>[\w.\-]+)\s*\{")
_GEMMA_BARE_CALL_RE = re.compile(r"\s*call:(?P<name>[\w.\-]+)\s*\{")
_GEMMA_QUOTE_TOKEN = '<|"|>'
_GEMMA_BARE_KEY_RE = re.compile(r"[\w.\-]+")
_GEMMA_BARE_VALUE_END_RE = re.compile(r"[,}\]]")
_GEMMA_LITERALS: dict[str, Any] = {
    "true": True,
    "false": False,
    "null": None,
    "none": None,
}


class _GemmaArgsError(ValueError):
    pass


class _GemmaArgsReader:
    def __init__(self, text: str, pos: int) -> None:
        self.text = text
        self.pos = pos

    def _skip_ws(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def _peek(self) -> str:
        self._skip_ws()
        if self.pos >= len(self.text):
            raise _GemmaArgsError("unexpected end of call")
        return self.text[self.pos]

    def read_object(self) -> dict[str, Any]:
        self.pos += 1
        result: dict[str, Any] = {}
        if self._peek() == "}":
            self.pos += 1
            return result
        while True:
            key = self._read_key()
            if self._peek() != ":":
                raise _GemmaArgsError("expected ':'")
            self.pos += 1
            result[key] = self._read_value()
            separator = self._peek()
            self.pos += 1
            if separator == "}":
                return result
            if separator != ",":
                raise _GemmaArgsError("expected ',' or '}'")

    def _read_list(self) -> list[Any]:
        self.pos += 1
        result: list[Any] = []
        if self._peek() == "]":
            self.pos += 1
            return result
        while True:
            result.append(self._read_value())
            separator = self._peek()
            self.pos += 1
            if separator == "]":
                return result
            if separator != ",":
                raise _GemmaArgsError("expected ',' or ']'")

    def _read_key(self) -> str:
        if self._peek() in "\"'" or self.text.startswith(_GEMMA_QUOTE_TOKEN, self.pos):
            return self._read_string()
        match = _GEMMA_BARE_KEY_RE.match(self.text, self.pos)
        if match is None:
            raise _GemmaArgsError("expected key")
        self.pos = match.end()
        return match.group(0)

    def _read_value(self) -> Any:
        char = self._peek()
        if char == "{":
            return self.read_object()
        if char == "[":
            return self._read_list()
        if char in "\"'" or self.text.startswith(_GEMMA_QUOTE_TOKEN, self.pos):
            return self._read_string()
        end_match = _GEMMA_BARE_VALUE_END_RE.search(self.text, self.pos)
        end = end_match.start() if end_match else len(self.text)
        token = self.text[self.pos : end].strip()
        self.pos = end
        if token.lower() in _GEMMA_LITERALS:
            return _GEMMA_LITERALS[token.lower()]
        for number_type in (int, float):
            try:
                return number_type(token)
            except ValueError:
                pass
        return token

    def _read_string(self) -> str:
        if self.text.startswith(_GEMMA_QUOTE_TOKEN, self.pos):
            start = self.pos + len(_GEMMA_QUOTE_TOKEN)
            end = self.text.find(_GEMMA_QUOTE_TOKEN, start)
            if end < 0:
                raise _GemmaArgsError("unterminated string")
            self.pos = end + len(_GEMMA_QUOTE_TOKEN)
            return self.text[start:end]
        quote = self.text[self.pos]
        self.pos += 1
        chars: list[str] = []
        while self.pos < len(self.text):
            char = self.text[self.pos]
            self.pos += 1
            if char == "\\" and self.pos < len(self.text):
                chars.append(self.text[self.pos])
                self.pos += 1
            elif char == quote:
                return "".join(chars)
            else:
                chars.append(char)
        raise _GemmaArgsError("unterminated string")


class GemmaCallToolCallParser:
    name = "gemma_call"

    def parse_text(
        self,
        text: str,
        *,
        allowed_tool_names: Iterable[str] | None = None,
    ) -> ToolCallParseResult:
        raw = text.strip()
        matches = list(_GEMMA_WRAPPED_CALL_RE.finditer(raw))
        if not matches:
            bare_match = _GEMMA_BARE_CALL_RE.match(raw)
            matches = [bare_match] if bare_match else []
        if not matches:
            return ToolCallParseResult()

        allowed = _normalize_allowed_tool_names(allowed_tool_names)
        parsed: list[ProviderToolCall] = []
        raw_name = matches[0].group("name")
        for match in matches:
            reader = _GemmaArgsReader(raw, match.end() - 1)
            try:
                args = reader.read_object()
            except _GemmaArgsError:
                return ToolCallParseResult(
                    metadata={
                        "fallback_parse_mode": self.name,
                        "fallback_tool_name_raw": raw_name,
                        "fallback_rejected_reason": "malformed_json_args",
                    }
                )
            resolved_name = _resolve_allowed_tool_name(
                match.group("name"),
                allowed_tool_names=allowed,
                arguments=args,
            )
            if resolved_name:
                parsed.append(
                    ProviderToolCall(
                        id="",
                        name=resolved_name,
                        arguments=args,
                        source="fallback",
                    )
                )

        metadata: dict[str, Any] = {
            "fallback_parse_mode": self.name,
            "fallback_tool_name_raw": raw_name,
        }
        if not parsed:
            metadata["fallback_rejected_reason"] = "tool_not_allowed"
            return ToolCallParseResult(metadata=metadata)
        metadata["fallback_tool_name_normalized"] = parsed[0].name
        return ToolCallParseResult(calls=parsed, metadata=metadata)
