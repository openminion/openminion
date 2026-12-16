import json
import socket
import time
import uuid
from functools import partial
from typing import Any, Dict, Mapping
from urllib import error as urllib_error
from urllib import request as urllib_request

from openminion.modules.runtime.sync import remaining_turn_timeout
from openminion.base.config.env import EnvironmentConfig, resolve_environment_config
from openminion.modules.llm.constants import DEFAULT_HTTP_USER_AGENT
from ...errors import LLMCtlError
from .client import ProviderHTTPClient
from .curl import curl_json_post
from .debug import (
    llm_debug_max_chars,
    truncate_debug_value,
    write_llm_debug_event,
)
from .error_facts import (
    malformed_response_facts,
    openai_error_facts,
    openai_error_message,
)
from .payload import SerializedJSONPayload, serialize_json_payload
from .telemetry import (
    elapsed_ms as _elapsed_ms,
    emit_transport_performance as _emit_transport_performance,
    emit_transport_timeout_counter as _emit_transport_timeout_counter,
)
from .trace import trace_http_json_request, trace_http_json_response


def _safe_http_error_body(exc: urllib_error.HTTPError) -> str:
    try:
        return exc.read().decode("utf-8", errors="replace")
    except Exception:
        return "(no response body)"


def _http_error_details(
    exc: urllib_error.HTTPError,
) -> tuple[str, dict[str, Any], str]:
    body = _safe_http_error_body(exc)
    headers = getattr(exc, "headers", None)
    facts = openai_error_facts(
        body,
        status_code=int(exc.code),
        request_id=response_header(headers, "X-Request-ID"),
        retry_after=response_header(headers, "Retry-After"),
    )
    return body, facts, openai_error_message(facts, status_code=int(exc.code))


def _record_malformed_response(
    *,
    trace_metadata: Dict[str, Any] | None,
    provider_name: str,
    url: str,
    status_code: int,
    raw: str,
    error: str,
    transport: str,
    trace_id: str,
    env: EnvironmentConfig,
    write_event: Any,
    parse_error: str = "",
) -> None:
    facts = malformed_response_facts(raw, status_code=status_code, error=error)
    trace_http_json_response(
        trace_metadata=trace_metadata,
        provider_name=provider_name,
        url=url,
        status_code=status_code,
        body_text=json.dumps(facts),
        transport=transport,
        parse_error=parse_error,
        env=env,
    )
    write_event(
        {
            "event": "error",
            "provider": provider_name,
            "trace_id": trace_id,
            "url": url,
            "error": error,
            "response_bytes": facts["response_bytes"],
        }
    )


def with_default_user_agent(headers: Dict[str, str]) -> Dict[str, str]:
    normalized = {str(key): str(value) for key, value in headers.items()}
    for key, value in normalized.items():
        if key.strip().lower() == "user-agent" and value.strip():
            return normalized
    normalized["User-Agent"] = DEFAULT_HTTP_USER_AGENT
    return normalized


def response_header(headers: Any, name: str) -> str:
    if headers is None:
        return ""
    for key, value in headers.items():
        if str(key).strip().lower() == name.strip().lower():
            return str(value or "").strip()
    return ""


def response_request_id(headers: Mapping[str, Any] | None) -> str:
    return response_header(headers, "X-Request-ID")


def _capture_response_request_id(
    response_metadata: Dict[str, str] | None,
    facts: Mapping[str, Any],
) -> str:
    request_id = str(facts.get("request_id") or "").strip()
    if response_metadata is not None and request_id:
        response_metadata["request_id"] = request_id
    return request_id


def _should_use_curl_fallback(reason: str) -> bool:
    lowered = reason.lower()
    return any(
        token in lowered
        for token in (
            "nodename nor servname provided",
            "name or service not known",
            "temporary failure in name resolution",
        )
    )


def _read_http_response(
    request: urllib_request.Request,
    *,
    timeout_seconds: int,
    http_client: ProviderHTTPClient | None,
) -> tuple[int, str, str, int]:
    open_url = http_client.urlopen if http_client else urllib_request.urlopen
    response_open_started = time.perf_counter()
    with open_url(
        request, timeout=remaining_turn_timeout(float(timeout_seconds))
    ) as response:
        response_open_ms = _elapsed_ms(response_open_started)
        status_code = int(getattr(response, "status", 200) or 200)
        request_id = response_request_id(getattr(response, "headers", None))
        raw = response.read().decode("utf-8")
        ctype = ""
        try:
            ctype = (response.headers.get("Content-Type") or "").lower()
        except Exception:  # noqa: BLE001 - header read is best-effort
            ctype = ""
    if ctype.startswith("text/event-stream"):
        # Some OpenAI-compatible gateways stream SSE even when the client did
        # not request streaming. Normalize the SSE envelope to a plain JSON
        # body by taking the last complete chat.completion chunk, so the
        # non-streaming JSON parser below can consume it.
        raw = _sse_to_chat_completion_json(raw)
    return status_code, raw, request_id, response_open_ms


def _sse_to_chat_completion_json(raw: str) -> str:
    best: str | None = None
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[len("data:") :].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("object") == "chat.completion":
            best = payload
    return best if best is not None else raw


def _curl_json_post_fallback(
    *,
    url: str,
    serialized_payload: SerializedJSONPayload,
    headers: Dict[str, str],
    timeout_seconds: int,
    provider_name: str,
    reason: str,
    trace_metadata: Dict[str, Any] | None,
    env: EnvironmentConfig,
    telemetryctl: Any | None,
    emit_performance: Any,
    request_build_ms: int,
    total_started: float,
) -> Dict[str, Any]:
    curl_started = time.perf_counter()
    try:
        response = curl_json_post(
            url=url,
            payload=serialized_payload.payload,
            body_json=serialized_payload.body_json,
            headers=headers,
            timeout_seconds=timeout_seconds,
            provider_name=provider_name,
            reason=reason,
            with_default_user_agent_fn=with_default_user_agent,
            trace_metadata=trace_metadata,
            env=env,
        )
    except LLMCtlError as error:
        status = "error"
        final_reason = error.code
        raise
    else:
        status = "ok"
        final_reason = reason
        return response
    finally:
        emit_performance(
            telemetryctl,
            provider_name=provider_name,
            method="POST",
            status=status,
            request_build_ms=request_build_ms,
            round_trip_ms=_elapsed_ms(curl_started),
            total_ms=_elapsed_ms(total_started),
            request_bytes=serialized_payload.byte_count,
            retry_count=1,
            reason=final_reason,
            transport="curl",
        )


def http_json_get(
    *,
    url: str,
    headers: Dict[str, str],
    timeout_seconds: int,
    provider_name: str,
    trace_metadata: Dict[str, Any] | None = None,
    env: EnvironmentConfig | Mapping[str, object] | None = None,
    telemetryctl: Any | None = None,
    http_client: ProviderHTTPClient | None = None,
    response_metadata: Dict[str, str] | None = None,
) -> Dict[str, Any]:
    total_started = time.perf_counter()
    env_owner = resolve_environment_config(env=env)
    request_build_started = time.perf_counter()
    request_headers = with_default_user_agent(headers)
    if response_metadata is not None:
        response_metadata.clear()
    transport_name = http_client.transport_name if http_client else "urllib"
    emit_performance = partial(
        _emit_transport_performance,
        transport=transport_name,
        trace_metadata=trace_metadata,
    )
    write_event = partial(write_llm_debug_event, env=env_owner)
    trace_id = uuid.uuid4().hex
    max_chars = llm_debug_max_chars(env=env_owner)
    write_event(
        {
            "event": "request",
            "provider": provider_name,
            "trace_id": trace_id,
            "url": url,
            "timeout_seconds": timeout_seconds,
            "method": "GET",
        }
    )
    trace_http_json_request(
        trace_metadata=trace_metadata,
        provider_name=provider_name,
        url=url,
        body_json="",
        payload=None,
        headers=request_headers,
        timeout_seconds=timeout_seconds,
        transport=transport_name,
        method="GET",
        env=env_owner,
    )
    request_obj = urllib_request.Request(
        url,
        headers=request_headers,
        method="GET",
    )
    request_build_ms = _elapsed_ms(request_build_started)
    round_trip_ms: int | None = None
    response_open_ms: int | None = None
    parse_ms: int | None = None
    response_bytes: int | None = None
    try:
        round_trip_started = time.perf_counter()
        status_code, raw, request_id, response_open_ms = _read_http_response(
            request_obj,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
        emit_performance = partial(emit_performance, response_open_ms=response_open_ms)
        if response_metadata is not None and request_id:
            response_metadata["request_id"] = request_id
        round_trip_ms = _elapsed_ms(round_trip_started)
        response_bytes = len(raw.encode("utf-8"))
    except urllib_error.HTTPError as exc:
        detail, error_facts, safe_detail = _http_error_details(exc)
        request_id = _capture_response_request_id(response_metadata, error_facts)
        response_bytes = len(detail.encode("utf-8"))
        trace_http_json_response(
            trace_metadata=trace_metadata,
            provider_name=provider_name,
            url=url,
            status_code=int(getattr(exc, "code", 0) or 0),
            body_text=json.dumps(error_facts),
            transport=transport_name,
            env=env_owner,
        )
        write_event(
            {
                "event": "error",
                "provider": provider_name,
                "trace_id": trace_id,
                "url": url,
                "status": getattr(exc, "code", 0),
                "error": safe_detail[:max_chars],
                **({"request_id": request_id} if request_id else {}),
            }
        )
        if exc.code in {401, 403}:
            emit_performance(
                telemetryctl,
                provider_name=provider_name,
                method="GET",
                status="error",
                request_build_ms=request_build_ms,
                round_trip_ms=round_trip_ms,
                parse_ms=parse_ms,
                total_ms=_elapsed_ms(total_started),
                response_bytes=response_bytes,
                reason=f"http_{exc.code}",
            )
            raise LLMCtlError(
                "AUTH_ERROR",
                f"{provider_name} auth failed: {safe_detail}",
                details={
                    "provider": provider_name,
                    "url": url,
                    **error_facts,
                },
            ) from exc
        if exc.code == 429:
            emit_performance(
                telemetryctl,
                provider_name=provider_name,
                method="GET",
                status="error",
                request_build_ms=request_build_ms,
                round_trip_ms=round_trip_ms,
                parse_ms=parse_ms,
                total_ms=_elapsed_ms(total_started),
                response_bytes=response_bytes,
                reason=f"http_{exc.code}",
            )
            raise LLMCtlError(
                "RATE_LIMITED",
                f"{provider_name} rate limited: {safe_detail}",
                details={
                    "provider": provider_name,
                    "url": url,
                    **error_facts,
                },
            ) from exc
        if exc.code in {408, 504}:
            _emit_transport_timeout_counter(
                telemetryctl,
                provider_name=provider_name,
                method="GET",
                reason=f"http_{exc.code}",
                trace_metadata=trace_metadata,
            )
            emit_performance(
                telemetryctl,
                provider_name=provider_name,
                method="GET",
                status="error",
                request_build_ms=request_build_ms,
                round_trip_ms=round_trip_ms,
                parse_ms=parse_ms,
                total_ms=_elapsed_ms(total_started),
                response_bytes=response_bytes,
                reason=f"http_{exc.code}",
            )
            raise LLMCtlError(
                "TIMEOUT",
                f"{provider_name} timeout: {safe_detail}",
                details={
                    "provider": provider_name,
                    "url": url,
                    **error_facts,
                },
            ) from exc
        emit_performance(
            telemetryctl,
            provider_name=provider_name,
            method="GET",
            status="error",
            request_build_ms=request_build_ms,
            round_trip_ms=round_trip_ms,
            parse_ms=parse_ms,
            total_ms=_elapsed_ms(total_started),
            response_bytes=response_bytes,
            reason=f"http_{exc.code}",
        )
        raise LLMCtlError(
            "PROVIDER_ERROR",
            f"{provider_name} request failed with HTTP {exc.code}: {safe_detail}",
            details={
                "provider": provider_name,
                "url": url,
                **error_facts,
            },
        ) from exc
    except urllib_error.URLError as exc:
        reason = str(exc.reason)
        write_event(
            {
                "event": "error",
                "provider": provider_name,
                "trace_id": trace_id,
                "url": url,
                "error": reason[:max_chars],
            }
        )
        if isinstance(exc.reason, socket.timeout) or "timed out" in reason.lower():
            _emit_transport_timeout_counter(
                telemetryctl,
                provider_name=provider_name,
                method="GET",
                reason=reason,
                trace_metadata=trace_metadata,
            )
            emit_performance(
                telemetryctl,
                provider_name=provider_name,
                method="GET",
                status="error",
                request_build_ms=request_build_ms,
                round_trip_ms=round_trip_ms,
                parse_ms=parse_ms,
                total_ms=_elapsed_ms(total_started),
                reason=reason,
            )
            raise LLMCtlError(
                "TIMEOUT",
                f"{provider_name} request timed out: {reason}",
                details={"provider": provider_name, "url": url},
            ) from exc
        emit_performance(
            telemetryctl,
            provider_name=provider_name,
            method="GET",
            status="error",
            request_build_ms=request_build_ms,
            round_trip_ms=round_trip_ms,
            parse_ms=parse_ms,
            total_ms=_elapsed_ms(total_started),
            reason=reason,
        )
        raise LLMCtlError(
            "PROVIDER_ERROR",
            f"{provider_name} request failed: {reason}",
            details={"provider": provider_name, "url": url},
        ) from exc
    try:
        parse_started = time.perf_counter()
        parsed = json.loads(raw)
        parse_ms = _elapsed_ms(parse_started)
    except json.JSONDecodeError as exc:
        parse_ms = _elapsed_ms(parse_started)
        parse_error = f"{type(exc).__name__}: {exc}"
        _record_malformed_response(
            trace_metadata=trace_metadata,
            provider_name=provider_name,
            url=url,
            status_code=status_code,
            raw=raw,
            error="invalid_json_response",
            transport=transport_name,
            trace_id=trace_id,
            parse_error=parse_error,
            env=env_owner,
            write_event=write_event,
        )
        emit_performance(
            telemetryctl,
            provider_name=provider_name,
            method="GET",
            status="error",
            request_build_ms=request_build_ms,
            round_trip_ms=round_trip_ms,
            parse_ms=parse_ms,
            total_ms=_elapsed_ms(total_started),
            response_bytes=response_bytes,
            reason="invalid_json_response",
        )
        raise LLMCtlError(
            "PROVIDER_ERROR", f"{provider_name} response was not valid JSON"
        ) from exc
    if not isinstance(parsed, dict):
        _record_malformed_response(
            trace_metadata=trace_metadata,
            provider_name=provider_name,
            url=url,
            status_code=status_code,
            raw=raw,
            error="response_not_object",
            transport=transport_name,
            trace_id=trace_id,
            env=env_owner,
            write_event=write_event,
        )
        emit_performance(
            telemetryctl,
            provider_name=provider_name,
            method="GET",
            status="error",
            request_build_ms=request_build_ms,
            round_trip_ms=round_trip_ms,
            parse_ms=parse_ms,
            total_ms=_elapsed_ms(total_started),
            response_bytes=response_bytes,
            reason="response_not_object",
        )
        raise LLMCtlError(
            "PROVIDER_ERROR", f"{provider_name} response was not an object"
        )
    trace_http_json_response(
        trace_metadata=trace_metadata,
        provider_name=provider_name,
        url=url,
        status_code=status_code,
        body_text=raw,
        transport=transport_name,
        parsed_json=parsed,
        env=env_owner,
    )
    write_event(
        {
            "event": "response",
            "provider": provider_name,
            "trace_id": trace_id,
            "url": url,
            "payload": truncate_debug_value(parsed, max_chars),
            **({"request_id": request_id} if request_id else {}),
        }
    )
    emit_performance(
        telemetryctl,
        provider_name=provider_name,
        method="GET",
        status="ok",
        request_build_ms=request_build_ms,
        round_trip_ms=round_trip_ms,
        parse_ms=parse_ms,
        total_ms=_elapsed_ms(total_started),
        response_bytes=response_bytes,
    )
    return parsed


def http_json_post(
    *,
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout_seconds: int,
    provider_name: str,
    trace_metadata: Dict[str, Any] | None = None,
    env: EnvironmentConfig | Mapping[str, object] | None = None,
    telemetryctl: Any | None = None,
    http_client: ProviderHTTPClient | None = None,
    response_metadata: Dict[str, str] | None = None,
    allow_curl_fallback: bool = True,
) -> Dict[str, Any]:
    total_started = time.perf_counter()
    env_owner = resolve_environment_config(env=env)
    request_build_started = time.perf_counter()
    request_headers = with_default_user_agent(headers)
    if response_metadata is not None:
        response_metadata.clear()
    transport_name = http_client.transport_name if http_client else "urllib"
    emit_performance = partial(
        _emit_transport_performance,
        transport=transport_name,
        trace_metadata=trace_metadata,
    )
    write_event = partial(write_llm_debug_event, env=env_owner)

    trace_id = uuid.uuid4().hex
    max_chars = llm_debug_max_chars(env=env_owner)
    write_event(
        {
            "event": "request",
            "provider": provider_name,
            "trace_id": trace_id,
            "url": url,
            "timeout_seconds": timeout_seconds,
            "payload": truncate_debug_value(payload, max_chars),
        }
    )

    serialized_payload = serialize_json_payload(payload)

    trace_http_json_request(
        trace_metadata=trace_metadata,
        provider_name=provider_name,
        url=url,
        body_json=serialized_payload.body_json,
        payload=serialized_payload.payload,
        headers=request_headers,
        timeout_seconds=timeout_seconds,
        transport=transport_name,
        env=env_owner,
    )
    request_obj = urllib_request.Request(
        url,
        data=serialized_payload.body_bytes,
        headers=request_headers,
        method="POST",
    )
    request_build_ms = _elapsed_ms(request_build_started)
    round_trip_ms: int | None = None
    response_open_ms: int | None = None
    parse_ms: int | None = None
    response_bytes: int | None = None

    try:
        round_trip_started = time.perf_counter()
        status_code, raw, request_id, response_open_ms = _read_http_response(
            request_obj,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
        emit_performance = partial(emit_performance, response_open_ms=response_open_ms)
        if response_metadata is not None and request_id:
            response_metadata["request_id"] = request_id
        round_trip_ms = _elapsed_ms(round_trip_started)
        response_bytes = len(raw.encode("utf-8"))
    except urllib_error.HTTPError as exc:
        detail, error_facts, safe_detail = _http_error_details(exc)
        request_id = _capture_response_request_id(response_metadata, error_facts)
        response_bytes = len(detail.encode("utf-8"))
        trace_http_json_response(
            trace_metadata=trace_metadata,
            provider_name=provider_name,
            url=url,
            status_code=int(getattr(exc, "code", 0) or 0),
            body_text=json.dumps(error_facts),
            transport=transport_name,
            env=env_owner,
        )
        write_event(
            {
                "event": "error",
                "provider": provider_name,
                "trace_id": trace_id,
                "url": url,
                "status": getattr(exc, "code", 0),
                "error": safe_detail[:max_chars],
                **({"request_id": request_id} if request_id else {}),
            }
        )
        if exc.code in {401, 403}:
            emit_performance(
                telemetryctl,
                provider_name=provider_name,
                method="POST",
                status="error",
                request_build_ms=request_build_ms,
                round_trip_ms=round_trip_ms,
                parse_ms=parse_ms,
                total_ms=_elapsed_ms(total_started),
                request_bytes=serialized_payload.byte_count,
                response_bytes=response_bytes,
                reason=f"http_{exc.code}",
            )
            raise LLMCtlError(
                "AUTH_ERROR",
                f"{provider_name} auth failed: {safe_detail}",
                details={
                    "provider": provider_name,
                    "url": url,
                    **error_facts,
                },
            ) from exc
        if exc.code == 429:
            emit_performance(
                telemetryctl,
                provider_name=provider_name,
                method="POST",
                status="error",
                request_build_ms=request_build_ms,
                round_trip_ms=round_trip_ms,
                parse_ms=parse_ms,
                total_ms=_elapsed_ms(total_started),
                request_bytes=serialized_payload.byte_count,
                response_bytes=response_bytes,
                reason=f"http_{exc.code}",
            )
            raise LLMCtlError(
                "RATE_LIMITED",
                f"{provider_name} rate limited: {safe_detail}",
                details={
                    "provider": provider_name,
                    "url": url,
                    **error_facts,
                },
            ) from exc
        if exc.code in {408, 504}:
            _emit_transport_timeout_counter(
                telemetryctl,
                provider_name=provider_name,
                method="POST",
                reason=f"http_{exc.code}",
                trace_metadata=trace_metadata,
            )
            emit_performance(
                telemetryctl,
                provider_name=provider_name,
                method="POST",
                status="error",
                request_build_ms=request_build_ms,
                round_trip_ms=round_trip_ms,
                parse_ms=parse_ms,
                total_ms=_elapsed_ms(total_started),
                request_bytes=serialized_payload.byte_count,
                response_bytes=response_bytes,
                reason=f"http_{exc.code}",
            )
            raise LLMCtlError(
                "TIMEOUT",
                f"{provider_name} timeout: {safe_detail}",
                details={
                    "provider": provider_name,
                    "url": url,
                    **error_facts,
                },
            ) from exc
        emit_performance(
            telemetryctl,
            provider_name=provider_name,
            method="POST",
            status="error",
            request_build_ms=request_build_ms,
            round_trip_ms=round_trip_ms,
            parse_ms=parse_ms,
            total_ms=_elapsed_ms(total_started),
            request_bytes=serialized_payload.byte_count,
            response_bytes=response_bytes,
            reason=f"http_{exc.code}",
        )
        raise LLMCtlError(
            "PROVIDER_ERROR",
            f"{provider_name} request failed with HTTP {exc.code}: {safe_detail}",
            details={
                "provider": provider_name,
                "url": url,
                **error_facts,
            },
        ) from exc
    except urllib_error.URLError as exc:
        reason = str(exc.reason)
        write_event(
            {
                "event": "error",
                "provider": provider_name,
                "trace_id": trace_id,
                "url": url,
                "error": reason[:max_chars],
            }
        )
        if isinstance(exc.reason, socket.timeout) or "timed out" in reason.lower():
            _emit_transport_timeout_counter(
                telemetryctl,
                provider_name=provider_name,
                method="POST",
                reason=reason,
                trace_metadata=trace_metadata,
            )
            emit_performance(
                telemetryctl,
                provider_name=provider_name,
                method="POST",
                status="error",
                request_build_ms=request_build_ms,
                round_trip_ms=round_trip_ms,
                parse_ms=parse_ms,
                total_ms=_elapsed_ms(total_started),
                request_bytes=serialized_payload.byte_count,
                reason=reason,
            )
            raise LLMCtlError(
                "TIMEOUT",
                f"{provider_name} request timed out: {reason}",
                details={"provider": provider_name, "url": url},
            ) from exc
        if allow_curl_fallback and _should_use_curl_fallback(reason):
            return _curl_json_post_fallback(
                url=url,
                serialized_payload=serialized_payload,
                headers=headers,
                timeout_seconds=timeout_seconds,
                provider_name=provider_name,
                reason=reason,
                trace_metadata=trace_metadata,
                env=env_owner,
                telemetryctl=telemetryctl,
                emit_performance=emit_performance,
                request_build_ms=request_build_ms,
                total_started=total_started,
            )
        emit_performance(
            telemetryctl,
            provider_name=provider_name,
            method="POST",
            status="error",
            request_build_ms=request_build_ms,
            round_trip_ms=round_trip_ms,
            parse_ms=parse_ms,
            total_ms=_elapsed_ms(total_started),
            request_bytes=serialized_payload.byte_count,
            reason=reason,
        )
        raise LLMCtlError(
            "PROVIDER_ERROR",
            f"{provider_name} request failed: {reason}",
            details={"provider": provider_name, "url": url},
        ) from exc

    try:
        parse_started = time.perf_counter()
        parsed = json.loads(raw)
        parse_ms = _elapsed_ms(parse_started)
    except json.JSONDecodeError as exc:
        parse_ms = _elapsed_ms(parse_started)
        parse_error = f"{type(exc).__name__}: {exc}"
        _record_malformed_response(
            trace_metadata=trace_metadata,
            provider_name=provider_name,
            url=url,
            status_code=status_code,
            raw=raw,
            error="invalid_json_response",
            transport=transport_name,
            trace_id=trace_id,
            parse_error=parse_error,
            env=env_owner,
            write_event=write_event,
        )
        emit_performance(
            telemetryctl,
            provider_name=provider_name,
            method="POST",
            status="error",
            request_build_ms=request_build_ms,
            round_trip_ms=round_trip_ms,
            parse_ms=parse_ms,
            total_ms=_elapsed_ms(total_started),
            request_bytes=serialized_payload.byte_count,
            response_bytes=response_bytes,
            reason="invalid_json_response",
        )
        raise LLMCtlError(
            "PROVIDER_ERROR", f"{provider_name} response was not valid JSON"
        ) from exc
    if not isinstance(parsed, dict):
        _record_malformed_response(
            trace_metadata=trace_metadata,
            provider_name=provider_name,
            url=url,
            status_code=status_code,
            raw=raw,
            error="response_not_object",
            transport=transport_name,
            trace_id=trace_id,
            env=env_owner,
            write_event=write_event,
        )
        emit_performance(
            telemetryctl,
            provider_name=provider_name,
            method="POST",
            status="error",
            request_build_ms=request_build_ms,
            round_trip_ms=round_trip_ms,
            parse_ms=parse_ms,
            total_ms=_elapsed_ms(total_started),
            request_bytes=serialized_payload.byte_count,
            response_bytes=response_bytes,
            reason="response_not_object",
        )
        raise LLMCtlError(
            "PROVIDER_ERROR", f"{provider_name} response was not an object"
        )

    trace_http_json_response(
        trace_metadata=trace_metadata,
        provider_name=provider_name,
        url=url,
        status_code=status_code,
        body_text=raw,
        transport=transport_name,
        parsed_json=parsed,
        env=env_owner,
    )

    write_event(
        {
            "event": "response",
            "provider": provider_name,
            "trace_id": trace_id,
            "url": url,
            "payload": truncate_debug_value(parsed, max_chars),
            **({"request_id": request_id} if request_id else {}),
        }
    )
    emit_performance(
        telemetryctl,
        provider_name=provider_name,
        method="POST",
        status="ok",
        request_build_ms=request_build_ms,
        round_trip_ms=round_trip_ms,
        parse_ms=parse_ms,
        total_ms=_elapsed_ms(total_started),
        request_bytes=serialized_payload.byte_count,
        response_bytes=response_bytes,
    )
    return parsed
