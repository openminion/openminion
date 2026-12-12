from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import http.client
import ipaddress
import socket
import ssl
import threading
import time
from typing import Any
import urllib.parse

DEFAULT_MAX_BODY_BYTES = 2 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 15.0

_AddressInfo = tuple[int, int, int, str, tuple[Any, ...]]
_Resolver = Callable[..., Sequence[_AddressInfo]]
_Connector = Callable[[int, int, int, tuple[Any, ...], float], Any]
_ConnectionFactory = Callable[
    [str, int, _AddressInfo, float], http.client.HTTPSConnection
]
_RESOLUTION_LOCK = threading.Lock()


def _is_forbidden_ip(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    return bool(
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


@dataclass(frozen=True, slots=True)
class PublicHttpsResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes


class PublicHttpsError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _connect_socket(
    family: int,
    socktype: int,
    proto: int,
    sockaddr: tuple[Any, ...],
    timeout: float,
) -> socket.socket:
    connection = socket.socket(family, socktype, proto)
    connection.settimeout(timeout)
    try:
        connection.connect(sockaddr)
    except OSError:
        connection.close()
        raise
    return connection


class _PinnedHttpsConnection(http.client.HTTPSConnection):
    _context: ssl.SSLContext

    def __init__(
        self,
        host: str,
        port: int,
        address: _AddressInfo,
        timeout: float,
        *,
        connector: _Connector = _connect_socket,
        context: ssl.SSLContext | None = None,
    ) -> None:
        ssl_context = context or ssl.create_default_context()
        super().__init__(
            host=host,
            port=port,
            timeout=timeout,
            context=ssl_context,
        )
        self._address = address
        self._connector = connector
        self._pinned_timeout = timeout

    def connect(self) -> None:
        family, socktype, proto, _, sockaddr = self._address
        deadline = time.monotonic() + self._pinned_timeout
        raw_socket = self._connector(
            family,
            socktype,
            proto,
            sockaddr,
            _remaining_seconds(deadline),
        )
        expected_peer = ipaddress.ip_address(str(sockaddr[0]))
        try:
            observed_peer = ipaddress.ip_address(str(raw_socket.getpeername()[0]))
            if observed_peer != expected_peer or _is_forbidden_ip(observed_peer):
                raise PublicHttpsError("PEER_MISMATCH")
            raw_socket.settimeout(_remaining_seconds(deadline))
            self.sock = self._context.wrap_socket(raw_socket, server_hostname=self.host)
            _remaining_seconds(deadline)
        except (OSError, ValueError, PublicHttpsError):
            raw_socket.close()
            raise


def _resolve_public_address(
    host: str,
    port: int,
    *,
    resolver: _Resolver,
    deadline: float,
) -> _AddressInfo:
    resolved: list[Sequence[_AddressInfo]] = []
    errors: list[OSError | UnicodeError] = []

    if not _RESOLUTION_LOCK.acquire(timeout=_remaining_seconds(deadline)):
        raise PublicHttpsError("TIMEOUT")

    def resolve() -> None:
        try:
            resolved.append(resolver(host, port, type=socket.SOCK_STREAM))
        except (OSError, UnicodeError) as exc:
            errors.append(exc)
        finally:
            _RESOLUTION_LOCK.release()

    thread = threading.Thread(target=resolve, daemon=True)
    try:
        thread.start()
    except RuntimeError:
        _RESOLUTION_LOCK.release()
        raise
    thread.join(_remaining_seconds(deadline))
    if thread.is_alive():
        raise PublicHttpsError("TIMEOUT")
    if errors:
        raise PublicHttpsError("RESOLUTION_FAILED") from errors[0]
    if not resolved:
        raise PublicHttpsError("RESOLUTION_FAILED")
    answers = list(resolved[0])
    if not answers:
        raise PublicHttpsError("RESOLUTION_FAILED")

    for answer in answers:
        try:
            family, _, _, _, sockaddr = answer
            candidate = ipaddress.ip_address(str(sockaddr[0]))
        except (IndexError, TypeError, ValueError) as exc:
            raise PublicHttpsError("RESOLUTION_FAILED") from exc
        if (
            isinstance(candidate, ipaddress.IPv6Address)
            and candidate.ipv4_mapped is not None
        ) or _is_forbidden_ip(candidate):
            raise PublicHttpsError("FORBIDDEN_DESTINATION")
    return answers[0]


def _remaining_seconds(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise PublicHttpsError("TIMEOUT")
    return remaining


def _set_connection_timeout(
    connection: http.client.HTTPSConnection,
    timeout: float,
) -> None:
    connection.timeout = timeout
    sock = getattr(connection, "sock", None)
    if sock is not None:
        sock.settimeout(timeout)


def _read_bounded_body(
    response: http.client.HTTPResponse,
    connection: http.client.HTTPSConnection,
    *,
    deadline: float,
    max_body_bytes: int,
) -> bytes:
    read1 = getattr(response, "read1", None)
    if not callable(read1):
        _set_connection_timeout(connection, _remaining_seconds(deadline))
        bounded_body = response.read(max_body_bytes + 1)
        _remaining_seconds(deadline)
        return bounded_body

    body_buffer = bytearray()
    while len(body_buffer) <= max_body_bytes:
        _set_connection_timeout(connection, _remaining_seconds(deadline))
        chunk = read1(min(64 * 1024, max_body_bytes + 1 - len(body_buffer)))
        _remaining_seconds(deadline)
        if not chunk:
            break
        body_buffer.extend(chunk)
    return bytes(body_buffer)


def _default_connection_factory(
    host: str,
    port: int,
    address: _AddressInfo,
    timeout: float,
) -> http.client.HTTPSConnection:
    return _PinnedHttpsConnection(host, port, address, timeout)


def request_public_https(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    resolver: _Resolver = socket.getaddrinfo,
    connection_factory: _ConnectionFactory = _default_connection_factory,
) -> PublicHttpsResponse:
    normalized_method = str(method).strip().upper()
    if normalized_method not in {"GET", "POST"}:
        raise PublicHttpsError("METHOD_NOT_ALLOWED")
    if not isinstance(body, (bytes, type(None))):
        raise PublicHttpsError("INVALID_BODY")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not 0 < timeout <= threading.TIMEOUT_MAX
        or isinstance(max_body_bytes, bool)
        or not isinstance(max_body_bytes, int)
        or max_body_bytes < 1
    ):
        raise PublicHttpsError("INVALID_BOUND")
    deadline = time.monotonic() + float(timeout)

    parsed = urllib.parse.urlsplit(str(url).strip())
    try:
        port = 443 if parsed.port is None else parsed.port
    except ValueError as exc:
        raise PublicHttpsError("INVALID_URL") from exc
    host = str(parsed.hostname or "").strip()
    if (
        parsed.scheme.lower() != "https"
        or not parsed.netloc
        or not host
        or port == 0
        or parsed.username is not None
        or parsed.password is not None
        or bool(parsed.fragment)
    ):
        raise PublicHttpsError("INVALID_URL")

    address = _resolve_public_address(host, port, resolver=resolver, deadline=deadline)
    connection = connection_factory(
        host,
        port,
        address,
        _remaining_seconds(deadline),
    )
    target = urllib.parse.urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
    try:
        _set_connection_timeout(connection, _remaining_seconds(deadline))
        connection.connect()
        _set_connection_timeout(connection, _remaining_seconds(deadline))
        connection.request(
            normalized_method,
            target,
            body=body,
            headers=dict(headers or {}),
        )
        _set_connection_timeout(connection, _remaining_seconds(deadline))
        response = connection.getresponse()
        response_body = _read_bounded_body(
            response,
            connection,
            deadline=deadline,
            max_body_bytes=max_body_bytes,
        )
        if len(response_body) > max_body_bytes:
            raise PublicHttpsError("RESPONSE_TOO_LARGE")
        return PublicHttpsResponse(
            status=int(response.status),
            headers={
                str(key).lower(): str(value) for key, value in response.getheaders()
            },
            body=response_body,
        )
    except PublicHttpsError:
        raise
    except (TimeoutError, socket.timeout) as exc:
        raise PublicHttpsError("TIMEOUT") from exc
    except ssl.SSLError as exc:
        raise PublicHttpsError("TLS_FAILED") from exc
    except (http.client.HTTPException, OSError) as exc:
        raise PublicHttpsError("NETWORK_FAILED") from exc
    finally:
        connection.close()


__all__ = [
    "DEFAULT_MAX_BODY_BYTES",
    "DEFAULT_TIMEOUT_SECONDS",
    "PublicHttpsError",
    "PublicHttpsResponse",
    "request_public_https",
]
