from __future__ import annotations

import io
import ipaddress
import os
import socket
from collections.abc import Iterator, Mapping
from threading import Lock
from urllib import error as urllib_error
from urllib import request as urllib_request

import httpx


def _is_ipv4_host(host: str) -> bool:
    try:
        ipaddress.IPv4Address(host.split("/")[0])
    except ValueError:
        return False
    return True


def _is_ipv6_host(host: str) -> bool:
    try:
        ipaddress.IPv6Address(host.split("/")[0])
    except ValueError:
        return False
    return True


def _env_proxy_url() -> str | None:
    for name in (
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        value = os.environ.get(name)
        if value:
            return value
    return None


def _env_proxy_settings() -> tuple[str | None, dict[str, None]]:
    """Proxy URL and no-proxy bypass mounts from the environment.

    Mirrors httpx's own no_proxy mapping, except bracketed IPv6 literals
    (for example "[::1]") are unwrapped first: httpx parses each entry as a
    URL pattern, and a bracketed literal makes it raise InvalidURL
    ("Invalid port: ':1]'") before any request is sent. A "*" entry disables
    the proxy entirely, as httpx does.
    """
    raw = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    entries = [entry.strip() for entry in raw.split(",")]
    if "*" in entries:
        return None, {}
    mounts: dict[str, None] = {}
    for host in entries:
        if not host:
            continue
        if host.startswith("[") and host.endswith("]"):
            host = host[1:-1]
        if "://" in host:
            mounts[host] = None
        elif _is_ipv4_host(host):
            mounts[f"all://{host}"] = None
        elif _is_ipv6_host(host):
            mounts[f"all://[{host}]"] = None
        elif host.lower() == "localhost":
            mounts[f"all://{host}"] = None
        else:
            mounts[f"all://*{host}"] = None
    return _env_proxy_url(), mounts


def _fallback_httpx_client() -> httpx.Client:
    proxy_url, mounts = _env_proxy_settings()
    return httpx.Client(
        follow_redirects=True,
        trust_env=False,
        proxy=proxy_url,
        mounts=mounts,
    )


class _ProviderHTTPResponse:
    def __init__(self, response: httpx.Response) -> None:
        self._response = response
        self.status = response.status_code
        self.headers = response.headers

    def read(self) -> bytes:
        return self._response.read()

    def __iter__(self) -> Iterator[bytes]:
        for line in self._response.iter_lines():
            yield line.encode("utf-8")

    def __enter__(self) -> "_ProviderHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self._response.close()


class ProviderHTTPClient:
    """Provider-owned HTTP client with persistent connection reuse."""

    transport_name = "httpx_pool"

    def __init__(self) -> None:
        self._client: httpx.Client | None = None
        self._lock = Lock()

    def urlopen(
        self,
        request: urllib_request.Request,
        timeout: float | None = None,
    ) -> _ProviderHTTPResponse:
        client = self._get_client()
        try:
            response = client.send(
                client.build_request(
                    request.get_method(),
                    request.full_url,
                    content=request.data,
                    headers=dict(request.header_items()),
                    timeout=timeout,
                ),
                stream=True,
            )
        except httpx.TimeoutException as exc:
            raise urllib_error.URLError(socket.timeout(str(exc))) from exc
        except httpx.RequestError as exc:
            raise urllib_error.URLError(str(exc)) from exc

        if response.status_code >= 400:
            body = response.read()
            response.close()
            raise urllib_error.HTTPError(
                request.full_url,
                response.status_code,
                response.reason_phrase,
                response.headers,
                io.BytesIO(body),
            )
        return _ProviderHTTPResponse(response)

    def close(self) -> None:
        with self._lock:
            client = self._client
            self._client = None
        if client is not None:
            client.close()

    def _get_client(self) -> httpx.Client:
        with self._lock:
            if self._client is None:
                try:
                    self._client = httpx.Client(follow_redirects=True, trust_env=True)
                except httpx.InvalidURL:
                    # Environments that list bracketed IPv6 literals such as
                    # "[::1]" in NO_PROXY make httpx fail parsing its proxy
                    # map at construction time. Fall back to the same proxy
                    # configuration built explicitly with those entries
                    # sanitized, instead of failing every provider call.
                    self._client = _fallback_httpx_client()
            return self._client


def http_client_for_config(
    client: ProviderHTTPClient,
    config: Mapping[str, object],
) -> ProviderHTTPClient | None:
    return client if config.get("http_connection_reuse_enabled", False) else None
