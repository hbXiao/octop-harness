"""Per-invocation HTTP header injection.

Some relays require a stable per-conversation header. ``ProviderConfig.session_header``
names that header; the value is the current ``thread_id`` (ContextVar), set for the
duration of ``HarnessAgent.call`` / ``stream`` / ``resume``.

``ProviderConfig.user_header`` uses the same hook machinery but a different
source: the current requester's user name. It is read per request from
``configurable["user_name"]`` (so it follows the turn, including HITL resumes
that replay a stored config), falling back to a ContextVar that the host sets
for calls made outside a graph run.

LangChain ``default_headers`` are bound to the cached chat-model client, so this
module attaches an httpx request hook on a *dedicated* client instead of mutating
shared langchain default clients.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any

import httpx

from octop_harness.llm.http_timeout import LLM_HTTP_TIMEOUT

_CURRENT_SESSION_ID: ContextVar[str | None] = ContextVar("harness_session_id", default=None)
_CURRENT_USER_VALUE: ContextVar[str | None] = ContextVar("harness_user_header", default=None)
_SESSION_HTTP_CLIENTS_ATTR = "_harness_session_http_clients"
_HEADER_ILLEGAL_CHARS = ("\r", "\n", "\x00")


def current_session_id() -> str:
    """Return the active invocation session id, or a throwaway UUID if unset."""
    value = _CURRENT_SESSION_ID.get()
    if value:
        return value
    return uuid.uuid4().hex


@contextmanager
def session_header_scope(thread_id: str | None) -> Iterator[str]:
    """Bind *thread_id* for the current task.

    An empty *thread_id* keeps an already-active outer scope instead of minting
    a throwaway id that would stomp the invocation's conversation id.
    """
    incoming = (thread_id or "").strip()
    existing = _CURRENT_SESSION_ID.get()
    if not incoming:
        if existing:
            yield existing
            return
        incoming = uuid.uuid4().hex
    token: Token[str | None] = _CURRENT_SESSION_ID.set(incoming)
    try:
        yield incoming
    finally:
        _CURRENT_SESSION_ID.reset(token)


def _stamp_session_header(request: httpx.Request, name: str, needle: str) -> None:
    if any(key.lower() == needle for key in request.headers):
        return
    request.headers[name] = current_session_id()


# ---------------------------------------------------------------------------
# Requester identity header (``ProviderConfig.user_header``)
# ---------------------------------------------------------------------------


def _clean_user_value(raw: Any) -> str | None:
    """Normalize a user name into a usable header value, or ``None``."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if any(ch in text for ch in _HEADER_ILLEGAL_CHARS):
        # Never let a crafted name split the header block.
        return None
    return text


def current_user_value() -> str | None:
    """Return the ContextVar-bound requester name (out-of-graph calls)."""
    return _clean_user_value(_CURRENT_USER_VALUE.get())


@contextmanager
def user_header_scope(user_name: str | None) -> Iterator[str | None]:
    """Bind *user_name* for calls made outside a graph run.

    Graph-hosted calls read ``configurable["user_name"]`` instead, so this scope
    is only needed by the host (e.g. text polish, commit messages, probes).
    Nesting restores the previous value on exit.
    """
    token: Token[str | None] = _CURRENT_USER_VALUE.set(_clean_user_value(user_name))
    try:
        yield _CURRENT_USER_VALUE.get()
    finally:
        _CURRENT_USER_VALUE.reset(token)


def _current_configurable() -> dict[str, Any]:
    """Return the active run's ``configurable`` mapping, or ``{}`` outside one."""
    config: Any = None
    try:
        from langgraph.config import get_config

        config = get_config()
    except (RuntimeError, ImportError):
        config = None
    if not isinstance(config, dict):
        try:
            from langchain_core.runnables.config import ensure_config

            config = ensure_config()
        except Exception:
            return {}
    configurable = config.get("configurable") if isinstance(config, dict) else None
    return configurable if isinstance(configurable, dict) else {}


def current_request_user_name() -> str | None:
    """Resolve the requester name for the request about to be sent.

    Prefers the turn's ``configurable["user_name"]`` so concurrent turns on the
    same cached model instance never cross values. Falls back to the ContextVar
    set by :func:`user_header_scope`; returns ``None`` when neither is present.
    """
    value = _clean_user_value(_current_configurable().get("user_name"))
    if value:
        return value
    return current_user_value()


def _stamp_user_header(request: httpx.Request, name: str, needle: str) -> None:
    if any(key.lower() == needle for key in request.headers):
        return
    value = current_request_user_name()
    if value:
        request.headers[name] = value


def install_user_header_hook(client: httpx.Client | httpx.AsyncClient, header_name: str) -> None:
    """Append a request hook that sets *header_name* from the requester name.

    Static ``ProviderConfig.headers`` of the same name win: the hook returns
    early when the header is already present, in any casing. ``httpx.AsyncClient``
    awaits every hook, so the async variant must be a coroutine function.
    """
    name = header_name.strip()
    if not name:
        return
    needle = name.lower()

    hooks = client.event_hooks.setdefault("request", [])
    if isinstance(client, httpx.AsyncClient):

        async def _async_hook(request: httpx.Request) -> None:
            _stamp_user_header(request, name, needle)

        hooks.append(_async_hook)
        return

    def _sync_hook(request: httpx.Request) -> None:
        _stamp_user_header(request, name, needle)

    hooks.append(_sync_hook)


def install_request_hook(client: httpx.Client | httpx.AsyncClient, header_name: str) -> None:
    """Append a request hook that sets *header_name* from :func:`current_session_id`.

    Existing values of *header_name* (any casing) are left untouched so user-supplied
    ``ProviderConfig.headers`` always win.

    ``httpx.AsyncClient`` awaits every request hook; a sync hook that returns
    ``None`` becomes ``TypeError: 'NoneType' object can't be awaited`` and the
    OpenAI SDK surfaces that as ``APIConnectionError: Connection error.``
    """
    name = header_name.strip()
    if not name:
        return
    needle = name.lower()

    hooks = client.event_hooks.setdefault("request", [])
    if isinstance(client, httpx.AsyncClient):

        async def _async_hook(request: httpx.Request) -> None:
            _stamp_session_header(request, name, needle)

        hooks.append(_async_hook)
        return

    def _sync_hook(request: httpx.Request) -> None:
        _stamp_session_header(request, name, needle)

    hooks.append(_sync_hook)


def session_http_clients(
    header_name: str,
    extra_headers: tuple[str, ...] = (),
) -> tuple[httpx.Client, httpx.AsyncClient]:
    """Dedicated httpx clients with the per-invocation hooks installed.

    *extra_headers* are identity headers (``ProviderConfig.user_header``); they
    share the client with the session hook so a single SDK client carries both.

    Clients carry :data:`~octop_harness.llm.http_timeout.LLM_HTTP_TIMEOUT` so
    they match the timeout passed to ChatOpenAI / ChatAnthropic. The SDK
    request timeout is what actually bounds the call; keep both aligned.
    ``trust_env=True`` keeps HTTP(S)_PROXY / ALL_PROXY.
    """
    sync_client = httpx.Client(timeout=LLM_HTTP_TIMEOUT, trust_env=True)
    async_client = httpx.AsyncClient(timeout=LLM_HTTP_TIMEOUT, trust_env=True)
    install_request_hook(sync_client, header_name)
    install_request_hook(async_client, header_name)
    for extra in extra_headers:
        install_user_header_hook(sync_client, extra)
        install_user_header_hook(async_client, extra)
    return sync_client, async_client


def attach_session_http_clients(
    instance: Any,
    sync_client: httpx.Client,
    async_client: httpx.AsyncClient,
) -> None:
    """Remember dedicated clients on *instance* so shutdown can close them."""
    with contextlib.suppress(AttributeError, TypeError):
        object.__setattr__(instance, _SESSION_HTTP_CLIENTS_ATTR, (sync_client, async_client))


def close_session_http_clients(instance: Any) -> None:
    """Synchronously close dedicated session-header httpx clients on *instance*."""
    pair = getattr(instance, _SESSION_HTTP_CLIENTS_ATTR, None)
    if not isinstance(pair, tuple) or len(pair) != 2:
        return
    with contextlib.suppress(AttributeError, TypeError):
        object.__setattr__(instance, _SESSION_HTTP_CLIENTS_ATTR, None)
    sync_client, async_client = pair
    with contextlib.suppress(Exception):
        sync_client.close()
    aclose = getattr(async_client, "aclose", None)
    if not callable(aclose):
        return
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        with contextlib.suppress(Exception):
            asyncio.run(aclose())


async def aclose_session_http_clients(instance: Any) -> None:
    """Async close dedicated session-header httpx clients on *instance*."""
    pair = getattr(instance, _SESSION_HTTP_CLIENTS_ATTR, None)
    if not isinstance(pair, tuple) or len(pair) != 2:
        return
    with contextlib.suppress(AttributeError, TypeError):
        object.__setattr__(instance, _SESSION_HTTP_CLIENTS_ATTR, None)
    sync_client, async_client = pair
    with contextlib.suppress(Exception):
        sync_client.close()
    aclose = getattr(async_client, "aclose", None)
    if callable(aclose):
        with contextlib.suppress(Exception):
            await aclose()


def bind_anthropic_session_header(
    instance: Any,
    header_name: str,
    extra_headers: tuple[str, ...] = (),
) -> None:
    """Replace ChatAnthropic cached HTTP clients with hooked dedicated ones.

    langchain-anthropic shares process-wide httpx clients via ``lru_cache``; the
    hook must not be installed on those. *extra_headers* carry the requester
    identity header on the same clients — calling this twice would drop the
    earlier hooks, so pass every header in one call.
    """
    params = getattr(instance, "_client_params", None)
    if not isinstance(params, dict):
        return
    try:
        import anthropic
    except ImportError:  # pragma: no cover - anthropic ships with langchain-anthropic
        return
    sync_http, async_http = session_http_clients(header_name, extra_headers)
    instance.__dict__["_client"] = anthropic.Client(**params, http_client=sync_http)
    instance.__dict__["_async_client"] = anthropic.AsyncClient(**params, http_client=async_http)
    attach_session_http_clients(instance, sync_http, async_http)


__all__ = [
    "aclose_session_http_clients",
    "attach_session_http_clients",
    "bind_anthropic_session_header",
    "close_session_http_clients",
    "current_request_user_name",
    "current_session_id",
    "current_user_value",
    "install_request_hook",
    "install_user_header_hook",
    "session_header_scope",
    "session_http_clients",
    "user_header_scope",
]
