"""Tests for the per-request requester-identity header (``ProviderConfig.user_header``)."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from octop_harness.config import ModelConfig, ProviderConfig
from octop_harness.llm.factory import _get_reasoning_aware_chat_openai, build_chat_model
from octop_harness.llm.session_header import (
    attach_session_http_clients,
    close_session_http_clients,
    current_request_user_name,
    current_user_value,
    install_user_header_hook,
    session_http_clients,
    user_header_scope,
)

USER_HEADER = "X-Oa-User"


def _apply_request_hooks(client: httpx.Client | httpx.AsyncClient, request: httpx.Request) -> None:
    for hook in client.event_hooks.get("request", []):
        hook(request)


def _config(user_name: str | None) -> dict[str, object]:
    return {} if user_name is None else {"user_name": user_name}


def test_user_header_scope_sets_and_restores() -> None:
    assert current_user_value() is None
    with user_header_scope("alice"):
        assert current_user_value() == "alice"
        with user_header_scope("bob"):
            assert current_user_value() == "bob"
        assert current_user_value() == "alice"
    assert current_user_value() is None


def test_user_header_scope_normalizes_blank_and_control_chars() -> None:
    with user_header_scope("   "):
        assert current_user_value() is None
    with user_header_scope("alice\r\nX-Injected: 1"):
        assert current_user_value() is None


def test_hook_injects_user_name_from_scope() -> None:
    client = httpx.Client()
    try:
        install_user_header_hook(client, USER_HEADER)
        with user_header_scope("alice"):
            request = httpx.Request("POST", "https://example.com/v1/chat")
            _apply_request_hooks(client, request)
        assert request.headers[USER_HEADER] == "alice"
    finally:
        client.close()


def test_hook_writes_nothing_without_identity() -> None:
    client = httpx.Client()
    try:
        install_user_header_hook(client, USER_HEADER)
        request = httpx.Request("POST", "https://example.com/v1/chat")
        _apply_request_hooks(client, request)
        assert USER_HEADER not in request.headers
    finally:
        client.close()


def test_hook_does_not_overwrite_static_header() -> None:
    client = httpx.Client()
    try:
        install_user_header_hook(client, USER_HEADER)
        request = httpx.Request(
            "POST",
            "https://example.com/v1/chat",
            headers={"x-oa-user": "pinned"},
        )
        with user_header_scope("alice"):
            _apply_request_hooks(client, request)
        assert request.headers[USER_HEADER] == "pinned"
    finally:
        client.close()


def test_configurable_outranks_context_var() -> None:
    with (
        patch("octop_harness.llm.session_header._current_configurable", return_value=_config("turn-user")),
        user_header_scope("scope-user"),
    ):
        assert current_request_user_name() == "turn-user"


def test_context_var_is_the_fallback_outside_graph() -> None:
    with patch("octop_harness.llm.session_header._current_configurable", return_value={}):
        with user_header_scope("scope-user"):
            assert current_request_user_name() == "scope-user"
        assert current_request_user_name() is None


@pytest.mark.asyncio
async def test_async_client_hook_is_awaitable() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["user"] = request.headers.get(USER_HEADER, "")
        return httpx.Response(200, json={"ok": True})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        install_user_header_hook(client, USER_HEADER)
        with user_header_scope("alice"):
            response = await client.get("https://example.com/")
        assert response.status_code == 200
        assert captured["user"] == "alice"
    finally:
        await client.aclose()


def test_session_http_clients_installs_both_hooks_per_flavour() -> None:
    sync_client, async_client = session_http_clients("x-session", (USER_HEADER,))
    holder = SimpleNamespace()
    attach_session_http_clients(holder, sync_client, async_client)
    try:
        for client in (sync_client, async_client):
            hooks = client.event_hooks["request"]
            assert len(hooks) == 2
        assert not any(inspect.iscoroutinefunction(h) for h in sync_client.event_hooks["request"])
        assert all(inspect.iscoroutinefunction(h) for h in async_client.event_hooks["request"])
    finally:
        close_session_http_clients(holder)


def test_provider_config_round_trips_user_header() -> None:
    provider = ProviderConfig(
        id="gateway",
        base_url="https://gateway.example.com/v1",
        api_key="sk",
        user_header=USER_HEADER,
    )
    restored = ProviderConfig.from_dict(provider.to_dict())
    assert restored.user_header == USER_HEADER
    assert ProviderConfig.from_dict({"id": "p", "base_url": "https://x", "api_key": "k"}).user_header is None
    assert ProviderConfig(id="p", base_url="https://x", api_key="k", user_header="  ").user_header is None


def test_openai_factory_builds_dedicated_clients_for_user_header_only() -> None:
    provider = ProviderConfig(
        id="gateway",
        base_url="https://gateway.example.com/v1",
        api_key="sk",
        protocol="openai",
        user_header=USER_HEADER,
    )
    from langchain_openai import ChatOpenAI

    cls = _get_reasoning_aware_chat_openai(ChatOpenAI)
    with patch.object(cls, "__init__", return_value=None) as mock_init:
        build_chat_model(provider, ModelConfig(id="gpt-X"))
    kwargs = mock_init.call_args.kwargs
    sync_client = kwargs["http_client"]
    try:
        request = httpx.Request("POST", "https://gateway.example.com/v1/chat/completions")
        with user_header_scope("alice"):
            _apply_request_hooks(sync_client, request)
        assert request.headers[USER_HEADER] == "alice"
    finally:
        sync_client.close()


def test_openai_factory_without_headers_keeps_shared_clients() -> None:
    provider = ProviderConfig(
        id="plain",
        base_url="https://api.example.com/v1",
        api_key="sk",
        protocol="openai",
    )
    from langchain_openai import ChatOpenAI

    cls = _get_reasoning_aware_chat_openai(ChatOpenAI)
    with patch.object(cls, "__init__", return_value=None) as mock_init:
        build_chat_model(provider, ModelConfig(id="gpt-X"))
    kwargs = mock_init.call_args.kwargs
    assert "http_client" not in kwargs
    assert "http_async_client" not in kwargs


def test_anthropic_binding_carries_both_headers() -> None:
    pytest.importorskip("langchain_anthropic")
    provider = ProviderConfig(
        id="claude",
        protocol="anthropic",
        base_url="https://api.anthropic.com",
        api_key="sk",
        session_header="x-session",
        user_header=USER_HEADER,
    )
    instance = build_chat_model(provider, ModelConfig(id="claude-sonnet-4"))
    try:
        sync_hooks = instance._client._client.event_hooks["request"]
        async_hooks = instance._async_client._client.event_hooks["request"]
        assert len(sync_hooks) == 2 and len(async_hooks) == 2
    finally:
        close_session_http_clients(instance)
