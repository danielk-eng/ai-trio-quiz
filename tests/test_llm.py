import asyncio
import json

import httpx
import pytest

from core.llm import LLMClient, LLMError, LLMSettings


def run(coro):
    return asyncio.run(coro)


def sse_body(chunks):
    """Собирает SSE-поток из списка payload'ов."""
    lines = []
    for c in chunks:
        lines.append(f"data: {json.dumps(c)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def delta(text, finish=None):
    d = {"choices": [{"delta": {"content": text}, "finish_reason": finish}]}
    return d


def make_client(handler, **kwargs):
    settings = LLMSettings(api_key="test-key", backoff_base=0.01, **kwargs)
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return LLMClient(settings, http)


def test_offline_without_key():
    client = LLMClient(LLMSettings(api_key=None))
    assert client.offline
    resp = run(client.chat([
        {"role": "system", "content": "Имя: Мира\nНастроение: радостное"},
        {"role": "user", "content": "Привет!"},
    ]))
    assert resp.offline is True
    assert resp.model == "offline-stub"
    assert resp.content  # непустой шаблонный ответ
    run(client.close())


def test_offline_deterministic():
    client = LLMClient(LLMSettings(api_key=None))
    msgs = [{"role": "user", "content": "расскажи что-нибудь"}]
    r1 = run(client.chat(msgs))
    r2 = run(client.chat(list(msgs)))
    assert r1.content == r2.content
    run(client.close())


def test_stream_aggregates_deltas():
    body = sse_body([delta("При"), delta("вет"), delta("", finish="stop")])

    def handler(request):
        assert request.headers["authorization"] == "Bearer test-key"
        payload = json.loads(request.content)
        assert payload["stream"] is True
        return httpx.Response(200, content=body,
                              headers={"content-type": "text/event-stream"})

    client = make_client(handler)
    resp = run(client.chat([{"role": "user", "content": "hi"}]))
    assert resp.content == "Привет"
    assert resp.finish_reason == "stop"
    assert resp.offline is False
    run(client.close())


def test_tool_calls_aggregated():
    chunks = [
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "c1",
             "function": {"name": "get_", "arguments": "{\"a\":"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0,
             "function": {"name": "time", "arguments": "1}"}}]},
                      "finish_reason": "tool_calls"}]},
    ]

    def handler(request):
        return httpx.Response(200, content=sse_body(chunks))

    client = make_client(handler)
    resp = run(client.chat([{"role": "user", "content": "hi"}],
                           tools=[{"type": "function", "function": {"name": "get_time"}}]))
    assert resp.tool_calls[0]["function"]["name"] == "get_time"
    assert resp.tool_calls[0]["function"]["arguments"] == '{"a":1}'
    assert resp.finish_reason == "tool_calls"
    run(client.close())


def test_retries_on_5xx_then_success():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(500, content=b"boom")
        return httpx.Response(200, content=sse_body([delta("ок")]))

    client = make_client(handler, max_retries=3)
    resp = run(client.chat([{"role": "user", "content": "hi"}]))
    assert resp.content == "ок"
    assert calls["n"] == 3
    run(client.close())


def test_gives_up_after_retries():
    def handler(request):
        return httpx.Response(500, content=b"boom")

    client = make_client(handler, max_retries=2)
    with pytest.raises(LLMError):
        run(client.chat([{"role": "user", "content": "hi"}]))
    run(client.close())


def test_4xx_not_retried():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(401, content=b"unauthorized")

    client = make_client(handler, max_retries=3)
    with pytest.raises(LLMError):
        run(client.chat([{"role": "user", "content": "hi"}]))
    assert calls["n"] == 1
    run(client.close())


def test_chat_stream_offline_yields_chunks():
    client = LLMClient(LLMSettings(api_key=None))

    async def collect():
        parts = []
        async for d in client.chat_stream([{"role": "user", "content": "привет"}]):
            parts.append(d)
        return "".join(parts)

    text = run(collect())
    assert len(text) > 0
    run(client.close())
