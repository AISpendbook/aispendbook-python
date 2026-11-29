"""Gemini (google-genai) instrumentation, using the real ``genai.Client`` over an httpx MockTransport."""

from __future__ import annotations

import asyncio
import gc
import json
from typing import Any, Callable, Dict, List, Optional

import pytest
from conftest import flushed_events, httpx

import spendbook
from spendbook import track

genai = pytest.importorskip("google.genai")
from google.genai import errors as genai_errors  # noqa: E402
from google.genai import types  # noqa: E402

MODEL = "gemini-3.8-flash"
USAGE = {
    "promptTokenCount": 1200,
    "cachedContentTokenCount": 200,
    "candidatesTokenCount": 50,
    "thoughtsTokenCount": 30,
    "totalTokenCount": 1280,
}


def gemini_response(
    text: str = "Hello", usage: Optional[Dict[str, Any]] = USAGE, rid: str = "resp_abc", parts: Any = None
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "candidates": [
            {"content": {"role": "model", "parts": parts or [{"text": text}]}, "finishReason": "STOP", "index": 0}
        ],
        "modelVersion": MODEL,
        "responseId": rid,
    }
    if usage is not None:
        out["usageMetadata"] = usage
    return out


STREAM_CHUNKS = [
    {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Hel"}]}, "index": 0}],
        "usageMetadata": {"promptTokenCount": 1200, "cachedContentTokenCount": 200, "totalTokenCount": 1200},
        "modelVersion": MODEL,
        "responseId": "resp_stream",
    },
    {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "lo"}]}, "finishReason": "STOP", "index": 0}],
        "usageMetadata": USAGE,
        "modelVersion": MODEL,
        "responseId": "resp_stream",
    },
]


def sse_body(chunks: List[Dict[str, Any]]) -> bytes:
    return "".join(f"data: {json.dumps(c)}\r\n\r\n" for c in chunks).encode()


def default_handler(request: Any) -> Any:
    if "streamGenerateContent" in str(request.url):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body(STREAM_CHUNKS))
    return httpx.Response(200, json=gemini_response())


def gemini_client(handler: Callable[[Any], Any] = default_handler) -> Any:
    return genai.Client(
        api_key="gk-test-key",
        http_options=types.HttpOptions(
            base_url="http://gemini.test",
            httpx_client=httpx.Client(transport=httpx.MockTransport(handler)),
            httpx_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        ),
    )


def _assert_usage(ev: Dict[str, Any]) -> None:
    assert ev["provider"] == "google" and ev["model"] == MODEL
    assert ev["input_tokens"] == 1000  # 1200 prompt - 200 cached
    assert ev["cache_read_tokens"] == 200
    assert ev["output_tokens"] == 80  # 50 candidates + 30 thinking
    assert ev["other_tokens"] == {"thinking_tokens": 30}
    assert ev["cache_write_tokens"] == 0


# -- non-streaming --------------------------------------------------------------------------------
def test_sync_generate_content_records_usage_and_attribution(sdk, ingest):
    client = gemini_client()
    with track(user_id="user_123", customer_id="company_456", feature="diet_generation"):
        resp = client.models.generate_content(model=MODEL, contents="hi")
    assert isinstance(resp, types.GenerateContentResponse) and resp.text == "Hello"
    (ev,) = flushed_events(ingest)
    _assert_usage(ev)
    assert ev["request_id"] == "resp_abc"
    assert ev["status"] == "success" and ev["streamed"] is False
    assert ev["customer_id"] == "company_456" and ev["end_user_id"] == "user_123"
    assert ev["feature"] == "diet_generation"
    assert isinstance(ev["latency_ms"], int)
    assert "content" not in ev


async def test_async_generate_content(sdk, ingest):
    client = gemini_client()
    async with track(customer_id="acme"):
        resp = await client.aio.models.generate_content(model=MODEL, contents="hi")
    assert resp.usage_metadata.prompt_token_count == 1200
    (ev,) = flushed_events(ingest)
    _assert_usage(ev)
    assert ev["customer_id"] == "acme"


def test_missing_usage_is_flagged_not_guessed(sdk, ingest):
    client = gemini_client(lambda r: httpx.Response(200, json=gemini_response(usage=None)))
    client.models.generate_content(model=MODEL, contents="hi")
    (ev,) = flushed_events(ingest)
    assert ev["input_tokens"] == 0 and ev["output_tokens"] == 0
    assert ev["metadata"]["usage_missing"] is True


def test_chats_are_recorded(sdk, ingest):
    chat = gemini_client().chats.create(model=MODEL)
    with track(feature="chat"):
        chat.send_message("hi")
    (ev,) = flushed_events(ingest)
    assert ev["feature"] == "chat" and ev["input_tokens"] == 1000


def test_automatic_function_calling_records_each_request(sdk, ingest):
    calls: List[Dict[str, Any]] = []

    def handler(request: Any) -> Any:
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            part = {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}
            usage = {"promptTokenCount": 100, "candidatesTokenCount": 10, "totalTokenCount": 110}
            return httpx.Response(200, json=gemini_response(parts=[part], usage=usage, rid="resp_1"))
        usage = {"promptTokenCount": 150, "candidatesTokenCount": 20, "totalTokenCount": 170}
        return httpx.Response(200, json=gemini_response("Sunny", usage=usage, rid="resp_2"))

    def get_weather(city: str) -> str:
        """Weather for a city."""
        return "sunny"

    client = gemini_client(handler)
    with track(customer_id="afc"):
        resp = client.models.generate_content(
            model=MODEL, contents="Weather in Paris?", config=types.GenerateContentConfig(tools=[get_weather])
        )
    assert resp.text == "Sunny" and len(calls) == 2
    events = flushed_events(ingest)
    assert [(e["request_id"], e["input_tokens"], e["output_tokens"]) for e in events] == [
        ("resp_1", 100, 10),
        ("resp_2", 150, 20),
    ]
    assert {e["customer_id"] for e in events} == {"afc"}


# -- streaming ------------------------------------------------------------------------------------
def test_sync_stream_uses_final_chunk_usage(sdk, ingest):
    client = gemini_client()
    with track(feature="stream"):
        text = "".join(c.text or "" for c in client.models.generate_content_stream(model=MODEL, contents="hi"))
    assert text == "Hello"
    (ev,) = flushed_events(ingest)
    _assert_usage(ev)
    assert ev["streamed"] is True and ev["status"] == "success"
    assert ev["request_id"] == "resp_stream" and ev["feature"] == "stream"


async def test_async_stream(sdk, ingest):
    client = gemini_client()
    async with track(customer_id="async-stream"):
        stream = await client.aio.models.generate_content_stream(model=MODEL, contents="hi")
        text = "".join([c.text or "" async for c in stream])
    assert text == "Hello"
    (ev,) = flushed_events(ingest)
    _assert_usage(ev)
    assert ev["streamed"] is True and ev["customer_id"] == "async-stream"


def test_stream_attribution_pinned_when_created(sdk, ingest):
    client = gemini_client()
    with track(customer_id="pinned", feature="later"):
        stream = client.models.generate_content_stream(model=MODEL, contents="hi")
    for _ in stream:  # consumed after the track block exited (the request is sent now)
        pass
    (ev,) = flushed_events(ingest)
    assert ev["customer_id"] == "pinned" and ev["feature"] == "later"


async def test_async_stream_attribution_pinned_when_created(sdk, ingest):
    client = gemini_client()
    async with track(customer_id="apinned"):
        stream = await client.aio.models.generate_content_stream(model=MODEL, contents="hi")
    async for _ in stream:
        pass
    (ev,) = flushed_events(ingest)
    assert ev["customer_id"] == "apinned"


def test_stream_closed_early_is_cancelled_with_observed_usage(sdk, ingest):
    client = gemini_client()
    stream = client.models.generate_content_stream(model=MODEL, contents="hi")
    first = next(stream)
    assert first.text == "Hel"
    stream.close()
    (ev,) = flushed_events(ingest)
    assert ev["status"] == "cancelled"
    assert (ev["input_tokens"], ev["cache_read_tokens"], ev["output_tokens"]) == (1000, 200, 0)


def test_stream_dropped_mid_iteration_is_cancelled(sdk, ingest):
    client = gemini_client()
    stream = client.models.generate_content_stream(model=MODEL, contents="hi")
    next(stream)
    del stream
    gc.collect()
    (ev,) = flushed_events(ingest)
    assert ev["status"] == "cancelled"


def test_stream_never_iterated_sends_nothing(sdk, ingest):
    requests: List[Any] = []

    def handler(request: Any) -> Any:
        requests.append(request)
        return default_handler(request)

    stream = gemini_client(handler).models.generate_content_stream(model=MODEL, contents="hi")
    del stream
    gc.collect()
    assert requests == [] and flushed_events(ingest) == []  # lazy: no request, no event


# -- failures -------------------------------------------------------------------------------------
def test_api_error_propagates_unchanged_and_is_recorded(sdk, ingest):
    def handler(request: Any) -> Any:
        body = {"error": {"code": 429, "message": "Resource exhausted", "status": "RESOURCE_EXHAUSTED"}}
        return httpx.Response(429, json=body)

    client = gemini_client(handler)
    with pytest.raises(genai_errors.ClientError) as info:
        client.models.generate_content(model=MODEL, contents="hi")
    assert info.value.code == 429
    (ev,) = flushed_events(ingest)
    assert ev["status"] == "error" and ev["error_type"] == "ClientError"
    assert ev["model"] == MODEL and ev["input_tokens"] == 0


async def test_async_server_error_propagates(sdk, ingest):
    def handler(request: Any) -> Any:
        return httpx.Response(503, json={"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}})

    with pytest.raises(genai_errors.ServerError):
        await gemini_client(handler).aio.models.generate_content(model=MODEL, contents="hi")
    (ev,) = flushed_events(ingest)
    assert ev["status"] == "error" and ev["error_type"] == "ServerError"


def test_stream_error_is_recorded_and_reraised(sdk, ingest):
    def handler(request: Any) -> Any:
        return httpx.Response(500, json={"error": {"code": 500, "message": "boom", "status": "INTERNAL"}})

    stream = gemini_client(handler).models.generate_content_stream(model=MODEL, contents="hi")
    with pytest.raises(genai_errors.ServerError):
        list(stream)
    (ev,) = flushed_events(ingest)
    assert ev["status"] == "error" and ev["streamed"] is True


def test_instrumentation_bug_never_breaks_the_host_call(init_sdk, ingest, monkeypatch):
    from spendbook.integrations import google as integration

    init_sdk(capture_content=True)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("telemetry bug")

    monkeypatch.setattr(integration, "usage_from", boom)
    monkeypatch.setattr(integration, "_texts", boom)
    client = gemini_client()
    assert client.models.generate_content(model=MODEL, contents="hi").text == "Hello"
    assert "".join(c.text or "" for c in client.models.generate_content_stream(model=MODEL, contents="hi")) == "Hello"
    assert spendbook.flush(5)


def test_not_initialised_is_passthrough(ingest):
    spendbook.instrument()
    try:
        client = gemini_client()
        assert client.models.generate_content(model=MODEL, contents="hi").text == "Hello"
        assert [c.text for c in client.models.generate_content_stream(model=MODEL, contents="hi")] == ["Hel", "lo"]
        assert ingest.events == []
    finally:
        spendbook.uninstrument()


def test_idempotent_and_uninstrument_restores(sdk):
    from google.genai.models import AsyncModels, Models

    original = Models._generate_content.__spendbook_original__
    assert spendbook.instrument()["google"] is True
    assert Models._generate_content.__spendbook_original__ is original
    spendbook.uninstrument()
    assert Models._generate_content is original
    assert not hasattr(AsyncModels.generate_content_stream, "__spendbook_original__")


# -- concurrency + content ------------------------------------------------------------------------
async def test_concurrent_async_calls_keep_their_own_attribution(sdk, ingest):
    def handler(request: Any) -> Any:
        prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
        return httpx.Response(200, json=gemini_response(rid=f"resp_{prompt}"))

    client = gemini_client(handler)

    async def one(i: int) -> None:
        async with track(customer_id=f"cust_{i}"):
            await asyncio.sleep(0.001 * (i % 3))
            await client.aio.models.generate_content(model=MODEL, contents=str(i))

    await asyncio.gather(*(one(i) for i in range(12)))
    events = flushed_events(ingest)
    assert len(events) == 12
    assert all(e["request_id"] == "resp_" + e["customer_id"].split("_")[1] for e in events)


def test_capture_content_is_opt_in_text_only_and_redacted(init_sdk, ingest):
    init_sdk(capture_content=True)
    client = gemini_client()
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part(text="Email me at jane@example.com"),
                types.Part.from_bytes(data=b"\x89PNG", mime_type="image/png"),
            ],
        )
    ]
    config = types.GenerateContentConfig(system_instruction="Be brief.")
    client.models.generate_content(model=MODEL, contents=contents, config=config)
    (ev,) = flushed_events(ingest)
    prompt = ev["content"]["prompt"]
    assert "jane@example.com" not in prompt and "Be brief." in prompt
    assert "PNG" not in prompt and "inline" not in prompt
    assert ev["content"]["response"] == "Hello"
