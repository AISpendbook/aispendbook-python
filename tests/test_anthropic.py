from __future__ import annotations

import gc
import inspect

import anthropic
import pytest
from conftest import (
    ANTHROPIC_MODEL,
    anthropic_clients,
    anthropic_handler,
    anthropic_message,
    flushed_events,
    httpx,
)

import spendbook
from spendbook import track

MSG = [{"role": "user", "content": "hi"}]


def _assert_message_usage(ev: dict) -> None:
    assert ev["provider"] == "anthropic"
    assert ev["model"] == ANTHROPIC_MODEL
    assert ev["input_tokens"] == 100  # Anthropic input_tokens are already uncached
    assert ev["output_tokens"] == 50
    assert ev["cache_read_tokens"] == 20
    assert ev["cache_write_tokens"] == 30
    assert ev["cache_write_1h_tokens"] == 10


def test_sync_create_records_usage_and_attribution(sdk, ingest):
    client, _ = anthropic_clients(anthropic_handler)
    with track(user_id="user_123", customer_id="company_456", feature="diet_generation", category="health"):
        msg = client.messages.create(model=ANTHROPIC_MODEL, max_tokens=64, messages=MSG)
    assert isinstance(msg, anthropic.types.Message)  # original return type preserved
    assert msg.content[0].text == "Hello there"

    (ev,) = flushed_events(ingest)
    _assert_message_usage(ev)
    assert ev["request_id"] == "req_abc"
    assert ev["service_tier"] == "standard"
    assert ev["status"] == "success" and ev["streamed"] is False
    assert ev["customer_id"] == "company_456" and ev["end_user_id"] == "user_123"
    assert ev["feature"] == "diet_generation" and ev["category"] == "health"
    assert ev["occurred_at"].endswith("Z") and ev["completed_at"].endswith("Z")
    assert isinstance(ev["latency_ms"], int)
    assert ev["sdk"] == {"name": "spendbook-python", "version": spendbook.__version__}
    assert "content" not in ev  # content capture is off by default
    req = ingest.requests[0]
    assert req["path"] == "/api/v1/ingest/batch"
    assert req["headers"]["Authorization"] == "Bearer afk_test_secret_123456"


async def test_async_create(sdk, ingest):
    _, aclient = anthropic_clients(anthropic_handler)
    async with track(customer_id="acme"):
        msg = await aclient.messages.create(model=ANTHROPIC_MODEL, max_tokens=64, messages=MSG)
    assert msg.usage.input_tokens == 100
    (ev,) = flushed_events(ingest)
    _assert_message_usage(ev)
    assert ev["customer_id"] == "acme"


def test_signature_preserved_and_uninstrument(sdk):
    from anthropic.resources.messages import Messages

    assert "max_tokens" in inspect.signature(Messages.create).parameters
    original = Messages.create.__spendbook_original__
    spendbook.instrument()  # idempotent
    assert Messages.create.__spendbook_original__ is original
    spendbook.uninstrument()
    assert Messages.create is original


def test_create_stream_true(sdk, ingest):
    client, _ = anthropic_clients(anthropic_handler)
    with track(feature="chat"):
        stream = client.messages.create(model=ANTHROPIC_MODEL, max_tokens=64, messages=MSG, stream=True)
    assert isinstance(stream, anthropic.Stream)
    types = [e.type for e in stream]
    assert types[0] == "message_start" and types[-1] == "message_stop"

    (ev,) = flushed_events(ingest)
    assert ev["streamed"] is True and ev["status"] == "success"
    assert ev["input_tokens"] == 100 and ev["output_tokens"] == 42
    assert ev["cache_read_tokens"] == 20 and ev["cache_write_tokens"] == 30 and ev["cache_write_1h_tokens"] == 10
    assert ev["request_id"] == "req_stream"
    assert ev["feature"] == "chat"  # attribution captured at call time


def test_messages_stream_helper_final_message(sdk, ingest):
    client, _ = anthropic_clients(anthropic_handler)
    with track(customer_id="c1"), client.messages.stream(model=ANTHROPIC_MODEL, max_tokens=64, messages=MSG) as s:
        final = s.get_final_message()
    assert final.usage.output_tokens == 42
    (ev,) = flushed_events(ingest)
    assert ev["status"] == "success" and ev["streamed"] is True
    assert ev["input_tokens"] == 100 and ev["output_tokens"] == 42
    assert ev["customer_id"] == "c1"


def test_messages_stream_text_stream(sdk, ingest):
    client, _ = anthropic_clients(anthropic_handler)
    with client.messages.stream(model=ANTHROPIC_MODEL, max_tokens=64, messages=MSG) as s:
        text = "".join(s.text_stream)
    assert text == "Hello world"
    (ev,) = flushed_events(ingest)
    assert ev["output_tokens"] == 42 and ev["status"] == "success"


async def test_async_messages_stream(sdk, ingest):
    _, aclient = anthropic_clients(anthropic_handler)
    async with (
        track(customer_id="async-c"),
        aclient.messages.stream(model=ANTHROPIC_MODEL, max_tokens=64, messages=MSG) as s,
    ):
        text = "".join([t async for t in s.text_stream])
    assert text == "Hello world"
    (ev,) = flushed_events(ingest)
    assert ev["output_tokens"] == 42 and ev["customer_id"] == "async-c" and ev["streamed"] is True


async def test_async_create_stream_true(sdk, ingest):
    _, aclient = anthropic_clients(anthropic_handler)
    stream = await aclient.messages.create(model=ANTHROPIC_MODEL, max_tokens=64, messages=MSG, stream=True)
    assert isinstance(stream, anthropic.AsyncStream)
    n = 0
    async for _ in stream:
        n += 1
    assert n > 0
    (ev,) = flushed_events(ingest)
    assert ev["input_tokens"] == 100 and ev["output_tokens"] == 42 and ev["status"] == "success"


def test_stream_abandoned_early_is_cancelled_with_observed_usage(sdk, ingest):
    client, _ = anthropic_clients(anthropic_handler)
    with client.messages.stream(model=ANTHROPIC_MODEL, max_tokens=64, messages=MSG) as s:
        for event in s:
            if event.type == "content_block_start":
                break
    (ev,) = flushed_events(ingest)
    assert ev["status"] == "cancelled"
    assert ev["input_tokens"] == 100  # observed from message_start
    assert ev["output_tokens"] == 1  # no message_delta seen yet: what message_start reported


def test_raw_stream_dropped_without_iteration_records_cancelled(sdk, ingest):
    client, _ = anthropic_clients(anthropic_handler)
    stream = client.messages.create(model=ANTHROPIC_MODEL, max_tokens=64, messages=MSG, stream=True)
    del stream
    gc.collect()
    (ev,) = flushed_events(ingest)
    assert ev["status"] == "cancelled"
    assert ev["metadata"]["usage_missing"] is True
    assert ev["input_tokens"] == 0


def test_api_error_propagates_unchanged_and_is_recorded(sdk, ingest):
    def handler(request):
        return httpx.Response(
            400,
            headers={"request-id": "req_err"},
            json={"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}},
        )

    client, _ = anthropic_clients(handler)
    with pytest.raises(anthropic.BadRequestError) as info:
        client.messages.create(model=ANTHROPIC_MODEL, max_tokens=64, messages=MSG)
    assert info.value.status_code == 400
    (ev,) = flushed_events(ingest)
    assert ev["status"] == "error" and ev["error_type"] == "BadRequestError"
    assert ev["model"] == ANTHROPIC_MODEL  # requested model when no response
    assert ev["request_id"] == "req_err"
    assert ev["input_tokens"] == 0 and ev["output_tokens"] == 0


async def test_async_error_propagates(sdk, ingest):
    def handler(request):
        return httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "x"}})

    _, aclient = anthropic_clients(handler)
    with pytest.raises(anthropic.APIStatusError):
        await aclient.messages.create(model=ANTHROPIC_MODEL, max_tokens=64, messages=MSG)
    (ev,) = flushed_events(ingest)
    assert ev["status"] == "error"


def test_usage_without_cache_breakdown(sdk, ingest):
    usage = {"input_tokens": 7, "output_tokens": 3}

    def handler(request):
        return httpx.Response(200, json=anthropic_message(usage))

    client, _ = anthropic_clients(handler)
    client.messages.create(model=ANTHROPIC_MODEL, max_tokens=64, messages=MSG)
    (ev,) = flushed_events(ingest)
    assert (ev["input_tokens"], ev["output_tokens"], ev["cache_read_tokens"], ev["cache_write_tokens"]) == (7, 3, 0, 0)


def test_not_initialised_is_passthrough(ingest):
    spendbook.instrument()
    try:
        client, _ = anthropic_clients(anthropic_handler)
        msg = client.messages.create(model=ANTHROPIC_MODEL, max_tokens=64, messages=MSG)
        assert msg.usage.output_tokens == 50
        assert ingest.events == []
    finally:
        spendbook.uninstrument()
