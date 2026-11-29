from __future__ import annotations

import json

import openai
import pytest
from conftest import OPENAI_MODEL, flushed_events, httpx, openai_clients, openai_handler

from spendbook import track

MSGS = [{"role": "user", "content": "hi"}]


def _recording_handler(seen: list):
    def handler(request):
        seen.append(json.loads(request.content))
        return openai_handler(request)

    return handler


def test_chat_completion_subtracts_cached_tokens(sdk, ingest):
    client, _ = openai_clients(openai_handler)
    with track(customer_id="cust_1", feature="summarize"):
        completion = client.chat.completions.create(model="gpt-test", messages=MSGS)
    assert isinstance(completion, openai.types.chat.ChatCompletion)
    (ev,) = flushed_events(ingest)
    assert ev["provider"] == "openai"
    assert ev["model"] == OPENAI_MODEL  # model as returned by the API, not as requested
    assert ev["input_tokens"] == 20  # 120 prompt - 100 cached
    assert ev["cache_read_tokens"] == 100
    assert ev["output_tokens"] == 40
    assert ev["other_tokens"] == {"reasoning_tokens": 12}
    assert ev["request_id"] == "req_oai"
    assert ev["service_tier"] == "default"
    assert ev["customer_id"] == "cust_1" and ev["feature"] == "summarize"


async def test_async_chat_completion(sdk, ingest):
    _, aclient = openai_clients(openai_handler)
    async with track(customer_id="async"):
        await aclient.chat.completions.create(model="gpt-test", messages=MSGS)
    (ev,) = flushed_events(ingest)
    assert ev["input_tokens"] == 20 and ev["customer_id"] == "async"


def test_responses_api(sdk, ingest):
    client, _ = openai_clients(openai_handler)
    resp = client.responses.create(model="gpt-test", input="hi")
    assert resp.output_text == "Hi from responses"
    (ev,) = flushed_events(ingest)
    assert ev["input_tokens"] == 150 and ev["cache_read_tokens"] == 50
    assert ev["output_tokens"] == 30 and ev["other_tokens"] == {"reasoning_tokens": 5}
    assert ev["status"] == "success" and ev["streamed"] is False


async def test_async_responses_api(sdk, ingest):
    _, aclient = openai_clients(openai_handler)
    await aclient.responses.create(model="gpt-test", input="hi")
    (ev,) = flushed_events(ingest)
    assert ev["input_tokens"] == 150


def test_chat_stream_with_user_include_usage(sdk, ingest):
    client, _ = openai_clients(openai_handler)
    stream = client.chat.completions.create(
        model="gpt-test", messages=MSGS, stream=True, stream_options={"include_usage": True}
    )
    assert isinstance(stream, openai.Stream)
    text = "".join(c.choices[0].delta.content or "" for c in stream if c.choices)
    assert text == "Hi there"
    (ev,) = flushed_events(ingest)
    assert ev["streamed"] is True and ev["status"] == "success"
    assert ev["input_tokens"] == 20 and ev["cache_read_tokens"] == 100 and ev["output_tokens"] == 40
    assert ev["request_id"] == "req_oai"
    assert "usage_missing" not in ev.get("metadata", {})


def test_chat_stream_without_usage_records_zero_and_flags(sdk, ingest):
    seen: list = []
    client, _ = openai_clients(_recording_handler(seen))
    for _ in client.chat.completions.create(model="gpt-test", messages=MSGS, stream=True):
        pass
    assert "stream_options" not in seen[0]  # request NOT mutated by default
    (ev,) = flushed_events(ingest)
    assert ev["input_tokens"] == 0 and ev["output_tokens"] == 0  # never guessed
    assert ev["metadata"]["usage_missing"] is True
    assert ev["model"] == OPENAI_MODEL and ev["status"] == "success"


def test_chat_stream_opt_in_usage_injection(init_sdk, ingest):
    init_sdk(openai_include_usage=True)
    seen: list = []
    client, _ = openai_clients(_recording_handler(seen))
    user_kwargs = {"model": "gpt-test", "messages": MSGS, "stream": True}
    for _ in client.chat.completions.create(**user_kwargs):
        pass
    assert seen[0]["stream_options"] == {"include_usage": True}
    assert "stream_options" not in user_kwargs  # caller's dict untouched
    (ev,) = flushed_events(ingest)
    assert ev["input_tokens"] == 20 and ev["output_tokens"] == 40


def test_opt_in_injection_respects_explicit_false(init_sdk, ingest):
    init_sdk(openai_include_usage=True)
    seen: list = []
    client, _ = openai_clients(_recording_handler(seen))
    for _ in client.chat.completions.create(
        model="gpt-test", messages=MSGS, stream=True, stream_options={"include_usage": False}
    ):
        pass
    assert seen[0]["stream_options"] == {"include_usage": False}
    (ev,) = flushed_events(ingest)
    assert ev["metadata"]["usage_missing"] is True


async def test_async_chat_stream(sdk, ingest):
    _, aclient = openai_clients(openai_handler)
    stream = await aclient.chat.completions.create(
        model="gpt-test", messages=MSGS, stream=True, stream_options={"include_usage": True}
    )
    async for _ in stream:
        pass
    (ev,) = flushed_events(ingest)
    assert ev["output_tokens"] == 40 and ev["streamed"] is True


def test_chat_stream_closed_early_is_cancelled(sdk, ingest):
    client, _ = openai_clients(openai_handler)
    with client.chat.completions.create(
        model="gpt-test", messages=MSGS, stream=True, stream_options={"include_usage": True}
    ) as stream:
        next(iter(stream))
    (ev,) = flushed_events(ingest)
    assert ev["status"] == "cancelled"
    assert ev["metadata"]["usage_missing"] is True


def test_responses_stream(sdk, ingest):
    client, _ = openai_clients(openai_handler)
    events = [e.type for e in client.responses.create(model="gpt-test", input="hi", stream=True)]
    assert events[-1] == "response.completed"
    (ev,) = flushed_events(ingest)
    assert ev["streamed"] is True and ev["input_tokens"] == 150 and ev["output_tokens"] == 30


def test_error_propagation(sdk, ingest):
    def handler(request):
        return httpx.Response(
            429, headers={"x-request-id": "req_rl"}, json={"error": {"message": "slow down", "type": "rate_limit"}}
        )

    client, _ = openai_clients(handler)
    with pytest.raises(openai.RateLimitError):
        client.chat.completions.create(model="gpt-test", messages=MSGS)
    (ev,) = flushed_events(ingest)
    assert ev["status"] == "error" and ev["error_type"] == "RateLimitError"
    assert ev["request_id"] == "req_rl" and ev["model"] == "gpt-test"


def test_network_error_propagation(sdk, ingest):
    def handler(request):
        raise httpx.ConnectError("boom", request=request)

    client, _ = openai_clients(handler)
    with pytest.raises(openai.APIConnectionError):
        client.chat.completions.create(model="gpt-test", messages=MSGS)
    (ev,) = flushed_events(ingest)
    assert ev["error_type"] == "APIConnectionError"


def test_parse_is_recorded_once(sdk, ingest):
    client, _ = openai_clients(openai_handler)
    client.chat.completions.parse(model="gpt-test", messages=MSGS)
    events = flushed_events(ingest)
    assert len(events) == 1 and events[0]["input_tokens"] == 20
