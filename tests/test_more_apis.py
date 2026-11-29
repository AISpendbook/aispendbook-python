"""D03: embeddings, Batch results, Realtime and image generation (fake HTTP, no provider calls)."""

from __future__ import annotations

import json
from collections import deque
from typing import Any, Dict, List

import pytest
from conftest import anthropic_clients, anthropic_message, flushed_events, httpx, openai_clients, sse

import spendbook
from spendbook import track


# -- OpenAI embeddings ----------------------------------------------------------------------------
def _embedding_handler(request: Any) -> Any:
    return httpx.Response(
        200,
        headers={"x-request-id": "req_emb"},
        json={
            "object": "list",
            "model": "text-embedding-test",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
            "usage": {"prompt_tokens": 17, "total_tokens": 17},
        },
    )


def test_openai_embeddings(sdk, ingest):
    client, _ = openai_clients(_embedding_handler)
    with track(customer_id="cust_emb", feature="search"):
        client.embeddings.create(model="text-embedding-test", input="hello world")
    (ev,) = flushed_events(ingest)
    assert ev["provider"] == "openai" and ev["model"] == "text-embedding-test"
    assert ev["input_tokens"] == 17 and ev["output_tokens"] == 0
    assert ev["metadata"]["operation"] == "embeddings" and ev["request_id"] == "req_emb"
    assert ev["customer_id"] == "cust_emb"


async def test_openai_async_embeddings(sdk, ingest):
    _, aclient = openai_clients(_embedding_handler)
    await aclient.embeddings.create(model="text-embedding-test", input=["a", "b"])
    (ev,) = flushed_events(ingest)
    assert ev["input_tokens"] == 17


# -- OpenAI images ------------------------------------------------------------------------------
def _image_handler(request: Any) -> Any:
    body = json.loads(request.content)
    if body.get("model") == "gpt-image-test":
        return httpx.Response(
            200,
            json={
                "created": 1,
                "data": [{"b64_json": "AAA"}, {"b64_json": "BBB"}],
                "size": "1024x1024",
                "quality": "high",
                "usage": {
                    "input_tokens": 50,
                    "output_tokens": 4000,
                    "total_tokens": 4050,
                    "input_tokens_details": {"text_tokens": 40, "image_tokens": 10},
                },
            },
        )
    return httpx.Response(200, json={"created": 1, "data": [{"url": "https://img.test/1.png"}]})


def test_gpt_image_generation_records_tokens_count_and_size(sdk, ingest):
    client, _ = openai_clients(_image_handler)
    client.images.generate(model="gpt-image-test", prompt="a cat", n=2)
    (ev,) = flushed_events(ingest)
    assert ev["model"] == "gpt-image-test"
    assert ev["input_tokens"] == 50 and ev["output_tokens"] == 4000
    assert ev["other_tokens"] == {"input_text_tokens": 40, "input_image_tokens": 10}
    assert ev["metadata"]["image_count"] == 2
    assert ev["metadata"]["image_size"] == "1024x1024" and ev["metadata"]["image_quality"] == "high"
    assert "usage_missing" not in ev["metadata"]


async def test_dalle_generation_records_count_and_size_without_tokens(sdk, ingest):
    _, aclient = openai_clients(_image_handler)
    await aclient.images.generate(model="dall-e-test", prompt="a dog", size="512x512")
    (ev,) = flushed_events(ingest)
    assert ev["input_tokens"] == 0 and ev["output_tokens"] == 0
    assert ev["metadata"]["image_count"] == 1 and ev["metadata"]["image_size"] == "512x512"
    assert ev["metadata"]["usage_missing"] is True


def test_streamed_image_generation(sdk, ingest):
    completed = {
        "type": "image_generation.completed",
        "b64_json": "AAA",
        "created_at": 1,
        "size": "1024x1536",
        "quality": "medium",
        "background": "auto",
        "output_format": "png",
        "usage": {
            "input_tokens": 30,
            "output_tokens": 1000,
            "total_tokens": 1030,
            "input_tokens_details": {"text_tokens": 30, "image_tokens": 0},
        },
    }

    def handler(request: Any) -> Any:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", "x-request-id": "req_img"},
            content=sse([("image_generation.completed", completed)]),
        )

    client, _ = openai_clients(handler)
    for _ in client.images.generate(model="gpt-image-test", prompt="x", stream=True):
        pass
    (ev,) = flushed_events(ingest)
    assert ev["streamed"] is True and ev["output_tokens"] == 1000
    assert ev["metadata"]["image_count"] == 1 and ev["metadata"]["image_size"] == "1024x1536"


# -- OpenAI Batch output ------------------------------------------------------------------------
BATCH_LINES = [
    {
        "id": "batch_req_1",
        "custom_id": "acme-ticket-1",
        "response": {
            "status_code": 200,
            "request_id": "req_b1",
            "body": {
                "object": "chat.completion",
                "created": 1735689600,
                "model": "gpt-test",
                "choices": [],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 40},
                },
            },
        },
        "error": None,
    },
    {
        "id": "batch_req_2",
        "custom_id": "acme-ticket-2",
        "response": {
            "status_code": 200,
            "request_id": "req_b2",
            "body": {
                "object": "response",
                "created_at": 1735689601,
                "model": "gpt-test",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        },
        "error": None,
    },
    {"id": "batch_req_3", "custom_id": "acme-ticket-3", "response": None, "error": {"code": "x", "message": "y"}},
]
BATCH_FILE = ("\n".join(json.dumps(line) for line in BATCH_LINES) + "\n").encode()


def _files_handler(request: Any) -> Any:
    if request.url.path.endswith("/files/file-batch/content"):
        return httpx.Response(200, content=BATCH_FILE)
    return httpx.Response(200, content=b'{"prompt": "a training file, not batch output"}\n')


def test_batch_output_download_records_each_request_with_batch_tier(sdk, ingest):
    client, _ = openai_clients(_files_handler)
    with track(customer_id="acme"):
        content = client.files.content("file-batch")
    assert content.content == BATCH_FILE  # caller still gets the full file
    events = sorted(flushed_events(ingest), key=lambda e: e["event_id"])
    assert len(events) == 2  # the failed line has no usage
    chat, resp = events
    assert chat["event_id"] == "openai-batch-batch_req_1" and chat["service_tier"] == "batch"
    assert chat["input_tokens"] == 60 and chat["cache_read_tokens"] == 40 and chat["output_tokens"] == 20
    assert chat["metadata"] == {"batch": True, "batch_custom_id": "acme-ticket-1"}
    assert chat["occurred_at"].startswith("2025-01-01T00:00:00")
    assert chat["customer_id"] == "acme" and chat["request_id"] == "req_b1"
    assert resp["input_tokens"] == 10 and resp["output_tokens"] == 5


async def test_async_batch_download_and_non_batch_files_ignored(sdk, ingest):
    _, aclient = openai_clients(_files_handler)
    await aclient.files.content("file-training")
    assert flushed_events(ingest) == []
    await aclient.files.content("file-batch")
    assert len(flushed_events(ingest)) == 2


# -- Anthropic Message Batches ------------------------------------------------------------------
def _anthropic_batch_handler(request: Any) -> Any:
    path = request.url.path
    if path.endswith("/results"):
        lines = [
            {"custom_id": "c1", "result": {"type": "succeeded", "message": anthropic_message()}},
            {
                "custom_id": "c2",
                "result": {
                    "type": "errored",
                    "error": {"type": "error", "error": {"type": "api_error", "message": "x"}},
                },
            },
        ]
        return httpx.Response(200, content=("\n".join(json.dumps(x) for x in lines) + "\n").encode())
    return httpx.Response(
        200,
        json={
            "id": "msgbatch_1",
            "type": "message_batch",
            "processing_status": "ended",
            "request_counts": {"processing": 0, "succeeded": 1, "errored": 1, "canceled": 0, "expired": 0},
            "ended_at": "2025-01-01T00:00:00Z",
            "created_at": "2025-01-01T00:00:00Z",
            "expires_at": "2025-01-02T00:00:00Z",
            "cancel_initiated_at": None,
            "archived_at": None,
            "results_url": "http://anthropic.test/v1/messages/batches/msgbatch_1/results",
        },
    )


def test_anthropic_batch_results_record_succeeded_with_batch_tier(sdk, ingest):
    client, _ = anthropic_clients(_anthropic_batch_handler)
    with track(feature="nightly_summaries"):
        results = list(client.messages.batches.results("msgbatch_1"))
    assert [r.custom_id for r in results] == ["c1", "c2"]
    (ev,) = flushed_events(ingest)
    assert ev["provider"] == "anthropic" and ev["service_tier"] == "batch"
    assert ev["event_id"] == "anthropic-batch-msgbatch_1-c1"
    assert ev["input_tokens"] == 100 and ev["cache_read_tokens"] == 20 and ev["cache_write_tokens"] == 30
    assert ev["metadata"]["batch"] is True and ev["feature"] == "nightly_summaries"


async def test_async_anthropic_batch_results(sdk, ingest):
    _, aclient = anthropic_clients(_anthropic_batch_handler)
    decoder = await aclient.messages.batches.results(message_batch_id="msgbatch_1")
    seen = [r.custom_id async for r in decoder]
    assert seen == ["c1", "c2"]
    (ev,) = flushed_events(ingest)
    assert ev["event_id"] == "anthropic-batch-msgbatch_1-c1"


# -- OpenAI Realtime ----------------------------------------------------------------------------
REALTIME_EVENTS: List[Dict[str, Any]] = [
    {
        "type": "session.created",
        "event_id": "e1",
        "session": {"type": "realtime", "id": "sess_1", "model": "gpt-realtime-test", "object": "realtime.session"},
    },
    {
        "type": "response.created",
        "event_id": "e2",
        "response": {"id": "resp_rt_1", "object": "realtime.response", "status": "in_progress"},
    },
    {
        "type": "response.done",
        "event_id": "e3",
        "response": {
            "id": "resp_rt_1",
            "object": "realtime.response",
            "status": "completed",
            "usage": {
                "input_tokens": 300,
                "output_tokens": 120,
                "total_tokens": 420,
                "input_token_details": {"cached_tokens": 100, "text_tokens": 50, "audio_tokens": 250},
                "output_token_details": {"text_tokens": 20, "audio_tokens": 100},
            },
        },
    },
]


def _fake_connection(cls: Any, frames: deque) -> Any:
    conn = cls.__new__(cls)  # no websocket: recv_bytes is replaced below
    if cls.__name__.startswith("Async"):

        async def recv_bytes() -> bytes:
            return frames.popleft()

    else:

        def recv_bytes() -> bytes:
            return frames.popleft()

    conn.recv_bytes = recv_bytes
    return conn


def test_realtime_response_done_records_usage(sdk, ingest):
    from openai.resources.realtime.realtime import RealtimeConnection

    conn = _fake_connection(RealtimeConnection, deque(json.dumps(e).encode() for e in REALTIME_EVENTS))
    with track(customer_id="voice_customer"):
        types = [conn.recv().type for _ in REALTIME_EVENTS]
    assert types == ["session.created", "response.created", "response.done"]
    (ev,) = flushed_events(ingest)
    assert ev["provider"] == "openai" and ev["model"] == "gpt-realtime-test"
    assert ev["event_id"] == "openai-realtime-resp_rt_1"
    assert ev["input_tokens"] == 200 and ev["cache_read_tokens"] == 100 and ev["output_tokens"] == 120
    assert ev["other_tokens"] == {
        "input_text_tokens": 50,
        "input_audio_tokens": 250,
        "output_text_tokens": 20,
        "output_audio_tokens": 100,
    }
    assert ev["metadata"]["operation"] == "realtime" and ev["customer_id"] == "voice_customer"


async def test_async_realtime_response_done(sdk, ingest):
    from openai.resources.realtime.realtime import AsyncRealtimeConnection

    conn = _fake_connection(AsyncRealtimeConnection, deque(json.dumps(e).encode() for e in REALTIME_EVENTS))
    for _ in REALTIME_EVENTS:
        await conn.recv()
    (ev,) = flushed_events(ingest)
    assert ev["model"] == "gpt-realtime-test" and ev["output_tokens"] == 120


# -- Google embed_content -----------------------------------------------------------------------
def _genai_client(handler: Any, **kwargs: Any) -> Any:
    genai = pytest.importorskip("google.genai")
    from google.genai import types

    return genai.Client(
        http_options=types.HttpOptions(
            base_url="http://gemini.test",
            httpx_client=httpx.Client(transport=httpx.MockTransport(handler)),
            httpx_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        ),
        **kwargs,
    )


def test_gemini_api_embed_content_flags_missing_usage(sdk, ingest):
    def handler(request: Any) -> Any:
        return httpx.Response(200, json={"embeddings": [{"values": [0.1, 0.2]}]})

    client = _genai_client(handler, api_key="gk-test")
    client.models.embed_content(model="gemini-embedding-test", contents="hello")
    (ev,) = flushed_events(ingest)
    assert ev["provider"] == "google" and ev["model"] == "gemini-embedding-test"
    assert ev["input_tokens"] == 0 and ev["metadata"]["usage_missing"] is True
    assert ev["metadata"]["operation"] == "embeddings"


async def test_vertex_embed_content_sums_token_statistics(sdk, ingest):
    def handler(request: Any) -> Any:
        return httpx.Response(
            200,
            json={
                "predictions": [
                    {"embeddings": {"values": [0.1], "statistics": {"token_count": 7, "truncated": False}}},
                    {"embeddings": {"values": [0.2], "statistics": {"token_count": 5, "truncated": False}}},
                ],
                "metadata": {"billableCharacterCount": 40},
            },
        )

    client = _genai_client(handler, vertexai=True, api_key="vertex-express-test")
    await client.aio.models.embed_content(model="text-embedding-test", contents=["a", "b"])
    (ev,) = flushed_events(ingest)
    assert ev["provider"] == "vertex" and ev["input_tokens"] == 12
    assert ev["metadata"]["billable_character_count"] == 40
    assert "usage_missing" not in ev["metadata"]


def test_new_apis_record_nothing_when_disabled(init_sdk, ingest):
    init_sdk(enabled=False)
    client, _ = openai_clients(_embedding_handler)
    client.embeddings.create(model="text-embedding-test", input="x")
    assert spendbook.get_client().stats == {}
