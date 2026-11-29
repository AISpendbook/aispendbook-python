from __future__ import annotations

import gzip
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

import spendbook

try:
    import httpx2 as httpx  # openai>=3 / anthropic>=2 use httpx2
except ImportError:  # pragma: no cover
    import httpx  # type: ignore[no-redef]

API_KEY = "afk_test_secret_123456"


class IngestServer:
    """In-process ingestion endpoint on 127.0.0.1:<ephemeral>."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.responses: List[Tuple[int, Dict[str, str], Optional[bytes]]] = []  # scripted, FIFO
        self.delay = 0.0
        self.lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = gzip.decompress(raw) if self.headers.get("Content-Encoding") == "gzip" else raw
                payload = json.loads(body)
                with server.lock:
                    server.requests.append({"path": self.path, "headers": dict(self.headers), "json": payload})
                    scripted = server.responses.pop(0) if server.responses else None
                if server.delay:
                    time.sleep(server.delay)
                if scripted is None:
                    n = len(payload.get("events", []))
                    scripted = (200, {}, json.dumps({"accepted": n, "duplicates": 0, "rejected": []}).encode())
                status, headers, out = scripted
                out = out if out is not None else b"{}"
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    @property
    def events(self) -> List[Dict[str, Any]]:
        with self.lock:
            return [e for r in self.requests for e in r["json"]["events"]]

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def ingest():
    server = IngestServer()
    yield server
    server.close()


@pytest.fixture
def init_sdk(ingest: IngestServer, monkeypatch: pytest.MonkeyPatch):
    """Factory: init the SDK against the local ingest server and instrument provider SDKs."""
    monkeypatch.delenv("SPENDBOOK_DISABLED", raising=False)

    def _init(**kwargs: Any) -> spendbook.Client:
        include_usage = kwargs.pop("openai_include_usage", False)
        params = {"api_key": API_KEY, "endpoint": ingest.url, "flush_interval": 0.05, "max_retry_duration": 5.0}
        params.update(kwargs)
        client = spendbook.init(**params)
        spendbook.instrument(openai_include_usage=include_usage)
        return client

    yield _init
    spendbook.uninstrument()
    spendbook._reset_for_tests()


@pytest.fixture
def sdk(init_sdk: Callable[..., spendbook.Client]) -> spendbook.Client:
    return init_sdk()


def flushed_events(server: IngestServer, timeout: float = 5.0) -> List[Dict[str, Any]]:
    assert spendbook.flush(timeout), "flush timed out"
    return server.events


# -- provider mocks -------------------------------------------------------------------------------
def sse(events: List[Tuple[Optional[str], Any]]) -> bytes:
    out = []
    for name, data in events:
        if name:
            out.append(f"event: {name}")
        out.append("data: " + (data if isinstance(data, str) else json.dumps(data)))
        out.append("")
    return ("\n".join(out) + "\n").encode()


def anthropic_clients(handler: Callable[[Any], Any]):
    import anthropic

    sync = anthropic.Anthropic(
        api_key="sk-ant-test-key",
        base_url="http://anthropic.test",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    async_ = anthropic.AsyncAnthropic(
        api_key="sk-ant-test-key",
        base_url="http://anthropic.test",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return sync, async_


def openai_clients(handler: Callable[[Any], Any]):
    import openai

    sync = openai.OpenAI(
        api_key="sk-test-key",
        base_url="http://openai.test/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    async_ = openai.AsyncOpenAI(
        api_key="sk-test-key",
        base_url="http://openai.test/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return sync, async_


ANTHROPIC_MODEL = "claude-test-1"
ANTHROPIC_USAGE = {
    "input_tokens": 100,
    "output_tokens": 50,
    "cache_read_input_tokens": 20,
    "cache_creation_input_tokens": 30,
    "cache_creation": {"ephemeral_1h_input_tokens": 10, "ephemeral_5m_input_tokens": 20},
    "service_tier": "standard",
}


def anthropic_message(usage: Optional[Dict[str, Any]] = None, text: str = "Hello there") -> Dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": ANTHROPIC_MODEL,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": usage or ANTHROPIC_USAGE,
    }


def anthropic_stream_body(output_tokens: int = 42) -> bytes:
    start_usage = dict(ANTHROPIC_USAGE, output_tokens=1)
    start_usage.pop("service_tier")
    message = dict(anthropic_message(start_usage), content=[], stop_reason=None)
    return sse(
        [
            ("message_start", {"type": "message_start", "message": message}),
            (
                "content_block_start",
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            ),
            ("ping", {"type": "ping"}),
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
            ),
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " world"}},
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": output_tokens},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
    )


def anthropic_handler(request: Any) -> Any:
    body = json.loads(request.content)
    if body.get("stream"):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", "request-id": "req_stream"},
            content=anthropic_stream_body(),
        )
    return httpx.Response(200, headers={"request-id": "req_abc"}, json=anthropic_message())


OPENAI_MODEL = "gpt-test-2025-01-01"
CHAT_USAGE = {
    "prompt_tokens": 120,
    "completion_tokens": 40,
    "total_tokens": 160,
    "prompt_tokens_details": {"cached_tokens": 100, "audio_tokens": 0},
    "completion_tokens_details": {"reasoning_tokens": 12},
}


def chat_completion() -> Dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": OPENAI_MODEL,
        "service_tier": "default",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi!"}, "finish_reason": "stop"}],
        "usage": CHAT_USAGE,
    }


def chat_stream_body(include_usage: bool) -> bytes:
    def chunk(**extra: Any) -> Dict[str, Any]:
        base = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": OPENAI_MODEL}
        base.update(extra)
        return base

    events: List[Tuple[Optional[str], Any]] = [
        (None, chunk(choices=[{"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}])),
        (None, chunk(choices=[{"index": 0, "delta": {"content": " there"}, "finish_reason": "stop"}])),
    ]
    if include_usage:
        events.append((None, chunk(choices=[], usage=CHAT_USAGE)))
    events.append((None, "[DONE]"))
    return sse(events)


RESPONSES_USAGE = {
    "input_tokens": 200,
    "input_tokens_details": {"cached_tokens": 50, "cache_write_tokens": 0},
    "output_tokens": 30,
    "output_tokens_details": {"reasoning_tokens": 5},
    "total_tokens": 230,
}


def responses_obj(status: str = "completed", usage: Any = RESPONSES_USAGE) -> Dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": OPENAI_MODEL,
        "status": status,
        "service_tier": "default",
        "output": [
            {
                "type": "message",
                "id": "m1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Hi from responses", "annotations": []}],
            }
        ],
        "usage": usage,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


def responses_stream_body() -> bytes:
    return sse(
        [
            (
                "response.created",
                {"type": "response.created", "sequence_number": 0, "response": responses_obj("in_progress", None)},
            ),
            (
                "response.output_text.delta",
                {
                    "type": "response.output_text.delta",
                    "sequence_number": 1,
                    "item_id": "m1",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": "Hi from responses",
                },
            ),
            ("response.completed", {"type": "response.completed", "sequence_number": 2, "response": responses_obj()}),
        ]
    )


def openai_handler(request: Any) -> Any:
    body = json.loads(request.content)
    headers = {"x-request-id": "req_oai"}
    if request.url.path.endswith("/chat/completions"):
        if body.get("stream"):
            include = bool((body.get("stream_options") or {}).get("include_usage"))
            return httpx.Response(
                200, headers={**headers, "content-type": "text/event-stream"}, content=chat_stream_body(include)
            )
        return httpx.Response(200, headers=headers, json=chat_completion())
    if request.url.path.endswith("/responses"):
        if body.get("stream"):
            return httpx.Response(
                200, headers={**headers, "content-type": "text/event-stream"}, content=responses_stream_body()
            )
        return httpx.Response(200, headers=headers, json=responses_obj())
    return httpx.Response(404, json={"error": {"message": "not found"}})
