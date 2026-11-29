from __future__ import annotations

import os
import socket
import threading
import time

import pytest
from conftest import ANTHROPIC_MODEL, API_KEY, anthropic_clients, anthropic_handler, flushed_events

import spendbook
from spendbook.config import Config
from spendbook.transport import Transport

MSG = [{"role": "user", "content": "hi"}]


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _event(i: int = 0) -> dict:
    return {"event_id": f"e{i}", "provider": "x", "occurred_at": "2026-01-01T00:00:00.000Z"}


def test_endpoint_down_host_call_still_succeeds(init_sdk):
    init_sdk(endpoint=f"http://127.0.0.1:{_free_port()}", max_retry_duration=1.0)
    client, _ = anthropic_clients(anthropic_handler)
    msg = client.messages.create(model=ANTHROPIC_MODEL, max_tokens=8, messages=MSG)
    assert msg.usage.input_tokens == 100
    assert spendbook.flush(5)  # processed (abandoned) within the retry budget
    stats = spendbook.get_client().stats
    assert stats["failed"] == 1 and stats["retries"] >= 1


def test_raising_transport_does_not_break_host(sdk, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("telemetry exploded")

    monkeypatch.setattr(Transport, "_post", boom)
    client, _ = anthropic_clients(anthropic_handler)
    for _ in range(3):
        assert client.messages.create(model=ANTHROPIC_MODEL, max_tokens=8, messages=MSG).usage.output_tokens == 50
    assert spendbook.flush(5)
    assert spendbook.get_client().stats["failed"] == 3


def test_event_building_failure_does_not_break_host(sdk, monkeypatch):
    monkeypatch.setattr(spendbook.Client, "build_event", lambda *a, **k: 1 / 0)
    client, _ = anthropic_clients(anthropic_handler)
    assert client.messages.create(model=ANTHROPIC_MODEL, max_tokens=8, messages=MSG).usage.output_tokens == 50


def test_retries_reuse_event_ids(init_sdk, ingest):
    init_sdk()
    ingest.responses = [(500, {}, None), (429, {"Retry-After": "0"}, None)]
    ids = [spendbook.record(provider="custom", model="m", input_tokens=i + 1) for i in range(3)]
    events = flushed_events(ingest)
    assert len(ingest.requests) == 3  # 500 -> 429 -> 200
    batches = [[e["event_id"] for e in r["json"]["events"]] for r in ingest.requests]
    assert batches[0] == batches[1] == batches[2] == ids  # same idempotency keys on every retry
    assert len({e["event_id"] for e in events}) == 3
    assert spendbook.get_client().stats["sent"] == 3


def test_grouping_keys_and_source_reported_cost_are_sent(init_sdk, ingest):
    init_sdk()
    with spendbook.track(trace_id="tr_1", session_id="sess_1", environment="staging"):
        spendbook.record(provider="custom", model="m", run_id="run_9", environment="production",
                         source_reported_cost_micros=1_250_000)
        spendbook.record(provider="custom", model="m")
    first, second = flushed_events(ingest)
    assert (first["trace_id"], first["session_id"], first["run_id"], first["environment"]) == (
        "tr_1", "sess_1", "run_9", "production")
    assert first["source_reported_cost_micros"] == 1_250_000
    assert second["environment"] == "staging"
    assert "run_id" not in second and "source_reported_cost_micros" not in second


def test_no_retry_on_4xx(init_sdk, ingest):
    init_sdk()
    ingest.responses = [(422, {}, b'{"detail":"bad"}')]
    spendbook.record(provider="custom", model="m")
    assert spendbook.flush(5)
    assert len(ingest.requests) == 1
    assert spendbook.get_client().stats["failed"] == 1


def test_401_logs_warning_without_key(init_sdk, ingest, caplog):
    init_sdk()
    ingest.responses = [(401, {}, None)]
    with caplog.at_level("DEBUG", logger="spendbook"):
        spendbook.record(provider="custom", model="m")
        assert spendbook.flush(5)
    assert any("401" in r.getMessage() for r in caplog.records)
    assert all(API_KEY not in r.getMessage() for r in caplog.records)


def test_batching_respects_max_batch_size(init_sdk, ingest):
    init_sdk(max_batch_size=10, flush_interval=10)
    for i in range(25):
        spendbook.record(provider="custom", model="m", input_tokens=i)
    assert spendbook.flush(5)
    sizes = [len(r["json"]["events"]) for r in ingest.requests]
    assert sum(sizes) == 25 and max(sizes) <= 10


def test_time_based_batch(init_sdk, ingest):
    init_sdk(flush_interval=0.1)
    spendbook.record(provider="custom", model="m")
    deadline = time.time() + 3
    while not ingest.requests and time.time() < deadline:
        time.sleep(0.02)
    assert len(ingest.events) == 1  # sent by the timer, without flush()


def test_gzip(init_sdk, ingest):
    init_sdk(gzip=True)
    spendbook.record(provider="custom", model="m")
    (ev,) = flushed_events(ingest)
    assert ingest.requests[0]["headers"]["Content-Encoding"] == "gzip"


def _blocked_transport(ingest, **cfg) -> tuple:
    """Transport whose worker is stuck sending, so the queue fills up."""
    config = Config(api_key=API_KEY, endpoint=ingest.url, flush_interval=0, max_batch_size=1, **cfg)
    transport = Transport(config)
    gate = threading.Event()
    sent: list = []
    original = transport._post

    def slow_post(body, headers):
        gate.wait(5)
        sent.append(body)
        return original(body, headers)

    transport._post = slow_post  # type: ignore[method-assign]
    return transport, gate, sent


def test_queue_overflow_drop_newest(ingest):
    transport, gate, _ = _blocked_transport(ingest, max_queue_size=5)
    t0 = time.perf_counter()
    results = [transport.enqueue(_event(i)) for i in range(50)]
    assert time.perf_counter() - t0 < 0.5  # enqueue never blocks
    assert results.count(False) >= 40
    assert transport.stats["dropped"] == results.count(False)
    gate.set()
    assert transport.flush(5)
    ids = [e["event_id"] for e in ingest.events]
    assert ids[0] == "e0" and "e49" not in ids  # newest dropped
    transport.shutdown(1)


def test_queue_overflow_drop_oldest(ingest):
    transport, gate, _ = _blocked_transport(ingest, max_queue_size=5, overflow_policy="drop_oldest")
    for i in range(50):
        transport.enqueue(_event(i))
    assert transport.stats["dropped"] >= 40
    gate.set()
    assert transport.flush(5)
    ids = [e["event_id"] for e in ingest.events]
    assert "e49" in ids  # newest kept
    transport.shutdown(1)


def test_flush_and_shutdown(init_sdk, ingest):
    init_sdk(flush_interval=30)  # only flush() can send within the test
    for _ in range(5):
        spendbook.record(provider="custom", model="m")
    assert spendbook.flush(5)
    assert len(ingest.events) == 5
    spendbook.record(provider="custom", model="m")
    assert spendbook.shutdown(5)
    assert len(ingest.events) == 6
    assert spendbook.record(provider="custom", model="m") is not None  # accepted call, but dropped
    assert spendbook.get_client().stats["dropped"] == 1
    assert len(ingest.events) == 6


def test_flush_timeout_returns_false(init_sdk, ingest):
    init_sdk()
    ingest.delay = 1.0
    spendbook.record(provider="custom", model="m")
    assert spendbook.flush(0.1) is False
    assert spendbook.flush(5) is True


def test_disabled_via_env(monkeypatch, ingest):
    monkeypatch.setenv("SPENDBOOK_DISABLED", "1")
    client = spendbook.init(api_key=API_KEY, endpoint=ingest.url)
    try:
        assert not client.active
        assert spendbook.instrument() == {"openai": False, "anthropic": False, "google": False, "bedrock": False}
        assert spendbook.record(provider="custom", model="m") is None
        assert spendbook.flush(1)
        assert ingest.requests == []
    finally:
        spendbook._reset_for_tests()


def test_disabled_via_init(ingest, monkeypatch):
    monkeypatch.delenv("SPENDBOOK_DISABLED", raising=False)
    spendbook.init(api_key=API_KEY, endpoint=ingest.url, enabled=False)
    try:
        assert spendbook.record(provider="custom", model="m") is None
    finally:
        spendbook._reset_for_tests()


def test_env_configuration(monkeypatch, ingest):
    monkeypatch.delenv("SPENDBOOK_DISABLED", raising=False)
    monkeypatch.setenv("SPENDBOOK_API_KEY", API_KEY)
    monkeypatch.setenv("SPENDBOOK_ENDPOINT", ingest.url + "/")
    client = spendbook.init(flush_interval=0.05)
    try:
        assert client.active and client.config.endpoint == ingest.url
        spendbook.record(provider="custom", model="m")
        assert len(flushed_events(ingest)) == 1
    finally:
        spendbook._reset_for_tests()


def test_missing_key_disables(monkeypatch):
    monkeypatch.delenv("SPENDBOOK_API_KEY", raising=False)
    monkeypatch.delenv("SPENDBOOK_DISABLED", raising=False)
    client = spendbook.init(endpoint="http://127.0.0.1:1")
    try:
        assert not client.active
    finally:
        spendbook._reset_for_tests()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
@pytest.mark.filterwarnings("ignore:This process.*multi-threaded:DeprecationWarning")
def test_fork_safety(init_sdk, ingest):
    init_sdk()
    spendbook.record(provider="custom", model="parent-1")
    assert spendbook.flush(5)
    pid = os.fork()
    if pid == 0:  # child: new worker thread must start and deliver its own events
        code = 1
        try:
            spendbook.record(provider="custom", model="child")
            code = 0 if spendbook.flush(5) else 2
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    assert os.WEXITSTATUS(status) == 0
    spendbook.record(provider="custom", model="parent-2")
    models = sorted(e["model"] for e in flushed_events(ingest))
    assert models == ["child", "parent-1", "parent-2"]
