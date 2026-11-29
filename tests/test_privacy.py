from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from conftest import (
    ANTHROPIC_MODEL,
    API_KEY,
    anthropic_clients,
    anthropic_handler,
    flushed_events,
    openai_clients,
    openai_handler,
)

import spendbook
from spendbook import redact_text, track
from spendbook.redaction import sanitize_metadata


def test_builtin_redaction_patterns():
    text = (
        "mail jane.doe@example.com call +1 (415) 555-0123 or 415-555-0199, "
        "card 4242 4242 4242 4242, keys sk-proj-abcdefghijklmnop afk_live_123456789 "
        "sk-ant-api03-zzzzzzzzzzzz, header Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc.def"
    )
    out = redact_text(text)
    for secret in (
        "jane.doe@example.com",
        "555-0123",
        "555-0199",
        "4242 4242 4242 4242",
        "sk-proj-",
        "afk_live",
        "sk-ant-",
        "eyJhbGci",
    ):
        assert secret not in out, secret
    assert "[REDACTED_EMAIL]" in out and "[REDACTED_CARD]" in out and "[REDACTED_PHONE]" in out
    assert "[REDACTED_API_KEY]" in out and "Bearer [REDACTED]" in out


def test_non_luhn_numbers_are_not_cards():
    assert "[REDACTED_CARD]" not in redact_text("order 1234 5678 9012 3456")
    assert redact_text("there are 42 apples") == "there are 42 apples"


def test_content_not_captured_by_default(sdk, ingest):
    client, _ = anthropic_clients(anthropic_handler)
    client.messages.create(model=ANTHROPIC_MODEL, max_tokens=8, messages=[{"role": "user", "content": "secret"}])
    (ev,) = flushed_events(ingest)
    assert "content" not in ev
    assert "secret" not in str(ingest.requests[0]["json"])


def test_content_capture_opt_in_with_redaction_and_hook(init_sdk, ingest):
    init_sdk(capture_content=True, redact=lambda s: s.replace("Bob", "[NAME]"))
    client, _ = anthropic_clients(anthropic_handler)
    client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=8,
        system="be nice",
        messages=[{"role": "user", "content": "I am Bob, email bob@corp.com, key sk-abcdefghijklmnopq"}],
    )
    (ev,) = flushed_events(ingest)
    prompt = ev["content"]["prompt"]
    assert "Bob" not in prompt and "[NAME]" in prompt
    assert "bob@corp.com" not in prompt and "sk-abcdefghijklmnopq" not in prompt
    assert "be nice" in prompt
    assert ev["content"]["response"] == "Hello there"


def test_content_capture_for_streams(init_sdk, ingest):
    init_sdk(capture_content=True)
    client, _ = anthropic_clients(anthropic_handler)
    with client.messages.stream(model=ANTHROPIC_MODEL, max_tokens=8, messages=[{"role": "user", "content": "x"}]) as s:
        s.until_done()
    oclient, _ = openai_clients(openai_handler)
    for _ in oclient.chat.completions.create(model="m", messages=[{"role": "user", "content": "y"}], stream=True):
        pass
    a, o = flushed_events(ingest)
    assert a["content"]["response"] == "Hello world"
    assert o["content"]["response"] == "Hi there"


def test_failing_redact_hook_drops_content(init_sdk, ingest):
    def bad(_):
        raise RuntimeError

    init_sdk(capture_content=True, redact=bad)
    client, _ = anthropic_clients(anthropic_handler)
    client.messages.create(model=ANTHROPIC_MODEL, max_tokens=8, messages=[{"role": "user", "content": "x"}])
    (ev,) = flushed_events(ingest)
    assert "content" not in ev and ev["input_tokens"] == 100


def test_metadata_sanitisation():
    meta = {
        "plan": "pro",
        "seats": 3,
        "ratio": 0.5,
        "beta": True,
        "password": "hunter2",
        "api_key": "x",
        "auth_token": "y",
        "note": "Bearer abcdefghijklmnop",
        "leak": "sk-abcdefghijklmnop",
        "nested": {"a": 1},
        "long": "x" * 1000,
        "nan": float("nan"),
    }
    out = sanitize_metadata(meta)
    assert out["plan"] == "pro" and out["seats"] == 3 and out["ratio"] == 0.5 and out["beta"] is True
    for dropped in ("password", "api_key", "auth_token", "note", "leak", "nested", "nan"):
        assert dropped not in out
    assert len(out["long"]) == 256
    assert len(sanitize_metadata({f"k{i}": i for i in range(50)})) == 20
    assert sanitize_metadata({"plan": "a", "other": "b"}, frozenset({"plan"})) == {"plan": "a"}


def test_metadata_allowlist_end_to_end(init_sdk, ingest):
    init_sdk(metadata_allowlist=["plan"])
    with track(customer_id="c", metadata={"plan": "pro", "region": "eu"}):
        spendbook.record(provider="custom", model="m")
    (ev,) = flushed_events(ingest)
    assert ev["metadata"] == {"plan": "pro"}


def test_api_key_never_in_repr_or_logs(init_sdk, ingest, caplog):
    with caplog.at_level(logging.DEBUG, logger="spendbook"):
        client = init_sdk()
        spendbook.record(provider="custom", model="m")
        spendbook.flush(5)
    assert API_KEY not in repr(client) and API_KEY not in repr(client.config)
    assert API_KEY not in repr(client.transport)
    assert "afk_****" in repr(client.config)
    assert all(API_KEY not in r.getMessage() for r in caplog.records)


def test_manual_record(sdk, ingest):
    start = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    with track(customer_id="ctx_customer", feature="ctx_feature"):
        event_id = spendbook.record(
            provider="mistral",
            model="mistral-large",
            input_tokens=10,
            output_tokens=5,
            other_tokens={"image_tokens": 3},
            occurred_at=start,
            latency_ms=1500,
            feature="explicit_feature",
            metadata={"route": "/x"},
        )
    (ev,) = flushed_events(ingest)
    assert ev["event_id"] == event_id
    assert ev["provider"] == "mistral" and ev["model"] == "mistral-large"
    assert ev["customer_id"] == "ctx_customer"  # from context
    assert ev["feature"] == "explicit_feature"  # explicit overrides context
    assert ev["occurred_at"] == "2026-01-02T03:04:05.000Z"
    assert ev["completed_at"] == (start + timedelta(seconds=1.5)).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )
    assert ev["latency_ms"] == 1500 and ev["other_tokens"] == {"image_tokens": 3}
    assert ev["metadata"] == {"route": "/x"}


def test_manual_record_invalid_tokens_never_raise(sdk, ingest):
    spendbook.record(provider="x", model="m", input_tokens="ten", output_tokens=-5)  # type: ignore[arg-type]
    (ev,) = flushed_events(ingest)
    assert ev["input_tokens"] == 0 and ev["output_tokens"] == 0


def test_record_when_not_initialised_returns_none():
    assert spendbook.get_client() is None or not spendbook.get_client().active
    assert spendbook.record(provider="x", model="m") is None


def test_default_environment_is_its_own_field(init_sdk, ingest, monkeypatch):
    monkeypatch.setenv("SPENDBOOK_ENVIRONMENT", "staging")
    init_sdk(environment="production")
    spendbook.record(provider="custom", model="m", project_id="search")
    with track(environment="eval"):
        spendbook.record(provider="custom", model="m")
    first, second = flushed_events(ingest)
    assert (first["environment"], first["project_id"]) == ("production", "search")
    assert second["environment"] == "eval" and "project_id" not in second


def test_environment_from_env_var(init_sdk, ingest, monkeypatch):
    monkeypatch.setenv("SPENDBOOK_ENVIRONMENT", "staging")
    init_sdk()
    spendbook.record(provider="custom", model="m")
    (ev,) = flushed_events(ingest)
    assert ev["environment"] == "staging"
