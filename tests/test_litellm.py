"""D04: LiteLLM callback, driven with a fake standard logging payload (litellm not required)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

from conftest import flushed_events

from spendbook import track
from spendbook.integrations.litellm import SpendbookCallback, provider_of, usage_of

START = 1735689600.0  # 2025-01-01T00:00:00Z


def payload(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "id": "chatcmpl-litellm-1",
        "call_type": "acompletion",
        "status": "success",
        "model": "claude-test-1",
        "model_group": "claude-default",
        "startTime": START,
        "endTime": START + 1.5,
        "prompt_tokens": 1500,
        "completion_tokens": 80,
        "total_tokens": 1580,
        "response_cost": 0.012345,
        "cache_hit": None,
        "stream": False,
        "end_user": "end_user_9",
        "request_tags": ["customer:acme", "feature:support_reply", "unrelated"],
        "metadata": {
            "user_api_key_team_id": "team_eu",
            "user_api_key_alias": "eu-prod-key",
            "requester_metadata": {"environment": "production", "run_id": "run_42"},
            "usage_object": {
                "prompt_tokens": 1500,
                "completion_tokens": 80,
                "prompt_tokens_details": {"cached_tokens": 1000},
                "cache_read_input_tokens": 1000,
                "cache_creation_input_tokens": 200,
                "completion_tokens_details": {"reasoning_tokens": 30},
            },
        },
    }
    base.update(overrides)
    return base


def kwargs_for(p: Dict[str, Any], provider: str = "anthropic") -> Dict[str, Any]:
    return {"model": p["model"], "litellm_params": {"custom_llm_provider": provider}, "standard_logging_object": p}


async def test_success_event_maps_payload(sdk, ingest):
    cb = SpendbookCallback()
    p = payload()
    await cb.async_log_success_event(kwargs_for(p), None, None, None)
    (ev,) = flushed_events(ingest)
    assert ev["event_id"] == "litellm-chatcmpl-litellm-1"
    assert ev["provider"] == "anthropic" and ev["model"] == "claude-test-1"
    assert ev["input_tokens"] == 300  # 1500 - 1000 cache read - 200 cache write
    assert ev["cache_read_tokens"] == 1000 and ev["cache_write_tokens"] == 200
    assert ev["output_tokens"] == 80 and ev["other_tokens"] == {"reasoning_tokens": 30}
    assert ev["source_reported_cost_micros"] == 12345
    assert ev["customer_id"] == "acme" and ev["feature"] == "support_reply"
    assert ev["environment"] == "production" and ev["run_id"] == "run_42"
    assert ev["end_user_id"] == "end_user_9"
    assert ev["latency_ms"] == 1500 and ev["occurred_at"].startswith("2025-01-01T00:00:00")
    assert ev["metadata"]["litellm_team_id"] == "team_eu"
    assert ev["metadata"]["litellm_model_group"] == "claude-default"


def test_sync_success_metadata_overrides_tags_and_track_is_fallback(sdk, ingest):
    cb = SpendbookCallback()
    p = payload(request_tags=["customer:from_tag"])
    p["metadata"]["requester_metadata"] = {"customer_id": "from_metadata"}
    with track(feature="from_track", customer_id="ignored"):
        cb.log_success_event(kwargs_for(p, "openai"), None, None, None)
    (ev,) = flushed_events(ingest)
    assert ev["customer_id"] == "from_metadata" and ev["feature"] == "from_track"
    assert ev["provider"] == "openai"


async def test_failure_event_records_error_without_tokens(sdk, ingest):
    cb = SpendbookCallback()
    p = payload(status="failure", error_information={"error_class": "RateLimitError"})
    await cb.async_log_failure_event(kwargs_for(p), None, None, None)
    (ev,) = flushed_events(ingest)
    assert ev["status"] == "error" and ev["error_type"] == "RateLimitError"
    assert ev["input_tokens"] == 0 and ev["output_tokens"] == 0


async def test_cache_hits_and_missing_payload_are_skipped(sdk, ingest):
    cb = SpendbookCallback()
    await cb.async_log_success_event(kwargs_for(payload(cache_hit=True)), None, None, None)
    await cb.async_log_success_event({"model": "x"}, None, None, None)
    assert flushed_events(ingest) == []


async def test_datetime_times_from_hook_arguments(sdk, ingest):
    cb = SpendbookCallback()
    p = payload(startTime=None, endTime=None)
    start = datetime(2025, 2, 1, tzinfo=timezone.utc)
    end = datetime(2025, 2, 1, 0, 0, 2, tzinfo=timezone.utc)
    await cb.async_log_success_event(kwargs_for(p), None, start, end)
    (ev,) = flushed_events(ingest)
    assert ev["occurred_at"].startswith("2025-02-01T00:00:00") and ev["latency_ms"] == 2000


def test_provider_mapping():
    assert provider_of({"custom_llm_provider": "azure"}, {}) == "azure_openai"
    assert provider_of({"litellm_params": {"custom_llm_provider": "bedrock_converse"}}, {}) == "bedrock"
    assert provider_of({}, {"hidden_params": {"custom_llm_provider": "vertex_ai"}}) == "vertex"
    assert provider_of({}, {"model": "gemini/gemini-test"}) == "google"
    assert provider_of({"custom_llm_provider": "mistral"}, {}) == "mistral"


def test_usage_without_usage_object_uses_payload_counts():
    usage = usage_of({"prompt_tokens": 50, "completion_tokens": 7, "metadata": {}})
    assert (usage.input_tokens, usage.output_tokens, usage.cache_read_tokens) == (50, 7, 0)


def test_callback_is_a_noop_without_sdk_init():
    assert SpendbookCallback().record(kwargs_for(payload()), None, None, status="success") is None


async def test_sdk_mode_reads_litellm_params_metadata_and_user(sdk, ingest):
    """LiteLLM Python SDK (no proxy): request metadata is in ``litellm_params.metadata``."""
    cb = SpendbookCallback()
    p = payload(request_tags=[], end_user=None)
    p["metadata"] = {"usage_object": {"prompt_tokens": 10, "completion_tokens": 20}}
    kwargs = {
        "user": "u1",
        "custom_llm_provider": "anthropic",
        "litellm_params": {"metadata": {"customer_id": "acme", "feature": "chat"}},
        "standard_logging_object": p,
    }
    await cb.async_log_success_event(kwargs, None, None, None)
    (ev,) = flushed_events(ingest)
    assert ev["customer_id"] == "acme" and ev["feature"] == "chat" and ev["end_user_id"] == "u1"
    assert ev["input_tokens"] == 10 and ev["output_tokens"] == 20
