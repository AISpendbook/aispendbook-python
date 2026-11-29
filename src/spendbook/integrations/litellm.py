"""LiteLLM callback (``pip install "aispendbook[litellm]"``).

Works for the LiteLLM Python SDK and the LiteLLM proxy::

    import litellm, spendbook
    from spendbook.integrations.litellm import SpendbookCallback

    spendbook.init()
    litellm.callbacks = [SpendbookCallback()]

Each successful call is read from LiteLLM's standard logging payload
(``kwargs["standard_logging_object"]``) and recorded as one event:

- provider: ``custom_llm_provider`` mapped to AI Spendbook ids (``azure`` -> ``azure_openai``,
  ``bedrock`` / ``bedrock_converse`` -> ``bedrock``, ``vertex_ai`` -> ``vertex``, ``gemini`` ->
  ``google``; others are passed through).
- tokens: ``prompt_tokens`` minus cache reads and cache writes is the uncached input; cache reads
  from ``prompt_tokens_details.cached_tokens`` / ``cache_read_input_tokens``, writes from
  ``cache_creation_input_tokens``.
- ``response_cost`` is sent as ``source_reported_cost_micros`` (stored for comparison, never used
  as spend).
- attribution: request metadata keys (``customer_id``, ``feature``, ``environment``, ``run_id``)
  or request tags (``customer:acme``, ``feature:chat``), the OpenAI ``user`` / end user as
  ``end_user_id``, and the active ``spendbook.track`` context as a fallback.

LiteLLM cache hits are not recorded (no provider request was made). The core SDK does not depend
on litellm: without it installed the class is a plain object with the same methods.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Mapping, Optional, Tuple

from ..client import get_active_client
from ..context import ATTRIBUTION_FIELDS
from ._core import (
    PROVIDER_AZURE_OPENAI,
    PROVIDER_BEDROCK,
    PROVIDER_VERTEX,
    Usage,
    as_int,
    stable_event_id,
)

try:  # pragma: no cover - exercised only when litellm is installed
    from litellm.integrations.custom_logger import CustomLogger as _Base
except Exception:  # pragma: no cover
    _Base = object  # type: ignore[assignment,misc]

logger = logging.getLogger("spendbook")

# LiteLLM ``custom_llm_provider`` -> AI Spendbook provider id (anything else passes through).
PROVIDER_MAP: Dict[str, str] = {
    "azure": PROVIDER_AZURE_OPENAI,
    "azure_ai": PROVIDER_AZURE_OPENAI,
    "bedrock": PROVIDER_BEDROCK,
    "bedrock_converse": PROVIDER_BEDROCK,
    "vertex_ai": PROVIDER_VERTEX,
    "vertex_ai_beta": PROVIDER_VERTEX,
    "gemini": "google",
}
DEFAULT_TAG_SEPARATOR = ":"
MICROS_PER_USD = 1_000_000
# Request-metadata keys read for attribution (``ATTRIBUTION_FIELDS`` names; ``user_id`` is the end user).
DEFAULT_METADATA_KEYS: Tuple[str, ...] = tuple(f for f in ATTRIBUTION_FIELDS if f != "user_id")


def _dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _str(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


def _when(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return datetime.fromtimestamp(value, tz=timezone.utc)
    return None


def provider_of(kwargs: Mapping[str, Any], payload: Mapping[str, Any]) -> str:
    raw = (
        _str(kwargs.get("custom_llm_provider"))
        or _str(_dict(kwargs.get("litellm_params")).get("custom_llm_provider"))
        or _str(_dict(payload.get("hidden_params")).get("custom_llm_provider"))
    )
    if raw is None:
        model = _str(payload.get("model")) or ""
        raw = model.split("/", 1)[0] if "/" in model else "litellm"
    raw = raw.lower()
    return PROVIDER_MAP.get(raw, raw)


def _model(payload: Mapping[str, Any], provider_prefix: str) -> Optional[str]:
    model = _str(payload.get("model"))
    if model and model.lower().startswith(provider_prefix + "/"):
        return model.split("/", 1)[1]
    return model


def usage_of(payload: Mapping[str, Any]) -> Usage:
    usage = _dict(_dict(payload.get("metadata")).get("usage_object"))
    prompt = as_int(usage.get("prompt_tokens", payload.get("prompt_tokens")))
    completion = as_int(usage.get("completion_tokens", payload.get("completion_tokens")))
    details = _dict(usage.get("prompt_tokens_details"))
    cache_read = as_int(details.get("cached_tokens")) or as_int(usage.get("cache_read_input_tokens"))
    cache_write = as_int(usage.get("cache_creation_input_tokens"))
    out = Usage(
        input_tokens=max(prompt - cache_read - cache_write, 0),
        output_tokens=completion,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
    )
    reasoning = as_int(_dict(usage.get("completion_tokens_details")).get("reasoning_tokens"))
    if reasoning:
        out.other_tokens["reasoning_tokens"] = reasoning
    return out


class SpendbookCallback(_Base):  # type: ignore[misc,valid-type]
    """LiteLLM ``CustomLogger`` that records each call to AI Spendbook (never raises)."""

    def __init__(
        self,
        *,
        metadata_keys: Tuple[str, ...] = DEFAULT_METADATA_KEYS,
        tag_separator: str = DEFAULT_TAG_SEPARATOR,
        **kwargs: Any,
    ) -> None:
        if _Base is not object:
            super().__init__(**kwargs)
        self.metadata_keys = metadata_keys
        self.tag_separator = tag_separator

    # -- LiteLLM hooks -----------------------------------------------------------------------------
    async def async_log_success_event(self, kwargs: Any, response_obj: Any, start_time: Any, end_time: Any) -> None:
        self.record(kwargs, start_time, end_time, status="success")

    def log_success_event(self, kwargs: Any, response_obj: Any, start_time: Any, end_time: Any) -> None:
        self.record(kwargs, start_time, end_time, status="success")

    async def async_log_failure_event(self, kwargs: Any, response_obj: Any, start_time: Any, end_time: Any) -> None:
        self.record(kwargs, start_time, end_time, status="error")

    def log_failure_event(self, kwargs: Any, response_obj: Any, start_time: Any, end_time: Any) -> None:
        self.record(kwargs, start_time, end_time, status="error")

    # -- mapping -----------------------------------------------------------------------------------
    def attribution_of(self, kwargs: Mapping[str, Any], payload: Mapping[str, Any]) -> Dict[str, Optional[str]]:
        meta = _dict(payload.get("metadata"))
        # Proxy: the caller's request metadata is ``requester_metadata``. SDK: ``litellm_params.metadata``.
        requested = {
            **_dict(_dict(kwargs.get("litellm_params")).get("metadata")),
            **_dict(meta.get("requester_metadata")),
        }
        tags: Dict[str, str] = {}
        for tag in payload.get("request_tags") or []:
            if isinstance(tag, str) and self.tag_separator in tag:
                key, value = tag.split(self.tag_separator, 1)
                tags.setdefault(key.strip(), value.strip())
        out: Dict[str, Optional[str]] = {}
        for key in self.metadata_keys:
            value = requested.get(key, tags.get(key, tags.get(key.replace("_id", ""))))
            out[key] = str(value) if value not in (None, "") else None
        out["end_user_id"] = (
            _str(payload.get("end_user")) or _str(meta.get("user_api_key_end_user_id")) or _str(kwargs.get("user"))
        )
        return out

    def record(self, kwargs: Any, start_time: Any, end_time: Any, *, status: str) -> Optional[str]:
        client = get_active_client()
        if client is None:
            return None
        try:
            kwargs = _dict(kwargs)
            payload = _dict(kwargs.get("standard_logging_object"))
            if not payload or payload.get("cache_hit") is True:
                return None
            provider = provider_of(kwargs, payload)
            started = _when(payload.get("startTime")) or _when(start_time) or datetime.now(timezone.utc)
            ended = _when(payload.get("endTime")) or _when(end_time) or started
            usage = usage_of(payload) if status == "success" else Usage()
            cost = payload.get("response_cost")
            meta = _dict(payload.get("metadata"))
            system_metadata = {
                k: v
                for k, v in (
                    ("litellm_team_id", _str(meta.get("user_api_key_team_id"))),
                    ("litellm_key_alias", _str(meta.get("user_api_key_alias"))),
                    ("litellm_model_group", _str(payload.get("model_group"))),
                )
                if v
            }
            return client.record(
                provider=provider,
                model=_model(payload, provider) or _str(kwargs.get("model")),
                occurred_at=started,
                completed_at=ended,
                latency_ms=max((ended - started) / timedelta(milliseconds=1), 0.0),
                status=status,
                error_type=_str(_dict(payload.get("error_information")).get("error_class"))
                if status != "success"
                else None,
                streamed=bool(payload.get("stream")),
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                other_tokens=usage.other_tokens,
                source_reported_cost_micros=(
                    round(cost * MICROS_PER_USD)
                    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost > 0
                    else None
                ),
                overrides=self.attribution_of(kwargs, payload),
                system_metadata=system_metadata or None,
                event_id=stable_event_id("litellm", _str(payload.get("id"))) if _str(payload.get("id")) else None,
            )
        except Exception:
            logger.debug("spendbook: litellm callback failed", exc_info=True)
            return None


__all__ = ["PROVIDER_MAP", "SpendbookCallback", "provider_of", "usage_of"]
