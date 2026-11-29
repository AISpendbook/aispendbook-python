"""Client: builds IngestEvents from usage + attribution and hands them to the transport."""

from __future__ import annotations

import atexit
import contextlib
import logging
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Mapping, Optional

from ._version import SDK_NAME, __version__
from .config import Config, redact_key
from .context import Attribution, current_attribution
from .redaction import apply_redaction, sanitize_metadata
from .transport import Transport

logger = logging.getLogger("spendbook")

_FIELD_LIMITS = {
    "customer_id": 200,
    "end_user_id": 200,
    "feature": 200,
    "category": 100,
    "workload_type": 100,
    "project_id": 200,
    "organization_ref": 200,
    "trace_id": 200,
    "session_id": 200,
    "run_id": 200,
    "environment": 64,
    "model": 200,
    "provider": 64,
    "request_id": 200,
    "service_tier": 64,
    "error_type": 200,
}
_TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "cache_write_1h_tokens",
)
_STATUSES = ("success", "error", "cancelled")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _non_negative_int(value: Any, name: str) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        logger.warning("spendbook: %s must be an int, got %r; using 0", name, type(value).__name__)
        return 0
    if value < 0:
        logger.warning("spendbook: %s must be >= 0, got %r; using 0", name, value)
        return 0
    return int(value)


class Client:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.transport: Optional[Transport] = Transport(config) if config.active else None

    def __repr__(self) -> str:
        return (
            f"Client(endpoint={self.config.endpoint!r}, api_key={redact_key(self.config.api_key)!r}, "
            f"active={self.active})"
        )

    @property
    def active(self) -> bool:
        return self.transport is not None

    @property
    def stats(self) -> Dict[str, int]:
        return dict(self.transport.stats) if self.transport else {}

    # -- event building ---------------------------------------------------------------------------
    def build_event(
        self,
        *,
        provider: str,
        model: Optional[str],
        occurred_at: datetime,
        completed_at: Optional[datetime] = None,
        latency_ms: Optional[float] = None,
        status: str = "success",
        error_type: Optional[str] = None,
        request_id: Optional[str] = None,
        service_tier: Optional[str] = None,
        streamed: bool = False,
        input_tokens: Any = 0,
        output_tokens: Any = 0,
        cache_read_tokens: Any = 0,
        cache_write_tokens: Any = 0,
        cache_write_1h_tokens: Any = 0,
        other_tokens: Optional[Mapping[str, Any]] = None,
        source_reported_cost_micros: Optional[int] = None,
        attribution: Optional[Attribution] = None,
        overrides: Optional[Mapping[str, Any]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        system_metadata: Optional[Mapping[str, Any]] = None,
        prompt: Optional[str] = None,
        response: Optional[str] = None,
        event_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        attr = attribution if attribution is not None else current_attribution()
        tokens = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_write_tokens": cache_write_tokens,
            "cache_write_1h_tokens": cache_write_1h_tokens,
        }
        event: Dict[str, Any] = {
            "event_id": event_id or str(uuid.uuid4()),
            "occurred_at": iso(occurred_at),
            "provider": provider,
            "model": model,
            "status": status if status in _STATUSES else "success",
            "streamed": bool(streamed),
        }
        for name in _TOKEN_FIELDS:
            event[name] = _non_negative_int(tokens[name], name)
        if event["cache_write_1h_tokens"] > event["cache_write_tokens"]:
            event["cache_write_tokens"] = event["cache_write_1h_tokens"]
        if completed_at is not None:
            event["completed_at"] = iso(completed_at)
        if latency_ms is not None:
            event["latency_ms"] = max(0, int(round(latency_ms)))
        if other_tokens:
            cleaned = {
                str(k): int(v)
                for k, v in other_tokens.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
            }
            if cleaned:
                event["other_tokens"] = cleaned
        if source_reported_cost_micros is not None:
            event["source_reported_cost_micros"] = _non_negative_int(
                source_reported_cost_micros, "source_reported_cost_micros"
            )

        values: Dict[str, Any] = {
            "request_id": request_id,
            "service_tier": service_tier,
            "error_type": error_type,
            "customer_id": attr.customer_id,
            "end_user_id": attr.user_id,
            "feature": attr.feature,
            "category": attr.category,
            "workload_type": attr.workload_type,
            "project_id": attr.project_id,
            "organization_ref": attr.organization_ref,
            "trace_id": attr.trace_id,
            "session_id": attr.session_id,
            "run_id": attr.run_id,
            "environment": attr.environment or self.config.environment,
        }
        if overrides:
            values.update({k: v for k, v in overrides.items() if v is not None})
        for key, value in values.items():
            if value is not None:
                event[key] = str(value)
        for key, limit in _FIELD_LIMITS.items():
            value = event.get(key)
            if isinstance(value, str):
                event[key] = value[:limit]
        if event.get("model") is None:
            event.pop("model")

        merged_meta = dict(attr.metadata)
        if metadata:
            merged_meta.update(metadata)
        clean_meta = sanitize_metadata(merged_meta, self.config.metadata_allowlist)
        if system_metadata:
            for key, value in system_metadata.items():
                if len(clean_meta) < 20 or key in clean_meta:
                    clean_meta[key] = value
        if clean_meta:
            event["metadata"] = clean_meta

        if self.config.capture_content:
            content = {}
            limit = self.config.max_content_chars
            for key, text in (("prompt", prompt), ("response", response)):
                if text:
                    redacted = apply_redaction(text[:limit], self.config.redact)
                    if redacted:
                        content[key] = redacted
            if content:
                event["content"] = content

        event["sdk"] = {"name": SDK_NAME, "version": __version__}
        return event

    def emit(self, event: Dict[str, Any]) -> bool:
        if self.transport is None:
            return False
        return self.transport.enqueue(event)

    def record(self, **kwargs: Any) -> Optional[str]:
        """Build and enqueue an event; returns its event_id (None when inactive)."""
        if self.transport is None:
            return None
        event = self.build_event(**kwargs)
        self.emit(event)
        return event["event_id"]

    def flush(self, timeout: Optional[float] = 5.0) -> bool:
        return self.transport.flush(timeout) if self.transport else True

    def shutdown(self, timeout: Optional[float] = 5.0) -> bool:
        return self.transport.shutdown(timeout) if self.transport else True


# -- global client --------------------------------------------------------------------------------
_client: Optional[Client] = None
_client_lock = threading.Lock()
_atexit_registered = False


def get_client() -> Optional[Client]:
    return _client


def get_active_client() -> Optional[Client]:
    client = _client
    return client if client is not None and client.transport is not None else None


def set_client(client: Optional[Client]) -> Optional[Client]:
    global _client, _atexit_registered
    with _client_lock:
        previous, _client = _client, client
        if not _atexit_registered:
            atexit.register(_atexit_flush)
            _atexit_registered = True
    return previous


def _atexit_flush() -> None:
    client = _client
    if client is not None:
        with contextlib.suppress(Exception):
            client.shutdown(client.config.shutdown_timeout)


def manual_record(
    *,
    provider: str,
    model: Optional[str],
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
    other_tokens: Optional[Mapping[str, int]] = None,
    occurred_at: Optional[datetime] = None,
    completed_at: Optional[datetime] = None,
    latency_ms: Optional[float] = None,
    status: str = "success",
    error_type: Optional[str] = None,
    request_id: Optional[str] = None,
    service_tier: Optional[str] = None,
    streamed: bool = False,
    user_id: Optional[str] = None,
    customer_id: Optional[str] = None,
    feature: Optional[str] = None,
    category: Optional[str] = None,
    workload_type: Optional[str] = None,
    project_id: Optional[str] = None,
    organization_ref: Optional[str] = None,
    trace_id: Optional[str] = None,
    session_id: Optional[str] = None,
    run_id: Optional[str] = None,
    environment: Optional[str] = None,
    source_reported_cost_micros: Optional[int] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    prompt: Optional[str] = None,
    response: Optional[str] = None,
    event_id: Optional[str] = None,
) -> Optional[str]:
    """Record usage for a provider/model the SDK does not auto-instrument.

    Explicit attribution arguments override the active ``track`` context. Returns the event_id,
    or None when the SDK is not initialised / disabled. Never raises.
    """
    client = get_active_client()
    if client is None:
        return None
    try:
        explicit_start = occurred_at is not None
        if completed_at is None:
            if occurred_at is not None and latency_ms is not None:
                completed_at = occurred_at + timedelta(milliseconds=latency_ms)
            else:
                completed_at = utcnow()
        if occurred_at is None:
            occurred_at = completed_at - timedelta(milliseconds=latency_ms or 0)
        if latency_ms is None and explicit_start:
            latency_ms = (completed_at - occurred_at).total_seconds() * 1000.0
        return client.record(
            provider=provider,
            model=model,
            occurred_at=occurred_at,
            completed_at=completed_at,
            latency_ms=latency_ms,
            status=status,
            error_type=error_type,
            request_id=request_id,
            service_tier=service_tier,
            streamed=streamed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_write_1h_tokens=cache_write_1h_tokens,
            other_tokens=other_tokens,
            source_reported_cost_micros=source_reported_cost_micros,
            overrides={
                "end_user_id": user_id,
                "customer_id": customer_id,
                "feature": feature,
                "category": category,
                "workload_type": workload_type,
                "project_id": project_id,
                "organization_ref": organization_ref,
                "trace_id": trace_id,
                "session_id": session_id,
                "run_id": run_id,
                "environment": environment,
            },
            metadata=metadata,
            prompt=prompt,
            response=response,
            event_id=event_id,
        )
    except Exception:
        logger.debug("spendbook: record() failed", exc_info=True)
        return None
