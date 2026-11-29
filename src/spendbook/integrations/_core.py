"""Shared instrumentation machinery: patch registry, call spans and transparent stream observation.

Every helper here swallows its own errors (logged at DEBUG on the ``spendbook`` logger) so a
telemetry bug can never change the behaviour of the host application's provider call.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import logging
import time
import weakref
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..client import Client, get_active_client, utcnow
from ..context import Attribution, current_attribution

logger = logging.getLogger("spendbook")

ORIGINAL_ATTR = "__spendbook_original__"


# -- patch registry -------------------------------------------------------------------------------
_patched: Dict[Tuple[type, str], Any] = {}


def patch_method(cls: type, name: str, make_wrapper: Callable[[Any], Any]) -> bool:
    """Replace ``cls.name`` with ``make_wrapper(original)``. Idempotent."""
    original = cls.__dict__.get(name)
    if original is None or getattr(original, ORIGINAL_ATTR, None) is not None:
        return False
    wrapper = make_wrapper(original)
    functools.update_wrapper(wrapper, original)
    setattr(wrapper, ORIGINAL_ATTR, original)
    setattr(cls, name, wrapper)
    _patched[(cls, name)] = original
    return True


def unpatch_all() -> None:
    for (cls, name), original in list(_patched.items()):
        current = cls.__dict__.get(name)
        if current is not None and getattr(current, ORIGINAL_ATTR, None) is original:
            setattr(cls, name, original)
        _patched.pop((cls, name), None)


# -- provider of the owning client (Bedrock / Vertex / Azure reuse the same resource classes) -------
PROVIDER_AZURE_OPENAI = "azure_openai"
PROVIDER_BEDROCK = "bedrock"
PROVIDER_VERTEX = "vertex"

# Client class name (anywhere in the MRO) -> provider id reported to AI Spendbook.
CLIENT_CLASS_PROVIDERS: Dict[str, str] = {
    "BaseAzureClient": PROVIDER_AZURE_OPENAI,
    "AzureOpenAI": PROVIDER_AZURE_OPENAI,
    "AsyncAzureOpenAI": PROVIDER_AZURE_OPENAI,
    "AnthropicBedrock": PROVIDER_BEDROCK,
    "AsyncAnthropicBedrock": PROVIDER_BEDROCK,
    "AnthropicBedrockMantle": PROVIDER_BEDROCK,
    "AsyncAnthropicBedrockMantle": PROVIDER_BEDROCK,
    "AnthropicVertex": PROVIDER_VERTEX,
    "AsyncAnthropicVertex": PROVIDER_VERTEX,
}


def client_provider(resource: Any, default: str) -> str:
    """Provider id for the client that owns an SDK resource (``resource._client``)."""
    try:
        client = getattr(resource, "_client", None)
        if client is None:
            return default
        for cls in type(client).__mro__:
            provider = CLIENT_CLASS_PROVIDERS.get(cls.__name__)
            if provider is not None:
                return provider
    except Exception:
        logger.debug("spendbook: could not resolve client provider", exc_info=True)
    return default


# -- usage + spans --------------------------------------------------------------------------------
@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_1h_tokens: int = 0
    other_tokens: Dict[str, int] = field(default_factory=dict)


def as_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value) if value > 0 else 0


def serialize_prompt(obj: Any) -> Optional[str]:
    """Serialize request content for capture without consuming iterators."""
    if obj is None:
        return None
    if isinstance(obj, str):
        return obj
    if not isinstance(obj, (list, tuple, dict)):
        return None
    try:
        return json.dumps(obj, default=str, ensure_ascii=False)
    except Exception:
        return None


def error_status(exc: BaseException) -> str:
    if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, GeneratorExit)):
        return "cancelled"
    return "error"


class CallSpan:
    """One provider request: captures attribution + start time, emits exactly one event."""

    def __init__(
        self,
        client: Client,
        provider: str,
        request_model: Any,
        *,
        streamed: bool = False,
        prompt: Optional[str] = None,
        attribution: Optional[Attribution] = None,
    ) -> None:
        self.client = client
        self.provider = provider
        self.request_model = request_model if isinstance(request_model, str) else None
        self.streamed = streamed
        self.prompt = prompt
        self.attribution = attribution if attribution is not None else current_attribution()
        self.occurred_at = utcnow()
        self._t0 = time.perf_counter()
        self.done = False

    def finish(
        self,
        *,
        status: str = "success",
        usage: Optional[Usage] = None,
        model: Optional[str] = None,
        request_id: Optional[str] = None,
        service_tier: Optional[str] = None,
        error_type: Optional[str] = None,
        response_text: Optional[str] = None,
        system_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self.done:
            return
        self.done = True
        try:
            latency_ms = (time.perf_counter() - self._t0) * 1000.0
            usage = usage or Usage()
            self.client.record(
                provider=self.provider,
                model=model or self.request_model,
                occurred_at=self.occurred_at,
                completed_at=utcnow(),
                latency_ms=latency_ms,
                status=status,
                error_type=error_type,
                request_id=request_id,
                service_tier=service_tier,
                streamed=self.streamed,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                cache_write_1h_tokens=usage.cache_write_1h_tokens,
                other_tokens=usage.other_tokens,
                attribution=self.attribution,
                system_metadata=system_metadata,
                prompt=self.prompt,
                response=response_text,
            )
        except Exception:
            logger.debug("spendbook: failed to record event", exc_info=True)

    def fail(self, exc: BaseException) -> None:
        self.finish(
            status=error_status(exc),
            error_type=type(exc).__name__,
            request_id=_safe_str(getattr(exc, "request_id", None)),
        )


def record_usage(
    provider: str,
    model: Optional[str],
    usage: Usage,
    *,
    occurred_at: Optional[datetime] = None,
    event_id: Optional[str] = None,
    request_id: Optional[str] = None,
    service_tier: Optional[str] = None,
    status: str = "success",
    system_metadata: Optional[Dict[str, Any]] = None,
    attribution: Optional[Attribution] = None,
) -> None:
    """Record usage that is not tied to one timed request (batch results, realtime responses)."""
    client = get_active_client()
    if client is None:
        return
    try:
        client.record(
            provider=provider,
            model=model,
            occurred_at=occurred_at or utcnow(),
            status=status,
            request_id=request_id,
            service_tier=service_tier,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            cache_write_1h_tokens=usage.cache_write_1h_tokens,
            other_tokens=usage.other_tokens,
            attribution=attribution,
            system_metadata=system_metadata,
            event_id=event_id,
        )
    except Exception:
        logger.debug("spendbook: failed to record usage", exc_info=True)


def stable_event_id(*parts: Any) -> str:
    """Deterministic event id so re-reading the same result is deduplicated by the API."""
    return "-".join(str(p) for p in parts if p).replace("/", "_")[:200]


def _safe_str(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


def start_span(
    provider: str,
    kwargs: Dict[str, Any],
    prompt_fn: Callable[[Dict[str, Any]], Any],
    *,
    streamed: bool,
    attribution: Optional[Attribution] = None,
) -> Optional[CallSpan]:
    client = get_active_client()
    if client is None:
        return None
    try:
        prompt = serialize_prompt(prompt_fn(kwargs)) if client.config.capture_content else None
        return CallSpan(
            client, provider, kwargs.get("model"), streamed=streamed, prompt=prompt, attribution=attribution
        )
    except Exception:
        logger.debug("spendbook: failed to start span", exc_info=True)
        return None


def safe(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except Exception:
        logger.debug("spendbook: instrumentation error in %s", getattr(fn, "__name__", fn), exc_info=True)
        return None


# -- stream observation ---------------------------------------------------------------------------
class StreamObserver:
    """Provider-specific accumulator fed with each streamed item."""

    def __init__(self, capture_content: bool) -> None:
        self.capture_content = capture_content
        self.text_parts: List[str] = []

    def observe(self, item: Any) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def finish_kwargs(self) -> Dict[str, Any]:  # pragma: no cover - interface
        """kwargs for CallSpan.finish (usage, model, request_id, ... and optionally status)."""
        raise NotImplementedError

    def response_text(self) -> Optional[str]:
        return "".join(self.text_parts) if self.capture_content and self.text_parts else None


def _finish_from_observer(
    span: CallSpan, observer: StreamObserver, status: str, error_type: Optional[str] = None
) -> None:
    if span.done:
        return
    kwargs: Dict[str, Any] = safe(observer.finish_kwargs) or {}
    if status != "success" or "status" not in kwargs:
        kwargs["status"] = status
    if error_type is not None:
        kwargs["error_type"] = error_type
    kwargs.setdefault("response_text", safe(observer.response_text))
    span.finish(**kwargs)


def wrap_sync_stream(stream: Any, observer: StreamObserver, span: CallSpan) -> Any:
    """Observe a provider ``Stream`` in place (same object returned to the caller).

    Records success when iteration completes, error when it raises, cancelled when the stream
    is closed / garbage collected before completion.
    """
    try:
        inner = stream._iterator
    except Exception:
        logger.debug("spendbook: unsupported stream object %r", type(stream), exc_info=True)
        span.finish(status="success", system_metadata={"usage_missing": True})
        return stream

    def observed() -> Any:
        try:
            for item in inner:
                try:
                    observer.observe(item)
                except Exception:
                    logger.debug("spendbook: stream observer error", exc_info=True)
                yield item
        except GeneratorExit:
            _finish_from_observer(span, observer, "cancelled")
            close = getattr(inner, "close", None)
            if close is not None:
                safe(close)
            raise
        except BaseException as exc:
            _finish_from_observer(span, observer, error_status(exc), type(exc).__name__)
            raise
        else:
            _finish_from_observer(span, observer, "success")

    try:
        stream._iterator = observed()
        _patch_close(stream, lambda: _finish_from_observer(span, observer, "cancelled"))
    except Exception:
        logger.debug("spendbook: could not observe stream", exc_info=True)
    return stream


def wrap_async_stream(stream: Any, observer: StreamObserver, span: CallSpan) -> Any:
    try:
        inner = stream._iterator
    except Exception:
        logger.debug("spendbook: unsupported async stream object %r", type(stream), exc_info=True)
        span.finish(status="success", system_metadata={"usage_missing": True})
        return stream

    async def observed() -> Any:
        try:
            async for item in inner:
                try:
                    observer.observe(item)
                except Exception:
                    logger.debug("spendbook: stream observer error", exc_info=True)
                yield item
        except GeneratorExit:
            _finish_from_observer(span, observer, "cancelled")
            aclose = getattr(inner, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:
                    logger.debug("spendbook: error closing inner stream", exc_info=True)
            raise
        except BaseException as exc:
            _finish_from_observer(span, observer, error_status(exc), type(exc).__name__)
            raise
        else:
            _finish_from_observer(span, observer, "success")

    try:
        stream._iterator = observed()
        _patch_close(stream, lambda: _finish_from_observer(span, observer, "cancelled"))
    except Exception:
        logger.debug("spendbook: could not observe async stream", exc_info=True)
    return stream


def _patch_close(stream: Any, on_close: Callable[[], None]) -> None:
    """Shadow ``stream.close`` on the instance so an early close records a cancelled event.

    Holds the stream only weakly to avoid a reference cycle that would delay closing the
    HTTP response when the caller drops the stream.
    """
    # A stream dropped without being iterated or closed still yields a (cancelled) event.
    weakref.finalize(stream, safe, on_close)
    cls_close = getattr(type(stream), "close", None)
    if cls_close is None:
        return
    ref = weakref.ref(stream)

    if inspect.iscoroutinefunction(cls_close):

        async def aclose_wrapper(*args: Any, **kwargs: Any) -> Any:
            safe(on_close)
            obj = ref()
            if obj is not None:
                return await cls_close(obj, *args, **kwargs)
            return None

        stream.close = aclose_wrapper
    else:

        def close_wrapper(*args: Any, **kwargs: Any) -> Any:
            safe(on_close)
            obj = ref()
            if obj is not None:
                return cls_close(obj, *args, **kwargs)
            return None

        stream.close = close_wrapper


def response_header(stream: Any, name: str) -> Optional[str]:
    try:
        value = stream.response.headers.get(name)
        return value if isinstance(value, str) and value else None
    except Exception:
        return None
