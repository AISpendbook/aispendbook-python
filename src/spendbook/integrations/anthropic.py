"""Anthropic Messages API instrumentation (``Messages.create`` / ``Messages.stream`` + async) and
Message Batches results (``messages.batches.results``, recorded with ``service_tier="batch"``).

``AnthropicBedrock`` clients are reported as provider ``bedrock``, ``AnthropicVertex`` as ``vertex``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from ..client import get_active_client
from ..context import Attribution, current_attribution
from ._core import (
    CallSpan,
    StreamObserver,
    Usage,
    as_int,
    client_provider,
    patch_method,
    record_usage,
    safe,
    stable_event_id,
    start_span,
    wrap_async_stream,
    wrap_sync_stream,
)
from ._core import response_header as _header

logger = logging.getLogger("spendbook")
PROVIDER = "anthropic"


def _prompt(kwargs: Dict[str, Any]) -> Any:
    if kwargs.get("system") is None:
        return kwargs.get("messages")
    messages = kwargs.get("messages")
    if not isinstance(messages, (list, tuple)):
        return None
    return {"system": kwargs.get("system"), "messages": list(messages)}


def usage_from(usage: Any) -> Usage:
    """Map an Anthropic ``Usage`` object (input_tokens are already uncached)."""
    out = Usage()
    if usage is None:
        return out
    out.input_tokens = as_int(getattr(usage, "input_tokens", 0))
    out.output_tokens = as_int(getattr(usage, "output_tokens", 0))
    out.cache_read_tokens = as_int(getattr(usage, "cache_read_input_tokens", 0))
    out.cache_write_tokens = as_int(getattr(usage, "cache_creation_input_tokens", 0))
    breakdown = getattr(usage, "cache_creation", None)
    if breakdown is not None:
        w1h = as_int(getattr(breakdown, "ephemeral_1h_input_tokens", 0))
        w5m = as_int(getattr(breakdown, "ephemeral_5m_input_tokens", 0))
        out.cache_write_1h_tokens = w1h
        out.cache_write_tokens = max(out.cache_write_tokens, w1h + w5m)
    _details_into(usage, out)
    return out


def _details_into(usage: Any, out: Usage) -> None:
    details = getattr(usage, "output_tokens_details", None)
    thinking = as_int(getattr(details, "thinking_tokens", 0)) if details is not None else 0
    if thinking:
        out.other_tokens["thinking_tokens"] = thinking


def _text_of(message: Any) -> Optional[str]:
    parts = [
        getattr(b, "text", "") for b in (getattr(message, "content", None) or []) if getattr(b, "type", None) == "text"
    ]
    return "".join(parts) or None


def _finish_message(span: CallSpan, message: Any) -> None:
    usage = getattr(message, "usage", None)
    if usage is None:
        logger.debug("spendbook: anthropic response without usage (%s); not recorded", type(message).__name__)
        span.done = True
        return
    span.finish(
        usage=usage_from(usage),
        model=getattr(message, "model", None),
        request_id=getattr(message, "_request_id", None),
        service_tier=getattr(usage, "service_tier", None),
        response_text=_text_of(message) if span.client.config.capture_content else None,
    )


class AnthropicStreamObserver(StreamObserver):
    """Accumulates usage from raw ``RawMessageStreamEvent``s.

    ``message_start.message.usage`` carries input / cache tokens; ``message_delta.usage`` carries
    the cumulative output tokens (and, on newer API versions, cumulative input/cache counts).
    """

    def __init__(self, capture_content: bool, request_id: Optional[str]) -> None:
        super().__init__(capture_content)
        self.request_id = request_id
        self.model: Optional[str] = None
        self.start_usage: Any = None
        self.delta_usage: Any = None
        self.seen_start = False

    def observe(self, event: Any) -> None:
        etype = getattr(event, "type", None)
        if etype == "message_start":
            message = getattr(event, "message", None)
            self.seen_start = True
            self.model = getattr(message, "model", None) or self.model
            self.start_usage = getattr(message, "usage", None)
        elif etype == "message_delta":
            self.delta_usage = getattr(event, "usage", None) or self.delta_usage
        elif etype == "content_block_delta" and self.capture_content:
            delta = getattr(event, "delta", None)
            if getattr(delta, "type", None) == "text_delta":
                self.text_parts.append(getattr(delta, "text", "") or "")

    def finish_kwargs(self) -> Dict[str, Any]:
        usage = usage_from(self.start_usage)
        delta = self.delta_usage
        if delta is not None:
            usage.output_tokens = as_int(getattr(delta, "output_tokens", usage.output_tokens))
            for src, dst in (
                ("input_tokens", "input_tokens"),
                ("cache_read_input_tokens", "cache_read_tokens"),
                ("cache_creation_input_tokens", "cache_write_tokens"),
            ):
                value = getattr(delta, src, None)
                if value is not None:
                    setattr(usage, dst, as_int(value))
            if usage.cache_write_1h_tokens > usage.cache_write_tokens:
                usage.cache_write_1h_tokens = usage.cache_write_tokens
            _details_into(delta, usage)
        kwargs: Dict[str, Any] = {
            "usage": usage,
            "model": self.model,
            "request_id": self.request_id,
            "service_tier": getattr(self.start_usage, "service_tier", None),
        }
        if not self.seen_start:
            kwargs["system_metadata"] = {"usage_missing": True}
        return kwargs


def _observer(span: CallSpan, stream: Any) -> AnthropicStreamObserver:
    return AnthropicStreamObserver(span.client.config.capture_content, _header(stream, "request-id"))


# -- wrappers -------------------------------------------------------------------------------------
def _wrap_create(original: Any) -> Any:
    def create(self: Any, *args: Any, **kwargs: Any) -> Any:
        streamed = bool(kwargs.get("stream"))
        span = start_span(client_provider(self, PROVIDER), kwargs, _prompt, streamed=streamed)
        if span is None:
            return original(self, *args, **kwargs)
        try:
            result = original(self, *args, **kwargs)
        except BaseException as exc:
            span.fail(exc)
            raise
        if streamed and hasattr(result, "response"):
            observer = safe(_observer, span, result) or AnthropicStreamObserver(False, None)
            return wrap_sync_stream(result, observer, span)
        safe(_finish_message, span, result)
        return result

    return create


def _wrap_async_create(original: Any) -> Any:
    async def create(self: Any, *args: Any, **kwargs: Any) -> Any:
        streamed = bool(kwargs.get("stream"))
        span = start_span(client_provider(self, PROVIDER), kwargs, _prompt, streamed=streamed)
        if span is None:
            return await original(self, *args, **kwargs)
        try:
            result = await original(self, *args, **kwargs)
        except BaseException as exc:
            span.fail(exc)
            raise
        if streamed and hasattr(result, "response"):
            observer = safe(_observer, span, result) or AnthropicStreamObserver(False, None)
            return wrap_async_stream(result, observer, span)
        safe(_finish_message, span, result)
        return result

    return create


_SYNC_MANAGER_ATTR = "_MessageStreamManager__api_request"
_ASYNC_MANAGER_ATTR = "_AsyncMessageStreamManager__api_request"


def _wrap_stream(original: Any) -> Any:
    """``messages.stream()`` returns a manager; the HTTP request happens in ``__enter__``.

    The manager object is returned unchanged; only its request callable is wrapped so the raw
    event stream is observed (covers iteration, ``text_stream``, ``get_final_message()`` and
    ``until_done()``).
    """

    def stream(self: Any, *args: Any, **kwargs: Any) -> Any:
        manager = original(self, *args, **kwargs)
        if get_active_client() is None:
            return manager
        safe(_hook_sync_manager, manager, kwargs, client_provider(self, PROVIDER))
        return manager

    return stream


def _hook_sync_manager(manager: Any, kwargs: Dict[str, Any], provider: str) -> None:
    api_request = getattr(manager, _SYNC_MANAGER_ATTR)
    attribution = current_attribution()

    def observed_request() -> Any:
        span = start_span(provider, kwargs, _prompt, streamed=True, attribution=attribution)
        if span is None:
            return api_request()
        try:
            raw = api_request()
        except BaseException as exc:
            span.fail(exc)
            raise
        observer = safe(_observer, span, raw) or AnthropicStreamObserver(False, None)
        return wrap_sync_stream(raw, observer, span)

    setattr(manager, _SYNC_MANAGER_ATTR, observed_request)


def _wrap_async_stream(original: Any) -> Any:
    def stream(self: Any, *args: Any, **kwargs: Any) -> Any:
        manager = original(self, *args, **kwargs)
        if get_active_client() is None:
            return manager
        safe(_hook_async_manager, manager, kwargs, client_provider(self, PROVIDER))
        return manager

    return stream


def _hook_async_manager(manager: Any, kwargs: Dict[str, Any], provider: str) -> None:
    api_request = getattr(manager, _ASYNC_MANAGER_ATTR)  # an awaitable (coroutine)
    attribution = current_attribution()

    async def observed_request() -> Any:
        span = start_span(provider, kwargs, _prompt, streamed=True, attribution=attribution)
        if span is None:
            return await api_request
        try:
            raw = await api_request
        except BaseException as exc:
            span.fail(exc)
            raise
        observer = safe(_observer, span, raw) or AnthropicStreamObserver(False, None)
        return wrap_async_stream(raw, observer, span)

    setattr(manager, _ASYNC_MANAGER_ATTR, observed_request())


# -- Message Batches results ----------------------------------------------------------------------
BATCH_SERVICE_TIER = "batch"


def _record_batch_item(provider: str, batch_id: Any, item: Any, attribution: Attribution) -> None:
    result = getattr(item, "result", None)
    if getattr(result, "type", None) != "succeeded":
        return  # errored / canceled / expired requests are not billed
    message = getattr(result, "message", None)
    usage = getattr(message, "usage", None)
    if usage is None:
        return
    custom_id = getattr(item, "custom_id", None)
    meta: Dict[str, Any] = {"batch": True}
    if isinstance(custom_id, str) and custom_id:
        meta["batch_custom_id"] = custom_id
    record_usage(
        provider,
        getattr(message, "model", None),
        usage_from(usage),
        event_id=stable_event_id("anthropic-batch", batch_id, custom_id),
        request_id=getattr(message, "id", None),
        service_tier=BATCH_SERVICE_TIER,
        system_metadata=meta,
        attribution=attribution,
    )


def _observe_results(decoder: Any, provider: str, batch_id: Any, is_async: bool) -> None:
    """Observe the JSONL decoder in place (the caller gets the SDK's own decoder back)."""
    attribution = current_attribution()
    inner = decoder._iterator

    def on_item(item: Any) -> None:
        safe(_record_batch_item, provider, batch_id, item, attribution)

    def observed() -> Any:
        for item in inner:
            on_item(item)
            yield item

    async def aobserved() -> Any:
        async for item in inner:
            on_item(item)
            yield item

    decoder._iterator = aobserved() if is_async else observed()


def _batch_id(args: Any, kwargs: Dict[str, Any]) -> Any:
    return kwargs.get("message_batch_id") or (args[0] if args else None)


def _wrap_results(original: Any) -> Any:
    def results(self: Any, *args: Any, **kwargs: Any) -> Any:
        decoder = original(self, *args, **kwargs)
        if get_active_client() is not None:
            safe(_observe_results, decoder, client_provider(self, PROVIDER), _batch_id(args, kwargs), False)
        return decoder

    return results


def _wrap_async_results(original: Any) -> Any:
    async def results(self: Any, *args: Any, **kwargs: Any) -> Any:
        decoder = await original(self, *args, **kwargs)
        if get_active_client() is not None:
            safe(_observe_results, decoder, client_provider(self, PROVIDER), _batch_id(args, kwargs), True)
        return decoder

    return results


def instrument() -> bool:
    try:
        from anthropic.resources.messages import AsyncMessages, Messages
    except Exception:
        logger.debug("spendbook: anthropic SDK not installed; skipping")
        return False
    patch_method(Messages, "create", _wrap_create)
    patch_method(AsyncMessages, "create", _wrap_async_create)
    patch_method(Messages, "stream", _wrap_stream)
    patch_method(AsyncMessages, "stream", _wrap_async_stream)
    # parse() is a non-streaming request returning a ParsedMessage with the same usage shape.
    patch_method(Messages, "parse", _wrap_create)
    patch_method(AsyncMessages, "parse", _wrap_async_create)
    try:
        from anthropic.resources.messages.batches import AsyncBatches, Batches

        patch_method(Batches, "results", _wrap_results)
        patch_method(AsyncBatches, "results", _wrap_async_results)
    except ImportError:
        logger.debug("spendbook: anthropic message batches not available; skipping")
    return True
