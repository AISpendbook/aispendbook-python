"""Google Gemini instrumentation for the ``google-genai`` SDK (``genai.Client``).

Covers ``client.models.generate_content`` / ``generate_content_stream`` and the async
``client.aio.models`` twins, plus ``client.chats`` (which calls the same methods), and
``embed_content``. A ``genai.Client(vertexai=True)`` is reported as provider ``vertex``.

One event per HTTP request. ``generate_content`` can send several requests for one call
(automatic function calling with Python callables as tools, and automatic continuation), so the
SDK's per-request methods ``Models._generate_content`` / ``_generate_content_stream`` (and the
``AsyncModels`` twins) are wrapped, which records each request with its own exact usage. If a
future google-genai release renames those methods, the public methods are wrapped instead (one
event per call, using the final response's usage).

Token mapping (``usage_metadata``; ``prompt_token_count`` INCLUDES cached tokens):
- input_tokens      = prompt_token_count - cached_content_token_count + tool_use_prompt_token_count
- cache_read_tokens = cached_content_token_count
- output_tokens     = candidates_token_count + thoughts_token_count (thinking is billed as output)
- other_tokens      = thinking_tokens, tool_use_prompt_tokens, input_{audio,image,video}_tokens

Streaming: chunks carry cumulative ``usage_metadata``; the last one seen (normally on the final
chunk) is recorded when the stream ends. Streams are lazy: the request is sent on first
iteration, so attribution is pinned to the ``track`` context active when
``generate_content_stream`` was called, even if the stream is consumed later.
"""

from __future__ import annotations

import contextvars
import logging
import weakref
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

from ..client import get_active_client
from ..context import Attribution, current_attribution
from ._core import (
    PROVIDER_VERTEX,
    CallSpan,
    StreamObserver,
    Usage,
    _finish_from_observer,
    as_int,
    error_status,
    patch_method,
    safe,
    start_span,
)

logger = logging.getLogger("spendbook")
PROVIDER = "google"

# Attribution captured when a (lazy) stream was created; read by the per-request wrappers.
_pinned: contextvars.ContextVar[Optional[Attribution]] = contextvars.ContextVar(
    "spendbook_google_attribution", default=None
)


def _provider(models: Any) -> str:
    """``genai.Client(vertexai=True)`` is Gemini on Vertex AI, billed through Google Cloud."""
    try:
        return PROVIDER_VERTEX if getattr(models._api_client, "vertexai", None) is True else PROVIDER
    except Exception:
        return PROVIDER


def _attribution() -> Attribution:
    pinned = _pinned.get()
    return pinned if pinned is not None else current_attribution()


def _model_name(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value:
        return None
    return value[len("models/") :] if value.startswith("models/") else value


def _str(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


# -- usage ----------------------------------------------------------------------------------------
_MODALITY_KEYS = {"AUDIO": "input_audio_tokens", "IMAGE": "input_image_tokens", "VIDEO": "input_video_tokens"}


def usage_from(md: Any) -> Usage:
    out = Usage()
    if md is None:
        return out
    prompt = as_int(getattr(md, "prompt_token_count", 0))
    cached = min(as_int(getattr(md, "cached_content_token_count", 0)), prompt)
    tool_prompt = as_int(getattr(md, "tool_use_prompt_token_count", 0))
    thoughts = as_int(getattr(md, "thoughts_token_count", 0))
    out.input_tokens = prompt - cached + tool_prompt
    out.cache_read_tokens = cached
    out.output_tokens = as_int(getattr(md, "candidates_token_count", 0)) + thoughts
    if thoughts:
        out.other_tokens["thinking_tokens"] = thoughts
    if tool_prompt:
        out.other_tokens["tool_use_prompt_tokens"] = tool_prompt
    for detail in getattr(md, "prompt_tokens_details", None) or []:
        modality = getattr(detail, "modality", None)
        key = _MODALITY_KEYS.get(str(getattr(modality, "name", None) or modality or ""))
        count = as_int(getattr(detail, "token_count", 0))
        if key and count:
            out.other_tokens[key] = out.other_tokens.get(key, 0) + count
    return out


# -- content capture (only when capture_content=True) -------------------------------------------
def _texts(obj: Any) -> Any:
    """Text-only view of contents (images, audio and files are never captured)."""
    if obj is None:
        return None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (list, tuple)):
        items = [t for t in (_texts(x) for x in obj) if t]
        return items or None
    parts = getattr(obj, "parts", None) if not isinstance(obj, dict) else obj.get("parts")
    if parts is not None:
        role = getattr(obj, "role", None) if not isinstance(obj, dict) else obj.get("role")
        text = "".join(_part_text(p) for p in parts or [])
        return {"role": role, "text": text} if text else None
    return _part_text(obj) or None


def _part_text(part: Any) -> str:
    if isinstance(part, str):
        return part
    thought = part.get("thought") if isinstance(part, dict) else getattr(part, "thought", None)
    text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
    return text if isinstance(text, str) and not thought else ""


def _prompt(kwargs: Dict[str, Any]) -> Any:
    contents = _texts(kwargs.get("contents"))
    config = kwargs.get("config")
    system = (
        config.get("system_instruction") if isinstance(config, dict) else getattr(config, "system_instruction", None)
    )
    if system is None:
        return contents
    return {"system_instruction": _texts(system), "contents": contents}


def _response_text(response: Any) -> Optional[str]:
    candidates = getattr(response, "candidates", None) or []
    content = getattr(candidates[0], "content", None) if candidates else None
    text = "".join(_part_text(p) for p in (getattr(content, "parts", None) or []))
    return text or None


# -- finishing ------------------------------------------------------------------------------------
def _finish_response(span: CallSpan, response: Any) -> None:
    md = getattr(response, "usage_metadata", None)
    span.finish(
        usage=usage_from(md),
        model=_model_name(getattr(response, "model_version", None)) or _model_name(span.request_model),
        request_id=_str(getattr(response, "response_id", None)),
        response_text=_response_text(response) if span.client.config.capture_content else None,
        system_metadata={"usage_missing": True} if md is None else None,
    )


class GeminiStreamObserver(StreamObserver):
    """Keeps the last cumulative ``usage_metadata`` plus response id and model version."""

    def __init__(self, capture_content: bool, request_model: Optional[str]) -> None:
        super().__init__(capture_content)
        self.request_model = request_model
        self.usage: Any = None
        self.model: Optional[str] = None
        self.response_id: Optional[str] = None

    def observe(self, chunk: Any) -> None:
        md = getattr(chunk, "usage_metadata", None)
        if md is not None:
            self.usage = md
        self.model = _model_name(getattr(chunk, "model_version", None)) or self.model
        self.response_id = _str(getattr(chunk, "response_id", None)) or self.response_id
        if self.capture_content:
            text = _response_text(chunk)
            if text:
                self.text_parts.append(text)

    def finish_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "usage": usage_from(self.usage),
            "model": self.model or _model_name(self.request_model),
            "request_id": self.response_id,
        }
        if self.usage is None:
            kwargs["system_metadata"] = {"usage_missing": True}
        return kwargs


def _observer(span: CallSpan) -> GeminiStreamObserver:
    return GeminiStreamObserver(span.client.config.capture_content, span.request_model)


def _observe_sync(inner: Iterator[Any], observer: StreamObserver, span: CallSpan) -> Iterator[Any]:
    try:
        for item in inner:
            safe(observer.observe, item)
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


async def _observe_async(inner: Any, observer: StreamObserver, span: CallSpan) -> AsyncIterator[Any]:
    try:
        async for item in inner:
            safe(observer.observe, item)
            yield item
    except GeneratorExit:
        _finish_from_observer(span, observer, "cancelled")
        aclose = getattr(inner, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                logger.debug("spendbook: error closing inner gemini stream", exc_info=True)
        raise
    except BaseException as exc:
        _finish_from_observer(span, observer, error_status(exc), type(exc).__name__)
        raise
    else:
        _finish_from_observer(span, observer, "success")


def _on_drop(obj: Any, span: CallSpan, observer: StreamObserver) -> None:
    """A stream dropped before (or without) iteration still yields one cancelled event."""
    try:
        weakref.finalize(obj, safe, _finish_from_observer, span, observer, "cancelled")
    except TypeError:
        logger.debug("spendbook: cannot watch gemini stream for early drop", exc_info=True)


# -- per-request wrappers -------------------------------------------------------------------------
def _wrap_call(original: Any) -> Any:
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        span = start_span(_provider(self), kwargs, _prompt, streamed=False, attribution=_attribution())
        if span is None:
            return original(self, *args, **kwargs)
        try:
            result = original(self, *args, **kwargs)
        except BaseException as exc:
            span.fail(exc)
            raise
        safe(_finish_response, span, result)
        return result

    return wrapper


def _wrap_async_call(original: Any) -> Any:
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        span = start_span(_provider(self), kwargs, _prompt, streamed=False, attribution=_attribution())
        if span is None:
            return await original(self, *args, **kwargs)
        try:
            result = await original(self, *args, **kwargs)
        except BaseException as exc:
            span.fail(exc)
            raise
        safe(_finish_response, span, result)
        return result

    return wrapper


def _wrap_stream(original: Any) -> Any:
    """Sync stream methods are generator functions: the request is sent on first ``next()``."""

    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        if get_active_client() is None:
            return original(self, *args, **kwargs)
        return _sync_stream(original, self, args, kwargs)

    return wrapper


def _sync_stream(original: Any, self: Any, args: Any, kwargs: Dict[str, Any]) -> Iterator[Any]:
    span = start_span(_provider(self), kwargs, _prompt, streamed=True, attribution=_attribution())
    inner = original(self, *args, **kwargs)
    if span is None:
        yield from inner
        return
    yield from _observe_sync(inner, _observer(span), span)


def _wrap_async_stream(original: Any) -> Any:
    """Async stream methods are coroutines that send the request and return an async iterator."""

    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        span = start_span(_provider(self), kwargs, _prompt, streamed=True, attribution=_attribution())
        if span is None:
            return await original(self, *args, **kwargs)
        try:
            inner = await original(self, *args, **kwargs)
        except BaseException as exc:
            span.fail(exc)
            raise
        observer = _observer(span)
        observed = _observe_async(inner, observer, span)
        _on_drop(observed, span, observer)
        return observed

    return wrapper


# -- attribution pinning for lazy public streams --------------------------------------------------
def _pin_stream(original: Any) -> Any:
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        if get_active_client() is None:
            return original(self, *args, **kwargs)
        return _pinned_iter(original(self, *args, **kwargs), current_attribution())

    return wrapper


def _pinned_iter(inner: Iterator[Any], attribution: Attribution) -> Iterator[Any]:
    try:
        while True:
            token = _pinned.set(attribution)
            try:
                item = next(inner)
            except StopIteration:
                return
            finally:
                _pinned.reset(token)
            yield item
    finally:
        close = getattr(inner, "close", None)
        if close is not None:
            close()


def _pin_async_stream(original: Any) -> Any:
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        if get_active_client() is None:
            return await original(self, *args, **kwargs)
        attribution = current_attribution()
        token = _pinned.set(attribution)
        try:
            inner = await original(self, *args, **kwargs)
        finally:
            _pinned.reset(token)
        return _pinned_aiter(inner, attribution)

    return wrapper


async def _pinned_aiter(inner: Any, attribution: Attribution) -> AsyncIterator[Any]:
    try:
        while True:
            token = _pinned.set(attribution)
            try:
                item = await inner.__anext__()
            except StopAsyncIteration:
                return
            finally:
                _pinned.reset(token)
            yield item
    finally:
        aclose = getattr(inner, "aclose", None)
        if aclose is not None:
            await aclose()


# -- embeddings -----------------------------------------------------------------------------------
def _embed_prompt(kwargs: Dict[str, Any]) -> Any:
    return _texts(kwargs.get("contents"))


def _finish_embedding(span: CallSpan, response: Any) -> None:
    """Vertex AI returns per-embedding ``statistics.token_count`` (and billable characters); the
    Gemini Developer API returns no usage, so the event is flagged ``usage_missing``."""
    counts = [
        getattr(getattr(e, "statistics", None), "token_count", None)
        for e in (getattr(response, "embeddings", None) or [])
    ]
    known = [as_int(c) for c in counts if c is not None]
    meta: Dict[str, Any] = {"operation": "embeddings"}
    chars = getattr(getattr(response, "metadata", None), "billable_character_count", None)
    if isinstance(chars, int) and not isinstance(chars, bool):
        meta["billable_character_count"] = chars
    if not known:
        meta["usage_missing"] = True
    span.finish(usage=Usage(input_tokens=sum(known)), system_metadata=meta)


def _wrap_embed(original: Any) -> Any:
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        span = start_span(_provider(self), kwargs, _embed_prompt, streamed=False)
        if span is None:
            return original(self, *args, **kwargs)
        try:
            result = original(self, *args, **kwargs)
        except BaseException as exc:
            span.fail(exc)
            raise
        safe(_finish_embedding, span, result)
        return result

    return wrapper


def _wrap_async_embed(original: Any) -> Any:
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        span = start_span(_provider(self), kwargs, _embed_prompt, streamed=False)
        if span is None:
            return await original(self, *args, **kwargs)
        try:
            result = await original(self, *args, **kwargs)
        except BaseException as exc:
            span.fail(exc)
            raise
        safe(_finish_embedding, span, result)
        return result

    return wrapper


# -- install --------------------------------------------------------------------------------------
_PER_REQUEST = ("_generate_content", "_generate_content_stream")


def instrument() -> bool:
    try:
        from google.genai.models import AsyncModels, Models
    except Exception:
        logger.debug("spendbook: google-genai SDK not installed; skipping")
        return False
    per_request = all(name in cls.__dict__ for cls in (Models, AsyncModels) for name in _PER_REQUEST)
    if per_request:
        patch_method(Models, "_generate_content", _wrap_call)
        patch_method(AsyncModels, "_generate_content", _wrap_async_call)
        patch_method(Models, "_generate_content_stream", _wrap_stream)
        patch_method(AsyncModels, "_generate_content_stream", _wrap_async_stream)
        patch_method(Models, "generate_content_stream", _pin_stream)
        patch_method(AsyncModels, "generate_content_stream", _pin_async_stream)
    else:
        logger.debug("spendbook: google-genai per-request methods not found; wrapping public methods")
        patch_method(Models, "generate_content", _wrap_call)
        patch_method(AsyncModels, "generate_content", _wrap_async_call)
        patch_method(Models, "generate_content_stream", _wrap_stream)
        patch_method(AsyncModels, "generate_content_stream", _wrap_async_stream)
    patch_method(Models, "embed_content", _wrap_embed)
    patch_method(AsyncModels, "embed_content", _wrap_async_embed)
    return True


__all__: List[str] = ["GeminiStreamObserver", "instrument", "usage_from"]
