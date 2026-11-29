"""OpenAI APIs beyond chat: embeddings, image generation, Batch API output files and Realtime.

- ``embeddings.create``: ``usage.prompt_tokens`` is recorded as input tokens.
- ``images.generate`` (also ``stream=True``): gpt-image token usage when the API returns it, plus
  ``image_count`` / ``image_size`` / ``image_quality`` in metadata (DALL-E returns no tokens).
- Batch API: when a Batch output file is downloaded with ``files.content``, every successful
  request line is recorded with ``service_tier="batch"`` and ``metadata.batch = true`` so the batch
  discount applies. Event ids come from the batch request id, so a second download is deduplicated.
- Realtime: each ``response.done`` server event received through ``connection.recv()`` (which also
  backs iteration) is recorded with its usage; the model comes from ``session.created`` /
  ``session.updated``.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from ..client import get_active_client
from ..context import current_attribution
from ._core import CallSpan, StreamObserver, Usage, as_int, client_provider, patch_method, record_usage, safe
from ._core import stable_event_id as _event_id
from .openai import PROVIDER, _make_async, _make_sync, _put, chat_usage, responses_usage

logger = logging.getLogger("spendbook")

BATCH_SERVICE_TIER = "batch"
MAX_METADATA_CHARS = 256


# -- embeddings -----------------------------------------------------------------------------------
def _embedding_prompt(kwargs: Dict[str, Any]) -> Any:
    return kwargs.get("input")


def _finish_embedding(span: CallSpan, result: Any, _kwargs: Any = None) -> None:
    usage = getattr(result, "usage", None)
    meta: Dict[str, Any] = {"operation": "embeddings"}
    if usage is None:
        meta["usage_missing"] = True
    span.finish(
        usage=Usage(input_tokens=as_int(getattr(usage, "prompt_tokens", 0))),
        model=getattr(result, "model", None),
        request_id=getattr(result, "_request_id", None),
        system_metadata=meta,
    )


# -- image generation -----------------------------------------------------------------------------
def _image_prompt(kwargs: Dict[str, Any]) -> Any:
    return kwargs.get("prompt")


def image_usage(usage: Any) -> Usage:
    out = Usage()
    if usage is None:
        return out
    total_in = as_int(getattr(usage, "input_tokens", 0))
    details = getattr(usage, "input_tokens_details", None)
    cached = min(as_int(getattr(details, "cached_tokens", 0)) if details is not None else 0, total_in)
    out.input_tokens = total_in - cached
    out.cache_read_tokens = cached
    out.output_tokens = as_int(getattr(usage, "output_tokens", 0))
    if details is not None:
        _put(out, "input_text_tokens", getattr(details, "text_tokens", 0))
        _put(out, "input_image_tokens", getattr(details, "image_tokens", 0))
    return out


def _image_metadata(count: int, size: Any, quality: Any, has_usage: bool) -> Dict[str, Any]:
    meta: Dict[str, Any] = {"operation": "images.generate", "image_count": count}
    if isinstance(size, str) and size:
        meta["image_size"] = size
    if isinstance(quality, str) and quality:
        meta["image_quality"] = quality
    if not has_usage:
        meta["usage_missing"] = True
    return meta


def _finish_image(span: CallSpan, result: Any, kwargs: Optional[Dict[str, Any]] = None) -> None:
    kwargs = kwargs or {}
    usage = getattr(result, "usage", None)
    data = getattr(result, "data", None)
    count = len(data) if isinstance(data, list) else (as_int(kwargs.get("n")) or 1)
    span.finish(
        usage=image_usage(usage),
        request_id=getattr(result, "_request_id", None),
        system_metadata=_image_metadata(
            count,
            getattr(result, "size", None) or kwargs.get("size"),
            getattr(result, "quality", None) or kwargs.get("quality"),
            usage is not None,
        ),
    )


class ImageStreamObserver(StreamObserver):
    """Streamed image generation: usage arrives on each ``image_generation.completed`` event."""

    def __init__(self, capture_content: bool, request_id: Optional[str]) -> None:
        super().__init__(False)  # image bytes are never captured
        self.request_id = request_id
        self.usages: List[Any] = []
        self.size: Any = None
        self.quality: Any = None

    def observe(self, event: Any) -> None:
        if getattr(event, "type", None) == "image_generation.completed":
            self.usages.append(getattr(event, "usage", None))
            self.size = getattr(event, "size", None) or self.size
            self.quality = getattr(event, "quality", None) or self.quality

    def finish_kwargs(self) -> Dict[str, Any]:
        total = Usage()
        for usage in self.usages:
            part = image_usage(usage)
            total.input_tokens += part.input_tokens
            total.cache_read_tokens += part.cache_read_tokens
            total.output_tokens += part.output_tokens
            for key, value in part.other_tokens.items():
                total.other_tokens[key] = total.other_tokens.get(key, 0) + value
        has_usage = any(u is not None for u in self.usages)
        return {
            "usage": total,
            "request_id": self.request_id,
            "system_metadata": _image_metadata(len(self.usages), self.size, self.quality, has_usage),
        }


# -- Batch API output files -----------------------------------------------------------------------
def _ns(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in value.items()})
    return value


def _batch_line_usage(body: Dict[str, Any]) -> Usage:
    usage = _ns(body["usage"])
    obj = body.get("object")
    if obj == "response":
        return responses_usage(usage)
    if obj == "list":  # embeddings
        return Usage(input_tokens=as_int(getattr(usage, "prompt_tokens", 0)))
    return chat_usage(usage)


def _str(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


def _record_batch_line(provider: str, line: Dict[str, Any], attribution: Any) -> None:
    response = line.get("response")
    body = response.get("body") if isinstance(response, dict) else None
    if not isinstance(body, dict) or not isinstance(body.get("usage"), dict):
        return  # failed request lines carry no usage
    created = body.get("created") or body.get("created_at")
    occurred = datetime.fromtimestamp(created, tz=timezone.utc) if isinstance(created, (int, float)) else None
    custom_id = _str(line.get("custom_id"))
    meta: Dict[str, Any] = {"batch": True}
    if custom_id:
        meta["batch_custom_id"] = custom_id[:MAX_METADATA_CHARS]
    record_usage(
        provider,
        _str(body.get("model")),
        _batch_line_usage(body),
        occurred_at=occurred,
        event_id=_event_id("openai-batch", _str(line.get("id")) or custom_id),
        request_id=_str(response.get("request_id")),
        service_tier=BATCH_SERVICE_TIER,
        system_metadata=meta,
        attribution=attribution,
    )


def record_batch_output(content: Any, provider: str = PROVIDER) -> int:
    """Record every successful request in an OpenAI Batch output file (JSONL ``bytes`` or ``str``).

    Content that is not batch output is ignored. Returns the number of batch lines read.
    """
    if get_active_client() is None:
        return 0
    text = content.decode("utf-8", "replace") if isinstance(content, (bytes, bytearray)) else content
    if not isinstance(text, str):
        return 0
    attribution = current_attribution()
    seen = 0
    for raw in text.splitlines():
        if not raw.strip():
            continue
        try:
            line = json.loads(raw)
        except ValueError:
            return seen
        if not (isinstance(line, dict) and "custom_id" in line and "response" in line):
            return seen  # not a batch output file
        seen += 1
        safe(_record_batch_line, provider, line, attribution)
    return seen


def _content_bytes(result: Any) -> Any:
    content = getattr(result, "content", None)
    return content if isinstance(content, (bytes, bytearray)) else None


def _wrap_file_content(original: Any) -> Any:
    def content(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        safe(record_batch_output, safe(_content_bytes, result), client_provider(self, PROVIDER))
        return result

    return content


def _wrap_async_file_content(original: Any) -> Any:
    async def content(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = await original(self, *args, **kwargs)
        safe(record_batch_output, safe(_content_bytes, result), client_provider(self, PROVIDER))
        return result

    return content


# -- Realtime -------------------------------------------------------------------------------------
_REALTIME_MODEL_ATTR = "_spendbook_realtime_model"
_REALTIME_STATUS = {"failed": "error", "cancelled": "cancelled"}


def realtime_usage(usage: Any) -> Usage:
    """``response.done`` usage: ``input_tokens`` include cached tokens; text/audio/image split kept."""
    out = Usage()
    total_in = as_int(getattr(usage, "input_tokens", 0))
    idetails = getattr(usage, "input_token_details", None)
    cached = min(as_int(getattr(idetails, "cached_tokens", 0)) if idetails is not None else 0, total_in)
    out.input_tokens = total_in - cached
    out.cache_read_tokens = cached
    out.output_tokens = as_int(getattr(usage, "output_tokens", 0))
    if idetails is not None:
        _put(out, "input_text_tokens", getattr(idetails, "text_tokens", 0))
        _put(out, "input_audio_tokens", getattr(idetails, "audio_tokens", 0))
        _put(out, "input_image_tokens", getattr(idetails, "image_tokens", 0))
    odetails = getattr(usage, "output_token_details", None)
    if odetails is not None:
        _put(out, "output_text_tokens", getattr(odetails, "text_tokens", 0))
        _put(out, "output_audio_tokens", getattr(odetails, "audio_tokens", 0))
    return out


def _observe_realtime(connection: Any, event: Any) -> None:
    etype = getattr(event, "type", None)
    if etype in ("session.created", "session.updated"):
        model = _str(getattr(getattr(event, "session", None), "model", None))
        if model:
            setattr(connection, _REALTIME_MODEL_ATTR, model)
        return
    if etype != "response.done":
        return
    response = getattr(event, "response", None)
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    response_id = _str(getattr(response, "id", None))
    record_usage(
        PROVIDER,
        getattr(connection, _REALTIME_MODEL_ATTR, None),
        realtime_usage(usage),
        event_id=_event_id("openai-realtime", response_id) if response_id else None,
        status=_REALTIME_STATUS.get(getattr(response, "status", None), "success"),
        system_metadata={"operation": "realtime"},
    )


def _wrap_recv(original: Any) -> Any:
    def recv(self: Any, *args: Any, **kwargs: Any) -> Any:
        event = original(self, *args, **kwargs)
        if get_active_client() is not None:
            safe(_observe_realtime, self, event)
        return event

    return recv


def _wrap_async_recv(original: Any) -> Any:
    async def recv(self: Any, *args: Any, **kwargs: Any) -> Any:
        event = await original(self, *args, **kwargs)
        if get_active_client() is not None:
            safe(_observe_realtime, self, event)
        return event

    return recv


def instrument() -> None:
    """Each API is skipped when the installed openai SDK does not have it."""
    try:
        from openai.resources.embeddings import AsyncEmbeddings, Embeddings

        patch_method(Embeddings, "create", _make_sync(_embedding_prompt, _finish_embedding, None, False))
        patch_method(AsyncEmbeddings, "create", _make_async(_embedding_prompt, _finish_embedding, None, False))
    except ImportError:
        logger.debug("spendbook: openai embeddings not available; skipping")
    try:
        from openai.resources.images import AsyncImages, Images

        patch_method(Images, "generate", _make_sync(_image_prompt, _finish_image, ImageStreamObserver, False))
        patch_method(AsyncImages, "generate", _make_async(_image_prompt, _finish_image, ImageStreamObserver, False))
    except ImportError:
        logger.debug("spendbook: openai images not available; skipping")
    try:
        from openai.resources.files import AsyncFiles, Files

        patch_method(Files, "content", _wrap_file_content)
        patch_method(AsyncFiles, "content", _wrap_async_file_content)
    except ImportError:
        logger.debug("spendbook: openai files not available; skipping")
    try:
        from openai.resources.realtime.realtime import AsyncRealtimeConnection, RealtimeConnection

        patch_method(RealtimeConnection, "recv", _wrap_recv)
        patch_method(AsyncRealtimeConnection, "recv", _wrap_async_recv)
    except ImportError:
        logger.debug("spendbook: openai realtime not available; skipping")
