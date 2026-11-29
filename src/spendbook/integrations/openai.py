"""OpenAI instrumentation: Chat Completions and Responses (``create`` / ``parse``, sync + async).
Embeddings, images, Batch output and Realtime live in ``openai_apis``. ``AzureOpenAI`` clients are
reported as provider ``azure_openai``.

Token mapping (OpenAI reports prompt/input tokens INCLUDING cached tokens):
- input_tokens      = prompt_tokens - cached_tokens   (Responses: input_tokens - cached_tokens)
- cache_read_tokens = cached_tokens
- output_tokens     = completion_tokens / output_tokens (inclusive of reasoning tokens)
- other_tokens      = reasoning / audio / prediction breakdowns (informational)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from ._core import (
    CallSpan,
    StreamObserver,
    Usage,
    as_int,
    client_provider,
    patch_method,
    safe,
    start_span,
    wrap_async_stream,
    wrap_sync_stream,
)
from ._core import response_header as _header

logger = logging.getLogger("spendbook")
PROVIDER = "openai"


class _Options:
    include_usage = False


options = _Options()


def _chat_prompt(kwargs: Dict[str, Any]) -> Any:
    return kwargs.get("messages")


def _responses_prompt(kwargs: Dict[str, Any]) -> Any:
    if kwargs.get("instructions") is None:
        return kwargs.get("input")
    inp = kwargs.get("input")
    if not isinstance(inp, (str, list, tuple)):
        return None
    return {"instructions": kwargs.get("instructions"), "input": inp if isinstance(inp, str) else list(inp)}


def _put(out: Usage, key: str, value: Any) -> None:
    value = as_int(value)
    if value:
        out.other_tokens[key] = value


def chat_usage(usage: Any) -> Usage:
    out = Usage()
    if usage is None:
        return out
    prompt = as_int(getattr(usage, "prompt_tokens", 0))
    pdetails = getattr(usage, "prompt_tokens_details", None)
    cached = as_int(getattr(pdetails, "cached_tokens", 0)) if pdetails is not None else 0
    cached = min(cached, prompt)
    out.input_tokens = prompt - cached
    out.cache_read_tokens = cached
    out.output_tokens = as_int(getattr(usage, "completion_tokens", 0))
    if pdetails is not None:
        _put(out, "input_audio_tokens", getattr(pdetails, "audio_tokens", 0))
        _put(out, "input_image_tokens", getattr(pdetails, "image_tokens", 0))
        _put(out, "cache_write_tokens", getattr(pdetails, "cache_write_tokens", 0))
    cdetails = getattr(usage, "completion_tokens_details", None)
    if cdetails is not None:
        _put(out, "reasoning_tokens", getattr(cdetails, "reasoning_tokens", 0))
        _put(out, "output_audio_tokens", getattr(cdetails, "audio_tokens", 0))
        _put(out, "accepted_prediction_tokens", getattr(cdetails, "accepted_prediction_tokens", 0))
        _put(out, "rejected_prediction_tokens", getattr(cdetails, "rejected_prediction_tokens", 0))
    return out


def responses_usage(usage: Any) -> Usage:
    out = Usage()
    if usage is None:
        return out
    total_in = as_int(getattr(usage, "input_tokens", 0))
    idetails = getattr(usage, "input_tokens_details", None)
    cached = as_int(getattr(idetails, "cached_tokens", 0)) if idetails is not None else 0
    cached = min(cached, total_in)
    out.input_tokens = total_in - cached
    out.cache_read_tokens = cached
    out.output_tokens = as_int(getattr(usage, "output_tokens", 0))
    if idetails is not None:
        _put(out, "cache_write_tokens", getattr(idetails, "cache_write_tokens", 0))
    odetails = getattr(usage, "output_tokens_details", None)
    if odetails is not None:
        _put(out, "reasoning_tokens", getattr(odetails, "reasoning_tokens", 0))
    return out


def _chat_text(completion: Any) -> Optional[str]:
    choices = getattr(completion, "choices", None) or []
    if not choices:
        return None
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    return content if isinstance(content, str) else None


def _responses_text(response: Any) -> Optional[str]:
    text = getattr(response, "output_text", None)
    return text if isinstance(text, str) and text else None


def _finish_chat(span: CallSpan, completion: Any, _kwargs: Any = None) -> None:
    if not hasattr(completion, "usage"):
        logger.debug("spendbook: openai result without usage (%s); not recorded", type(completion).__name__)
        span.done = True
        return
    usage = getattr(completion, "usage", None)
    span.finish(
        usage=chat_usage(usage),
        model=getattr(completion, "model", None),
        request_id=getattr(completion, "_request_id", None),
        service_tier=getattr(completion, "service_tier", None),
        response_text=_chat_text(completion) if span.client.config.capture_content else None,
        system_metadata={"usage_missing": True} if usage is None else None,
    )


def _finish_response(span: CallSpan, response: Any, _kwargs: Any = None) -> None:
    if not hasattr(response, "usage"):
        logger.debug("spendbook: openai result without usage (%s); not recorded", type(response).__name__)
        span.done = True
        return
    usage = getattr(response, "usage", None)
    status = getattr(response, "status", None)
    span.finish(
        status="error" if status == "failed" else "success",
        error_type="ResponseFailed" if status == "failed" else None,
        usage=responses_usage(usage),
        model=getattr(response, "model", None),
        request_id=getattr(response, "_request_id", None),
        service_tier=getattr(response, "service_tier", None),
        response_text=_responses_text(response) if span.client.config.capture_content else None,
        system_metadata={"usage_missing": True} if usage is None else None,
    )


class ChatStreamObserver(StreamObserver):
    """Usage arrives only in the final chunk and only with ``stream_options={"include_usage": True}``."""

    def __init__(self, capture_content: bool, request_id: Optional[str]) -> None:
        super().__init__(capture_content)
        self.request_id = request_id
        self.model: Optional[str] = None
        self.service_tier: Optional[str] = None
        self.usage: Any = None

    def observe(self, chunk: Any) -> None:
        self.model = self.model or getattr(chunk, "model", None)
        self.service_tier = getattr(chunk, "service_tier", None) or self.service_tier
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            self.usage = usage
        if self.capture_content:
            for choice in getattr(chunk, "choices", None) or []:
                if getattr(choice, "index", 0) == 0:
                    text = getattr(getattr(choice, "delta", None), "content", None)
                    if isinstance(text, str):
                        self.text_parts.append(text)

    def finish_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "usage": chat_usage(self.usage),
            "model": self.model,
            "request_id": self.request_id,
            "service_tier": self.service_tier,
        }
        if self.usage is None:
            kwargs["system_metadata"] = {"usage_missing": True}
        return kwargs


class ResponsesStreamObserver(StreamObserver):
    """Usage arrives in the terminal ``response.completed`` / ``.incomplete`` / ``.failed`` event."""

    TERMINAL = ("response.completed", "response.incomplete", "response.failed")

    def __init__(self, capture_content: bool, request_id: Optional[str]) -> None:
        super().__init__(capture_content)
        self.request_id = request_id
        self.model: Optional[str] = None
        self.final: Any = None
        self.final_type: Optional[str] = None

    def observe(self, event: Any) -> None:
        etype = getattr(event, "type", None)
        if etype in ("response.created", "response.in_progress") or etype in self.TERMINAL:
            response = getattr(event, "response", None)
            self.model = getattr(response, "model", None) or self.model
            if etype in self.TERMINAL:
                self.final, self.final_type = response, etype
        elif etype == "response.output_text.delta" and self.capture_content:
            delta = getattr(event, "delta", None)
            if isinstance(delta, str):
                self.text_parts.append(delta)

    def finish_kwargs(self) -> Dict[str, Any]:
        usage = getattr(self.final, "usage", None) if self.final is not None else None
        kwargs: Dict[str, Any] = {
            "usage": responses_usage(usage),
            "model": self.model,
            "request_id": self.request_id,
            "service_tier": getattr(self.final, "service_tier", None),
        }
        if self.final_type == "response.failed":
            kwargs["status"] = "error"
            kwargs["error_type"] = "ResponseFailed"
        if usage is None:
            kwargs["system_metadata"] = {"usage_missing": True}
        return kwargs


def _maybe_inject_usage(kwargs: Dict[str, Any]) -> None:
    """Opt-in (``instrument(openai_include_usage=True)``): request usage on streamed chat completions."""
    if not (options.include_usage and kwargs.get("stream")):
        return
    stream_options = kwargs.get("stream_options")
    if stream_options is None:
        kwargs["stream_options"] = {"include_usage": True}
    elif isinstance(stream_options, dict) and "include_usage" not in stream_options:
        kwargs["stream_options"] = {**stream_options, "include_usage": True}


# -- wrappers -------------------------------------------------------------------------------------
def _make_sync(prompt_fn: Any, finish: Any, observer_cls: Any, inject: bool) -> Any:
    def make(original: Any) -> Any:
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            streamed = bool(kwargs.get("stream"))
            span = start_span(client_provider(self, PROVIDER), kwargs, prompt_fn, streamed=streamed)
            if span is None:
                return original(self, *args, **kwargs)
            if inject:
                safe(_maybe_inject_usage, kwargs)
            try:
                result = original(self, *args, **kwargs)
            except BaseException as exc:
                span.fail(exc)
                raise
            if streamed and hasattr(result, "response"):
                observer = observer_cls(span.client.config.capture_content, _header(result, "x-request-id"))
                return wrap_sync_stream(result, observer, span)
            safe(finish, span, result, kwargs)
            return result

        return wrapper

    return make


def _make_async(prompt_fn: Any, finish: Any, observer_cls: Any, inject: bool) -> Any:
    def make(original: Any) -> Any:
        async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            streamed = bool(kwargs.get("stream"))
            span = start_span(client_provider(self, PROVIDER), kwargs, prompt_fn, streamed=streamed)
            if span is None:
                return await original(self, *args, **kwargs)
            if inject:
                safe(_maybe_inject_usage, kwargs)
            try:
                result = await original(self, *args, **kwargs)
            except BaseException as exc:
                span.fail(exc)
                raise
            if streamed and hasattr(result, "response"):
                observer = observer_cls(span.client.config.capture_content, _header(result, "x-request-id"))
                return wrap_async_stream(result, observer, span)
            safe(finish, span, result, kwargs)
            return result

        return wrapper

    return make


def instrument(include_usage: bool = False) -> bool:
    options.include_usage = include_usage
    try:
        from openai.resources.chat.completions import AsyncCompletions, Completions
    except Exception:
        logger.debug("spendbook: openai SDK not installed; skipping")
        return False
    from . import openai_apis

    openai_apis.instrument()
    patch_method(Completions, "create", _make_sync(_chat_prompt, _finish_chat, ChatStreamObserver, True))
    patch_method(AsyncCompletions, "create", _make_async(_chat_prompt, _finish_chat, ChatStreamObserver, True))
    patch_method(Completions, "parse", _make_sync(_chat_prompt, _finish_chat, ChatStreamObserver, False))
    patch_method(AsyncCompletions, "parse", _make_async(_chat_prompt, _finish_chat, ChatStreamObserver, False))
    try:
        from openai.resources.responses import AsyncResponses, Responses
    except Exception:
        logger.debug("spendbook: openai Responses API not available; skipping")
        return True
    patch_method(Responses, "create", _make_sync(_responses_prompt, _finish_response, ResponsesStreamObserver, False))
    patch_method(
        AsyncResponses, "create", _make_async(_responses_prompt, _finish_response, ResponsesStreamObserver, False)
    )
    patch_method(Responses, "parse", _make_sync(_responses_prompt, _finish_response, ResponsesStreamObserver, False))
    patch_method(
        AsyncResponses, "parse", _make_async(_responses_prompt, _finish_response, ResponsesStreamObserver, False)
    )
    return True
