"""Amazon Bedrock through boto3 (``boto3.client("bedrock-runtime")``), reported as provider ``bedrock``.

boto3 builds client classes at runtime, so ``botocore.client.BaseClient._make_api_call`` is wrapped
and only ``bedrock-runtime`` operations are observed:

- ``Converse``: ``usage.inputTokens`` (uncached), ``outputTokens``, ``cacheReadInputTokens``,
  ``cacheWriteInputTokens``.
- ``InvokeModel``: the ``x-amzn-bedrock-*-token-count`` response headers (the body is a stream
  owned by the caller and is never read).

``modelId`` is reported as sent (a model id, inference profile id or ARN). Streaming operations
(``ConverseStream``, ``InvokeModelWithResponseStream``) are not observed.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from ._core import PROVIDER_BEDROCK, CallSpan, Usage, as_int, patch_method, safe, start_span

logger = logging.getLogger("spendbook")

SERVICE_NAME = "bedrock-runtime"
OPERATIONS = ("Converse", "InvokeModel")
HEADER_INPUT = "x-amzn-bedrock-input-token-count"
HEADER_OUTPUT = "x-amzn-bedrock-output-token-count"
HEADER_CACHE_READ = "x-amzn-bedrock-cache-read-input-token-count"
HEADER_CACHE_WRITE = "x-amzn-bedrock-cache-write-input-token-count"


def _prompt(kwargs: Dict[str, Any]) -> Any:
    return kwargs.get("messages")


def _service(client: Any) -> Optional[str]:
    try:
        return client.meta.service_model.service_name
    except Exception:
        return None


def converse_usage(usage: Any) -> Usage:
    usage = usage if isinstance(usage, dict) else {}
    return Usage(
        input_tokens=as_int(usage.get("inputTokens")),
        output_tokens=as_int(usage.get("outputTokens")),
        cache_read_tokens=as_int(usage.get("cacheReadInputTokens")),
        cache_write_tokens=as_int(usage.get("cacheWriteInputTokens")),
    )


def _header_int(headers: Dict[str, Any], name: str) -> int:
    try:
        return as_int(int(headers.get(name, 0)))
    except (TypeError, ValueError):
        return 0


def _finish(span: CallSpan, operation: str, result: Any) -> None:
    meta = result.get("ResponseMetadata") if isinstance(result, dict) else None
    meta = meta if isinstance(meta, dict) else {}
    request_id = meta.get("RequestId") if isinstance(meta.get("RequestId"), str) else None
    if operation == "Converse":
        raw = result.get("usage")
        span.finish(
            usage=converse_usage(raw),
            request_id=request_id,
            system_metadata=None if isinstance(raw, dict) else {"usage_missing": True},
        )
        return
    headers = meta.get("HTTPHeaders") if isinstance(meta.get("HTTPHeaders"), dict) else {}
    headers = {str(k).lower(): v for k, v in headers.items()}
    span.finish(
        usage=Usage(
            input_tokens=_header_int(headers, HEADER_INPUT),
            output_tokens=_header_int(headers, HEADER_OUTPUT),
            cache_read_tokens=_header_int(headers, HEADER_CACHE_READ),
            cache_write_tokens=_header_int(headers, HEADER_CACHE_WRITE),
        ),
        request_id=request_id,
        system_metadata=None if HEADER_INPUT in headers else {"usage_missing": True},
    )


def _wrap_api_call(original: Any) -> Any:
    def _make_api_call(self: Any, operation_name: Any, api_params: Any) -> Any:
        if operation_name not in OPERATIONS or _service(self) != SERVICE_NAME:
            return original(self, operation_name, api_params)
        params = api_params if isinstance(api_params, dict) else {}
        span = start_span(PROVIDER_BEDROCK, {"model": params.get("modelId"), **params}, _prompt, streamed=False)
        if span is None:
            return original(self, operation_name, api_params)
        try:
            result = original(self, operation_name, api_params)
        except BaseException as exc:
            span.fail(exc)
            raise
        safe(_finish, span, operation_name, result)
        return result

    return _make_api_call


def instrument() -> bool:
    try:
        from botocore.client import BaseClient
    except Exception:
        logger.debug("spendbook: botocore not installed; skipping bedrock-runtime")
        return False
    patch_method(BaseClient, "_make_api_call", _wrap_api_call)
    return True
