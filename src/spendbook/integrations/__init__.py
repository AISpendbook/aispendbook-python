"""Auto-instrumentation of installed provider SDKs."""

from __future__ import annotations

import logging
from typing import Dict

from ..client import get_client
from ..config import disabled_by_env
from . import anthropic as _anthropic
from . import bedrock as _bedrock
from . import google as _google
from . import openai as _openai
from ._core import unpatch_all

logger = logging.getLogger("spendbook")


def instrument(
    *,
    openai: bool = True,
    anthropic: bool = True,
    google: bool = True,
    bedrock: bool = True,
    openai_include_usage: bool = False,
) -> Dict[str, bool]:
    """Patch the installed ``openai`` / ``anthropic`` / ``google-genai`` SDKs and boto3
    ``bedrock-runtime`` clients (via ``botocore``). Idempotent; safe if a SDK is missing.

    ``openai_include_usage=True`` injects ``stream_options={"include_usage": True}`` into streamed
    Chat Completions requests that do not set it, so streamed usage can be recorded. Off by default
    because it changes the request (an extra final chunk with empty ``choices`` is delivered).

    Returns ``{"openai": bool, "anthropic": bool, "google": bool, "bedrock": bool}`` telling which
    SDKs were instrumented.
    """
    result = {"openai": False, "anthropic": False, "google": False, "bedrock": False}
    client = get_client()
    if disabled_by_env() or (client is not None and not client.config.enabled):
        logger.debug("spendbook: disabled; not instrumenting")
        return result
    for name, enabled, install in (
        ("openai", openai, lambda: _openai.instrument(include_usage=openai_include_usage)),
        ("anthropic", anthropic, _anthropic.instrument),
        ("google", google, _google.instrument),
        ("bedrock", bedrock, _bedrock.instrument),
    ):
        if not enabled:
            continue
        try:
            result[name] = install()
        except Exception:
            logger.debug("spendbook: %s instrumentation failed", name, exc_info=True)
    return result


def uninstrument() -> None:
    """Restore every patched provider method."""
    unpatch_all()
    _openai.options.include_usage = False


__all__ = ["instrument", "uninstrument"]
