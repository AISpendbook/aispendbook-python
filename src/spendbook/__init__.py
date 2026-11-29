"""AI Spendbook tracking SDK.

import spendbook
spendbook.init(api_key="afk_...", endpoint="https://www.aispendbook.com")
spendbook.instrument()

with spendbook.track(customer_id="company_456", feature="diet_generation"):
    ...  # OpenAI / Anthropic calls in here are attributed
"""

from __future__ import annotations

import logging
from typing import Callable, Iterable, Optional

from ._version import __version__
from .client import Client, get_client
from .client import manual_record as record
from .client import set_client as _set_client
from .config import Config
from .context import Attribution, current_attribution, track
from .integrations import instrument, uninstrument
from .redaction import redact_text

logging.getLogger("spendbook").addHandler(logging.NullHandler())
logger = logging.getLogger("spendbook")


def init(
    api_key: Optional[str] = None,
    endpoint: Optional[str] = None,
    *,
    enabled: Optional[bool] = None,
    capture_content: bool = False,
    redact: Optional[Callable[[str], str]] = None,
    metadata_allowlist: Optional[Iterable[str]] = None,
    max_queue_size: int = 10_000,
    overflow_policy: str = "drop_newest",
    max_batch_size: int = 100,
    flush_interval: float = 2.0,
    request_timeout: float = 10.0,
    max_retry_duration: float = 60.0,
    gzip: bool = False,
    shutdown_timeout: float = 2.0,
    environment: Optional[str] = None,
) -> Client:
    """Configure the global client. ``api_key`` / ``endpoint`` default to ``SPENDBOOK_API_KEY`` /
    ``SPENDBOOK_ENDPOINT``; ``environment`` defaults to ``SPENDBOOK_ENVIRONMENT`` and is sent on
    every event that does not set its own; ``SPENDBOOK_DISABLED=1`` (or ``enabled=False``) makes the SDK a no-op.

    Calling ``init`` again replaces the previous client (which is flushed and shut down).
    """
    config = Config.from_env(
        api_key=api_key,
        endpoint=endpoint,
        enabled=enabled,
        capture_content=capture_content,
        redact=redact,
        metadata_allowlist=frozenset(metadata_allowlist) if metadata_allowlist is not None else None,
        max_queue_size=max_queue_size,
        overflow_policy=overflow_policy,
        max_batch_size=max_batch_size,
        flush_interval=flush_interval,
        request_timeout=request_timeout,
        max_retry_duration=max_retry_duration,
        gzip=gzip,
        shutdown_timeout=shutdown_timeout,
        environment=environment,
    )
    if config.enabled and not config.active:
        logger.warning(
            "spendbook: missing %s; tracking disabled",
            "api_key (SPENDBOOK_API_KEY)" if not config.api_key else "endpoint (SPENDBOOK_ENDPOINT)",
        )
    client = Client(config)
    previous = _set_client(client)
    if previous is not None:
        try:
            previous.shutdown(timeout=config.shutdown_timeout)
        except Exception:
            logger.debug("spendbook: error shutting down previous client", exc_info=True)
    return client


def flush(timeout: Optional[float] = 5.0) -> bool:
    """Block until queued events are sent (or ``timeout`` seconds). Returns True if fully flushed."""
    client = get_client()
    try:
        return client.flush(timeout) if client is not None else True
    except Exception:
        logger.debug("spendbook: flush failed", exc_info=True)
        return False


def shutdown(timeout: Optional[float] = 5.0) -> bool:
    """Flush and stop the background worker. Further events are dropped until ``init`` is called."""
    client = get_client()
    try:
        return client.shutdown(timeout) if client is not None else True
    except Exception:
        logger.debug("spendbook: shutdown failed", exc_info=True)
        return False


def _reset_for_tests() -> None:  # pragma: no cover - test helper
    previous = _set_client(None)
    if previous is not None:
        previous.shutdown(timeout=0.5)


__all__ = [
    "Attribution",
    "Client",
    "Config",
    "__version__",
    "current_attribution",
    "flush",
    "get_client",
    "init",
    "instrument",
    "record",
    "redact_text",
    "shutdown",
    "track",
    "uninstrument",
]
