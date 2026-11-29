"""SDK configuration (explicit arguments override environment variables)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, FrozenSet, Optional

ENV_API_KEY = "SPENDBOOK_API_KEY"
ENV_ENDPOINT = "SPENDBOOK_ENDPOINT"
ENV_DISABLED = "SPENDBOOK_DISABLED"
ENV_ENVIRONMENT = "SPENDBOOK_ENVIRONMENT"

OVERFLOW_DROP_NEWEST = "drop_newest"
OVERFLOW_DROP_OLDEST = "drop_oldest"

MAX_EVENTS_PER_REQUEST = 500  # ingestion API limit


def _truthy(value: Optional[str]) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def redact_key(key: Optional[str]) -> str:
    """Render an API key safely: keep the prefix only (e.g. ``afk_****``)."""
    if not key:
        return "None"
    prefix = key.split("_", 1)[0] + "_" if "_" in key[:8] else ""
    return f"{prefix}****"


@dataclass
class Config:
    api_key: Optional[str] = field(default=None, repr=False)
    endpoint: Optional[str] = None
    enabled: bool = True
    # Default deployment environment ("production", "staging") sent on every event that does not set
    # one in `track()`. Environment is its own field; project_id is for projects and team budgets.
    environment: Optional[str] = None
    # Privacy
    capture_content: bool = False
    redact: Optional[Callable[[str], str]] = None
    metadata_allowlist: Optional[FrozenSet[str]] = None
    max_content_chars: int = 16_000
    # Transport
    max_queue_size: int = 10_000
    overflow_policy: str = OVERFLOW_DROP_NEWEST
    max_batch_size: int = 100
    flush_interval: float = 2.0
    request_timeout: float = 10.0
    max_retry_duration: float = 60.0
    gzip: bool = False
    shutdown_timeout: float = 2.0

    def __post_init__(self) -> None:
        if self.overflow_policy not in (OVERFLOW_DROP_NEWEST, OVERFLOW_DROP_OLDEST):
            raise ValueError(f"overflow_policy must be {OVERFLOW_DROP_NEWEST!r} or {OVERFLOW_DROP_OLDEST!r}")
        self.max_batch_size = max(1, min(int(self.max_batch_size), MAX_EVENTS_PER_REQUEST))
        self.max_queue_size = max(1, int(self.max_queue_size))
        self.flush_interval = max(0.0, float(self.flush_interval))
        if self.metadata_allowlist is not None:
            self.metadata_allowlist = frozenset(self.metadata_allowlist)
        if self.endpoint:
            self.endpoint = self.endpoint.rstrip("/")
        self.environment = (str(self.environment).strip()[:64] or None) if self.environment else None

    @property
    def active(self) -> bool:
        """True when events will actually be sent."""
        return bool(self.enabled and self.api_key and self.endpoint)

    def __repr__(self) -> str:
        return (
            f"Config(api_key={redact_key(self.api_key)!r}, endpoint={self.endpoint!r}, "
            f"enabled={self.enabled!r}, capture_content={self.capture_content!r}, "
            f"max_queue_size={self.max_queue_size!r}, overflow_policy={self.overflow_policy!r}, "
            f"max_batch_size={self.max_batch_size!r}, flush_interval={self.flush_interval!r}, "
            f"gzip={self.gzip!r})"
        )

    @classmethod
    def from_env(cls, **overrides: object) -> Config:
        values = {k: v for k, v in overrides.items() if v is not None}
        values.setdefault("api_key", os.environ.get(ENV_API_KEY) or None)
        values.setdefault("endpoint", os.environ.get(ENV_ENDPOINT) or None)
        values.setdefault("environment", os.environ.get(ENV_ENVIRONMENT) or None)
        if _truthy(os.environ.get(ENV_DISABLED)):
            values["enabled"] = False
        return cls(**values)  # type: ignore[arg-type]


def disabled_by_env() -> bool:
    return _truthy(os.environ.get(ENV_DISABLED))
