"""Context-local attribution (``track``) built on :mod:`contextvars`.

Each asyncio task gets a copy of the context at creation time and each new thread starts with an
empty context, so attribution never leaks between concurrent requests.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
from dataclasses import dataclass, field, fields, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

ATTRIBUTION_FIELDS = (
    "user_id",
    "customer_id",
    "feature",
    "category",
    "workload_type",
    "project_id",
    "organization_ref",
    "trace_id",
    "session_id",
    "run_id",
    "environment",
)


@dataclass(frozen=True)
class Attribution:
    user_id: Optional[str] = None
    customer_id: Optional[str] = None
    feature: Optional[str] = None
    category: Optional[str] = None
    workload_type: Optional[str] = None
    project_id: Optional[str] = None
    organization_ref: Optional[str] = None
    trace_id: Optional[str] = None
    session_id: Optional[str] = None
    run_id: Optional[str] = None
    environment: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def merge(self, inner: Attribution) -> Attribution:
        """Return a new Attribution where non-None fields of ``inner`` override ``self``."""
        updates: Dict[str, Any] = {
            f.name: getattr(inner, f.name)
            for f in fields(inner)
            if f.name != "metadata" and getattr(inner, f.name) is not None
        }
        if inner.metadata:
            updates["metadata"] = {**self.metadata, **inner.metadata}
        return replace(self, **updates) if updates else self


_EMPTY = Attribution()
_current: contextvars.ContextVar[Attribution] = contextvars.ContextVar("spendbook_attribution", default=_EMPTY)


def current_attribution() -> Attribution:
    """The attribution active in the current context (empty if none)."""
    return _current.get()


class track:  # noqa: N801 - public API is lower-case by design
    """Attribute AI calls made inside a block or function.

    Usable as ``with track(...)``, ``async with track(...)``, ``@track(...)`` on sync or async
    functions. Nested contexts merge: inner non-None values override outer ones, metadata dicts merge.
    """

    def __init__(
        self,
        *,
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
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.attribution = Attribution(
            user_id=_str_or_none(user_id),
            customer_id=_str_or_none(customer_id),
            feature=_str_or_none(feature),
            category=_str_or_none(category),
            workload_type=_str_or_none(workload_type),
            project_id=_str_or_none(project_id),
            organization_ref=_str_or_none(organization_ref),
            trace_id=_str_or_none(trace_id),
            session_id=_str_or_none(session_id),
            run_id=_str_or_none(run_id),
            environment=_str_or_none(environment),
            metadata=dict(metadata or {}),
        )
        self._tokens: List[contextvars.Token] = []

    def _enter(self) -> contextvars.Token:
        return _current.set(_current.get().merge(self.attribution))

    # -- context manager -------------------------------------------------------------------------
    def __enter__(self) -> track:
        self._tokens.append(self._enter())
        return self

    def __exit__(self, *exc: object) -> None:
        _current.reset(self._tokens.pop())

    async def __aenter__(self) -> track:
        return self.__enter__()

    async def __aexit__(self, *exc: object) -> None:
        self.__exit__(*exc)

    # -- decorator -------------------------------------------------------------------------------
    def __call__(self, func: F) -> F:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                token = self._enter()
                try:
                    return await func(*args, **kwargs)
                finally:
                    _current.reset(token)

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            token = self._enter()
            try:
                return func(*args, **kwargs)
            finally:
                _current.reset(token)

        return wrapper  # type: ignore[return-value]

    def __repr__(self) -> str:
        set_fields = {k: getattr(self.attribution, k) for k in ATTRIBUTION_FIELDS if getattr(self.attribution, k)}
        return f"track({', '.join(f'{k}={v!r}' for k, v in set_fields.items())})"


def _str_or_none(value: Any) -> Optional[str]:
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)
