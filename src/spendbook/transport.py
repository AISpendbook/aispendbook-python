"""Non-blocking batching transport: bounded queue + background daemon thread + urllib.

- ``enqueue`` is O(1) and never blocks; when the queue is full an event is dropped
  (``drop_newest``: the incoming event; ``drop_oldest``: the oldest queued event) and counted.
- The worker sends a batch when it has ``max_batch_size`` events or ``flush_interval`` seconds
  after the first event of the batch arrived.
- 5xx / 429 / network errors are retried with exponential backoff + jitter (``Retry-After`` honoured)
  until ``max_retry_duration`` is exhausted. Other 4xx responses are not retried.
- Retries resend the exact same body, so every event keeps its client-generated ``event_id`` and
  the server can deduplicate.
- After ``os.fork()`` the child gets a fresh queue/lock/worker (inherited queued events are discarded;
  the parent still owns and sends them).
"""

from __future__ import annotations

import contextlib
import gzip as gzip_lib
import http.client
import json
import logging
import os
import queue
import random
import threading
import time
import urllib.error
import urllib.request
import weakref
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional, Tuple

from ._version import SDK_NAME, __version__
from .config import OVERFLOW_DROP_OLDEST, Config

logger = logging.getLogger("spendbook")

INGEST_PATH = "/api/v1/ingest/batch"
_BACKOFF_BASE = 0.5
_BACKOFF_CAP = 30.0


class _Signal:
    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"<{self.name}>"


_WAKE = _Signal("wake")
_STOP = _Signal("stop")

_live_transports: weakref.WeakSet[Transport] = weakref.WeakSet()


class _Retryable(Exception):
    def __init__(self, reason: str, retry_after: Optional[float] = None) -> None:
        super().__init__(reason)
        self.retry_after = retry_after


class Transport:
    def __init__(self, config: Config) -> None:
        self._config = config
        self._url = f"{config.endpoint}{INGEST_PATH}"
        self._auth_warned = False
        self.stats: Dict[str, int] = {
            "enqueued": 0,
            "dropped": 0,  # queue overflow / enqueue after shutdown
            "sent": 0,  # events in batches the server answered 2xx
            "accepted": 0,
            "duplicates": 0,
            "rejected": 0,
            "failed": 0,  # events abandoned after non-retryable error or retry budget exhausted
            "requests": 0,
            "retries": 0,
        }
        self._init_runtime_state()
        _live_transports.add(self)

    def _init_runtime_state(self) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=self._config.max_queue_size)
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._pending = 0  # events enqueued but not yet fully processed
        self._flushers = 0
        self._thread: Optional[threading.Thread] = None
        self._pid = os.getpid()
        self._closed = False
        self._abort = threading.Event()  # interrupts retry back-off on shutdown timeout

    def __repr__(self) -> str:
        return f"Transport(url={self._url!r}, pending={self._pending})"

    # -- public ----------------------------------------------------------------------------------
    def enqueue(self, event: Dict[str, Any]) -> bool:
        """Queue an event. Never blocks. Returns False if the event was dropped."""
        if self._pid != os.getpid():
            self._reset_after_fork()
        if self._closed:
            self._count("dropped")
            return False
        self._ensure_worker()
        with self._lock:
            self._pending += 1
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            if self._config.overflow_policy == OVERFLOW_DROP_OLDEST and self._evict_oldest():
                try:
                    self._queue.put_nowait(event)
                    self._count("enqueued")
                    return True
                except queue.Full:
                    pass
            with self._idle:
                self._pending -= 1
                self.stats["dropped"] += 1
                self._idle.notify_all()
            logger.debug("spendbook: event queue full; dropped event")
            return False
        self._count("enqueued")
        return True

    def flush(self, timeout: Optional[float] = 5.0) -> bool:
        """Block until all queued events are processed (sent or abandoned) or ``timeout`` elapses."""
        if self._pid != os.getpid():
            return True
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            if self._pending == 0:
                return True
            self._flushers += 1
        try:
            self._signal(_WAKE)
            with self._idle:
                while self._pending > 0:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        return False
                    self._idle.wait(remaining if remaining is None else min(remaining, 0.5))
                return True
        finally:
            with self._lock:
                self._flushers -= 1

    def shutdown(self, timeout: Optional[float] = 5.0) -> bool:
        """Flush, stop the worker and refuse further events."""
        if self._closed:
            return True
        ok = self.flush(timeout)
        self._closed = True
        thread = self._thread
        if thread is not None and thread.is_alive() and self._pid == os.getpid():
            self._signal(_STOP)
            thread.join(0.0 if not ok else min(timeout or 1.0, 1.0))
        if not ok:
            self._abort.set()
        return ok

    # -- internals -------------------------------------------------------------------------------
    def _count(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.stats[key] += n

    def _evict_oldest(self) -> bool:
        try:
            old = self._queue.get_nowait()
        except queue.Empty:
            return False
        if isinstance(old, _Signal):
            return True
        with self._idle:
            self._pending -= 1
            self.stats["dropped"] += 1
            self._idle.notify_all()
        return True

    def _signal(self, sig: _Signal) -> None:
        # If the queue is full the worker is busy draining it and will get there anyway.
        with contextlib.suppress(queue.Full):
            self._queue.put_nowait(sig)

    def _ensure_worker(self) -> None:
        thread = self._thread
        if thread is not None and thread.is_alive():
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._run, name="spendbook-transport", daemon=True)
            self._thread.start()

    def _reset_after_fork(self) -> None:
        stats = self.stats
        self._init_runtime_state()
        self.stats = {k: 0 for k in stats}

    def _done(self, n: int) -> None:
        if n <= 0:
            return
        with self._idle:
            self._pending -= n
            self._idle.notify_all()

    def _run(self) -> None:
        batch: List[Dict[str, Any]] = []
        deadline = 0.0
        while True:
            try:
                if batch:
                    remaining = deadline - time.monotonic()
                    item = self._queue.get(timeout=remaining) if remaining > 0 else self._queue.get_nowait()
                else:
                    item = self._queue.get()
            except queue.Empty:
                item = _WAKE
            if item is _STOP:
                self._send_and_ack(batch)
                return
            if item is _WAKE:
                self._send_and_ack(batch)
                batch = []
                continue
            batch.append(item)
            if len(batch) == 1:
                deadline = time.monotonic() + self._config.flush_interval
            if len(batch) >= self._config.max_batch_size or (self._flushers and self._queue.empty()):
                self._send_and_ack(batch)
                batch = []

    def _send_and_ack(self, batch: List[Dict[str, Any]]) -> None:
        if not batch:
            return
        try:
            self._send(batch)
        except Exception:  # never let the worker die
            self._count("failed", len(batch))
            logger.debug("spendbook: unexpected error sending batch", exc_info=True)
        finally:
            self._done(len(batch))

    def _send(self, batch: List[Dict[str, Any]]) -> None:
        body = json.dumps({"events": batch}, separators=(",", ":"), default=str).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._config.api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"{SDK_NAME}/{__version__}",
        }
        if self._config.gzip:
            body = gzip_lib.compress(body)
            headers["Content-Encoding"] = "gzip"

        start = time.monotonic()
        attempt = 0
        while True:
            try:
                status, payload = self._post(body, headers)
                self._handle_response(status, payload, len(batch))
                return
            except _Retryable as exc:
                reason, retry_after = str(exc), exc.retry_after
            except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
                reason, retry_after = f"network error: {type(exc).__name__}", None

            attempt += 1
            delay = min(_BACKOFF_CAP, _BACKOFF_BASE * (2 ** (attempt - 1)))
            delay = delay / 2 + random.uniform(0, delay / 2)  # equal jitter
            if retry_after is not None:
                delay = max(delay, retry_after)
            elapsed = time.monotonic() - start
            if elapsed + delay > self._config.max_retry_duration or self._abort.is_set():
                self._count("failed", len(batch))
                logger.debug("spendbook: giving up on batch of %d events (%s)", len(batch), reason)
                return
            self._count("retries")
            logger.debug("spendbook: retrying batch in %.2fs (%s)", delay, reason)
            if self._abort.wait(delay):
                self._count("failed", len(batch))
                return

    def _post(self, body: bytes, headers: Dict[str, str]) -> Tuple[int, bytes]:
        """POST the body. Returns (status, response body) for HTTP responses; raises on network errors."""
        self._count("requests")
        req = urllib.request.Request(self._url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self._config.request_timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as err:
            status = err.code
            try:
                payload = err.read()
            except Exception:
                payload = b""
            if status == 429 or status >= 500:
                retry_after = _parse_retry_after(err.headers.get("Retry-After"))
                raise _Retryable(f"HTTP {status}", retry_after) from None
            return status, payload

    def _handle_response(self, status: int, payload: bytes, n: int) -> None:
        if 200 <= status < 300:
            self._count("sent", n)
            try:
                data = json.loads(payload or b"{}")
            except ValueError:
                return
            if isinstance(data, dict):
                rejected = data.get("rejected") or []
                with self._lock:
                    self.stats["accepted"] += int(data.get("accepted") or 0)
                    self.stats["duplicates"] += int(data.get("duplicates") or 0)
                    self.stats["rejected"] += len(rejected)
                for item in rejected[:10]:
                    logger.debug("spendbook: event rejected by server: %s", item)
            return
        self._count("failed", n)
        if status in (401, 403):
            if not self._auth_warned:
                self._auth_warned = True
                logger.warning("spendbook: ingestion API returned %d (check SPENDBOOK_API_KEY)", status)
            return
        logger.debug("spendbook: ingestion API returned %d; dropping batch of %d events", status, n)


def _parse_retry_after(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(value)
        return max(0.0, dt.timestamp() - time.time())
    except Exception:
        return None


def _after_fork_in_child() -> None:
    for transport in list(_live_transports):
        with contextlib.suppress(Exception):
            transport._reset_after_fork()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)
