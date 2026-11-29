from __future__ import annotations

import asyncio
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from conftest import (
    ANTHROPIC_MODEL,
    anthropic_clients,
    anthropic_handler,
    flushed_events,
    openai_clients,
    openai_handler,
)

from spendbook import current_attribution, track

MSG = [{"role": "user", "content": "hi"}]


def test_nested_track_merges_inner_overrides():
    with track(customer_id="outer", feature="f1", metadata={"a": 1, "b": 1}):
        with track(feature="f2", user_id="u", metadata={"b": 2}):
            attr = current_attribution()
            assert (attr.customer_id, attr.feature, attr.user_id) == ("outer", "f2", "u")
            assert dict(attr.metadata) == {"a": 1, "b": 2}
        attr = current_attribution()
        assert (attr.feature, attr.user_id) == ("f1", None)
    assert current_attribution().customer_id is None  # no leakage after exit


def test_track_restores_context_on_exception():
    try:
        with track(customer_id="x"):
            raise ValueError
    except ValueError:
        pass
    assert current_attribution().customer_id is None


def test_decorator_sync_and_async():
    @track(feature="sync_feature")
    def f():
        return current_attribution().feature

    @track(feature="async_feature")
    async def g():
        await asyncio.sleep(0)
        return current_attribution().feature

    assert f.__name__ == "f"
    assert f() == "sync_feature"
    assert asyncio.run(g()) == "async_feature"
    assert current_attribution().feature is None


def test_decorator_with_outer_context():
    @track(feature="inner")
    def f():
        a = current_attribution()
        return a.customer_id, a.feature

    with track(customer_id="c"):
        assert f() == ("c", "inner")


def test_thread_isolation(sdk, ingest):
    client, _ = anthropic_clients(anthropic_handler)
    barrier = threading.Barrier(8)

    def work(i: int) -> None:
        assert current_attribution().customer_id is None  # fresh threads start empty
        with track(customer_id=f"cust_{i}", user_id=f"user_{i}", feature=f"feat_{i}"):
            barrier.wait()
            for _ in range(3):
                time.sleep(random.random() / 100)
                client.messages.create(model=ANTHROPIC_MODEL, max_tokens=8, messages=MSG)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(8)))

    events = flushed_events(ingest)
    assert len(events) == 24
    for ev in events:
        i = ev["customer_id"].split("_")[1]
        assert ev["end_user_id"] == f"user_{i}" and ev["feature"] == f"feat_{i}"
    assert {ev["customer_id"] for ev in events} == {f"cust_{i}" for i in range(8)}


async def test_asyncio_gather_isolation(sdk, ingest):
    _, aclient = anthropic_clients(anthropic_handler)
    _, oclient = openai_clients(openai_handler)

    async def request(i: int) -> None:
        async with track(customer_id=f"cust_{i}", feature=f"feat_{i}"):
            await asyncio.sleep(random.random() / 100)
            await aclient.messages.create(model=ANTHROPIC_MODEL, max_tokens=8, messages=MSG)
            await asyncio.sleep(random.random() / 100)
            await oclient.chat.completions.create(model="gpt-test", messages=MSG)

    await asyncio.gather(*(request(i) for i in range(20)))
    events = flushed_events(ingest)
    assert len(events) == 40
    for ev in events:
        assert ev["feature"] == "feat_" + ev["customer_id"].split("_")[1]
    by_customer: dict = {}
    for ev in events:
        by_customer.setdefault(ev["customer_id"], set()).add(ev["provider"])
    assert all(v == {"openai", "anthropic"} for v in by_customer.values()) and len(by_customer) == 20


async def test_untracked_calls_have_no_attribution(sdk, ingest):
    _, aclient = anthropic_clients(anthropic_handler)

    async def tracked():
        async with track(customer_id="t"):
            await asyncio.sleep(0.01)

    task = asyncio.create_task(tracked())
    await aclient.messages.create(model=ANTHROPIC_MODEL, max_tokens=8, messages=MSG)
    await task
    (ev,) = flushed_events(ingest)
    assert "customer_id" not in ev
