from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
from scipy import sparse
import torch

from scripts.amhf_p12.hp_preparation_cache import HPPreparationCache
from scripts.amhf_p12.hp_storage import _vector_sha
from scripts.amhf_p12.sparse_train import NativeBatchPipeline, NativeSparseBatch, ResidentCache


def test_owned_row_reservations_bind_single_flight_and_reject_rebinding():
    cache = HPPreparationCache(64)
    calls = []

    def make_row():
        calls.append("one")
        return (np.ones(8, np.float64),)

    with ThreadPoolExecutor(16) as workers:
        array_ids = list(workers.map(lambda i: id(cache.get("one", 64, make_row)[0]), range(16)))
    assert len(set(array_ids)) == len(calls) == 1
    assert (cache.resident_bytes, cache.hits, cache.misses) == (64, 15, 1)
    with pytest.raises(ValueError, match="different reservation"):
        cache.get("one", 32, make_row)
    with pytest.raises(ValueError, match="read-only"):
        cache.get("one", 64, make_row)[0][0] = 4
    with pytest.raises(ValueError, match="bytes differ"):
        cache.get("bad", 32, make_row)
    assert cache.resident_bytes == 0
    assert cache.evictions == 1
    assert cache.get("next", 64, make_row)[0][0] == 1
    assert cache.resident_bytes == 64


def test_mechanical_host_workset_does_not_double_count_concurrent_misses():
    cache = ResidentCache(120, host_budget_bytes=30)
    calls = []

    def build():
        calls.append("one")
        return object()

    with ThreadPoolExecutor(16) as workers:
        ids = list(workers.map(lambda i: id(cache.get_host("one", 20, build)), range(16)))
    assert len(set(ids)) == len(calls) == 1
    assert cache.host_reserved_bytes == 20
    with pytest.raises(ValueError, match="different memory reservation"):
        cache.get_host("one", 10, build)
    cache.get_host("next", 20, build)
    assert cache.host_reserved_bytes == 20 and cache.host_evictions == 1


def test_hard_storage_unmodified_and_reconstructed_stage_and_parent_reused():
    n = 8
    solution = np.arange(1, n + 1, dtype=np.float64)
    matrix = sparse.eye(n, format="csr") * 2.
    rhs = matrix @ solution
    expected = {1: solution * .25, 2: solution * .5}
    records = {index: dict(stage="model_1" if index == 2 else 4,
                            certificate={"resolved": True}, iterate_sha256=_vector_sha(state))
               for index, state in expected.items()}
    records[2]["vector_row"] = 0
    reads = {"parents": 0, "pcg": 0, "hard": 0}

    def parent_row(parent):
        reads["parents"] += 1
        assert parent == 0
        return rhs.copy(), solution.copy()

    def stored(index):
        if index == 2:
            reads["hard"] += 1
            return expected[index].copy()
        return None

    def trial(load, index, epoch, seed, pcg):
        reads["pcg"] += 1
        return expected[index].copy()

    batch = NativeSparseBatch.__new__(NativeSparseBatch)
    batch.scope = {"carrier": "B06", "dofs": n}
    batch.cache = ResidentCache(4096, hp_rows_budget_bytes=1024)
    batch._hp_cache_scope = object()
    batch.native_curriculum = True
    batch.family = SimpleNamespace(
        matrix=matrix, dt_s=1., supervised_indices=lambda: range(1, 3), sample_parent_index=lambda index: 0,
        sample_cached_iterate=stored,
        hp_data=SimpleNamespace(recipe=lambda index: (0, records[index], None), sample_parent=parent_row))
    batch._host_workset = lambda: (None, None, (None, None))
    batch._trial_state = trial

    first = batch.prepare_host((1, 2), epoch=1)
    for array in first:
        array.fill(1234.)  # Consumers own their outputs.
    second = batch.prepare_host((2, 1), epoch=2)
    assert reads == {"parents": 1, "pcg": 1, "hard": 2}
    assert batch.cache.hp_preparation.resident_bytes == 3 * n * 8
    np.testing.assert_array_equal(second[0], np.stack((rhs, rhs)))
    np.testing.assert_array_equal(second[1], np.stack((solution, solution)))
    np.testing.assert_array_equal(second[2], np.stack((expected[2], expected[1])))
    batch.cache.clear()  # A resumed run starts cold.
    third = batch.prepare_host((2, 1), epoch=2)
    for cold, warm in zip(third, second, strict=True):
        np.testing.assert_array_equal(cold, warm)
    assert reads == {"parents": 2, "pcg": 2, "hard": 3}
    with pytest.raises(ValueError, match="supervised recipe"):
        batch.prepare_host((0,), epoch=1)
    batch.family.sample_cached_iterate = lambda index: None
    with pytest.raises(ValueError, match="must have a materialized iterate"):
        batch.prepare_host((2,), epoch=1)


def test_pipeline_fifo_discard_and_reuse_terminal_lease():
    start, unblock = Event(), Event()
    calls = []

    class Batch:
        def prepare_host(self, indices, *, epoch):
            index, = indices
            calls.append(index)
            if index == 1:
                start.set()
                if not unblock.wait(5):
                    raise RuntimeError("test timed out waiting for the controller")
            return (np.full((1, 4), index, np.float64),)

    batch = Batch()
    pipe = NativeBatchPipeline("cpu", budget_bytes=512)
    try:
        first = pipe.submit(batch, (1,), epoch=5)
        assert start.wait(5)
        cancelled = pipe.submit(batch, (2,), epoch=5)
        with pytest.raises(RuntimeError, match="ordered consumer"), pipe.consume(cancelled):
            pytest.fail("Later preparation reordered a presentation")
        assert pipe.discard(cancelled) is None
        assert cancelled.slot.future is None
        replacement = pipe.submit(batch, (3,), epoch=5)
        with pytest.raises(RuntimeError, match="slots are leased"):
            pipe.submit(batch, (4,), epoch=5)
        unblock.set()
        with pipe.consume(first) as rows:
            with pytest.raises(RuntimeError, match="cannot be discarded"):
                pipe.discard(first)
            assert rows.for_batch(batch, (1,), 5)[0].tolist() == [[1.] * 4]
        assert first.slot.future is None
        with pytest.raises(RuntimeError, match="ordered consumer"), pipe.consume(first):
            pytest.fail("A sample lease was consumed twice")
        with pipe.consume(replacement) as rows:
            assert rows.for_batch(batch, (3,), 5)[0].tolist() == [[3.] * 4]
        assert calls == [1, 3]
    finally:
        unblock.set()
        pipe.close()
    assert replacement.slot.ticket is None and replacement.slot.future is None


def test_pipeline_error_resume_clears_future_and_cpu_storage():
    refs = []

    class Batch:
        def host_preparation_nbytes(self, samples):
            return 32 * samples

        def prepare_host(self, indices, *, epoch):
            if indices == (0,):
                raise ValueError("synthetic preparation failure")
            array = np.ones((1, 4), np.float64)
            refs.append(weakref.ref(array))
            return (array,)

    batch = Batch()
    pipe = NativeBatchPipeline("cpu", budget_bytes=64)
    try:
        with pytest.raises(MemoryError, match="bounded input slots"):
            pipe.submit(batch, (1, 2))
        with pytest.raises(TypeError):
            pipe.submit(batch, (1.5,))
        with pytest.raises(ValueError, match="exact physical task indices"):
            pipe.submit(batch, (True,))
        bad = pipe.submit(batch, (0,))
        with pytest.raises(ValueError, match="synthetic preparation failure"), pipe.consume(bad):
            pytest.fail("A failed batch was exposed")
        assert bad.slot.future is None
        resumed = pipe.submit(batch, (1,))
        with pipe.consume(resumed) as rows:
            assert rows.for_batch(batch, (1,), None)[0].sum().item() == 4.
        assert refs[0]() is None
        assert resumed.slot.future is None
    finally:
        pipe.close()

@pytest.fixture
def fake_dma(monkeypatch):
    trace = []
    enqueued, continue_copy = Event(), Event()
    fault = RuntimeError("original H2D event failure")
    config = SimpleNamespace(trace=trace, enqueued=enqueued, continue_copy=continue_copy, fault=fault,
                             block_copy=False, event_fault=None, drain_fails=False)

    class Stream:
        def synchronize(self):
            trace.append("drain")
            if config.drain_fails:
                raise RuntimeError("secondary copy stream failure")

        def wait_event(self, event):
            trace.append("wait")

    class CopyEvent:
        def record(self, stream):
            trace.append("record")
            if config.event_fault == "record":
                config.event_fault = None
                raise fault

        def synchronize(self):
            trace.append("event-sync")

    def make_event():
        trace.append("event")
        if config.event_fault == "event":
            config.event_fault = None
            raise fault
        return CopyEvent()

    original_empty = torch.empty
    original_copy = torch.Tensor.copy_

    def allocate(*args, **kwargs):
        kwargs.pop("pin_memory", None)  # Keep the entire fixture on CPU.
        return original_empty(*args, **kwargs)

    def copy(destination, source, *, non_blocking=False):
        if non_blocking:
            trace.append("enqueue")
            enqueued.set()
            if config.block_copy and not continue_copy.wait(5):
                raise TimeoutError("test controller did not release fake DMA")
        return original_copy(destination, source, non_blocking=non_blocking)

    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", make_event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: Stream())
    config.stream = Stream()
    return config


class _FakeH2DBatch:
    def prepare_host(self, indices, *, epoch):
        return (np.full((1, 4), indices[0], dtype=np.float64),)


@pytest.mark.parametrize("event_fault", ["event", "record"])
def test_failed_h2d_event_drains_before_slot_can_be_reused(fake_dma, event_fault):
    fake_dma.event_fault = event_fault
    batch = _FakeH2DBatch()
    pipe = NativeBatchPipeline("cpu", budget_bytes=512)
    pipe.stream = fake_dma.stream
    try:
        failed = pipe.submit(batch, (1,))
        with pytest.raises(RuntimeError, match="original H2D") as first, pipe.consume(failed):
            pytest.fail("A failed transfer was published")
        assert first.value is fake_dma.fault
        prefix = ["enqueue", "event"] + (["record"] if event_fault == "record" else [])
        assert fake_dma.trace == [*prefix, "drain"]
        assert failed.slot.ticket is None
        retry = pipe.submit(batch, (2,))
        assert retry.slot is failed.slot
        with pipe.consume(retry) as rows:
            assert rows.for_batch(batch, (2,), None)[0].tolist() == [[2.] * 4]
        enqueues = [i for i, action in enumerate(fake_dma.trace) if action == "enqueue"]
        assert len(enqueues) == 2 and fake_dma.trace.index("drain") < enqueues[1]
    finally:
        pipe.close()


def test_undrainable_h2d_preserves_error_and_quarantines_already_queued_work(fake_dma):
    fake_dma.event_fault = "record"
    fake_dma.drain_fails = fake_dma.block_copy = True
    batch = _FakeH2DBatch()
    pipe = NativeBatchPipeline("cpu", budget_bytes=512)
    pipe.stream = fake_dma.stream
    try:
        failed = pipe.submit(batch, (1,))
        assert fake_dma.enqueued.wait(5)
        queued = pipe.submit(batch, (2,))
        fake_dma.continue_copy.set()
        with pytest.raises(RuntimeError, match="original H2D") as first, pipe.consume(failed):
            pytest.fail("The broken transfer was published")
        assert first.value is fake_dma.fault
        assert failed.slot.ticket is failed
        assert failed.slot.pinned is not None and failed.slot.device is not None
        assert pipe.discard(failed) is fake_dma.fault and failed.slot.ticket is failed
        with pytest.raises(RuntimeError, match="quarantined"):
            queued.slot.future.result(timeout=5)
        with pytest.raises(RuntimeError, match="quarantined"):
            pipe.submit(batch, (3,))
        with pytest.raises(RuntimeError, match="original H2D") as close:
            pipe.close()
        assert close.value is fake_dma.fault
        assert failed.slot.pinned is not None and failed.slot.device is not None
        assert fake_dma.trace.count("enqueue") == 1
    finally:
        fake_dma.continue_copy.set()
        fake_dma.drain_fails = False
        pipe.close()
    assert failed.slot.ticket is None and failed.slot.pinned is None and failed.slot.device is None
