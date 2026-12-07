"""Verify exact native curriculum preparation and activation lifetime across slots."""

import os
from pathlib import Path
import sys
from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

torch = pytest.importorskip("torch")
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path[:0] = [str(SCRIPTS / "amhf_p12"), str(SCRIPTS / "amhf_p11")]
from sparse_train import NATIVE_CURRICULUM, NativeBatchPipeline, NativeSparseBatch, ResidentCache


def test_lookahead_prepares_next_curriculum_while_current_slot_is_active():
    class Batch:
        def __init__(self):
            self.prepared = [Event() for _ in range(3)]
            self.workers = []

        def prepare_host(self, indices, *, epoch):
            index, = indices
            self.workers.append(get_ident())
            host = np.full((1, 4), index + epoch, dtype=np.float64)
            self.prepared[index].set()
            return host, -host, 2 * host

    batch = Batch()
    pipe = NativeBatchPipeline("cpu", budget_bytes=512)
    owner = get_ident()
    try:
        current = pipe.submit(batch, [0], epoch=2)
        with pipe.consume(current) as rows:
            next_batch = pipe.submit(batch, [1], epoch=2)
            assert batch.prepared[1].wait(5.)
            assert batch.workers and all(thread != owner for thread in batch.workers)
            with pytest.raises(RuntimeError, match="slots are leased"):
                pipe.submit(batch, [2], epoch=2)
            with pytest.raises(ValueError, match="active physical minibatch"):
                rows.for_batch(batch, [1], 2)
            assert rows.for_batch(batch, [0], 2)[-1].tolist() == [[4.] * 4]
        with pytest.raises(ValueError, match="active physical minibatch"):
            rows.for_batch(batch, [0], 2)
        recycled = pipe.submit(batch, [2], epoch=2)
        assert recycled.slot is current.slot
        with pipe.consume(next_batch) as rows:
            assert rows.for_batch(batch, [1], 2)[-1].tolist() == [[6.] * 4]
        with pipe.consume(recycled) as rows:
            assert rows.for_batch(batch, [2], 2)[-1].tolist() == [[8.] * 4]
    finally:
        pipe.close()


def test_prefetch_failure_releases_slot_without_returning_partial_input():
    class Batch:
        def prepare_host(self, indices, **kwargs):
            return (np.ones((1, indices[0]), dtype=np.float64),)

    batch = Batch()
    pipe = NativeBatchPipeline("cpu", budget_bytes=64)
    try:
        bad = pipe.submit(batch, [5])
        with pytest.raises(MemoryError, match="bounded input slots"), pipe.consume(bad):
            pytest.fail("Oversize input became visible")
        okay = pipe.submit(batch, [3])
        assert okay.slot is bad.slot
        with pipe.consume(okay) as rows:
            assert rows.for_batch(batch, [3], None)[0].shape == (1, 3)
    finally:
        pipe.close()


def test_host_solver_stages_and_prefetched_training_agree_with_original_system(monkeypatch):
    pytest.importorskip("physicsnemo")
    from vkm_world.representations.world0.forecast_learning import best_residual_line
    from vkm_world.representations.world0.solver_capability import classify
    from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE

    n = 48
    matrix = sparse.diags((-np.ones(n - 1), np.linspace(2.1, 3., n), -np.ones(n - 1)), (-1, 0, 1),
                          format="csr")
    dofs = np.arange(n)
    u = np.zeros(n)
    stages = ("protected", "global", "local", 0, 4, 12, 24, 48)
    ids = list(range(len(stages) + 1))

    def sample(index):
        target = np.cos(dofs + index)
        return matrix @ target, target

    family = SimpleNamespace(record={"solver_stages": stages}, matrix=matrix, capability=classify(matrix),
                             task_count=len(ids), dt_s=10, raw_addresses=dofs,
                             coordinate_scale=1. / np.sqrt(matrix.diagonal()),
                             xyz=np.column_stack((dofs, u, u)), protected=np.ones((n, 1)), U=u, Q=None,
                             sample=sample, sample_solver_stage=lambda index: None if index == 0 else stages[index - 1])
    model = UnifiedPhysicsPSE(width=8, levels=2, processor_size=2, residual_conditioned=True,
                              full_domain=True).eval()
    batch = NativeSparseBatch(family, model, torch.device("cpu"), {"loss": {"residual": 1.}},
                              ResidentCache(1024**2), partition_size=6, goal_floor_m=1e-8,
                              native_curriculum=NATIVE_CURRICULUM, execution_policy="resident-fp32")
    rhs, teacher, bases = batch.prepare_host(ids, epoch=1)
    domain, _, (seed, pcg) = batch._host_workset()
    assert pcg.maxiter == 48
    for index, (load, base) in enumerate(zip(rhs, bases, strict=True)):
        stage = family.sample_solver_stage(index)
        protected, remainder = domain.mechanics.complement_rhs(load)
        if stage in (None, "protected"):
            expected = protected
        elif stage in ("global", "local"):
            candidate = seed.global_action(load, operator_sha256=seed.operator_sha256) if stage == "global" else (
                protected + domain.mechanics.local_precondition(remainder))
            projected, _ = domain.mechanics.complement_rhs(load, candidate)
            expected = best_residual_line(matrix, load, protected, projected - protected)
        else:
            expected = seed(load, operator_sha256=seed.operator_sha256)
            if stage:
                solved = pcg.bounded_iterate(load, expected, stage)
                expected, _ = domain.mechanics.complement_rhs(load, solved)
        np.testing.assert_array_equal(base, expected)
    residual = rhs - (matrix @ bases.T).T
    np.testing.assert_allclose((matrix @ (teacher-bases).T).T, residual, atol=4e-15, rtol=2e-13)
    np.testing.assert_allclose(domain.binding.decoder.protected.T @ residual.T, 0., atol=4e-15)
    pipe = NativeBatchPipeline("cpu")
    try:
        selected = [2, 5]
        direct = batch.loss(model, selected, epoch=1)
        with pipe.consume(pipe.submit(batch, selected, epoch=1)) as device_rows:
            pipelined = batch.loss(model, selected, epoch=1, device_rows=device_rows)
            torch.testing.assert_close(pipelined, direct, atol=0., rtol=0.)
            pipelined.backward()
        assert batch._host_workset()[0] is domain
        assert not domain.binding.graph._tensor_cache and not domain.binding._port_tensors

        model.zero_grad(set_to_none=True)
        seen = []
        original_forward = model.forward

        def watch_graph(carrier, prepared, *, fast_graph, **kwargs):
            assert fast_graph and kwargs["neural_precision"] == "bf16-static"
            seen.append(prepared.residual_amplitude.detach().clone())
            return original_forward(carrier, prepared, **kwargs)

        monkeypatch.setattr(model, "forward", watch_graph)
        batch.execution_policy = "resident-bf16-static-hp"
        with pipe.consume(pipe.submit(batch, selected, epoch=1)) as device_rows:
            rolled = batch.loss(model, selected, epoch=1, device_rows=device_rows, unroll_steps=2)
            assert torch.isfinite(rolled)
            rolled.backward()
        assert len(seen) == 3 and not torch.equal(seen[0], seen[1])
        assert torch.isfinite(model.decode[-1].weight.grad).all()
        assert torch.count_nonzero(model.decode[-1].weight.grad)
    finally:
        pipe.close()


@pytest.mark.gpu
def test_cuda_copy_does_not_overwrite_inputs_before_compute_finishes():
    if os.environ.get("AMHF_P12_HP_TEST_CUDA") != "1":
        pytest.skip("Run with the dedicated P12 HP GPU lease")

    class Batch:
        def prepare_host(self, indices, **kwargs):
            return (np.full((1, 128), indices[0], dtype=np.float64),)

    batch = Batch()
    pipe = NativeBatchPipeline("cuda", budget_bytes=4096)
    try:
        one = pipe.submit(batch, [1])
        another = pipe.submit(batch, [2])
        with pipe.consume(one) as rows:
            source = rows.for_batch(batch, [1], None)[0]
            torch.cuda._sleep(10_000_000)
            saved = source.clone()
        reuse = pipe.submit(batch, [3])
        with pipe.consume(another) as rows:
            assert rows.for_batch(batch, [2], None)[0].sum().item() == 256.
        with pipe.consume(reuse) as rows:
            assert rows.for_batch(batch, [3], None)[0].sum().item() == 384.
        assert reuse.slot is one.slot and saved.sum().item() == 128.
    finally:
        pipe.close()
