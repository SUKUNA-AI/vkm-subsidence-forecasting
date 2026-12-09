from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from scripts.amhf_p12 import hp_r2_runtime_benchmark as benchmark
from scripts.amhf_p12.hp_r2_monitor import BoundMonitor, MonitorDocument
from scripts.amhf_p12.hp_residuals import _digest_model
from test_p12_hp_r2_gradient_calibration import FixtureBatch


@pytest.fixture
def bound_probe(monkeypatch):
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    for name in benchmark.THREAD_VARIABLES:
        monkeypatch.setenv(name, "1")

    @contextmanager
    def route(routed):
        # The toy model has no LayerNorm; the real route is covered by the CUDA proof.
        assert routed is model
        yield dict(identity={"route": "linear-layernorm-fp64signed"}, action=None, selected={}, calls={})

    monkeypatch.setattr(benchmark, "production_gradient_route", route)
    model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False, dtype=torch.float32))
    with torch.no_grad():
        model[0].weight.fill_(.25)
    model[0].eval()
    calls = []
    batches = []
    for slot in range(10):
        batch = FixtureBatch(slot % 2, calls)
        batch.slot = slot
        batch.device = torch.device("cpu")
        batch.family.record.update(operator_id=f"{slot + 1:064x}", group=slot)
        batches.append(batch)
    rows = {b.family.record["operator_id"]: b.family.record for b in batches}
    order = [((0, (200, 201)),)] * 1538
    for slot, i in enumerate(benchmark.FIT_GROUPS):
        count = 1 if i == 990 else 2 if i == 312 else 4
        order[i] = tuple((slot, (2 * j, 2 * j + 1)) for j in range(count))
    plan = SimpleNamespace(plan_sha256="1" * 64, schedule_sha256="2" * 64, order=tuple(order))
    monitor = BoundMonitor(
        document=MonitorDocument(bank_sha256="5" * 64, monitor_sha256="3" * 64, recipes=(),
                                 excluded_parents=frozenset(), fit_bindings=dict.fromkeys(rows),
                                 monitor_seed=42, bank_records=rows),
        plan_sha256=plan.plan_sha256, batches=(),
    )
    kwargs = dict(group_indices=tuple(sorted(set(benchmark.FIT_GROUPS) | set(range(1000, 1054)))),
                  expected_plan_sha256=plan.plan_sha256, group_index_sha256=benchmark.SOURCE_INDEX_SHA256,
                  initialization_tensor_sha256=_digest_model(model))
    try:
        yield model, batches, plan, monitor, calls, kwargs
    finally:
        torch.set_num_threads(prior_threads)


def test_paired_probe_preserves_intact_groups_weights_and_mode(bound_probe, monkeypatch):
    model, batches, plan, monitor, calls, kwargs = bound_probe

    def forbidden(*args, **kwargs):
        pytest.fail("The benchmark called an optimizer or a per-term gradient VJP")

    monkeypatch.setattr(torch.optim.AdamW, "step", forbidden)
    monkeypatch.setattr(torch.autograd, "grad", forbidden)
    report = benchmark.run_r2_runtime_benchmark(model, batches, plan, monitor, **kwargs)
    assert report["status"] == "PASS_RUNTIME_PROBE"
    assert report["gradient_route"] == {"route": "linear-layernorm-fp64signed"}
    assert report["optimizer_updates"] == report["term_vjp_calls"] == report["developmental_presentations"] == 0
    assert report["declared_group_indices"] == list(benchmark.FIT_GROUPS)
    assert len(report["measurement_sequence_sha256"]) == 64
    assert report["operator_first_touch"]["physical_count"] == report["immediate_repeat"]["physical_count"] == 70
    assert len(calls) == 70
    assert [row["operator_first_touch"]["physical_count"] for row in report["groups"]].count(2) == 1
    assert [row["operator_first_touch"]["physical_count"] for row in report["groups"]].count(4) == 1
    for row in report["groups"]:
        first, repeat = row["operator_first_touch"], row["immediate_repeat"]
        assert first["measurements"] == repeat["measurements"]
        assert first["unclipped_gradient_norm_fp64"] == repeat["unclipped_gradient_norm_fp64"] > 0
        assert first["seconds"] > 0
    assert model.training and not model[0].training
    assert all(p.grad is None for p in model.parameters())
    assert _digest_model(model) == kwargs["initialization_tensor_sha256"]


def test_probe_stops_and_validates_pins_before_forward(bound_probe):
    model, batches, plan, monitor, calls, kwargs = bound_probe
    with pytest.raises(ValueError, match="declared R2 FIT source"):
        benchmark.run_r2_runtime_benchmark(model, batches, plan, monitor,
                                           **(kwargs | {"group_index_sha256": "4" * 64}))
    assert calls == []
    partial = benchmark.run_r2_runtime_benchmark(model, batches, plan, monitor, **kwargs,
                                                 should_stop=lambda: len(calls) == 1)
    assert partial["status"] == "PARTIAL_INTERRUPTED"
    assert partial["groups"] == []
    assert all(p.grad is None for p in model.parameters())
