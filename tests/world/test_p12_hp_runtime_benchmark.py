from collections import defaultdict
from types import SimpleNamespace

import pytest

from scripts.amhf_p12 import hp_runtime_benchmark as benchmark


@pytest.mark.parametrize(("layer", "origin", "materialized", "expected"), [
    ("CORE", "local", True, "core_cached"),
    ("EXTENDED", "accepted_predictor", True, "extended_predictor"),
    ("HARD", "local", True, "hard_cached"),
    ("HARD", "local", False, None),
    ("CORE", "local", False, "classical_reconstructed"),
])
def test_benchmark_case_strata(layer, origin, materialized, expected):
    metadata = dict(eligible_for_training=True, layer=layer, origin=origin)
    assert benchmark.recipe_kind(metadata, materialized) == expected
    assert benchmark.recipe_kind(dict(metadata, eligible_for_training=False), materialized) is None


def test_benchmark_receipt_cannot_bind_parent_or_unresolved_stage():
    source = SimpleNamespace(
        metadata=lambda _: dict(eligible_for_training=False),
        recipe=lambda _: (0, None, None),
    )
    with pytest.raises(ValueError, match="admitted supervised"):
        benchmark.recipe_record(source, 0)
    source.metadata = lambda _: dict(eligible_for_training=True)
    source.recipe = lambda _: (0, {"certificate": {"resolved": False}}, None)
    with pytest.raises(ValueError, match="admitted supervised"):
        benchmark.recipe_record(source, 0)


def test_latency_retains_distribution_and_rejects_nonfinite_values():
    summary = benchmark.latency([1.0, 2.0, 20.0])
    assert summary == {"count": 3, "median_ms": 2.0, "p95_ms": pytest.approx(18.2), "max_ms": 20.0}
    with pytest.raises(ValueError, match="finite"):
        benchmark.latency([float("nan")])


def test_benchmark_timing_recovers_instrumented_source_methods():
    before = benchmark._Mmaps.get
    samples = defaultdict(list)
    with benchmark.phase_monitor(samples):
        assert benchmark._Mmaps.get is not before
        with benchmark.elapsed(samples, "operation"):
            pass
    assert benchmark._Mmaps.get is before
    assert len(samples["operation"]) == 1
    assert samples["operation"][0] >= 0
