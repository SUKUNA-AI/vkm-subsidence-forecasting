"""R2 runtime optimizations keep the exact coverage semantics (Class A)."""
from copy import deepcopy
import json

import pytest

from scripts.amhf_p12 import hp_coverage as coverage
from test_p12_hp_coverage import _checkpoint_fixture
from test_p12_hp_focus_window import build, inputs  # noqa: F401  (fixture)


def test_bound_identity_produces_the_same_boundary_bits(inputs):
    plan = build(inputs, focus_recipes=24)
    actual = deepcopy(plan["window"][0:2])
    plain = coverage.actual_boundary(plan, update_start=0, actual_updates=actual, commit_id="c")
    bound = coverage.actual_boundary(plan, update_start=0, actual_updates=actual, commit_id="c",
                                     identity=coverage.plan_identity(plan))
    assert coverage._encode(plain) == coverage._encode(bound)


def test_bound_identity_commit_matches_the_unbound_commit(inputs, tmp_path):
    plan = build(inputs, focus_recipes=24)
    identity = coverage.plan_identity(plan)
    ledgers = []
    for name, extra in (("plain", {}), ("bound", {"identity": identity})):
        root = tmp_path / name
        root.mkdir()
        fixture = _checkpoint_fixture(root, plan, update_start=0, update_end=1, commit_id="one")
        ledger, receipt = coverage.commit_completed_atomic(root / "ledger.json", plan, **fixture, **extra)
        assert receipt["status"] == "COMMITTED"
        ledgers.append((ledger, fixture["checkpoint_sha256"]))
    (plain, plain_sha), (bound, bound_sha) = ledgers
    assert plain_sha == bound_sha
    assert coverage._encode(plain) == coverage._encode(bound)


def test_mutated_plan_object_still_fails_closed_with_a_bound_identity(inputs, tmp_path):
    plan = build(inputs, focus_recipes=24)
    identity = coverage.plan_identity(plan)
    fixture = _checkpoint_fixture(tmp_path, plan, update_start=0, update_end=1, commit_id="one")
    coverage.commit_completed_atomic(tmp_path / "warm.json", plan, **fixture, identity=identity)
    tampered = deepcopy(plan)
    tampered["seed"] = plan["seed"] + 1
    with pytest.raises(ValueError, match="different semantic plan"):
        coverage.commit_completed_atomic(tmp_path / "ledger.json", tampered, **fixture, identity=identity)


def test_plan_semantics_memo_is_content_addressed(inputs, tmp_path):
    plan = build(inputs, focus_recipes=24)
    fixture = _checkpoint_fixture(tmp_path, plan, update_start=0, update_end=1, commit_id="one")
    coverage.commit_completed_atomic(tmp_path / "first.json", plan, **fixture)
    changed = deepcopy(plan)
    changed["seed"] = plan["seed"] + 1
    fixture["plan_path"].write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="different semantic plan"):
        coverage.commit_completed_atomic(tmp_path / "second.json", plan, **fixture)


def test_host_workset_budget_is_independent_of_the_device_budget():
    from scripts.amhf_p12.sparse_train import ResidentCache

    gib = 1024**3
    cache = ResidentCache(3 * gib, host_budget_bytes=16 * gib)
    assert cache.budget_bytes == 3 * gib and cache.host_budget_bytes == 16 * gib
    assert cache.hp_preparation.budget_bytes == 64 * 1024**2  # unchanged HP row budget
    for key in range(5):  # five host worksets fit only in the separate host budget
        cache.get_host(key, 3 * gib, lambda key=key: key)
    assert cache.host_evictions == 0 and len(cache.host_entries) == 5
    legacy = ResidentCache(3 * gib)
    assert legacy.host_budget_bytes == 3 * gib


def test_trainer_wires_the_host_cache_option():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[2] / "scripts" / "amhf_p11" / "train_residual_pse.py").read_text(
        encoding="utf-8")
    assert 'ResidentCache(args.cache_bytes, host_budget_bytes=getattr(args, "host_cache_bytes", None))' in source
    assert '"--host-cache-bytes", type=int' in source


def test_launcher_forwards_the_runtime_options_from_readiness():
    from pathlib import Path

    launcher = (Path(__file__).resolve().parents[2] / "scripts" / "amhf_p12" / "Start-Training.ps1").read_text(
        encoding="utf-8")
    assert "'prefetch_policy', 'host_cache_bytes'" in launcher
