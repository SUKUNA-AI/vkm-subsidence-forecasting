import hashlib
import sys
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy import sparse

_scripts = Path(__file__).resolve().parents[2] / "scripts"
with patch.object(sys, "path", [str(_scripts / "amhf_p05"), str(_scripts / "amhf_p04"), *sys.path]):
    import native_dispatch as dispatch
    from native_binding import matrix_digest
from vkm_world.representations.world0.solver_capability import classify


class Bound:
    def __init__(self, path):
        self.store = path
        self.tally = {"accepted": 0}
        self.engine = SimpleNamespace(fields_sha=lambda fields: hashlib.sha256(fields["U"].tobytes()).hexdigest())
        self.original = sparse.diags([2.0, 3.0], format="csr")

    def factor(self, dt):
        return {"A": self.original, "solve": lambda rhs: rhs / self.original.diagonal()}

    def remaining(self):
        pass

    def step(self, fields, begin, end, output):
        dt = end - begin
        self.factor(dt)["solve"](fields["U"])
        half = self.factor(dt // 2)["solve"](fields["U"])
        renewed = self.factor(dt // 2)["solve"](fields["U"] + half)
        self.tally["accepted"] += 1
        return {"U": renewed}, {"candidate_guard": np.bool_(True)}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def setup(tmp_path):
    bound = Bound(tmp_path)
    adopted = SimpleNamespace(pin=lambda path: path.name, require=require, put=dispatch.put_receipt)
    return bound, adopted, {"U": np.ones(2, dtype=np.float64)}


def admitted(tmp_path, bound, dt, *, kind="LEARNED_COARSE", result=None, cost=None):
    value = bound.original
    qualified = tmp_path / f"QUALIFICATION_{dt}_{kind}.json"
    dispatch.put_receipt(qualified, dict(
        status="SCOPED_PASS", scope="NATIVE_NUMERICAL_DISPATCH_ADMISSION",
        matrix_sha256=matrix_digest(value), dt_s=dt, kind=kind,
        original_operator_guard=True, model_sha256="b" * 64))
    digest = hashlib.sha256(qualified.read_bytes()).hexdigest()
    if result is None:
        result = lambda rhs: dispatch.TrialSolution(
            rhs / value.diagonal(), kind, 2, learned_effect=0.1)
    if cost is None:
        cost = dispatch.Cost(0.1, 0.1, 0.01, 4, True, True)
    return dispatch.Route("scoped", kind, matrix_digest(value), dt, frozenset({"SPD"}),
                          qualified, digest, cost, result)


DIRECT_COST = dispatch.Cost(0, 0.3, 0.01, 4, True, True)


def run(tmp_path, bound, adopted, fields, routes, *, accept=lambda *_: True, direct_cost=DIRECT_COST):
    cap = classify(bound.original)
    return dispatch.advance_dispatched(
        adopted, bound, fields, 0, 2, tmp_path / "output",
        routes_by_dt={dt: [route] for dt, route in routes.items()},
        capabilities={1: cap, 2: cap}, direct_costs={1: direct_cost, 2: direct_cost}, accept=accept,
    )


def test_estimator_only_is_not_a_learned_commit(tmp_path):
    bound, adopted, fields = setup(tmp_path)
    _, _, record = run(tmp_path, bound, adopted, fields, {2: admitted(tmp_path, bound, 2)})
    assert record["linear_calls"][0]["learned_used_in_linear_solve"]
    assert not record["linear_calls"][0]["selected_substep_for_commit"]
    assert not record["learned_contribution_committed"]
    assert bound.tally["accepted"] == 1


def test_half_steps_commit_and_numpy_booleans_serialize(tmp_path):
    bound, adopted, fields = setup(tmp_path)
    calls = 0

    def result(rhs):
        nonlocal calls
        calls += 1
        return dispatch.TrialSolution(rhs / bound.original.diagonal(), "LEARNED_COARSE", np.int64(2),
                                      learned_effect=np.float64(0.05))

    route = admitted(tmp_path, bound, 1, result=result,
                     cost=dispatch.Cost(0.01, 0.01, 0.001, 4, np.bool_(True), np.bool_(True)))
    _, step, record = run(tmp_path, bound, adopted, fields, {1: route})
    assert calls == 2 and step["candidate_guard"] and record["learned_contribution_committed"]
    assert sum(row["committed_learned"] for row in record["linear_calls"]) == 2
    assert json.loads((tmp_path / "output/SOLVER_DISPATCH.json").read_bytes())["learned_contribution_committed"]


def test_exact_authority_if_candidate_bails(tmp_path):
    bound, adopted, fields = setup(tmp_path)
    route = admitted(tmp_path, bound, 1, result=lambda rhs: dispatch.TrialSolution(
        rhs / bound.original.diagonal(), dispatch.DIRECT, 2, fallback_reason="FACTOR_USED"))
    _, _, record = run(tmp_path, bound, adopted, fields, {1: route})
    assert not record["learned_contribution_committed"]
    assert all(row["applied"] == dispatch.DIRECT for row in record["linear_calls"])
    assert all(row["fallback_reason"] == "FACTOR_USED" for row in record["attempted"])


def test_physical_rejection_rolls_back_both_halves(tmp_path):
    bound, adopted, fields = setup(tmp_path)
    _, _, record = run(tmp_path, bound, adopted, fields, {1: admitted(tmp_path, bound, 1)},
                       accept=lambda *_: False)
    assert record["physical_route"] == "FALLBACK_AFTER_PHYSICAL_REJECTION"
    assert not record["learned_contribution_committed"]
    assert bound.tally["accepted"] == 1
    assert sum(row["reverted_by_physical_guard"] for row in record["linear_calls"]) == 2
    assert sum(row["selected_substep_for_commit"] for row in record["linear_calls"]) == 2


def test_nonfinite_cost_and_tampered_qualification_fail_closed(tmp_path):
    bound, adopted, fields = setup(tmp_path)
    route = admitted(tmp_path, bound, 1)
    Path(route.qualification_path).write_text("{}")
    _, _, record = run(tmp_path, bound, adopted, fields, {1: route},
                       direct_cost=dispatch.Cost(0, float("nan"), 0.01, 4, True, True))
    assert record["decisions"][0]["direct_cost"]["solve_p95_s"] is None
    assert record["decisions"][0]["routes"][0]["reason"] == "QUALIFICATION_MISSING"
    assert not record["attempted"] and bound.tally["accepted"] == 1


def test_receipt_io_failure_does_not_commit_tally(tmp_path, monkeypatch):
    bound, adopted, fields = setup(tmp_path)

    def simulate_disk_failure(*unused):
        raise OSError("test simulated full disk")

    monkeypatch.setattr(dispatch, "put_receipt", simulate_disk_failure)
    with pytest.raises(OSError, match="full disk"):
        run(tmp_path, bound, adopted, fields, {})
    assert bound.tally["accepted"] == 0


def test_conservative_cost_and_operator_bindings(tmp_path):
    bound, adopted, fields = setup(tmp_path)
    expensive = admitted(tmp_path, bound, 1, cost=dispatch.Cost(4, 0.1, 0.08, 4, False, True))
    _, _, record = run(tmp_path, bound, adopted, fields, {1: expensive, 2: expensive})
    choices = record["decisions"]
    assert choices[0]["routes"][0]["reason"] == "AUTHORITATIVE_DIRECT_CHEAPER"
    assert choices[1]["routes"][0]["reason"] == "WRONG_OPERATOR_OR_INTERVAL"
    assert all(choice["selected"] == dispatch.DIRECT for choice in choices)


def test_complete_factor_override_does_not_open_exact_factor(tmp_path):
    bound, adopted, fields = setup(tmp_path)
    exact_opens = []
    alternate_opens = []
    base_factor = bound.factor

    def counted_authority(dt):
        exact_opens.append(dt)
        return base_factor(dt)

    bound.factor = counted_authority
    routes = {dt: [admitted(tmp_path, bound, dt, kind="DETERMINISTIC")] for dt in (1, 2)}
    cap = classify(bound.original)
    digests = {dt: matrix_digest(bound.original) for dt in routes}

    def alternate(dt):
        alternate_opens.append(dt)
        return base_factor(dt)

    _, _, receipt = dispatch.advance_dispatched(
        adopted, bound, fields, 0, 2, tmp_path / "output",
        routes_by_dt=routes, capabilities={1: cap, 2: cap}, direct_costs={1: DIRECT_COST, 2: DIRECT_COST},
        accept=lambda *_: True, pinned_matrix_sha256=digests,
        factor_overrides={(dt, "scoped"): (lambda dt=dt: alternate(dt)) for dt in routes},
    )
    assert exact_opens == [] and alternate_opens == [2, 1]
    assert not receipt["native_factor_used"] and bound.tally["accepted"] == 1


def test_rejected_complete_override_reopens_full_original_factor(tmp_path):
    bound, adopted, fields = setup(tmp_path)
    exact_opens = []
    base_factor = bound.factor

    def counted_authority(dt):
        exact_opens.append(dt)
        return base_factor(dt)

    bound.factor = counted_authority
    kind = "DETERMINISTIC"
    routes = {dt: [admitted(tmp_path, bound, dt, kind=kind, result=lambda rhs: dispatch.TrialSolution(
        np.full_like(rhs, np.nan), kind, 2))] for dt in (1, 2)}
    cap = classify(bound.original)
    _, _, receipt = dispatch.advance_dispatched(
        adopted, bound, fields, 0, 2, tmp_path / "output",
        routes_by_dt=routes, capabilities={1: cap, 2: cap}, direct_costs={1: DIRECT_COST, 2: DIRECT_COST},
        accept=lambda *_: True, pinned_matrix_sha256={dt: matrix_digest(bound.original) for dt in routes},
        factor_overrides={(dt, "scoped"): (lambda dt=dt: base_factor(dt)) for dt in routes},
    )
    assert exact_opens == [2, 1]
    assert receipt["physical_route"] == "FALLBACK_AFTER_PHYSICAL_REJECTION"
    assert receipt["linear_calls"][0]["applied"] == "OVERRIDE_REJECTED_BEFORE_RETRY"
    assert not receipt["linear_calls"][0]["trial_accepted"]
    assert receipt["native_factor_used"] and bound.tally["accepted"] == 1


def test_complete_override_setup_failure_recovers_from_original(tmp_path):
    bound, adopted, fields = setup(tmp_path)
    exact_opens = []
    base_factor = bound.factor

    def counted_authority(dt):
        exact_opens.append(dt)
        return base_factor(dt)

    def unavailable():
        raise FileNotFoundError("predecessor cache disappeared before opening")

    bound.factor = counted_authority
    routes = {dt: [admitted(tmp_path, bound, dt, kind="DETERMINISTIC")] for dt in (1, 2)}
    cap = classify(bound.original)
    _, _, receipt = dispatch.advance_dispatched(
        adopted, bound, fields, 0, 2, tmp_path / "output",
        routes_by_dt=routes, capabilities={1: cap, 2: cap}, direct_costs={1: DIRECT_COST, 2: DIRECT_COST},
        accept=lambda *_: True, pinned_matrix_sha256={dt: matrix_digest(bound.original) for dt in routes},
        factor_overrides={(dt, "scoped"): unavailable for dt in routes},
    )
    assert exact_opens == [2, 1]
    assert receipt["physical_route"] == "FALLBACK_AFTER_PHYSICAL_REJECTION"
    assert receipt["native_factor_used"] and bound.tally["accepted"] == 1
    assert "cache disappeared" in (tmp_path / "output/REJECTED_TRIAL.json").read_text()


def test_dispatch_counts_both_physical_attempts_and_authority_cost(tmp_path, monkeypatch):
    from itertools import count
    import native_hook

    ticks = count()
    monkeypatch.setattr(native_hook, "time", SimpleNamespace(monotonic=lambda: next(ticks) / 100))
    bound, adopted, fields = setup(tmp_path)

    _, _, record = run(
        tmp_path, bound, adopted, fields, {1: admitted(tmp_path, bound, 1)},
        accept=lambda *_: False,
    )

    timing = record["native_step_timing"]
    trial = timing["attempts"]["trial"]
    fallback = timing["attempts"]["authoritative_retry"]
    assert trial["extra_candidate_admission_s"] > 0
    assert fallback["extra_candidate_admission_s"] == 0
    assert timing["end_to_end_s"] >= sum(trial.values()) + sum(fallback.values())
    assert len(record["linear_calls"]) == 6
    assert all(call["timing_s"]["authority_s"] > 0 for call in record["linear_calls"][3:])
    assert all(call["timing_s"]["candidate_s"] > 0 for call in record["linear_calls"][1:3])
    assert all(call["timing_s"]["residual_check_s"] > 0 for call in record["linear_calls"][1:3])
    assert record["dispatch_timing"]["elapsed_before_receipt_s"] >= record["dispatch_timing"]["route_choice_s"]


def test_p06_profile_binds_scalar_operator_and_device(tmp_path, monkeypatch):
    with patch.object(sys, "path", [str(_scripts / "amhf_p05"), str(_scripts / "amhf_p04"), *sys.path]):
        import learned_dispatch_provider as provider

    fake = SimpleNamespace(
        is_available=lambda: True, get_device_name=lambda: "test CUDA card",
        get_device_capability=lambda: (12, 0),
    )
    monkeypatch.setattr(provider.torch, "cuda", fake)
    adopted = SimpleNamespace(
        pin=lambda path, sha: dict(path=str(path), sha256=sha),
        read=lambda pin: json.loads(Path(pin["path"]).read_bytes()),
    )
    scope = dict(
        status="SCOPED_PASS", scope="P06_GUARDED_NATIVE_PCG_PROFILE", matrix_digest="1" * 64,
        dt_s=2, rhs_width=1, original_operator_guard=True, action_layout="row", coarse_layout="column",
        runtime={"torch": str(provider.torch.__version__), "cuda": provider.torch.version.cuda,
                 "device": "test CUDA card", "capability": [12, 0]},
    )
    path = tmp_path / "PCG_PROFILE.json"
    dispatch.put_receipt(path, scope)
    lookup = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    profile = provider.bind_pcg_profile(adopted, lookup, "1" * 64, 2)
    assert profile.action_layout == "row" and profile.coarse_layout == "column"
    with pytest.raises(ValueError, match="exact scalar native solve"):
        provider.bind_pcg_profile(adopted, lookup, "2" * 64, 2)
    fake.get_device_capability = lambda: (8, 0)
    with pytest.raises(ValueError, match="different CUDA runtime"):
        provider.bind_pcg_profile(adopted, lookup, "1" * 64, 2)


def test_p06_cached_inverse_matches_fixed_spd_coarse_action():
    torch = pytest.importorskip("torch")
    with patch.object(sys, "path", [str(_scripts / "amhf_p05"), *sys.path]):
        from learned_coarse import additive_inverse, checked_gram

    full = sparse.csr_matrix([[8.0, -2.0, 0.0], [-2.0, 3.0, -0.5], [0.0, -0.5, 1.0]])
    basis = sparse.csr_matrix([[1.0, 0.0], [1.0, 0.5], [0.0, 1.0]])
    factor = checked_gram(full, basis)
    block = torch.arange(12.0, dtype=torch.float64).reshape(3, 4)
    reference = additive_inverse(full, basis, factor, device="cpu")(block)
    for layout in ("row", "column", "matvec_columns"):
        measured = additive_inverse(full, basis, factor, device="cpu", cached_inverse_layout=layout)(block)
        torch.testing.assert_close(measured, reference, rtol=2e-14, atol=1e-14)
