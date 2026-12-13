"""Cross-component tests of re-anchoring, cold gradients and persistent binding."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import sparse

from scripts.amhf_p12 import hp_r3_action as action
from scripts.amhf_p12.hp_r31_anchor import EnergyCheck, classical_seed
from scripts.amhf_p12.hp_r3_fit import _check_components
from scripts.amhf_p12.hp_r3_steps import prepare_stage, monitor_rows
from scripts.amhf_p12.hp_r3_update import _component_stats
from scripts.amhf_p12.sparse_train import CSRAction
from vkm_world.representations.world0 import r3_mechanics as mechanics


def fp(data):
    return torch.tensor(data, dtype=torch.float64)


def toy():
    a = sparse.diags([1., 2., 4.], format="csr")
    op = CSRAction(a, "cpu", symmetric=True)
    rhs = fp([[2, 4, 8]])
    x = fp([[3, -1, 2]])
    classical = action.Anchor(fp([[2, 0, 0]]), fp([[0, 1, 0]]), fp([[0, 0, 0]]))
    balance = SimpleNamespace(operator=op, anchor=lambda r: classical, complement=lambda v: v)
    carrier = SimpleNamespace(_r3_balance=balance, pack_device=lambda frames, rc: rc.clone())

    def prepare(model, indices, **kw):
        assert kw['defer_r31_pack'] and kw['retain_staged_frames']
        return carrier, None, x+2, rhs+op(x), x, rhs, SimpleNamespace(
            operator=op, lift_action=None), ("frame",)

    def verify(matrix, t, d, r, images):
        assert torch.equal(t, fp([[2, 2, 2]]))
        assert torch.equal(d, fp([[2, 2, 0]]))
        assert torch.equal(images, torch.cat([op(t), op(d), op(t-d)]))
        return fp([[0, 0]])

    batch = SimpleNamespace(prepare=prepare, r31_enabled=True, r3_enabled=True, family=SimpleNamespace(matrix=a),
                            r3_verifier=verify)
    return batch, balance


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = torch.nn.Parameter(fp([[0., 0., 0.]]))

    def r3_addition(self, carrier, packed, **kw):
        assert torch.equal(packed, fp([[0., 0., 8.]]))
        return self.delta


def test_exact_teacher_is_rebased_before_single_pack_and_cold_gradient():
    batch, balance = toy()
    model = Model()
    stage = prepare_stage(batch, model, [1])
    assert torch.equal(stage.seed.remaining, stage.residual - stage.physics.operator(stage.seed.displacement))
    assert not torch.count_nonzero(stage.closure())
    _, (loss, raw, trial, scales) = stage.evaluate(model)
    assert torch.equal(raw, trial) and torch.equal(raw, stage.seed.displacement)
    assert scales[0, 0] == 0.
    loss.sum().backward()
    assert model.delta.grad[0, 2] < 0 and torch.isfinite(model.delta.grad).all()
    # No extra classical displacement at nonzero model output either.
    with torch.no_grad():
        model.delta[0, 2] = .25
    _, (_, raw, trial, scales) = stage.evaluate(model)
    assert torch.equal(raw, fp([[2, 2, .25]]))
    assert torch.equal(trial, fp([[2, 2, 2]]))
    assert scales[0, 0] == 8.
    bound = SimpleNamespace(batches=[(batch, [{"recipe_index": 1}])])
    row, = monitor_rows(bound, model)
    assert row["alpha"] == 8 and row["physical_ok"] and row["learned_used"]
    assert row["remaining_sha256"] != row["r_sha256"] and row["q_guarded"] == 0.
    assert "lambda_global" not in row and model.training


def test_energy_cache_is_bound_and_rejects_growth():
    batch, balance = toy()
    r = fp([[1., 0., 0.]])
    z = torch.zeros_like(r)
    bad = action.Anchor(3*r, z, z)
    seed = classical_seed(balance, r, z, bad)
    assert not seed.energy_ok.item() and torch.equal(seed.remaining, r)
    assert not torch.count_nonzero(seed.displacement)
    check = balance._r31_energy
    assert check.absolute.col_indices().data_ptr() == balance.operator.matrix.col_indices().data_ptr()
    balance.operator = CSRAction(batch.family.matrix, "cpu")
    with pytest.raises(ValueError, match="different operator"):
        classical_seed(balance, r, z, bad)


def test_device_energy_matches_cpu_including_resolved_zero_and_exact_boundary():
    a = sparse.csr_matrix([[2., -1.], [-1., 2.]])
    op = CSRAction(a, "cpu")
    h = fp([[1, 0], [1, 1], [1, 0], [-1, 0], [0, 0]])
    r = fp([[1, 1], [1, 1], [2, 1], [1, 1], [1, 1]])
    passes = EnergyCheck(op.matrix).accepted(r, h, op(h))
    ref = [mechanics.energy_certificate(a, x, y, np.zeros(2)).against_zero
           for x, y in zip(r.numpy(), h.numpy(), strict=True)]
    assert passes.tolist() == ref == [False, True, True, False, True]


def test_factors_do_not_cross_immutable_operator_bindings(monkeypatch):
    cap = object()
    m = SimpleNamespace(decoder=SimpleNamespace(operator_sha256="one"))
    b = SimpleNamespace(family=SimpleNamespace(capability=cap), r31_enabled=True)
    monkeypatch.setattr(action, "partition_unity_basis", lambda _: "basis")
    monkeypatch.setattr(mechanics, "build_r3_global", lambda *args: SimpleNamespace(
        operator_sha256="one", capability=cap))
    original = action._host_action(b, m)
    assert action._host_action(b, m) is original
    assert b.r31_factor_builds == b.r31_factor_hits == 1
    b.family.capability = object()
    with pytest.raises(ValueError, match="cannot reuse"):
        action._host_action(b, m)


def test_gradient_diagnostics_and_inactive_convention():
    a, b = fp([3,4]), fp([-3,-4])
    result = _component_stats([[a], [b]])
    assert result == dict(raw_log_norm=5., trial_norm=5., cosine=-1.)
    with pytest.raises(FloatingPointError):
        _check_components(dict(components=result, alpha_positive=1), cold=True)
    inactive = _component_stats([[a], [b*0.]])
    assert inactive["cosine"] is None
    _check_components(dict(components=inactive, alpha_positive=0), cold=True)


def test_r32_single_packing_live_cold_signal_and_separate_historical_raw():
    batch, _ = toy()
    batch.r32_enabled = True
    model = Model()
    stage = prepare_stage(batch, model, [1])
    _, (loss, raw, guard, scales) = stage.evaluate(model)
    assert torch.equal(raw, guard) and torch.equal(raw, stage.seed.displacement)
    assert scales[0, 0] == 0.
    loss.sum().backward()
    assert model.delta.grad[0, 2] < 0 and torch.isfinite(model.delta.grad).all()
    with torch.no_grad():
        model.delta[0, 2] = .25
    row, = monitor_rows(SimpleNamespace(batches=[(batch, [{"recipe_index": 1}])]), model)
    assert row["physical_ok"] and row["learned_used"] and row["ray_policy"] == "free"
    assert row["alpha"] == 8. and row["q_guarded"] == row["q_standalone"] == 0.
    assert row["q_raw"] == pytest.approx(7. / np.sqrt(84.), rel=1e-14, abs=0.)
