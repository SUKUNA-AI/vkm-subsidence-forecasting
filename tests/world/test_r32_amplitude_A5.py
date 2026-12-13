"""CPU-only synthetic R3.2 group, witness and receipt interlocks. No optimizer steps."""
from contextlib import nullcontext
from math import sqrt
from types import SimpleNamespace as NS

import pytest
import torch

from scripts.amhf_p12 import hp_r3_update as update, hp_r32_gates as gates, hp_r32_objective as objective
from scripts.amhf_p12.hp_r3_fit import _check
from scripts.amhf_p12.hp_r3_steps import PreparedStage, prepare_stage
from scripts.amhf_p12.hp_r3_training import _directional
from vkm_world.representations.world0 import r3_mechanics, r32_ray
from test_hp_r31_steps import Model, toy


PAIR = (0.8148148742128007, .25)


def test_stage_carries_validated_pair_without_changing_classical_seed():
    batch, _ = toy()
    batch.r32_enabled = True
    before = prepare_stage(batch, Model(), [0])
    assert before.amplitude is None
    batch.r32_amplitude = PAIR
    after = prepare_stage(batch, Model(), [0])
    assert after.amplitude == PAIR
    assert torch.equal(before.seed.remaining, after.seed.remaining)
    assert torch.equal(before.packed, after.packed)
    batch.r32_enabled = False
    with pytest.raises(PermissionError):
        prepare_stage(batch, Model(), [0])


@pytest.mark.parametrize("bad", [(), (1.,), [1., 1.], (1, 1.), (1., True), (float("nan"), 1.),
                                 (1., float("inf")), (0., 1.), (1., -1.)])
def test_invalid_amplitude_is_not_legacy(bad):
    with pytest.raises(ValueError):
        gates.validate_amplitude(bad)


@pytest.fixture
def calibration(monkeypatch):
    # Two independent coordinates and a third term coupling them. Closed-form
    # gradients are (2,0), (0,4), (6,6), independent of the group size.
    model = torch.nn.Module()
    model.p = torch.nn.Parameter(torch.tensor([1., 2.], dtype=torch.double))
    model.r3_addition = lambda *a, **kw: model.p.expand(2, -1)
    opt = NS(state={}, zero_grad=model.zero_grad, step=lambda: pytest.fail("optimizer step"))
    batch = NS(r32_enabled=True, r32_amplitude=PAIR, family=NS(capability=None))
    identity = dict(schema=gates.SCHEMA, amplitude=dict(s0=PAIR[0], lambda_amp=PAIR[1]))
    session = NS(identity=identity, batches=[batch], model=model, optimizer=opt, device="cpu",
                 bound=NS(order=[[(0, [0, 1])] * 4] * 64))
    state = NS(host=0, derivative=0, fault=None)

    def inputs(batches, order, device):
        return nullcontext((i, j, batches[g], g, ix, None)
                           for i, micros in order for j, (g, ix) in enumerate(micros))

    def stage(b, *args):
        r = torch.ones(2, 2, dtype=torch.double)
        zero = r * 0.
        seed = NS(displacement=zero, remaining=r)
        return PreparedStage(NS(blocks=None), None, r, r, zero, r,
                             NS(operator=lambda x: x, lift_action=None), NS(complement=lambda x: x),
                             None, None, seed=seed, r32=True, amplitude=b.r32_amplitude)

    def bundle(stage, fine, *, decisions, amplitude=None):
        assert amplitude == stage.amplitude
        decisions.extend([NS(reason="IMPROVED", policy="free", alpha=.5)] * 2)
        x, y = fine.unbind(1)
        terms = x.square(), y.square()
        total = .5 * (terms[0] + terms[1])
        if amplitude is not None and state.fault != "missing":
            terms += ((x+y).square(),)
            total = total + amplitude[1] * terms[2]
            if state.fault == "rows":
                total = total + fine.new_tensor([.5, -.5])
        return (total, fine, .5*fine, fine.new_tensor([[.5, 1.]] * 2)), terms

    def derivative(stage, fine, *, decisions, amplitude):
        assert decisions is stage.decisions and len(decisions) == 2 and amplitude == stage.amplitude
        state.derivative += 1
        terms = fine.new_tensor([[2., 0.]] * 2), fine.new_tensor([[0., 4.]] * 2)
        if amplitude is None:
            return terms
        return *terms, torch.full_like(fine, 5. if state.fault == "derivative" else 6.)

    def host(load, start, addition, *, residual):
        state.host += 1
        return NS(anchor=start, remaining=residual, raw=addition, h_delta=addition, guard=addition*.5)

    monkeypatch.setattr(update, "ordered_inputs", inputs)
    monkeypatch.setattr(update, "prepare_stage", stage)
    monkeypatch.setattr(update, "screen_stage", lambda s: None)
    monkeypatch.setattr(update, "partition_unity_basis", lambda _: None)
    monkeypatch.setattr(objective, "r32_bundle", bundle)
    monkeypatch.setattr(objective, "r32_derivative", derivative)
    monkeypatch.setattr(r3_mechanics, "R3Mechanics", lambda *args: NS(decompose31=host))
    monkeypatch.setattr(r32_ray, "select_ray", lambda *a: NS(reason="IMPROVED", alpha=.5, guard=.5*a[-1]))
    return session, state


def test_three_independent_group_vjps_only_four_host_witnesses(calibration):
    session, state = calibration
    witnesses = (0, 10, 23, 63)
    result = dict(update.groups(session, range(64), clip_norm=None, witnesses=witnesses, component_gradients=True))
    assert len(result) == 64 and state.host == 4*8 and state.derivative == 64*4
    for i, row in result.items():
        gates.check_update(row, float("inf"), amplitude=PAIR)
        assert (row["orientation"], row["certified"], row["amp"], row["loss"]) == (1., 4., 9., 4.75)
        assert row["alpha_positive"] == 8 and row["alpha_mean"] == .5
        assert row["components"] == pytest.approx(dict(
            orientation_norm=2., certified_norm=4., amp_norm=sqrt(72.), cosine=0.,
            cosine_orientation_amp=1/sqrt(2.), cosine_certified_amp=1/sqrt(2.)))
        assert row["grad_norm"] == pytest.approx(sqrt(2.5**2 + 3.5**2))
        assert ("mechanical_error" in row) == (i in witnesses)
        if i in witnesses:
            _check(row)
    assert session.model.p.grad.tolist() == [2.5, 3.5]
    assert session.model.p.tolist() == [1., 2.] and not session.optimizer.state


def test_witness_without_flag_and_legacy_metrics(calibration):
    session, _ = calibration
    active = dict(update.groups(session, [0, 1], clip_norm=None, witnesses=(0,)))
    assert "components" in active[0] and "components" not in active[1]
    del session.identity["amplitude"]
    session.batches[0].r32_amplitude = None
    _, legacy = next(update.groups(session, [0], clip_norm=None, witnesses=(0,)))
    gates.check_update(legacy, float("inf"), amplitude=None)
    assert legacy["components"] == dict(orientation_norm=2., certified_norm=4., cosine=0.)
    assert legacy["loss"] == 2.5 and not {"amp", "lambda_amp", "s0"}.intersection(legacy)
    for key in ("raw_q2", "guard_q2", "alpha_positive", "alpha_mean", "ray_microbatches"):
        assert legacy[key] == active[0][key]
    with pytest.raises(ValueError):
        gates.check_update(legacy, float("inf"), amplitude=PAIR)
    with pytest.raises(ValueError):
        gates.check_update(active[0], float("inf"), amplitude=None)


@pytest.mark.parametrize("fault", ["absent", "null", "lambda", "other", "schema"])
def test_inconsistent_binding_rejected_before_forward(calibration, fault):
    session, _ = calibration
    if fault == "absent":
        del session.identity["amplitude"]
    elif fault == "null":
        session.identity["amplitude"] = None
    elif fault == "lambda":
        session.identity["amplitude"]["lambda_amp"] = .125
    elif fault == "other":
        session.batches.append(NS(r32_enabled=True))
    else:
        session.identity["schema"] = "legacy"
    with pytest.raises(PermissionError):
        next(update.groups(session, [0], clip_norm=None))
    assert session.model.p.grad is None


def test_missing_identity_and_tuple_cannot_downgrade_amplitude_objective(calibration):
    session, _ = calibration
    spec = dict(schema=gates.SCHEMA, objective=gates.AMPLITUDE_OBJECTIVE)
    session.identity = spec.copy()
    session.batches[0].r32_amplitude = None
    with pytest.raises(PermissionError):
        _directional(session, spec)
    with pytest.raises(PermissionError):
        next(update.groups(session, [0], clip_norm=None))


def test_coordinated_config_change_does_not_mix_groups(calibration):
    session, _ = calibration
    rows = update.groups(session, [0, 1], clip_norm=None)
    next(rows)
    session.identity["amplitude"]["lambda_amp"] = .125
    session.batches[0].r32_amplitude = (PAIR[0], .125)
    with pytest.raises(PermissionError, match="between groups"):
        next(rows)


@pytest.mark.parametrize("fault", ["missing", "rows", "derivative"])
def test_unweighted_component_and_row_consistency(calibration, fault):
    session, state = calibration
    state.fault = fault
    if fault == "derivative":
        _, row = next(update.groups(session, [0], clip_norm=None, witnesses=(0,)))
        assert row["modal_error"] > 0 and row["vjp_error"] > 0
        with pytest.raises(FloatingPointError):
            _check(row)
    else:
        with pytest.raises(RuntimeError if fault == "missing" else ArithmeticError):
            next(update.groups(session, [0], clip_norm=None))


def test_incomplete_or_forged_receipt(calibration):
    session, _ = calibration
    _, row = next(update.groups(session, [0], clip_norm=None))
    for key in ("amp", "s0", "lambda_amp"):
        with pytest.raises((ValueError, FloatingPointError)):
            gates.check_update({k: v for k, v in row.items() if k != key}, float("inf"))
    for change in (dict(amp=False), dict(s0=1.), dict(loss=2.5), dict(lambda_amp=.5, loss=7.)):
        with pytest.raises((ValueError, FloatingPointError)):
            gates.check_update(row | change, float("inf"), amplitude=PAIR)


def test_zero_component_has_no_angle_and_support_is_not_reordered():
    a = torch.tensor([3., 4.])
    stats = update._component_stats([[a], [-a], [0.*a]])
    assert stats["cosine"] == -1. and stats["amp_norm"] == 0.
    assert stats["cosine_orientation_amp"] is stats["cosine_certified_amp"] is None
    with pytest.raises(ValueError):
        update._component_stats([[a, None], [None, a], [a, None]])
