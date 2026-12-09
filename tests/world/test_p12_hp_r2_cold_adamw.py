"""Pinned R2 optimizer and mutation-free first-step diagnostics on CPU."""

import json
import math

import pytest

torch = pytest.importorskip("torch")

from scripts.amhf_p12.hp_gradient_preflight import (
    adamw_first_step_delta, calibrate_r2_q90, measure_accumulated_gradient_norm, predict_first_adamw_step,
)
from scripts.amhf_p12.optimizer import (
    ADAMW_PROFILES, R2_ADAMW_BETAS, R2_ADAMW_DECAY, R2_ADAMW_REVISION,
    build_cold_adamw, build_optimizer,
)
from scripts.amhf_p12.sparse_train import clip_fp64_gradients
from test_p12_hp_optimizer import SmallPSE


def _by_name(manifest):
    return {name: row for row in manifest["groups"] for name in row["parameters"]}


def test_cold_contract_preserves_tuned_roles_and_actual_multipliers():
    model = SmallPSE()
    model.fields.register_parameter("extra_tensor", torch.nn.Parameter(torch.zeros(2, 3, 4)))
    model.kernels = torch.nn.Linear(2, 2)
    model.kernels.weight.requires_grad_(False)
    model.network.add_module("custom_norm", torch.nn.Linear(2, 2, bias=False))

    _, old = build_optimizer(model, "adamw-tuned", lr=.001)
    optimizer, new = build_cold_adamw(model, lr=.001)
    existing, cold = _by_name(old), _by_name(new)
    assert old["revision"] == "p12-hp-v1" and new["revision"] == R2_ADAMW_REVISION
    assert _by_name(old)["decode.weight"]["weight_decay"] == 0.
    assert isinstance(optimizer, torch.optim.AdamW) and not optimizer.state
    assert existing.keys() == cold.keys()
    assert "kernels.weight" not in cold
    assert json.loads(json.dumps(new, allow_nan=False)) == new
    for name, row in cold.items():
        role = existing[name]["role"]
        assert row["role"] == role and row["backend"] == "adamw"
        assert row["lr_multiplier"] == ADAMW_PROFILES[role][0]
        assert row["lr"] == .001 * row["lr_multiplier"]
        assert row["betas"] == list(R2_ADAMW_BETAS)
        assert row["eps"] == 1e-8
        parameter = model.get_parameter(name)
        decay = parameter.ndim == 2 and role != "normalization_scaling"
        assert row["weight_decay"] == (R2_ADAMW_DECAY if decay else 0.)
    assert cold["decode.weight"]["weight_decay"] == R2_ADAMW_DECAY
    assert cold["network.custom_norm.weight"]["weight_decay"] == 0.


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("clip_norm", [None, .7, 1e-39])
def test_predicted_first_step_matches_torch_adamw_without_mutating(dtype, clip_norm):
    torch.manual_seed(77)
    model = SmallPSE().to(dtype=dtype)
    optimizer, _ = build_cold_adamw(model, lr=.017)
    with torch.no_grad():
        for i, parameter in enumerate(model.parameters()):
            if i == 0:
                parameter.grad = None
            elif i == 3:
                parameter.grad = torch.zeros_like(parameter)
            else:
                parameter.grad = torch.linspace(-1.e-6, 4., steps=parameter.numel(), dtype=dtype).reshape(parameter.shape)
    original_parameters = {p: p.detach().clone() for p in model.parameters()}
    original_gradients = {p: None if p.grad is None else p.grad.detach().clone() for p in model.parameters()}
    original_state = optimizer.state_dict()
    report = predict_first_adamw_step(optimizer, clip_norm=clip_norm)
    assert report["optimizer_updates"] == 0 and not optimizer.state
    assert report["gradient_norm_fp64"] == measure_accumulated_gradient_norm(optimizer)
    assert original_state == optimizer.state_dict()
    for parameter in model.parameters():
        torch.testing.assert_close(parameter, original_parameters[parameter], rtol=0., atol=0.)
        gradient = original_gradients[parameter]
        if gradient is None:
            assert parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, gradient, rtol=0., atol=0.)
    if clip_norm is not None:
        measured = clip_fp64_gradients(model, max_norm=clip_norm)
        assert measured == report["gradient_norm_fp64"]
    expected = {}
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            expected[parameter] = adamw_first_step_delta(parameter, parameter.grad, lr=group["lr"],
                                                          weight_decay=group["weight_decay"], eps=group["eps"])
    optimizer.step()  # Synthetic CPU fixture only.
    for parameter, predicted in expected.items():
        actual = parameter.detach().double() - original_parameters[parameter].double()
        torch.testing.assert_close(actual, predicted, rtol=0., atol=4. * torch.finfo(dtype).eps)
    update_l2 = math.hypot(*(torch.linalg.vector_norm(row).item() for row in expected.values()))
    weight_l2 = math.hypot(*(torch.linalg.vector_norm(p.double()).item() for p in original_parameters.values()))
    assert report["ratio"]["update_to_weight"] == pytest.approx(update_l2 / weight_l2, abs=1e-15)
    with pytest.raises(ValueError, match="empty moments"):
        predict_first_adamw_step(optimizer)


@pytest.mark.parametrize("with_gradient", [False, True])
def test_zero_weight_denominator_is_explicit_and_json_safe(with_gradient):
    p = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float64))
    if with_gradient:
        p.grad = torch.ones_like(p)
    optimizer = torch.optim.AdamW([p], lr=.1)
    report = predict_first_adamw_step(optimizer)
    ratio = report["ratio"]
    assert ratio["weight_l2"] == 0. and ratio["update_to_weight"] is None
    status = "ZERO_WEIGHT_NONZERO_UPDATE" if with_gradient else "ZERO_WEIGHT_ZERO_UPDATE"
    assert ratio["ratio_status"] == status
    json.dumps(report, allow_nan=False)


def test_q90_resolves_exact_rank_interpolation_of_64_accumulated_groups():
    result = calibrate_r2_q90(iter(range(64, 0, -1)))
    assert result["sample_count"] == 64 and result["optimizer_updates"] == 0
    assert result["rank_values"] == [57., 58.]
    assert result["rank_zero_based"] == [56, 57]
    assert result["q90"] == 57.7
    assert calibrate_r2_q90([1.] * 64)["q90"] == 1.
    for invalid in ([1.] * 63, [1.] * 65, [1.] * 63 + [float("inf")],
                    [1.] * 63 + [float("nan")], [1.] * 63 + [False],
                    [1.] * 63 + [0.], [1.] * 63 + [-1.]):
        with pytest.raises(ValueError, match="64 finite positive"):
            calibrate_r2_q90(invalid)
