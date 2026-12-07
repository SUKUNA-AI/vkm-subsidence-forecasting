"""CPU qualification for the P12 HP optimizer candidates."""

import copy
import json

import pytest

torch = pytest.importorskip("torch")

from scripts.amhf_p12.optimizer import OPTIMIZER_ROUTES, build_optimizer
from scripts.amhf_p12.optimizer_soap import MatrixSOAP


class SmallPSE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fields = torch.nn.Linear(3, 5)
        self.residual_encoder = torch.nn.Linear(5, 6)
        self.network = torch.nn.Sequential(torch.nn.LayerNorm(6), torch.nn.Linear(6, 8))
        self.overlap_encoder = torch.nn.Linear(8, 4)
        self.decode = torch.nn.Linear(4, 1)

    def forward(self, value):
        value = self.fields(value).tanh()
        value = self.residual_encoder(value).tanh()
        return self.decode(self.overlap_encoder(self.network(value)).tanh())


def test_group_assignment_and_sensitive_decoder_keep_adamw():
    model = SmallPSE()
    for route in OPTIMIZER_ROUTES:
        if route == "muon-adamw" and not hasattr(torch.optim, "Muon"):
            continue
        optimizer, receipt = build_optimizer(model, route)
        assert json.loads(json.dumps(receipt)) == receipt
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        assert len(parameters) == len({id(p) for p in parameters}) == len(list(model.parameters()))
        if route == "adamw-reference":
            assert len(optimizer.param_groups) == 1 and optimizer.param_groups[0]["weight_decay"] == 1e-4
            continue
        bindings = {name: group for group in receipt["groups"] for name in group["parameters"]}
        assert {group["role"] for group in bindings.values()} == {
            "physical_context", "signed_residual", "graph_processor", "coarse_global",
            "mechanical_decoder", "normalization_scaling"}
        for name in ("decode.weight", "decode.bias", "network.0.weight", "network.0.bias"):
            assert bindings[name]["backend"] == "adamw" and bindings[name]["weight_decay"] == 0.
        expected = {"adamw-tuned": "adamw", "muon-adamw": "muon", "soap-adamw": "soap"}[route]
        assert {bindings[k]["backend"] for k in ("fields.weight", "residual_encoder.weight", "network.1.weight",
                                                 "overlap_encoder.weight")} == {expected}
    _, bounded = build_optimizer(model, "soap-adamw", soap_max_dim=6)
    outer = {name: group["backend"] for group in bounded["groups"] for name in group["parameters"]}
    assert outer["network.1.weight"] == "adamw" and outer["fields.weight"] == "soap"


@pytest.mark.parametrize("route", OPTIMIZER_ROUTES)
def test_scheduler_states_exactly_resume_including_refresh(route):
    if route == "muon-adamw" and not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is unavailable")
    torch.manual_seed(710)
    first = SmallPSE()
    data = torch.randn(4, 3)
    truth = torch.tensor([[.3], [.2], [1.], [2.]])

    def start(model):
        optimizer, _ = build_optimizer(model, route, soap_refresh=2)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: 1. - i / 20.)
        return optimizer, scheduler

    def update(model, optimizer, scheduler):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(data) - truth).square().mean()
        loss.backward()
        optimizer.step()
        scheduler.step()
        return loss.item()

    opt, schedule = start(first)
    for _ in range(4):
        assert update(first, opt, schedule) > 0.
    clone = SmallPSE()
    clone.load_state_dict(first.state_dict())
    equivalent, continuation = start(clone)
    equivalent.load_state_dict(copy.deepcopy(opt.state_dict()))
    continuation.load_state_dict(schedule.state_dict())
    for _ in range(3):
        assert update(first, opt, schedule) == update(clone, equivalent, continuation)
    assert schedule.get_last_lr() == continuation.get_last_lr()
    for original, restored in zip(first.parameters(), clone.parameters(), strict=True):
        assert torch.equal(original, restored)


def test_soap_two_sided_covariance_and_exact_second_update():
    parameter = torch.nn.Parameter(torch.ones((2, 3)))
    optimizer = MatrixSOAP([dict(params=[parameter], lr=.02, weight_decay=.1, betas=(.9, .8))], refresh=1)
    g1 = torch.tensor([[1., 0., 0.], [0., 2., 0.]])
    g2 = torch.tensor([[0., 2., 3.], [3., 0., 0.]])
    parameter.grad = g1
    with torch.autocast("cpu", dtype=torch.bfloat16):
        optimizer.step()
    state = optimizer.state[parameter]
    assert all(value.dtype == torch.float32 for value in state.values() if isinstance(value, torch.Tensor))
    assert torch.equal(parameter, torch.ones_like(parameter))
    left, right = state["q_left"], state["q_right"]
    direction = left @ ((left.T @ g2 @ right).sign()) @ right.T
    parameter.grad = g2
    optimizer.step()
    torch.testing.assert_close(parameter, 1. - .02 * .1 - .02 * direction)
    torch.testing.assert_close(state["left"], .02 * (.98 * (g1 @ g1.T) + g2 @ g2.T))
    torch.testing.assert_close(state["right"], .02 * (.98 * (g1.T @ g1) + g2.T @ g2))
    torch.testing.assert_close(state["q_left"].T @ state["q_left"], torch.eye(2))
    torch.testing.assert_close(state["q_right"].T @ state["q_right"], torch.eye(3))
    assert state["variance"].dtype == torch.float32 and state["step"] == 1


def test_muon_backend_update_uses_official_shape_scaling():
    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is unavailable")
    model = SmallPSE()
    optimizer, receipt = build_optimizer(model, "muon-adamw")
    parameter = model.fields.weight
    twin = torch.nn.Parameter(parameter.detach().clone())
    group = next(group for group in optimizer.parts["muon"].param_groups if any(p is parameter for p in group["params"]))
    direct = torch.optim.Muon([twin], lr=group["lr"], weight_decay=group["weight_decay"],
                              adjust_lr_fn="match_rms_adamw")
    grad = torch.arange(1., 16.).reshape(parameter.shape) / 15.
    parameter.grad = grad.clone()
    twin.grad = grad.clone()
    optimizer.step()
    direct.step()
    assert torch.equal(parameter, twin) and torch.isfinite(parameter).all()
    assert receipt["muon"]["orthogonalization_dtype"] == "bfloat16"
