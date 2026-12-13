"""Prevent accidental resumption, weight writes and changes to the pilot gates."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.amhf_p12.hp_r32_calibration import estimate_step, snapshot
from scripts.amhf_p12.hp_r32_verify import (
    OBJECTIVE, R31_HEAD, R31_WEIGHTS, SCOPE, _compatibility, check_scope, restore512,
)
from scripts.amhf_p12.hp_r3_campaign import R32_SCHEMA
from scripts.amhf_p12.hp_r3_training import train
from scripts.amhf_p12.hp_r3_update import groups


def specification():
    return dict(schema=R32_SCHEMA, graph="fused", authorization=SCOPE, objective=OBJECTIVE,
                pilot_updates=0, main_seconds=0)


@pytest.mark.parametrize("change", [{"authorization": "owner_R31_one_test_pilot_only"},
                                    {"graph": "cached"}, {"objective": "raw"}, {"pilot_updates": 1},
                                    {"main_seconds": 1}, {"schema": "amhf.r31.solver/1"}])
def test_probe_cannot_be_a_launch(change):
    check_scope(specification())
    with pytest.raises(PermissionError):
        check_scope(specification() | change)


def test_no_training_even_with_clip_or_resume():
    session = SimpleNamespace(identity=specification())
    with pytest.raises(PermissionError):
        next(groups(session, [0], clip_norm=2., projection=object()))
    with pytest.raises(PermissionError):
        train(session, None, specification(), baseline=[], clip_norm=2., prefix="pilot")


def test_frozen_source_hash_precedes_deserialization(tmp_path):
    p = tmp_path / "fake.pt"
    p.write_bytes(b"not weights")
    with pytest.raises(ValueError, match="Wrong step"):
        restore512(None, p, R31_WEIGHTS, {"head": R31_HEAD})


def test_reject_changed_route_even_for_matching_signature():
    base = dict.fromkeys(("pins", "plan_sha256", "monitor_sha256", "signature", "model_hash",
                          "batch_size", "accumulation", "coarse", "local", "torch", "cuda", "device"), "same")
    route = dict(graph="fused", lower_level="fp64", binaries="native", sources={"hp_r3_action.py": "a"})
    old = dict(base, route=route, schema="amhf.r31.solver/1", head=R31_HEAD)
    new = dict(base, route=route, **specification())
    _compatibility(old, new)
    for k in ("pins", "monitor_sha256", "model_hash", "device"):
        with pytest.raises(ValueError):
            _compatibility(old, new | {k: "changed"})
    with pytest.raises(ValueError):
        _compatibility(old, new | {"route": route | {"sources": {"hp_r3_action.py": "b"}}})


def test_bias_corrected_step_is_read_only():
    p = torch.nn.Parameter(torch.tensor([2., -3.], dtype=torch.float64))
    p.grad = torch.tensor([3., 4.], dtype=torch.float64)
    group = dict(params=[p], r2_role="test", r2_lr_multiplier=.5)
    opt = torch.optim.AdamW([group], lr=.01, weight_decay=.1, eps=.5)
    frozen = p.detach().clone()
    snaps = snapshot(opt)
    item, = estimate_step(snaps, 5., 2.5, .02)
    expected = .01 * np.array([1.5 / 2. + .2, 2. / 2.5 - .3])
    assert item["step_norm"] == pytest.approx(np.linalg.norm(expected), rel=1e-14, abs=0.)
    assert item["clip_factor"] == .5
    assert torch.equal(frozen, p) and not opt.state
    assert p.grad.tolist() == [3., 4.]
    with pytest.raises(ValueError):
        estimate_step(snaps, 5., float("nan"), .02)


def test_certified_log_uses_real_increment_not_unrounded_sum():
    from scripts.amhf_p12.hp_r3_steps import loss_components
    # The first requested component disappears upon addition to the stored x.
    x = torch.tensor([[2.**54, 0.]], dtype=torch.float64)
    r = torch.tensor([[1., 1.]], dtype=torch.float64)
    stage = SimpleNamespace(physics=SimpleNamespace(operator=lambda rows: rows),
                            residual=r, start=x, r32=True)
    stats = loss_components(stage, (r[:, 0], r, r, None))
    assert stats[0, 1] == 0.  # historical raw action
    assert stats[0, 2] == pytest.approx(.5, rel=1e-14, abs=0.)
    stage.r32 = False
    assert loss_components(stage, (r[:, 0], r, r, None))[0, 2] == 0.
