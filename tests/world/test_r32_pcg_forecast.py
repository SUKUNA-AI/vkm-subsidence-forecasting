"""The R3.2 forecast entry point loads R3.1 diagnostic weights separately."""

from contextlib import nullcontext
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.amhf_p12 import hp_r32_verify, hp_r3_forecast as api
from scripts.amhf_p12.hp_r2_initialization import tensor_digest
from vkm_world.representations.world0.forecast_runtime import ForecastIdentity, ForecastMode, TrialRejected
from vkm_world.representations.world0.step_context import StepContext


def test_forecast_requires_explicit_mode_and_schur_does_not_restore(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A no-model route loaded weight or graph state")

    monkeypatch.setattr(hp_r32_verify, "restore512", forbidden)
    monkeypatch.setattr(api, "production_gradient_route", forbidden)
    session = SimpleNamespace(model=object(), identity={"schema": "amhf.r32.solver/1"})
    identity = ForecastIdentity("fixture", "fixture", "1" * 64, "2" * 64, "3" * 64)
    options = dict(batches_by_duration={}, operator_digest=lambda _: "4" * 64,
                   identity=identity, event_cursor=7, cohorts=(), load=forbidden, finish=forbidden,
                   stage=forbidden, classic=forbidden, goals=forbidden, adjudicate=forbidden)
    with pytest.raises(ValueError, match="explicit"):
        with api.forecast_interval(session, **options):
            pass
    with api.forecast_interval(session, mode="r32_schur", **options) as (op, timing):
        fields = dict(U=np.zeros(2), Q=np.zeros(2), D=np.ones(2))
        ctx = StepContext("FULL", 0, 4, identity.recipe_sha256, "4" * 64, 7, fields)
        with pytest.raises(TrialRejected, match="route"):
            op.substep(ctx, op.factors(4), ForecastMode.HYBRID)
        assert not timing
    with api.forecast_interval(session, mode="r32_classical", **options) as (_, timing):
        assert not timing


def test_neural_mode_restores_only_pinned_r31_weights_then_enters_eval(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 1)
    model.signature = {"addition": "R3"}
    model.schema = SimpleNamespace(manifest=lambda: {"constraints": 2})
    optimizer = torch.optim.AdamW(model.parameters())
    session = SimpleNamespace(
        model=model, optimizer=optimizer, identity=dict(schema="amhf.r32.solver/1",
            head="9" * 40, model_hash=tensor_digest(model.state_dict()), route={"graph": "fixed"}))
    old = {"schema": "amhf.r31.solver/1", "head": hp_r32_verify.R31_HEAD}
    weights = {name: torch.full_like(value, .25) for name, value in model.state_dict().items()}
    checkpoint = tmp_path / "synthetic_r31_step512.pt"
    torch.save(dict(model=weights, signature=model.signature, schema=model.schema.manifest(),
                    cursor={"completed_steps": 512}, scheduler={"updates": 512},
                    run_config=dict(identity=old, spec_sha256=hp_r32_verify.R31_SPEC),
                    report={"pilot_passed": False}), checkpoint)
    pin = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    monkeypatch.setattr(hp_r32_verify, "R31_WEIGHTS", pin)
    monkeypatch.setattr(api, "production_gradient_route", lambda current: nullcontext())
    identity = ForecastIdentity("fixture", "fixture", "1" * 64, "2" * 64, "3" * 64)
    options = dict(batches_by_duration={}, operator_digest=lambda _: "4" * 64,
                   identity=identity, event_cursor=7, cohorts=(), load=None, finish=None,
                   stage=None, classic=None, goals=None, adjudicate=None, checkpoint=checkpoint,
                   checkpoint_sha256=pin, mode="r32_neural", physical_frame=lambda *_: None)
    with pytest.raises(ValueError, match="R3.1 identity"):
        with api.forecast_interval(session, old_identity=session.identity, **options):
            pass
    assert model.training and not optimizer.state
    with api.forecast_interval(session, old_identity=old, **options):
        assert model.training is False and not optimizer.state
        assert tensor_digest(model.state_dict()) == tensor_digest(weights)
        assert session.identity["head"] == "9" * 40 and old["head"] == hp_r32_verify.R31_HEAD
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == pin
