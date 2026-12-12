"""Training admission checks with tiny in-memory operator fixtures."""
from types import SimpleNamespace
from contextlib import contextmanager

import pytest
import torch

from scripts.amhf_p12 import hp_r3_fit as fit, hp_r3_update as update


def test_sampling_covers_real_prefix_and_stays_within_it():
    order = [[(i % 20, (1, 2))]*4 for i in range(512)]
    chosen, proof = fit.calibration_groups(order)
    assert len(chosen) == len(set(chosen)) == 64
    assert len(set(proof)) == 4 and set(proof) <= set(chosen)
    assert {order[i][0][0] for i in chosen} == set(range(20))
    with pytest.raises(ValueError):
        fit.calibration_groups(order[:511])
    order[2][0] = (2, (1,))
    with pytest.raises(ValueError):
        fit.calibration_groups(order)


def test_excitation_rolls_back_on_failed_vjp():
    model = SimpleNamespace(decode=[torch.nn.Linear(8, 1)], overlap_decoder=[torch.nn.Linear(8, 1)])
    for head in (model.decode, model.overlap_decoder):
        torch.nn.init.zeros_(head[-1].weight)
    with pytest.raises(RuntimeError, match="witness"):
        with fit._excite_heads(model):
            assert torch.count_nonzero(model.decode[-1].weight)
            raise RuntimeError("witness")
    for head in (model.decode, model.overlap_decoder):
        assert not torch.count_nonzero(head[-1].weight)


@pytest.mark.parametrize("key,value", [("modal_error", 1.01e-10), ("mechanical_error", 1.01e-10),
                                       ("vjp_error", 5.01e-6), ("vjp_error", float("nan"))])
def test_bad_proof_rejected(key, value):
    fields = dict(modal_error=0, mechanical_error=0, vjp_error=0)
    fit._check(fields)
    with pytest.raises(FloatingPointError):
        fit._check(dict(fields, **{key:value}))


def test_changed_identity_or_missing_exit_is_fatal(tmp_path):
    (tmp_path/"run.log").write_bytes(b"ok")
    identity = dict(head="fixed", graph="fixed")
    fit.record(tmp_path/"IDENTITY.json", identity)
    fit.record(tmp_path/"RESULT.json", dict(action="screen", spec_sha256="plan",
                                            identity_sha256=fit.sha(tmp_path/"IDENTITY.json")))
    with pytest.raises(FileNotFoundError):
        fit._receipt(tmp_path, "screen", "plan", identity)
    fit.record(tmp_path/"RECEIPT.json", dict(step="screen", exit_code=0, status="PASS",
                                             head="fixed", log_sha256=fit.sha(tmp_path/"run.log")))
    assert fit._receipt(tmp_path, "screen", "plan", identity)["action"] == "screen"
    with pytest.raises(ValueError):
        fit._receipt(tmp_path, "screen", "other", identity)
    with pytest.raises(ValueError):
        fit._receipt(tmp_path, "screen", "plan", dict(identity, graph="changed"))


def test_bad_recipe_stops_before_differentiation(monkeypatch):
    @contextmanager
    def rows(*args):
        yield iter([(0, 0, None, 2, (0, 1), None)])

    model = torch.nn.Linear(1, 1)
    opt = torch.optim.AdamW(model.parameters())
    session = SimpleNamespace(model=model, optimizer=opt, batches=[], device="cpu",
                              bound=SimpleNamespace(order=[[(2, (0, 1))]]))
    monkeypatch.setattr(update, "ordered_inputs", rows)
    stage = SimpleNamespace(verifier=object(), closure=lambda _: torch.tensor([[2.89e-10], [0.]]))
    monkeypatch.setattr(update, "prepare_stage", lambda *args: stage)
    with pytest.raises(FloatingPointError):
        list(update.groups(session, [0], clip_norm=None))
    assert not opt.state and model.weight.grad is None
