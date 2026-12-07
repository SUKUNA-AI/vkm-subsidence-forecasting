"""Frozen full-bank model selection and exact P12 optimizer continuation."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS / "amhf_p11"))
import train_residual_pse as training
from selection import POLICY, adjudicate, frontier_scores, summarize_development


def development(raw, guarded_residual=.60, guarded_energy=.50, base=.75):
    tasks = [dict(index=i, base_residual=base, raw_residual=value,
                  guarded_residual=guarded_residual, base_energy=.75, raw_energy=value,
                  guarded_energy=guarded_energy, resolved_gain=guarded_residual < base)
             for i, value in enumerate(raw)]
    return [dict(operator_sha256="frozen-b08", carrier="B08", task_count=len(tasks), tasks=tasks)]


def test_frozen_population_and_joint_admission():
    incumbent = summarize_development(development([1.] * 32))
    improved_median = summarize_development(development([.4] * 26 + [8.3] * 6))
    decision = adjudicate(improved_median, incumbent, 1.)
    assert improved_median["metrics"]["raw_residual"]["p50"] == pytest.approx(.4)
    assert {"raw_residual_max", "raw_residual_p95"}.issubset(decision["vetoes"])
    assert not decision["improved"]
    assert frontier_scores(improved_median, incumbent) == {}
    weaker_guarded = summarize_development(development([.8] * 32, guarded_residual=.67))
    assert "mean_guarded_original_gain" in adjudicate(weaker_guarded, incumbent, 1.)["vetoes"]
    energetic_error = summarize_development(development([.95] * 32, guarded_energy=1.2))
    assert not adjudicate(energetic_error, incumbent, 1.)["improved"]
    useful = summarize_development(development([.8] * 32, guarded_residual=.55, guarded_energy=.48))
    decision = adjudicate(useful, incumbent, 1.)
    assert decision["improved"] and decision["score"] < 1.
    frontier = frontier_scores(useful, incumbent)
    assert set(frontier) == {"typical", "stability", "mechanics"} and max(frontier.values()) < 1.
    assert not adjudicate(useful, incumbent, decision["score"])["improved"]
    with pytest.raises(ValueError, match="requires all 32"):
        summarize_development(development([1.] * 3))
    with pytest.raises(ValueError, match="deterministic anchor"):
        adjudicate(summarize_development(development([.8] * 32, base=.74)), incumbent, 1.)


class ToyModel(torch.nn.Linear):
    def __init__(self):
        super().__init__(1, 1, bias=False)
        self.weight.data.zero_()
        self.signature = {"test": "same model"}
        self.schema = SimpleNamespace(manifest=lambda: {})


class TrainRows:
    n = 8
    scope = {"carrier": "B18"}
    family = SimpleNamespace(record={}, predictor_u=None, sample_class=lambda _: "compatible")

    def loss(self, model, ids, *, epoch):
        assert epoch == 1
        return (model.weight - (ids.float().mean() + torch.rand(()) + 1.)).square().mean()


def test_native_load_sampler_visits_full_population_and_exercises_both_new_strata():
    updates, state = training.epoch_schedule([92, 63], 44, 1, 1, 1,
                                             native_strata=[(80, 5), (51, 5)])
    assert (updates, state) == training.epoch_schedule([92, 63], 44, 1, 1, 1,
                                                      native_strata=[(80, 5), (51, 5)])
    for group, original, total in ((0, 80, 92), (1, 51, 63)):
        first = [ids[0] for update in updates[:4] for g, ids in update if g == group]
        assert original <= first[0] < original + 5 <= first[1]
        assert sorted(ids[0] for update in updates for g, ids in update if g == group) == list(range(total))


class DevRows:
    n = 32
    scope = {"carrier": "B08", "operator_sha256": "frozen-b08"}

    def selection_rows(self, model, indices):
        raw = [1.] * 32 if model.weight.item() == 0. else [.4] * 26 + [8.3] * 6
        tasks = development(raw)[0]["tasks"]
        return {key: torch.as_tensor([tasks[i][key] for i in indices],
                                     dtype=torch.bool if key == "resolved_gain" else torch.float64)
                for key in tasks[0] if key != "index"}


def test_trainer_freezes_incumbent_full_statistics_and_exact_scheduler_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "build_groups", lambda *args, **kwargs: {
        "train": [TrainRows()], "dev": [DevRows()]})
    monkeypatch.setattr(training, "check_bank", lambda args: "test-bank-digest")
    monkeypatch.setattr(training, "stop_requested", lambda: False)
    plan_data = {"model": {"full_domain": True}, "seed": 42}
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(plan_data))
    pinned = tmp_path / "existing_p12.pt"
    model = ToyModel()
    torch.save(dict(signature=model.signature, schema={}, model=model.state_dict(),
                    cursor={"completed_steps": 192}), pinned)

    def args(output, max_steps, resume=False):
        return SimpleNamespace(output=output, plan=plan, native_bank=None, native_bank_sha256=None,
                               selection_policy=POLICY, initial_checkpoint=None if resume else pinned,
                               initial_checkpoint_sha256=None if resume else training.digest(pinned),
                               eval_per_operator=None, skip_initial_evaluation=False,
                               validate_every=1, schedule_steps=40, resume=output / "last.pt" if resume else None,
                               batch_size=4, accumulation=1, sparse=False, partition_size=2, epochs=1,
                               max_steps=max_steps, checkpoint_every=2, learning_rate=.001)

    interrupted, continuous = tmp_path / "interrupted", tmp_path / "continuous"
    cpu = torch.device("cpu")
    torch.manual_seed(plan_data["seed"])
    training.train(args(interrupted, 1), plan_data, ToyModel(), cpu)
    receipt_path = interrupted / "incumbent.json"
    initial_receipt = receipt_path.read_bytes()
    assert (interrupted / "incumbent.pt").read_bytes() == pinned.read_bytes()
    interrupted_report = json.loads((interrupted / "TRAINING.json").read_bytes())
    assert interrupted_report["selected_optimizer_step"] == 0
    assert interrupted_report["incumbent"]["source_optimizer_step"] == 192
    assert interrupted_report["incumbent"]["development"]["task_count"] == 32
    assert interrupted_report["development_steps"][0]["selection"]["vetoes"]

    training.train(args(interrupted, None, resume=True), plan_data, ToyModel(), cpu)
    torch.manual_seed(plan_data["seed"])
    training.train(args(continuous, None), plan_data, ToyModel(), cpu)
    checkpoints = [torch.load(path / "last.pt", weights_only=True) for path in (interrupted, continuous)]
    a, b = checkpoints
    assert a["cursor"] == b["cursor"] and a["scheduler"] == b["scheduler"]
    assert torch.equal(a["model"]["weight"], b["model"]["weight"])
    assert a["optimizer"]["param_groups"] == b["optimizer"]["param_groups"]
    assert b["rng"]["torch_cpu"].equal(a["rng"]["torch_cpu"])
    assert receipt_path.read_bytes() == initial_receipt
    selected = torch.load(interrupted / "selected.pt", weights_only=True)
    assert selected["cursor"]["completed_steps"] == 0 and selected["model"]["weight"].item() == 0.
    from scripts.amhf_p12.native_readiness import verify_incumbent_wrapper

    verify_incumbent_wrapper(interrupted / "selected.pt", selected, "test-bank-digest")
    receipt_path.write_bytes(initial_receipt + b"\n")
    with pytest.raises(ValueError, match="immutable incumbent development receipt changed"):
        training.train(args(interrupted, None, resume=True), plan_data, ToyModel(), cpu)
    with pytest.raises(ValueError, match="exact immutable P12 incumbent and receipt"):
        verify_incumbent_wrapper(interrupted / "selected.pt", selected, "test-bank-digest")
