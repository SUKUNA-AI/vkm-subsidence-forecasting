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

    def host_rows(self, ids):
        return list(ids)

    def loss(self, model, ids, *, epoch, host_rows=None):
        assert epoch >= 1
        if host_rows is not None:
            assert host_rows == ids.tolist()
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
    improves = False
    prefers = None
    scope = {"carrier": "B08", "operator_sha256": "frozen-b08"}

    def selection_rows(self, model, indices):
        changed = model.weight.item() != 0.
        raw = [1.] * 32 if not changed else ([.8] * 32 if self.improves else [.4] * 26 + [8.3] * 6)
        quality = {"guarded_energy": .48, "guarded_residual": .55} if changed and self.improves else {}
        if self.prefers is not None and changed and model.weight.item() != self.prefers:
            raw, quality = [.9] * 32, {"guarded_energy": .49, "guarded_residual": .57}
        tasks = development(raw, **quality)[0]["tasks"]
        return {key: torch.as_tensor([tasks[i][key] for i in indices],
                                     dtype=torch.bool if key == "resolved_gain" else torch.float64)
                for key in tasks[0] if key != "index"}


@pytest.fixture
def training_case(tmp_path, monkeypatch):
    dev = DevRows()
    monkeypatch.setattr(training, "build_groups", lambda *args, **kwargs: {
        "train": [TrainRows()], "dev": [dev]})
    monkeypatch.setattr(training, "check_bank", lambda args: "test-bank-digest")
    monkeypatch.setattr(training, "stop_requested", lambda: False)
    plan_data = {"model": {"full_domain": True}, "seed": 42}
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(plan_data))
    pinned = tmp_path / "existing_p12.pt"
    model = ToyModel()
    torch.save(dict(signature=model.signature, schema={}, model=model.state_dict(),
                    cursor={"completed_steps": 192}), pinned)

    def args(output, max_steps, resume=False, **settings):
        return SimpleNamespace(output=output, plan=plan, native_bank=None, native_bank_sha256=None,
                               selection_policy=POLICY, initial_checkpoint=None if resume else pinned,
                               initial_checkpoint_sha256=None if resume else training.digest(pinned),
                               eval_per_operator=None, skip_initial_evaluation=False,
                               validate_every=1, schedule_steps=40, resume=output / "last.pt" if resume else None,
                               batch_size=4, accumulation=1, sparse=False, partition_size=2, epochs=1,
                               max_steps=max_steps, checkpoint_every=2, learning_rate=.001, **settings)

    return args, plan_data, torch.device("cpu"), dev


def test_trainer_freezes_incumbent_full_statistics_and_exact_scheduler_resume(tmp_path, training_case):
    args, plan_data, cpu, _ = training_case
    interrupted, continuous = tmp_path / "interrupted", tmp_path / "continuous"
    torch.manual_seed(plan_data["seed"])
    training.train(args(interrupted, 1), plan_data, ToyModel(), cpu)
    receipt_path = interrupted / "incumbent.json"
    initial_receipt = receipt_path.read_bytes()
    assert (interrupted / "incumbent.pt").read_bytes() == args(interrupted, 1).initial_checkpoint.read_bytes()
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


def test_distinct_warm_start_and_positive_floor_continue_exactly(tmp_path, training_case):
    args, plan_data, cpu, dev = training_case
    dev.improves = True
    dev.prefers = .25
    interrupted, continuous = tmp_path / "warm-interrupted", tmp_path / "warm-continuous"
    warm_path = tmp_path / "warm.pt"
    warm = ToyModel()
    warm.weight.data.fill_(.25)
    torch.save(dict(signature=warm.signature, schema={}, model=warm.state_dict(),
                    cursor={"completed_steps": 48}), warm_path)

    def request(path, max_steps=None, resume=False):
        value = args(path, max_steps, resume=resume, min_lr_ratio=.1)
        value.schedule_steps = 1
        if not resume:
            value.incumbent_checkpoint, value.incumbent_checkpoint_sha256 = (
                value.initial_checkpoint, value.initial_checkpoint_sha256)
            value.initial_checkpoint, value.initial_checkpoint_sha256 = warm_path, training.digest(warm_path)
        return value

    torch.manual_seed(42)
    training.train(request(interrupted, 0), plan_data, ToyModel(), cpu)
    initial = torch.load(interrupted / "last.pt", weights_only=True)
    assert initial["model"]["weight"].item() == .25
    assert initial["report"]["warm_initialization"]["source_optimizer_step"] == 48
    assert initial["report"]["incumbent"]["source_optimizer_step"] == 192
    assert initial["report"]["warm_development_selection"]["improved"]
    selected = torch.load(interrupted / "selected.pt", weights_only=True)
    assert selected["model"]["weight"].item() == .25
    assert initial["best"] == selected["best"] == initial["report"]["warm_development_selection"]["score"]
    assert (interrupted / "warm_initialization.pt").read_bytes() == warm_path.read_bytes()
    from scripts.amhf_p12.native_readiness import verify_incumbent_wrapper

    verify_incumbent_wrapper(interrupted / "selected.pt", selected, "test-bank-digest")
    training.train(request(interrupted, 1, resume=True), plan_data, ToyModel(), cpu)
    partial = torch.load(interrupted / "last.pt", weights_only=True)
    assert partial["scheduler"]["_last_lr"] == pytest.approx([.0001])
    weaker = partial["report"]["development_steps"][0]["selection"]
    assert selected["best"] < weaker["score"] < 1. and not weaker["vetoes"] and not weaker["improved"]
    assert partial["report"]["selected_optimizer_step"] == 0
    training.train(request(interrupted, resume=True), plan_data, ToyModel(), cpu)
    torch.manual_seed(42)
    training.train(request(continuous), plan_data, ToyModel(), cpu)
    a, b = [torch.load(path / "last.pt", weights_only=True) for path in (interrupted, continuous)]
    assert a["cursor"] == b["cursor"] and a["scheduler"] == b["scheduler"]
    assert a["scheduler"]["_last_lr"] == pytest.approx([.0001])
    assert torch.equal(a["model"]["weight"], b["model"]["weight"])
    selected["model"]["weight"].fill_(.26)
    with pytest.raises(ValueError, match="changed the qualified warm weights"):
        verify_incumbent_wrapper(interrupted / "selected.pt", selected, "test-bank-digest")
    archive = interrupted / "warm_initialization.pt"
    archive.write_bytes(archive.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="warm initialization checkpoint is missing or changed"):
        training.train(request(interrupted, resume=True), plan_data, ToyModel(), cpu)


def test_stagnation_requires_flat_full_development_after_complete_epoch():
    window = [dict(step=100 * i, epoch=2, best=False, selection={"score": .9 + .00001 * i})
              for i in range(24)]
    assert training.flat_development_window(window, 0) is None
    assert training.flat_development_window(window[:23], 24) is None
    assert training.flat_development_window(window, 24)["relative_spread"] < .002
    for changed in (dict(epoch=1), dict(best=True), dict(selection={"score": .8})):
        assert training.flat_development_window([{**window[0], **changed}, *window[1:]], 24) is None


def test_stagnation_restores_the_terminal_optimizer_boundary(tmp_path, training_case):
    args, plan_data, cpu, _ = training_case
    output = tmp_path / "stagnation"
    torch.manual_seed(42)
    initial = args(output, None, stale_validation_limit=2)
    initial.epochs = 5
    training.train(initial, plan_data, ToyModel(), cpu)
    report = json.loads((output / "TRAINING.json").read_bytes())
    assert report["status"] == "STOP_STAGNATION"
    assert report["stagnation"] == {"full_development_checks": 2, "relative_spread": 0.,
                                    "first_step": 3, "last_step": 4}
    before = training.digest(output / "last.pt")
    resume = args(output, None, resume=True, stale_validation_limit=2)
    resume.epochs = 5
    training.train(resume, plan_data, ToyModel(), cpu)
    assert training.digest(output / "last.pt") == before
    assert json.loads((output / "TRAINING.json").read_bytes())["status"] == "STOP_STAGNATION"


def test_failed_cold_start_preserves_final_path_and_existing_data(tmp_path, training_case, monkeypatch):
    args, plan_data, cpu, _ = training_case
    output = tmp_path / "model"
    request = args(output, 0)

    def no_data(*args, **kwargs):
        raise MemoryError("cold native bank")

    with monkeypatch.context() as fault:
        fault.setattr(training, "build_groups", no_data)
        with pytest.raises(MemoryError, match="cold native bank"):
            training.train(request, plan_data, ToyModel(), cpu)
    assert not output.exists()

    bad_weights = ToyModel()
    bad_weights.signature = {"test": "wrong architecture"}
    torch.save(dict(signature=bad_weights.signature, schema={}, model=bad_weights.state_dict()), request.initial_checkpoint)
    request.initial_checkpoint_sha256 = training.digest(request.initial_checkpoint)
    with pytest.raises(ValueError, match="Starting weights differ"):
        training.train(request, plan_data, ToyModel(), cpu)
    assert not output.exists() and not list(tmp_path.glob(".model-initial-*"))

    good_weights = ToyModel()
    torch.save(dict(signature=good_weights.signature, schema={}, model=good_weights.state_dict(),
                    cursor={"completed_steps": 192}), request.initial_checkpoint)
    request.initial_checkpoint_sha256 = training.digest(request.initial_checkpoint)
    original_writer = training.write_checkpoint

    def fail_before_first_commit(path, data):
        assert path != output / "last.pt" and not output.exists()
        original_writer(path, data)
        raise OSError("fault in staging checkpoint")

    with monkeypatch.context() as fault:
        fault.setattr(training, "write_checkpoint", fail_before_first_commit)
        with pytest.raises(OSError, match="fault in staging checkpoint"):
            training.train(request, plan_data, ToyModel(), cpu)
    assert not output.exists() and not list(tmp_path.glob(".model-initial-*"))

    training.train(request, plan_data, ToyModel(), cpu)
    original_hash = training.digest(output / "last.pt")
    guard = output / "unrelated.txt"
    guard.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        training.train(request, plan_data, ToyModel(), cpu)
    assert training.digest(output / "last.pt") == original_hash and guard.read_bytes() == b"keep"


def test_restarts_committed_selection_and_pareto_after_interrupted_promotion(tmp_path, training_case, monkeypatch):
    args, plan_data, cpu, dev = training_case
    dev.improves = True
    output = tmp_path / "model"
    original_replace = Path.replace

    def interrupt_frontier(path, destination):
        if path.name == ".best_stability_pending.pt":
            raise OSError("interrupted promotion")
        return original_replace(path, destination)

    request = args(output, 1, execution_policy="resident-fp32")
    with monkeypatch.context() as fault:
        fault.setattr(Path, "replace", interrupt_frontier)
        with pytest.raises(OSError, match="interrupted promotion"):
            training.train(request, plan_data, ToyModel(), cpu)
    durable = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
    report = durable["report"]
    assert durable["cursor"]["completed_steps"] == report["selected_optimizer_step"] == 1
    assert set(report["pareto"]) == {"typical", "stability", "mechanics"}
    assert training.digest(output / "selected.pt") == report["selected_checkpoint_sha256"]
    assert (output / ".best_stability_pending.pt").is_file() and not (output / "best_stability.pt").exists()

    training.train(args(output, 1, resume=True, execution_policy="resident-fp32"), plan_data, ToyModel(), cpu)
    repaired = json.loads((output / "TRAINING.json").read_bytes())
    assert repaired["durable_optimizer_steps"] == 1
    assert set(repaired["pareto"]) == set(report["pareto"])
    for key, entry in report["pareto"].items():
        assert entry["step"] == 1 and training.digest(output / f"best_{key}.pt") == entry["sha256"]
        assert not (output / f".best_{key}_pending.pt").exists()


def test_oom_before_commit_preserves_terminal_selected_and_frontier(tmp_path, training_case, monkeypatch):
    args, plan_data, cpu, dev = training_case
    dev.improves = True
    output = tmp_path / "model"
    original_writer = training.write_checkpoint

    def cannot_stage_candidate(path, data):
        if path.name == ".best_stability_pending.pt":
            raise MemoryError("cannot stage candidate checkpoint")
        original_writer(path, data)

    with monkeypatch.context() as fault:
        fault.setattr(training, "write_checkpoint", cannot_stage_candidate)
        training.train(args(output, 1, execution_policy="resident-fp32"), plan_data, ToyModel(), cpu)
    terminal = json.loads((output / "TRAINING.json").read_bytes())
    assert terminal["status"] == "STOP_RESOURCE" and terminal["attempted_cursor"]["next_update"] == 1
    assert terminal["durable_optimizer_steps"] == terminal["selected_optimizer_step"] == 0
    assert training.digest(output / "selected.pt") == terminal["selected_checkpoint_sha256"]
    assert not terminal.get("pareto") and not terminal["development_steps"]
    training.train(args(output, 1, resume=True, execution_policy="resident-fp32"), plan_data, ToyModel(), cpu)
    retried = json.loads((output / "TRAINING.json").read_bytes())
    assert retried["selected_optimizer_step"] == retried["durable_optimizer_steps"] == 1


def test_resident_precision_stop_reports_only_committed_checkpoint(tmp_path, training_case, monkeypatch):
    from vkm_world.representations.world0.pse_decoder import ResidentPrecisionError

    args, plan_data, cpu, dev = training_case
    output = tmp_path / "model"
    evaluate = dev.selection_rows

    def reject_precision(model, indices):
        if model.weight.item() != 0.:
            raise ResidentPrecisionError("Cannot represent residual in working precision")
        return evaluate(model, indices)

    monkeypatch.setattr(dev, "selection_rows", reject_precision)
    training.train(args(output, 1, execution_policy="resident-fp32"), plan_data, ToyModel(), cpu)
    terminal = json.loads((output / "TRAINING.json").read_bytes())
    assert terminal["status"] == "STOP_PRECISION"
    assert terminal["failure"] == "Cannot represent residual in working precision"
    assert terminal["attempted_cursor"]["next_update"] == 1
    assert terminal["durable_optimizer_steps"] == terminal["selected_optimizer_step"] == 0
    assert not terminal["development_steps"]
    assert training.digest(output / "last.pt") == terminal["last_checkpoint_sha256"]
    assert training.digest(output / "selected.pt") == terminal["selected_checkpoint_sha256"]

def test_plateau_stop_commits_scheduled_development_before_resume(tmp_path, training_case, monkeypatch):
    make_args, plan_data, cpu, _ = training_case
    interrupted, continuous = tmp_path / "plateau-interrupted", tmp_path / "plateau-continuous"
    settings = dict(execution_policy="resident-fp32-hp", optimizer_route="adamw-tuned",
                    plateau_schedule=True, warmup_steps=1, min_lr_ratio=.125)
    real_build = training.build_optimizer
    stop = False

    def build_armed_optimizer(*args, **kwargs):
        optimizer, receipt = real_build(*args, **kwargs)
        step = optimizer.step

        def update_then_request_stop():
            nonlocal stop
            step()
            stop = True

        optimizer.step = update_then_request_stop
        return optimizer, receipt

    torch.manual_seed(42)
    with monkeypatch.context() as armed:
        armed.setattr(training, "build_optimizer", build_armed_optimizer)
        armed.setattr(training, "stop_requested", lambda: stop)
        training.train(make_args(interrupted, None, **settings), plan_data, ToyModel(), cpu)
    first = torch.load(interrupted / "last.pt", weights_only=True)
    assert first["cursor"]["completed_steps"] == 1
    assert first["scheduler"]["last_observed_update"] == 1
    assert first["report"]["development_steps"][-1]["step"] == 1

    training.train(make_args(interrupted, None, resume=True, **settings), plan_data, ToyModel(), cpu)
    torch.manual_seed(42)
    training.train(make_args(continuous, None, **settings), plan_data, ToyModel(), cpu)
    resumed = torch.load(interrupted / "last.pt", weights_only=True)
    reference = torch.load(continuous / "last.pt", weights_only=True)
    assert resumed["scheduler"] == reference["scheduler"]
    assert resumed["cursor"] == reference["cursor"]
    assert torch.equal(resumed["model"]["weight"], reference["model"]["weight"])
