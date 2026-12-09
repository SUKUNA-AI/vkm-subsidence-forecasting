"""Exercise runtime coverage across real toy checkpoint writes on CPU."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.amhf_p12 import hp_coverage
from scripts.amhf_p12.hp_plan_binding import HPCheckpointCoverage
from test_p12_hp_focus_window import inputs
from test_p12_hp_plan_binding import _load, prepared
from test_p12_selection import ToyModel, training, training_case, torch


@pytest.fixture
def wiring_case(prepared, training_case, tmp_path, monkeypatch):
    make_args, architecture, device, dev = training_case
    prepared_path, descriptor, families, manifest = prepared
    bound = _load(prepared)
    architecture_path = make_args(tmp_path / "unused", 1).plan
    model = ToyModel()
    incumbent = tmp_path / "synthetic-28160.pt"
    torch.save(dict(signature=model.signature, schema={}, model=model.state_dict(),
                    plan_sha256=training.digest(architecture_path),
                    cursor={"completed_steps": 28160}), incumbent)
    fake_dev = tmp_path / "development.json"
    fake_dev.write_text("synthetic B08 test stub", encoding="utf-8")
    measured = []
    stop = [False]
    trigger_stop = [0]

    class Batch:
        def __init__(self, group, family):
            self.group, self.family = group, family
            self.family.sample_class = lambda index: "synthetic"
            self.n = family.record["tasks"]
            self.scope = dict(carrier=family.record["family"], dt_s=1)

        def prepare_host(self, indices, *, epoch):
            return (np.zeros((len(indices), 1), np.float64),) * 3

        def host_rows(self, ids):
            return list(ids)

        def loss(self, model, ids, **kwargs):
            if kwargs.get("host_rows") is not None:
                assert kwargs["host_rows"] == ids.tolist()
            measured.append((self.group, tuple(ids.tolist())))
            if trigger_stop[0] == len(measured):
                stop[0] = True
            return (model.weight - (ids.float().mean() + 1.)).square().mean()

    monkeypatch.setattr(training, "build_groups", lambda *args, **kwargs: {
        "train": [Batch(i, family) for i, family in enumerate(families)], "dev": [dev]})
    monkeypatch.setattr(training, "check_bank", lambda args: descriptor["bank"]["sha256"])
    monkeypatch.setattr(training, "matches_selected_checkpoint", lambda digest: digest == training.digest(incumbent))
    # The input artifact was independently bound to its synthetic manifest.
    # This stub lets ToyModel use its own serialized synthetic initial weights.
    monkeypatch.setattr(training, "load_hp_plan", lambda *args, **kwargs: bound)
    monkeypatch.setattr(training, "stop_requested", lambda: stop[0])

    def args(output, resume=False, data_only=False):
        result = make_args(output, 1, resume=resume, execution_policy="resident-fp32-hp",
                           optimizer_route="adamw-tuned", plateau_schedule=True, warmup_steps=1,
                           min_lr_ratio=.125, reuse_actions=True, hp_objective=True,
                           hp_real_updates_go=not data_only, hp_data_only=data_only,
                           bank=manifest, hp_prepared=prepared_path, hp_prepared_sha256=training.digest(prepared_path),
                           hp_development_bank=fake_dev, hp_development_bank_sha256=training.digest(fake_dev))
        result.batch_size = result.accumulation = 2
        if not resume:
            result.initial_checkpoint = incumbent
            result.initial_checkpoint_sha256 = training.digest(incumbent)
        return result

    source = Path(descriptor["coverage_ledger"]["path"])
    return args, architecture, device, bound, measured, stop, trigger_stop, source


def _load_checkpoint(output):
    return torch.load(output / "last.pt", map_location="cpu", weights_only=True)


@pytest.mark.parametrize("interrupt", ["before_last", "after_last"])
def test_wiring_projects_only_completed_toy_updates_across_crash(wiring_case, tmp_path, monkeypatch, interrupt):
    args, architecture, device, bound, measured, _, _, source = wiring_case
    output = tmp_path / "run"
    journal = output / HPCheckpointCoverage.PROJECTION_NAME
    frozen = source.read_bytes()
    write = training.write_checkpoint

    def before(path, payload):
        if path == output / "last.pt" and payload["cursor"]["completed_steps"]:
            raise OSError("crash before last.pt")
        return write(path, payload)

    def after(*args, **kwargs):
        raise OSError("crash after last.pt, before projection")

    with monkeypatch.context() as fault:
        if interrupt == "before_last":
            fault.setattr(training, "write_checkpoint", before)
        else:
            fault.setattr(hp_coverage, "commit_completed_atomic", after)
        with pytest.raises(OSError, match="crash"):
            training.train(args(output), architecture, ToyModel(), device)

    last = _load_checkpoint(output)
    expected_offset = 0 if interrupt == "before_last" else 1
    assert last["hp_plan_cursor"]["next_update"] == expected_offset
    if journal.exists():
        assert hp_coverage.load(journal)["committed"]["presentations"] == 0
    before_resume = len(measured)
    training.train(args(output, resume=True), architecture, ToyModel(), device)
    repaired = _load_checkpoint(output)
    projected = hp_coverage.load(journal)
    assert repaired["hp_plan_cursor"]["next_update"] == projected["progress"]["update_offset"] == 1
    assert projected["committed"]["presentations"] == bound.cursor(1).presentations
    assert len(projected["commits"]) == 1
    assert measured[:len(bound.order[0])] == list(bound.order[0])
    assert len(measured) - before_resume == (len(bound.order[0]) if interrupt == "before_last" else 0)
    assert repaired["hp_coverage_projected_checkpoint_sha256"] == projected["commits"][0]["checkpoint_sha256"]
    assert source.read_bytes() == frozen

    # A boundary carried by a no-op STOP checkpoint is not counted twice.
    stable = journal.read_bytes()
    training.train(args(output, resume=True), architecture, ToyModel(), device)
    assert journal.read_bytes() == stable


@pytest.mark.parametrize("stop_after_micro", [1, 2])
def test_stop_abandons_a_partial_accumulation_and_data_only_does_not_project(wiring_case, tmp_path, stop_after_micro):
    args, architecture, device, bound, measured, stop, trigger_stop, source = wiring_case
    output = tmp_path / "interrupted"
    before = source.read_bytes()
    assert len(bound.order[0]) == 2  # Three or four presentations, at least two microbatches.
    trigger_stop[0] = stop_after_micro
    training.train(args(output), architecture, ToyModel(), device)
    assert len(measured) == stop_after_micro
    checkpoint = _load_checkpoint(output)
    assert checkpoint["hp_plan_cursor"]["next_update"] == 0
    assert checkpoint["model"]["weight"].item() == 0.
    assert "hp_coverage_boundary" not in checkpoint
    assert not (output / HPCheckpointCoverage.PROJECTION_NAME).exists()
    stop[0], trigger_stop[0] = False, 0

    data_only = tmp_path / "data-only"
    training.train(args(data_only, data_only=True), architecture, ToyModel(), device)
    receipt = json.loads((data_only / "TRAINING.json").read_bytes())
    assert receipt["status"] == "HP_DATA_ONLY_VERIFIED" and receipt["optimizer_updates"] == 0
    assert not (data_only / HPCheckpointCoverage.PROJECTION_NAME).exists()
    assert not (data_only / "last.pt").exists()
    assert source.read_bytes() == before


def test_advanced_runtime_projection_blocks_resume_of_an_older_model(wiring_case, tmp_path):
    args, architecture, device, _, _, _, _, _ = wiring_case
    output = tmp_path / "run"
    checkpoint = output / "last.pt"
    journal = output / HPCheckpointCoverage.PROJECTION_NAME
    training.train(args(output), architecture, ToyModel(), device)
    step_one = checkpoint.read_bytes()
    resume = args(output, resume=True)
    resume.max_steps = 2
    training.train(resume, architecture, ToyModel(), device)
    assert hp_coverage.load(journal)["progress"]["update_offset"] == 2

    # Simulate externally restoring an older model while retaining its later projection.
    checkpoint.write_bytes(step_one)
    ledger_before = journal.read_bytes()
    with pytest.raises(ValueError, match="ahead of the checkpoint"):
        training.train(resume, architecture, ToyModel(), device)
    assert journal.read_bytes() == ledger_before and checkpoint.read_bytes() == step_one


def test_prepared_without_coverage_retains_old_fixed_cursor(wiring_case, tmp_path, monkeypatch):
    args, architecture, device, bound, _, _, _, _ = wiring_case
    old_prepared = replace(bound, coverage_ref=None)
    monkeypatch.setattr(training, "load_hp_plan", lambda *args, **kwargs: old_prepared)
    output = tmp_path / "old-prepared"
    training.train(args(output), architecture, ToyModel(), device)
    step = _load_checkpoint(output)
    assert step["hp_plan_cursor"]["next_update"] == 1
    assert "hp_coverage_boundary" not in step and "hp_coverage_revision" not in step["run_config"]
    assert not (output / HPCheckpointCoverage.PROJECTION_NAME).exists()
    training.train(args(output, resume=True), architecture, ToyModel(), device)
    assert _load_checkpoint(output)["hp_plan_cursor"] == step["hp_plan_cursor"]
