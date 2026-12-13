"""Amplitude release checks never issue tokens or change model parameters."""
from types import SimpleNamespace as NS
import json
from datetime import datetime, timezone

import pytest

from scripts.amhf_p12 import hp_r32_amp_contract as contract, hp_r32_launch as launch
from scripts.amhf_p12.hp_r32_gates import session_amplitude


def ratios():
    return dict(zip(map(str, contract.WITNESSES), (3., 4., 7., 100.), strict=True))


def test_frozen_ratio_fit_and_cap():
    sample = ratios()
    assert contract.choose_weight(sample) == 1.375
    sample["0"] = .01
    assert contract.choose_weight(sample) == .005


@pytest.mark.parametrize("bad", [True, 0., -1., float("inf"), float("nan")])
def test_bad_norm_ratio(bad):
    with pytest.raises(ValueError):
        contract.choose_weight(ratios() | {"42": bad})
    with pytest.raises(ValueError):
        contract.choose_weight(ratios() | {"100": 1.})


def test_legacy_request_rejected_before_hardware(tmp_path):
    p = tmp_path / "WARM_REQUEST.json"
    p.write_text(json.dumps({"schema": "amhf.r32.warm-request/2"}), encoding="utf-8")
    with pytest.raises(PermissionError):
        launch.release(tmp_path, tmp_path, launch.c.sha(p))
    with pytest.raises(PermissionError):
        contract.prepare(None, {"schema": "amhf.r32.warm-request/2"}, None)


def test_no_old_grant_or_old_run():
    assert launch.RUN != "amhf-r32-warm-512-once"
    ready = dict(status="READY_FOR_OWNER_AUTHORIZATION", blockers=[], request_sha256="q",
                 independent_acceptance="PASS", training_authorized=False)
    old = dict(action="AUTHORIZE_ONE_FRESH_R32_WARM_PILOT", request_sha256="q", ready_sha256="z",
               valid_from="2000-01-01T00:00:00+00:00", expires="2100-01-01T00:00:00+00:00")
    with pytest.raises(PermissionError):
        launch._guard(ready, old, "q", "z", datetime.now(timezone.utc))


def test_amplitude_binding_reaches_every_batch():
    session = NS(identity=dict(schema=launch.c.R32_SCHEMA, model_hash=launch.WEIGHTS),
                 batches=[NS(r32_enabled=True) for _ in range(20)], optimizer=NS(state={}))
    contract.configure(session, 1.25)
    assert session_amplitude(session) == (contract.S0, 1.25)
    assert session.identity["objective"] == contract.OBJECTIVE
    session.batches[-1].r32_amplitude = None
    with pytest.raises(PermissionError):
        session_amplitude(session)
    session.optimizer.state[1] = {"step": 512}
    with pytest.raises(PermissionError):
        contract.configure(session, 1.25)


def test_fit64_envelope_cannot_be_bypassed_by_the_four_witnesses():
    from scripts.amhf_p12.hp_r32_amp_evidence import bound_weight
    rows = {str(i): {"components": dict(base_norm=5., amp_norm=1.)} for i in range(64)}
    rows["1"]["components"]["amp_norm"] = 0.
    rows["21"]["components"]["amp_norm"] = 100.
    assert bound_weight(1.25, rows) == .025
    assert bound_weight(.01, rows) == .01
    with pytest.raises(ValueError):
        bound_weight(1., {})
    with pytest.raises(ValueError):
        bound_weight(float("nan"), rows)
    rows["21"]["components"]["base_norm"] = 0.
    with pytest.raises(ArithmeticError):
        bound_weight(1.25, rows)
    rows["21"]["components"]["amp_norm"] = float("nan")
    with pytest.raises(ValueError):
        bound_weight(1.25, rows)


@pytest.mark.parametrize("folder,trial", [("cal64", "probe"), ("bounded64", "check42")])
def test_old_and_new_weights_have_a_single_scale_source(folder, trial):
    from scripts.amhf_p12.hp_r32_amp_evidence import _links
    tables = {"tensors.csv": "t", "roles.csv": "r"}
    evidence = {"ACTIVE.json": "a", "ADAMW.json": "u", "blocks.csv": "b"}
    files = {"scale03/RESULT.json": "s", "cal64/ACTIVE.json": "a", folder + "/RESULT.json": "q"}
    files.update({folder + "/" + k: v for k, v in evidence.items()})
    files.update({trial + "/" + k: v for k, v in tables.items()})
    cal = dict(scale_sha256="s", fit64_sha256="a", evidence=evidence)
    probe = dict(calibration_sha256="q", tables=tables)
    _links(files, folder, trial, cal, probe)
    with pytest.raises(ValueError):
        _links(files, folder, trial, dict(cal, scale_sha256="0" * 64), probe)
    with pytest.raises(ValueError):
        _links(files, folder, trial, cal, dict(probe, tables={}))
    with pytest.raises(ValueError):
        _links(files, folder, trial, dict(cal, evidence={}), probe)


def test_recompute_first_step_medians_for_every_role():
    from scripts.amhf_p12.hp_r32_amp_evidence import _initial_rates
    rates = [dict(role=str(i), first_lr=1.e-5, peak_lr=2.e-4,
                  predicted_first_relative_median=-1.) for i in range(6)]
    sample = {str(j): {phase: [dict(role=r["role"], lr=r[key], relative_step=float(i+j))
                               for i, r in enumerate(rates)]
                       for phase, key in (("initial", "first_lr"), ("peak", "peak_lr"))} for j in range(64)}
    actual = _initial_rates(rates, sample, range(64))
    assert [r["predicted_first_relative_median"] for r in actual] == [31.5+i for i in range(6)]
    assert rates[0]["predicted_first_relative_median"] == -1.
    with pytest.raises(ValueError):
        _initial_rates(rates, sample, range(63))
    sample["42"]["peak"][1]["lr"] = 0.
    with pytest.raises(ValueError):
        _initial_rates(rates, sample, range(64))
    sample["42"]["peak"][1]["lr"] = 2.e-4
    sample["42"]["initial"][0]["relative_step"] = float("nan")
    with pytest.raises(ValueError):
        _initial_rates(rates, sample, range(64))
