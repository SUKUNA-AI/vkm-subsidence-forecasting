"""Synthetic, CPU-only witnesses for the offline reader and the existing direct route."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest

from scripts.amhf_p12.evaluate_priority import compare, main, validate_split
from vkm_world.representations.world0.microkernel_priority import (
    Context, Partition, aggregate, digest, observe, ranking,
)
from vkm_world.representations.world0.physical_schur import SchurIdentity


def fixture():
    part = Partition(("B", "A", "shared"), np.array([0, 0, 1, 2]), np.array([4., 1., 9., 7.]), ("shared",))
    system = SchurIdentity("a"*64, "unit", 4., "D", "law", "grid", "C", "basis")
    return part, Context(system, part.sha, *(str(i)*64 for i in range(1, 8)))


def test_same_system_teacher_and_duality():
    p, _ = fixture()
    a = np.diag(p.diagonal)
    a[0, 1] = a[1, 0] = .25
    x = np.arange(4.)
    b = np.array([.5, 1., 2., 3.])
    t = np.linalg.solve(a, b) - x
    g = np.array([[1., -2., 1., 0.]])
    out = aggregate(p, t, g)
    q = np.array([4*t[0]**2 + t[1]**2, 9*t[2]**2, 7*t[3]**2])
    np.testing.assert_allclose(out.eta**2, q)
    np.testing.assert_allclose(out.share[:2], q[:2]/q[:2].sum())
    assert out.share.mask.tolist() == [False, False, True]
    perm = np.array([2, 1, 3, 0])
    lift = np.eye(4)[:, perm] * np.array([-1., 2., -.5, 1.])
    new = Partition(p.ids, p.owner[perm], np.diag(lift.T @ a @ lift), p.mandatory)
    changed = aggregate(new, np.linalg.solve(lift, t), g @ lift)
    np.testing.assert_allclose(changed.eta, out.eta)
    np.testing.assert_allclose(changed.signed, out.signed)
    assert np.isclose(out.signed.sum(), (g @ t)[0])
    assert abs(.5*t[0]*t[1]) > 1e-4
    assert (t @ a @ t) - q.sum() == pytest.approx(.5*t[0]*t[1], abs=1e-13)


def test_shared_remainder_missing_unknown_duplicates_and_cancellation():
    p, ctx = fixture()
    v = np.ones(4)
    out = observe(p, ctx, ctx, v, goals=np.array([[1., 0., -1., 0.]]))
    assert out.optional == ("A", "B") and out.mandatory == ("shared",)
    assert out.scores.signed.sum() == 0 and np.abs(out.scores.signed).sum() == 2
    assert aggregate(p, v).signed is None
    for bad in ([-1, 0, 1, 2], [0, 0, 2, 2], [0, 0, 1, 2, 2], [[0, 1], [1, 2]]):
        with pytest.raises(ValueError):
            replace(p, owner=np.array(bad))
    with pytest.raises(ValueError):
        replace(p, ids=("A", "A", "B"))
    for d in (0., -1., np.nan):
        with pytest.raises(ValueError):
            replace(p, diagonal=np.array([1., d, 1., 1.]))
    with pytest.raises(ValueError):
        aggregate(replace(p, mandatory=p.ids), v)


@pytest.mark.parametrize("scale", [1e-250, 1., 1e250])
def test_extremes_invalid_and_stale(scale):
    p, ctx = fixture()
    v = np.full(4, scale)
    np.testing.assert_allclose(aggregate(p, v).share[:2], [5/14, 9/14])
    for bad in (np.zeros(4), np.full(4, np.nan), np.full(4, np.inf), np.ones(3), np.ones(4, np.float32)):
        assert observe(p, ctx, ctx, bad).scores is None
    for wrong in (replace(ctx, checkpoint_sha="a"*64), replace(ctx, map_sha="b"*64),
                  replace(ctx, system=replace(ctx.system, dt_s=2.)),
                  replace(ctx, system=replace(ctx.system, basis_id="other"))):
        assert observe(p, ctx, wrong, v).status == "STALE"
    assert observe(replace(p, owner=p.owner[::-1]), ctx, ctx, v).status == "STALE"


def test_ties_and_budget():
    for ids in (["B", "A"], ["A", "B"]):
        assert ids[ranking(ids, [1., 1.])[0]] == "A"
        for row in compare(ids, [.5, .5], [1., 1.]):
            assert row["k"] == 1 and row["coverage"] == .5 and row["recall"] == 1.
            assert row["expected_recall"] == .5 and row["spearman"] is None


def test_same_accepted_fields_with_and_without_observer(tmp_path):
    interval = runpy.run_path(str(Path(__file__).with_name("test_r32_pcg_interval.py")))["interval"]
    p, ctx = fixture()
    fingerprints = set()
    for i, proposal in enumerate((None, np.full(4, np.nan), np.arange(4.))):
        root = tmp_path / str(i)
        root.mkdir()
        run, runtime, parent, mechanics, schur, proposals, _ = interval("schur", root)
        before = digest(parent.fields["Q"], parent.fields["U"])
        advisory = observe(p, ctx, ctx, proposal)
        assert advisory.mandatory == ("shared",) and (advisory.scores is not None) == (i == 2)
        assert before == digest(parent.fields["Q"], parent.fields["U"])
        state = run()
        assert runtime.current().manifest_sha256 == state.manifest_sha256
        assert state.admission["actual_route"] == "REFERENCE_DIRECT_NATIVE"
        assert not mechanics and not proposals and schur == ["FULL", "HALF1", "HALF2"]
        fingerprints.add(digest(*(state.fields[k] for k in sorted(state.fields))))
    assert len(fingerprints) == 1


def test_lineage_and_protected_splits():
    fit = dict(lineage="l1", parent_id="P", carrier="B01", operator_sha256="X", state_sha256="S",
               split="train", recipe_id="r", eligible_for_training=True, stage_certificate=dict(resolved=True))
    dev = dict(fit, lineage="l2", carrier="B02", operator_sha256="Y", recipe_id="s", parent_id="Q", state_sha256="T")
    validate_split([fit], [dev])
    for key in ("lineage", "parent_id", "operator_sha256", "state_sha256", "recipe_id"):
        with pytest.raises(ValueError):
            validate_split([fit], [dict(dev, **{key: fit[key]})])
    for blocked in ("B08", "B20", "B23"):
        with pytest.raises(ValueError):
            validate_split([fit], [dict(dev, carrier=blocked)])


def test_offline_cli_ignores_future_values(tmp_path, monkeypatch):
    p, ctx = fixture()
    binding = tmp_path / "input.json"
    binding.write_text(json.dumps(asdict(ctx)))
    records = []
    for k in (0, 1):
        inputs, output = tmp_path / "p.npz", tmp_path / f"{k}.json"
        np.savez(inputs, **vars(p), context=binding.read_text(), correction=np.arange(4.), future=np.ones(4)*k)
        monkeypatch.setattr(sys, "argv", ["cli", str(binding), str(inputs), str(output)])
        assert main() == 0
        record = json.loads(output.read_text())
        records.append((record["optional"], record["share"]))
    assert records[0] == records[1]


def test_coarse_residual_can_vanish_while_spatial_error_remains():
    a = np.array([[2., -1.], [-1., 2.]])
    b = np.array([2., 0.])
    x = np.array([1., 0.])
    assert (b - a @ x)[0] == 0 and np.linalg.solve(a, b)[1] > .6
