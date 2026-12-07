"""V2 native teacher shards and lineage isolation."""

from dataclasses import asdict
from hashlib import sha256

import numpy as np
import pytest
from scipy import sparse

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.expand_native_bank import spectral_teachers, write_array
from vkm_world.representations.world0.solver_capability import CholeskyBinding, matrix_fingerprint


def key(value):
    return sha256(value.encode()).hexdigest()


def row(family, dt, *, operator, state, predictors=()):
    return dict(family=family, split=bank.FAMILY_SPLIT[family], group=bank.FAMILY_GROUP[family],
                dt_s=dt, clock_s=bank.CUTOFF - 1, matrix={"matrix_digest": operator},
                state={"sha256": state}, predictor_state_sha256=list(predictors))


def test_operator_variants_are_grouped_and_split_checks_provenance():
    b08 = row("B08", 2, operator=key("A"), state=key("dev-state"))
    b16 = row("B16", 4, operator=key("B"), state=key("b16-state"))
    b16_half = row("B16", 2, operator=key("B-half"), state=key("b16-state"))
    dataset = dict(schema=bank.STREAMING_SCHEMA, families=[b08, b16, b16_half])
    bank.validate_split(dataset)

    for changed in (
        dict(b16_half, matrix=b08["matrix"]),
        dict(b16_half, state=b08["state"]),
        dict(b16_half, predictor_state_sha256=[b08["state"]["sha256"]]),
        dict(b16_half, group=b08["group"]),
        dict(b16_half, clock_s=bank.CUTOFF),
        b16,
    ):
        with pytest.raises(ValueError):
            bank.validate_split(dict(dataset, families=[b08, b16, changed]))
    with pytest.raises(ValueError):
        bank.validate_split(dict(dataset, families=[dict(row("B20", 2, operator=key("test"),
                                                            state=key("held"), predictors=()), split="train")]))


def test_related_state_is_checked_against_every_split():
    dev = row("B08", 2, operator=key("A"), state=key("dev-state"), predictors=(key("dev-parent"),))
    related = dict(family="B17", state={"sha256": key("b17-state")}, clock_s=bank.CUTOFF - 1)
    train = dict(row("B16", 4, operator=key("B"), state=key("b16-state")), related_physical_state=related)
    bank.validate_split(dict(schema=bank.STREAMING_SCHEMA, families=[dev, train]))

    for shared in (dev["state"]["sha256"], dev["predictor_state_sha256"][0]):
        changed = dict(train, related_physical_state=dict(related, state={"sha256": shared}))
        for order in ([dev, changed], [changed, dev]):
            with pytest.raises(ValueError, match="Physical provenance crosses"):
                bank.validate_split(dict(schema=bank.STREAMING_SCHEMA, families=order))

    for changed in (dict(related, family="B08"), dict(related, family="B18"), dict(related, clock_s=bank.CUTOFF)):
        with pytest.raises(ValueError, match="Related physical state crosses"):
            bank.validate_split(dict(schema=bank.STREAMING_SCHEMA,
                                     families=[dev, dict(train, related_physical_state=changed)]))


def test_streaming_load_preserves_signed_fp64_labels_and_detects_tampering(tmp_path):
    matrix = sparse.diags([2., 3., 5.], format="csr")
    matrix_path = tmp_path / "matrix.npz"
    sparse.save_npz(matrix_path, matrix)
    payload = tmp_path / "carrier.npz"
    np.savez(payload, raw=np.arange(3), D=np.ones(3), xyz=np.eye(3), U=np.zeros(3), Q=np.zeros(3),
             goals=np.eye(3), protected=np.ones((3, 1)), rhs=np.empty((0, 3)), reference=np.empty((0, 3)))
    force = np.array([[1., -2., 3.], [-1., 2., -3.]])
    fields = dict(additional_rhs=force, additional_solution=force / matrix.diagonal(),
                  predictor_u=np.array([[1., 2., 3.]]), predictor_q=np.array([[-3., -2., -1.]]))
    shards = {name: write_array(tmp_path, "train", name, value) for name, value in fields.items()}
    manifest = row("B16", 2, operator=bank.native_operator_digest(matrix), state=key("train-state"))
    manifest["matrix"].update(bank.pin(matrix_path))
    witness = CholeskyBinding(matrix_fingerprint(matrix), key("factor"), key("recipe"), key("proof"),
                              2, (3, 3), 1.0, 0.0, 1e-11)
    manifest.update(seed=111, tasks=6, original_tasks=4, cholesky=asdict(witness),
                    payload=dict(name=payload.name, sha256=bank.sha(payload)), array_shards=shards)
    path = tmp_path / "BANK.json"
    bank.put(path, dict(schema=bank.STREAMING_SCHEMA, families=[manifest]))

    family, = bank.load_family(path, "train")
    assert isinstance(family.additional_rhs, np.memmap) and not family.additional_rhs.flags.writeable
    rhs, exact = family.sample_batch([4, 5, 1, 0])
    np.testing.assert_array_equal(rhs[:2], force)
    np.testing.assert_allclose((matrix @ exact.T).T, rhs)
    np.testing.assert_array_equal(family.sample_state(4)[0], [1., 2., 3.])
    np.testing.assert_array_equal(family.sample_state(5)[0], [0., 0., 0.])
    del family

    corrupt = tmp_path / shards["additional_rhs"]["name"]
    with corrupt.open("ab") as stream:
        stream.write(b"altered")
    with pytest.raises(ValueError, match="Exact source bytes changed"):
        list(bank.load_family(path, "train"))


def test_ritz_bank_uses_full_original_action_and_reports_global_defect():
    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(90, 3))
    raw = np.arange(len(xyz))
    matrix = sparse.diags(np.linspace(.5, 8., len(xyz)), format="csr")
    targets, proof = spectral_teachers(matrix, xyz, raw, 1. / np.sqrt(matrix.diagonal()))
    assert targets.shape == (6, len(xyz))
    np.testing.assert_allclose(targets @ (matrix @ targets.T), np.eye(6), atol=1e-13)
    np.testing.assert_allclose(proof["ritz_values"], np.ones(6), atol=1e-13)
    assert max(proof["full_equilibrated_absolute_ritz_defect"]) < 1e-13
