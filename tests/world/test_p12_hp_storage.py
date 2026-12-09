"""HP parent, stage and view custody through the existing native loader."""

from dataclasses import asdict
from hashlib import sha256
from os.path import samefile

import numpy as np
import pytest
from scipy import sparse

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12 import hp_checkpoint
from scripts.amhf_p12.hp_storage import HPBankWriter, ParentCandidate
from vkm_world.representations.world0.solver_capability import CholeskyBinding, matrix_fingerprint


def key(value):
    return sha256(value.encode()).hexdigest()


def source(root):
    matrix = sparse.diags([2., 4., 8.], format="csr")
    matrix_path, payload = root / "operator.npz", root / "payload.npz"
    sparse.save_npz(matrix_path, matrix)
    np.savez(payload, raw=np.arange(3), D=np.ones(3), xyz=np.zeros((3, 3)),
             U=np.zeros(3), Q=np.zeros(3), goals=np.zeros((1, 3)), protected=np.ones((3, 1)),
             rhs=np.empty((0, 3)), reference=np.empty((0, 3)))
    witness = CholeskyBinding(matrix_fingerprint(matrix), key("factor"), key("recipe"), key("proof"),
                              10, matrix.shape, 1., 0., 1e-11)
    row = dict(family="B16", group=bank.FAMILY_GROUP["B16"], split="train", dt_s=10, clock_s=20, tasks=9,
               original_tasks=0, parent_tasks=1, solver_stages=list(bank.SOLVER_STAGES),
               matrix=dict(bank.pin(matrix_path), matrix_digest=bank.native_operator_digest(matrix)),
               state={"sha256": key("state")}, cholesky=asdict(witness),
               payload={"name": payload.name, "sha256": bank.sha(payload)})
    # The protected control deliberately references no readable vector payload.
    dev = dict(row, family="B08", group=bank.FAMILY_GROUP["B08"], split="dev",
               matrix={"matrix_digest": key("dev-operator")}, state={"sha256": key("dev-state")},
               payload={"name": "unavailable.npz", "sha256": key("unavailable")})
    manifest = root / "SOURCE.json"
    bank.put(manifest, dict(schema=bank.TYPED_SCHEMA, families=[row, dev]))
    return manifest, bank.read(manifest)["families"][0], matrix


def parent(matrix, d, *, layer="CORE", stages=None, **extra):
    target = np.asarray(d, dtype=np.float64)
    meta = dict(status="STRICT_TEACHER", certificate={}, layer=layer,
                origin="manufactured", generator="synthetic", seed=1)
    return ParentCandidate(matrix @ target, target, meta, stages=stages, **extra)


def test_hp_views_dedup_and_stream_original_stage(tmp_path, monkeypatch):
    checkpoint_sha = key("synthetic checkpoint")
    commitment = key(f"AMHF-HP-R1/selected/{hp_checkpoint.CHECKPOINT_STEP}:{checkpoint_sha}")
    monkeypatch.setattr(hp_checkpoint, "CHECKPOINT_COMMITMENT", commitment)
    source_path, row, matrix = source(tmp_path)
    root = tmp_path / "bank"
    core = parent(matrix, [1., 2., 3.], stages={"protected": np.zeros(3), 4: np.array([.5, 1., 1.5]),
                                                48: np.array([1., 2., 3.])})
    extended = parent(matrix, [-1., 2., 3.], layer="EXTENDED")
    diagnostic = ParentCandidate(np.array([2., 4., 8.]), None,
                                 dict(origin="low-amplitude", status="RESIDUAL_ONLY", certificate={}))
    with HPBankWriter(root, source_path, configuration={"seed": 1}, shard_rows=2) as writer:
        receipt = writer.commit_family(row, [core, parent(matrix, [3., 6., 9.]), extended, diagnostic])
        assert receipt["candidates"] == 4
        assert receipt["row"]["parent_tasks"] == 2
        core_view = writer.snapshot(layers=["CORE"])
        train, = bank.load_family(core_view, "train")
        assert train.task_count == 3
        assert not list(bank.load_family(core_view, "dev"))
        parent_id = train.sample_metadata(0)["parent_id"]
        old_refs = [dict(x) for x in receipt["row"]["hp_shards"]]

    with HPBankWriter(root, source_path, configuration={"seed": 1}, shard_rows=2) as writer:
        assert writer.commit_family(row, None)["row"]["hp_shards"] == old_refs
        wrong_checkpoint = dict(checkpoint_sha256=key("wrong checkpoint"), checkpoint_step=28160)
        with pytest.raises(ValueError, match="exact frozen selected checkpoint"):
            writer.append_stages(row, [(parent_id, {"model_1": (np.ones(3) / 4, wrong_checkpoint)})])
        metadata = dict(checkpoint_sha256=checkpoint_sha, checkpoint_step=28160)
        writer.append_stages(row, [(parent_id, {"model_1": (np.ones(3) / 4, metadata)})])
        after_core_view = writer.snapshot(layers=["CORE"])
        hard_view = writer.snapshot(layers=["HARD"])
        final = writer.finish()
    train, = bank.load_family(final, "train")
    assert train.task_count == 5
    assert train.record["stage_certificates"] == {"qualified": 3, "rejected": 1, "aliases": 0}
    found = {train.sample_solver_stage(i): i for i in range(train.task_count)
             if train.sample_solver_stage(i) is not None}
    assert set(found) == {"protected", 4, "model_1"}
    sample = found["model_1"]
    assert train.sample_parent_index(sample) == 0
    assert train.sample_metadata(sample)["parent_id"] == parent_id
    assert train.sample_metadata(sample)["layer"] == "HARD"
    assert train.sample_metadata(sample)["eligible_for_training"]
    assert not train.sample_metadata(0)["eligible_for_training"]
    b, dstar = train.sample(sample)
    np.testing.assert_array_equal(b, core.rhs)
    np.testing.assert_array_equal(dstar, core.teacher)
    np.testing.assert_array_equal(train.sample_cached_iterate(sample), np.ones(3) / 4)
    assert all(isinstance(a, np.memmap) and not a.flags.writeable for a in train.hp_data.maps.open.values())
    del train
    earlier, = bank.load_family(core_view, "train")
    assert earlier.task_count == 3
    core_after, = bank.load_family(after_core_view, "train")
    assert core_after.task_count == 3
    assert all(core_after.sample_metadata(i)["layer"] == "CORE" for i in core_after.supervised_indices())
    hard, = bank.load_family(hard_view, "train")
    assert hard.task_count == 2
    hard_index, = hard.supervised_indices()
    assert hard.sample_parent_index(hard_index) == 0
    assert hard.sample_metadata(hard_index)["layer"] == "HARD"
    assert hard.sample_metadata(hard_index)["parent_id"] == parent_id
    np.testing.assert_array_equal(hard.sample(hard_index)[0], core.rhs)
    assert not list(bank.load_family(final, "train", operator_keys={('B06', 10)}))
    residual_ref = bank.read(final)["diagnostic_index"]["residual_only"]
    diagnostic, = bank.read(root / residual_ref["name"])
    assert diagnostic["rhs_row"] == 0 and not diagnostic["eligible_for_training"]

    union = tmp_path / "union"
    with HPBankWriter(union, source_path, configuration={"seed": 1}) as writer:
        imported = writer.import_operator(root, row)
        union_manifest = writer.finish()
    assert imported["row"]["hp_shards"] == old_refs
    loaded, = bank.load_family(union_manifest, "train", operator_keys={('B16', 10)})
    assert loaded.sample_metadata(sample)["parent_id"] == parent_id
    # Release the read-only verification leases before corrupting the fixture.
    del loaded, earlier, core_after, hard

    shard = bank.read(root / old_refs[0]["name"])
    assert samefile(root / shard["arrays"]["rhs"]["name"], union / shard["arrays"]["rhs"]["name"])
    with (root / shard["arrays"]["rhs"]["name"]).open("ab") as stream:
        stream.write(b"altered")
    train, = bank.load_family(final, "train")
    with pytest.raises(ValueError, match="Exact source bytes changed"):
        train.sample(0)


def test_hp_rejects_protected_state_and_unqualified_strict_teacher(tmp_path):
    source_path, row, matrix = source(tmp_path)
    candidate = parent(matrix, [1., 2., 3.])
    candidate.metadata["state_sha256"] = key("dev-state")
    with HPBankWriter(tmp_path / "bank", source_path, configuration={}) as writer:
        with pytest.raises(ValueError, match="pre-origin state"):
            writer.commit_family(row, [candidate])
        candidate.metadata.pop("state_sha256")
        candidate.teacher *= 1.001
        with pytest.raises(ValueError, match="failed original operator readback"):
            writer.commit_family(row, [candidate])


def test_hp_restart_from_a_partial_operator_reuses_verified_shard(tmp_path):
    source_path, row, matrix = source(tmp_path)
    root = tmp_path / "bank"
    first = parent(matrix, [1., 2., 3.])
    second = parent(matrix, [1., -2., 3.])

    def interrupted():
        yield first
        raise RuntimeError("interrupted generator")

    with HPBankWriter(root, source_path, configuration={}, shard_rows=1) as writer:
        with pytest.raises(RuntimeError, match="interrupted generator"):
            writer.commit_family(row, interrupted())
    shard, = root.glob("HP_SHARD-*.json")
    previous = bank.pin(shard)
    assert not list(root.glob("HP_OPERATOR-*.json"))

    with HPBankWriter(root, source_path, configuration={}, shard_rows=1) as writer:
        with pytest.raises(ValueError, match="ended before an existing checkpoint"):
            writer.commit_family(row, [])
        result = writer.commit_family(row, [first, second])
        output = writer.finish()
    assert bank.pin(shard) == previous
    assert result["candidates"] == 2
    family, = bank.load_family(output, "train")
    np.testing.assert_array_equal(family.sample(1)[0], second.rhs)


def test_hp_arithmetic_holdback_filters_only_flagged_recovery_and_stages(tmp_path):
    source_path, row, matrix = source(tmp_path)
    baseline = parent(matrix, [1., 2., 3.])
    baseline.metadata["archive_parent_index"] = 42
    recovery = parent(matrix, [1., -2., 3.], layer="EXTENDED", stages={"protected": np.zeros(3)})
    recovery.metadata.update(archive_parent_index=42, recovery_receipt={"sha256": key("recovery")},
                             arithmetic_robustness="DIAGNOSTIC_PENDING")
    csv_path = tmp_path / "arithmetic.csv"
    csv_path.write_text("family,dt_s,operator_digest,v3_parent_index,original_fp64_pass,formal_teacher_status,"
                        "original_fp64_relative,compensated_below_threshold,compensated_full_relative\n"
                        f"B16,10,{row['matrix']['matrix_digest']},42,True,STRICT_TEACHER,1e-12,False,2e-10\n",
                        encoding="utf-8")
    root = tmp_path / "bank"
    with HPBankWriter(root, source_path, configuration={}, shard_rows=1) as writer:
        commit = writer.commit_family(row, [baseline, recovery])
        before = writer.snapshot()
        output = writer.finish(arithmetic_diagnostics=bank.pin(csv_path))
    family, = bank.load_family(before, "train")
    assert family.task_count == 3
    family, = bank.load_family(output, "train")
    assert family.task_count == 1
    np.testing.assert_array_equal(family.sample(0)[0], baseline.rhs)
    result = bank.read(output)
    assert result["arithmetic_holdback"]["excluded_strict_parents"] == 1
    assert family.record["hp_shards"] == commit["row"]["hp_shards"]
    diagnostic, = bank.read(root / result["diagnostic_index"]["exclusions"]["name"])
    assert diagnostic["admission"] == "STRICT_TEACHER"
    assert diagnostic["reason"] == "COMPENSATED_GE_STRICT_THRESHOLD"
    assert not diagnostic["eligible_for_training"]
