from copy import deepcopy
import json

import pytest

from scripts.amhf_p12 import hp_analyze_bank as analytics


def _write(path, content):
    path.write_text(json.dumps(content), encoding="utf-8")
    return {"name": path.name, "sha256": analytics.sha(path)}


def _manifest(tmp_path, *, wrong_alias=False, alias_relative=1e-14):
    basis = dict(carrier="B06", split="train", lineage="g", operator_sha256="A", dt_s=2,
                 clock_s=3, state_sha256="S", origin="distributed", direction="patch")
    first = dict(basis, parent_id="p", vector_row=0, candidate_id="c1", status="STRICT_TEACHER",
                 direction_sketch=[1.] + [0.] * 95,
                 readback=dict(rhs_norm=.3, original_relative=5e-14, original_absolute=1.5e-14),
                 certificate=dict(refinement_iterations=2, stop_reason="ORIGINAL_STRICT"))
    repeat = dict(basis, candidate_id="c2", status="STRICT_TEACHER", storage_status="DUPLICATE",
                  duplicate_reason="EXACT_RHS", certificate=dict(rhs_norm=.3))
    unresolved = dict(basis, candidate_id="c3", status="RESIDUAL_ONLY", certificate=dict(rhs_norm=.3))
    certificate = dict(resolved=True, original_closure_stage_relative=1e-14, original_closure_parent_relative=1e-15,
                       stage_rhs_norm=.03, parent_rhs_norm=.3)
    model = dict(stage="model_1", stage_id="s2", parent_id="p", certificate=certificate)
    valid = dict(stage=4, stage_id="s1", parent_id="p", certificate=certificate, iterate_sha256="it")
    alias = dict(valid, stage=12, stage_id="s4", duplicate_of="s1",
                 certificate=dict(certificate, original_closure_stage_relative=alias_relative),
                 iterate_sha256="mismatch" if wrong_alias else valid["iterate_sha256"])
    unresolved_stage = dict(stage=48, stage_id="s3", parent_id="p",
                            certificate=dict(certificate, resolved=False, original_closure_stage_relative=1e-9))
    vector_path = tmp_path / "vectors.npy"
    vector_path.write_bytes(b"mock pinned vectors")
    array = dict(name=vector_path.name, sha256=analytics.sha(vector_path))
    shard = dict(operator_id="op", parents=[first, repeat, unresolved], stages=[alias, model, unresolved_stage],
                 arrays={"rhs": array})
    shard_ref = _write(tmp_path / "shard.json", shard)
    later_anchor_ref = _write(tmp_path / "later-anchor.json", dict(operator_id="op", stages=[valid], arrays={}))
    payload = _write(tmp_path / "carrier.json", {})
    matrix = _write(tmp_path / "matrix.json", {})
    row = dict(operator_id="op", family="B06", split="train", dt_s=2, group="g", payload=payload,
               matrix=dict(matrix, matrix_digest="A", path=str(tmp_path / "matrix.json")), hp_shards=[shard_ref],
               hp_stage_appends=[later_anchor_ref], parent_tasks=1, tasks=3,
               stage_certificates=dict(qualified=2, rejected=1, aliases=1))
    receipt = dict(operator_id="op", row=row, candidates=3)
    root = dict(schema=analytics.HP_SCHEMA, status="DATA_ONLY", families=[deepcopy(row)], cutoff_s=4,
                parent_tasks=1, total_train_tasks=3, operator_variants=1, training_parent_groups=["g"],
                split_manifest=dict(train=["op"], development=[], independent=[], protected=sorted(analytics.PROTECTED)),
                operator_receipts=[_write(tmp_path / "operator.json", receipt)], selected_layers=["CORE"])
    path = tmp_path / "BANK.json"
    _write(path, root)
    return path, vector_path


def test_hp_audit_keeps_dedup_and_stage_admission_separate(tmp_path):
    path, _ = _manifest(tmp_path)
    audit = analytics.hp_population(path, verify_arrays=True)
    assert (audit["offered_parents"], audit["strict_parents"], audit["admitted_parents"]) == (3, 2, 1)
    assert audit["duplicates_by_reason"] == {"EXACT_RHS": 1}
    assert audit["rhs_admission_bins"]["[0.1; 1)"]["admitted"]["count"] == 1
    assert audit["classical_recipe_catalog"] == {"4": 1, "12": 0, "48": 0}
    assert audit["aliased_stage_directions"] == 1
    assert audit["verified_stage_aliases"] == audit["forward_stage_aliases"] == 1
    assert audit["frozen_recipe_catalog"] == {"model_1": 1}
    assert audit["loader_recipe_count"] == 3
    assert audit["numerical_certificates"]["original_absolute_residual"]["max"] == 1.5e-14
    assert audit["numerical_certificates"]["normwise_backward_error"]["availability"]["count"] == 0
    assert audit["direction_effective_rank_by_operator"] == {"A": 1.}


def test_hp_audit_rejects_mismatched_canonical_iterate(tmp_path):
    path, _ = _manifest(tmp_path, wrong_alias=True)
    with pytest.raises(ValueError, match="same resolved parent and iterate"):
        analytics.hp_population(path)


def test_hp_audit_rejects_alias_at_closure_threshold(tmp_path):
    path, _ = _manifest(tmp_path, alias_relative=analytics.STRICT_LIMIT)
    with pytest.raises(ValueError, match="original-scale relative closure"):
        analytics.hp_population(path)


def test_hp_audit_keeps_core_roots_for_hard_stages(tmp_path):
    path, _ = _manifest(tmp_path)
    doc = analytics.read(path)
    doc["selected_layers"] = ["HARD"]
    doc["total_train_tasks"] = 2
    doc["supervised_recipes"] = 1
    doc["families"][0].update(hp_layer_policy="STAGE_AWARE", hp_layers=["HARD"], tasks=2,
                              stage_certificates=dict(qualified=1, rejected=0, aliases=0))
    _write(path, doc)
    audit = analytics.hp_population(path)
    assert audit["admitted_parents"] == 1
    assert audit["supervised_recipe_count"] == 1
    assert audit["classical_recipes"] == 0
    assert audit["verified_stage_aliases"] == 1
    assert audit["aliased_stage_directions"] == 0


def test_hp_audit_detects_changed_vector_and_manifest(tmp_path):
    path, vector = _manifest(tmp_path)
    vector.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="vector shard failed SHA"):
        analytics.hp_population(path, verify_arrays=True)
    doc = analytics.read(path)
    doc["families"][0]["tasks"] = 4
    _write(path, doc)
    with pytest.raises(ValueError, match="operator counts"):
        analytics.hp_population(path)


def test_sampler_report_is_bound_to_exact_bank(tmp_path):
    receipt = tmp_path / "sampler.json"
    _write(receipt, dict(bank_sha256="v3", hierarchical=dict(optimizer_updates=0)))
    with pytest.raises(ValueError, match="different bank manifest"):
        analytics.sampler(receipt, "r1")
