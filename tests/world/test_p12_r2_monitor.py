from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from scripts.amhf_p12.hp_r2_monitor import (
    METRIC_KEYS, MonitorDocument, _stage_order, bind_monitor, eligible_fit_indices, evaluate_monitor,
    load_monitor, monitor_anchor_mismatches, score_monitor,
)


def digest(value):
    return f"{value:064x}"


class Family:
    def __init__(self):
        self.record = dict(operator_id=digest(1), split="train", family="B05", parent_tasks=3)
        common = dict(carrier="B05", split="train", dt_s=10, operator_sha256=digest(2), origin="prescribed_force")
        self.roots = [{**common, "parent_id": digest(num)} for num in (10, 11, 12)]
        self.rows = list(self.roots)
        for root, stage, number in ((0, 0, 0), (0, 4, 1), (1, 0, 2), (2, 0, 3)):
            self.rows.append({**self.roots[root], "eligible_for_training": True, "stage": stage,
                              "stage_id": digest(20 + number), "recipe_id": digest(30 + number),
                              "stage_certificate": dict(resolved=True, original_closure_stage_relative=1e-12)})

    def sample_metadata(self, index):
        return self.rows[index]

    def sample_parent_index(self, index):
        return (0, 0, 1, 2)[index - 3]

    def supervised_indices(self):
        return range(3, 7)


class Batch:
    def __init__(self, family):
        self.family = family
        self.raw = 2.
        self.dtype = torch.float64
        self.calls = []

    def selection_rows(self, model, ids, *, epoch, energy_trace=None):
        assert epoch == 1
        assert not model.training
        assert not torch.is_grad_enabled()
        self.calls.append(ids.tolist())
        if energy_trace is not None:
            energy_trace.extend({"row": int(i)} for i in ids)
        return {key: torch.full((len(ids),), True if key == "resolved_gain" else self.raw if key == "raw_residual" else 1.,
                                dtype=torch.bool if key == "resolved_gain" else self.dtype)
                for key in METRIC_KEYS} | {"guarded_surface_m": torch.full((len(ids),), 0.123)}


def fixture():
    family = Family()
    batch = Batch(family)
    operator = family.record["operator_id"]
    order = lambda index: _stage_order(99, family.rows[index], operator)
    target_index = min((3, 4), key=order)
    row = {**family.rows[target_index], "operator_id": operator, "recipe_index": target_index, "parent_index": 0,
           "stage_order_sha256": order(target_index)}
    excluded = frozenset((operator, digest(parent)) for parent in (10, 11))
    document = MonitorDocument(digest(60), digest(61), (row,), excluded,
                               {operator: dict(fit_parents=1, fit_eligible_stages=1)}, {operator: family.record}, 99)
    return document, batch, SimpleNamespace(plan_sha256=digest(62), order=(((0, (6,)),),))


def test_exclusion_closes_all_sibling_stages_and_related_parents():
    document, batch, plan = fixture()
    assert eligible_fit_indices(document, batch.family) == (6,)
    assert bind_monitor(document, [batch], plan).batches[0][1] == document.recipes
    for forbidden in (3, 4, 5):
        plan.order = (((0, (forbidden,)),),)
        with pytest.raises(ValueError, match="excluded monitor parent"):
            bind_monitor(document, [batch], plan)


def test_native_stage_and_full_fit_binding_tampering_are_rejected():
    document, batch, plan = fixture()
    bad = deepcopy(document)
    bad.recipes[0]["stage"] = "local"
    with pytest.raises(ValueError, match="actual native"):
        bind_monitor(bad, [batch], plan)
    bad = deepcopy(document)
    next(iter(bad.fit_bindings.values()))["fit_eligible_stages"] += 1
    with pytest.raises(ValueError, match="eligibility mask"):
        bind_monitor(bad, [batch], plan)
    batch.family.rows[document.recipes[0]["recipe_index"]]["stage_certificate"]["resolved"] = False
    with pytest.raises(ValueError, match="strict TRAIN"):
        bind_monitor(document, [batch], plan)


def test_monitor_uses_fp64_native_metrics_preserves_mode_and_scores_from_cold_initial():
    document, batch, plan = fixture()
    bound = bind_monitor(document, [batch], plan)
    model = torch.nn.Linear(1, 1).train()
    initial = evaluate_monitor(bound, model)
    assert model.training
    assert batch.calls == [[document.recipes[0]["recipe_index"]]]
    assert initial["goal_status"] == "NO_QUALIFIED_MONITOR_GOALS" and "guarded_surface_m" not in initial["rows"][0]
    assert initial["raw_tail_count"] == 1
    assert score_monitor(initial, initial)["score"] == 1.
    batch.raw = 1.
    improved = score_monitor(evaluate_monitor(bound, model), initial, best_score=1.)
    assert improved["improved"]
    assert improved["score"] == pytest.approx((0.5 + 1 + 1) / 3)
    current = evaluate_monitor(bound, model)
    current["rows"][0]["base_residual"] = 0.5
    mismatches = monitor_anchor_mismatches(current, initial)
    assert len(mismatches) == 1 and not mismatches[0]["identity_differences"]
    anchor = mismatches[0]["anchor_differences"]["base_residual"]
    assert anchor["initial"] == 1. and anchor["repeat"] == 0.5
    assert anchor["absolute"] == anchor["relative"] == 0.5
    with pytest.raises(ValueError, match="FP64 anchors"):
        score_monitor(current, initial)
    batch.dtype = torch.float32
    with pytest.raises(ValueError, match="native FP64"):
        evaluate_monitor(bound, model)
    assert model.training


def test_monitor_pin_detects_change_before_parsing(tmp_path):
    path = tmp_path / "monitor.json"
    path.write_text("changed bytes", encoding="utf-8")
    with pytest.raises(ValueError, match="monitor SHA-256"):
        load_monitor(path, monitor_sha256=digest(1), bank_path=path, bank_sha256=digest(2))


def test_monitor_energy_trace_is_optional_and_aligned_with_rows():
    document, batch, plan = fixture()
    bound = bind_monitor(document, [batch], plan)
    model = torch.nn.Linear(1, 1).train()
    plain = evaluate_monitor(bound, model)
    traced = evaluate_monitor(bound, model, energy_trace=True)
    assert "energy_trace" not in plain
    assert traced["energy_trace"] == [{"row": document.recipes[0]["recipe_index"], "chunk_start": 0}]
    assert {k: v for k, v in traced.items() if k != "energy_trace"} == plain
    assert monitor_anchor_mismatches(traced, plain) == []
    with pytest.raises(ValueError, match="Boolean"):
        evaluate_monitor(bound, model, energy_trace=1)


def test_base_energy_trace_reports_bit_identity_of_the_energy_pipeline():
    from scipy import sparse

    from scripts.amhf_p12.sparse_train import CSRAction, base_energy_trace

    matrix = sparse.csr_matrix([[4., -1., 0.], [-1., 4., -1.], [0., -1., 3.]])
    physics = SimpleNamespace(operator=CSRAction(matrix, torch.device("cpu"), symmetric=True))
    target = torch.tensor([[1., 2., 3.], [0.5, -1., 2.]], dtype=torch.float64)
    base = 0.25 * target
    rhs = physics.operator(target)
    records = base_energy_trace(physics, rhs, target, base)
    assert len(records) == 2
    error = (base - target).numpy()
    for i, record in enumerate(records):
        assert record["A_target_repeat_equal"] and record["A_error_repeat_equal"] and record["A_target_width1_equal"]
        assert float.fromhex(record["denominator"]) == pytest.approx(target[i].numpy() @ matrix @ target[i].numpy())
        assert float.fromhex(record["numerator"]) == pytest.approx(error[i] @ matrix @ error[i])
        assert record["width"] == 2 and len(record["target"]) == 16
    assert records[0]["target"] != records[1]["target"]
