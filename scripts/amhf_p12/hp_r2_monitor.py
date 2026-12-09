"""Bind and score the fixed COLD R2 TRAIN-only numerical monitor."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import math
import re

import numpy as np
import torch

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.hp_storage import MODEL_STAGES, STRICT_LIMIT
from scripts.amhf_p12.sampling import PROTECTED_TRAIN_CARRIERS
from scripts.amhf_p12.selection import describe


SCHEMA = "amhf.cold-r2.train-monitor/1"
SCORE_POLICY = "cold-r2-monitor-score/1"
TOP_K = 12
SCALE_FLOOR = 1e-12
ANCHOR_TOLERANCE = 1e-12
RECIPE_KEYS = ("carrier", "dt_s", "operator_sha256", "origin", "parent_id", "stage", "stage_id")
METRIC_KEYS = ("base_residual", "raw_residual", "guarded_residual",
               "base_energy", "raw_energy", "guarded_energy", "resolved_gain")
STAGES = (*bank.SOLVER_STAGES, *MODEL_STAGES)


@dataclass(frozen=True)
class MonitorDocument:
    bank_sha256: str
    monitor_sha256: str
    recipes: tuple
    excluded_parents: frozenset
    fit_bindings: dict
    bank_records: dict
    monitor_seed: int


@dataclass(frozen=True)
class BoundMonitor:
    document: MonitorDocument
    plan_sha256: str
    batches: tuple


def _is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _read_pinned(path, digest, label):
    content = Path(path).read_bytes()
    if not _is_sha(digest) or sha256(content).hexdigest() != digest:
        raise ValueError(f"{label} SHA-256 differs")
    value = json.loads(content)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _stage_order(seed, row, operator):
    return sha256(f"COLD-R2-MONITOR-STAGE|{seed}|{row['carrier']}|{row['stage']}|"
                  f"{operator}|{row['parent_id']}|{row['stage_id']}".encode("utf-8")).hexdigest()


def load_monitor(path, *, monitor_sha256, bank_path, bank_sha256):
    """Pin the exact monitor and its original immutable COMBINED bank."""
    monitor = _read_pinned(path, monitor_sha256, "COLD R2 monitor")
    source = _read_pinned(bank_path, bank_sha256, "COLD R2 bank")
    if (source.get("schema") != bank.HP_SCHEMA or source.get("status") != "DATA_ONLY"
            or source.get("no_field_targets") is not True or source.get("selected_layers") != ["CORE", "EXTENDED", "HARD"]
            or monitor.get("schema") != SCHEMA or monitor.get("source_split") != "train"
            or monitor.get("source_view") != "combined" or monitor.get("snapshot_sha256") != bank_sha256
            or monitor.get("status") != "PINNED_FIT_ALL_LINKS_METADATA"):
        raise ValueError("Monitor is outside the pinned COMBINED TRAIN binding")
    bank.validate_split(source)
    records = {row["operator_id"]: row for row in source["families"]}
    rows = tuple(monitor["monitor_recipes"])
    closure = [(row["operator_id"], row["parent_id"]) for row in monitor["fit_excluded_parents"]]
    excluded = frozenset(closure)
    bindings = {row["operator_id"]: row for row in monitor["fit_bindings"]}
    monitor_ops = {row["operator_id"] for row in rows}
    keys = [(row["operator_id"], row["parent_id"]) for row in rows]
    if (len(rows) != len(set(row["parent_id"] for row in rows)) or len(rows) != 120
            or len(monitor_ops) != 20 or len(records) != 30 or bindings.keys() != records.keys()
            or len(monitor["fit_bindings"]) != 30
            or monitor.get("monitor_count") != len(rows) or monitor.get("monitor_operator_links") != len(monitor_ops)
            or monitor.get("fit_operator_links") != len(records)
            or type(monitor.get("monitor_seed")) is not int
            or len(closure) != len(excluded) or not set(keys) <= excluded
            or any(operator not in records or not _is_sha(parent) for operator, parent in excluded)):
        raise ValueError("Monitor population or full parent exclusion closure differs")
    for operator, binding in bindings.items():
        record = records[operator]
        if (binding["operator_group"] != record["group"] or binding["carrier"] != record["family"]
                or binding["dt_s"] != record["dt_s"]
                or any(type(binding[key]) is not int or binding[key] <= 0
                       for key in ("fit_parents", "fit_eligible_stages"))):
            raise ValueError("A fit operator link differs from the native TRAIN bank")
    if any(monitor.get(total) != sum(binding[key] for binding in bindings.values())
           for total, key in (("fit_parent_count", "fit_parents"), ("fit_eligible_stage_count", "fit_eligible_stages"))):
        raise ValueError("The pinned fit inventory totals disagree")
    for row in rows:
        record = records[row["operator_id"]]
        index, parent_index = row["recipe_index"], row["parent_index"]
        stage = row["stage"]
        if (row["carrier"] in PROTECTED_TRAIN_CARRIERS or row["carrier"] != record["family"]
                or row["operator_group"] != record["group"] or row["dt_s"] != record["dt_s"]
                or row["operator_sha256"] != record["matrix"]["matrix_digest"]
                or type(index) is not int or not record["parent_tasks"] <= index < record["tasks"]
                or type(parent_index) is not int or not 0 <= parent_index < record["parent_tasks"]
                or not _is_sha(row["stage_id"]) or type(stage) not in (int, str) or stage not in STAGES
                or row["stage_order_sha256"] != _stage_order(monitor["monitor_seed"], row, row["operator_id"])):
            raise ValueError("A monitor recipe differs from its fixed TRAIN operator or stage")
    return MonitorDocument(bank_sha256, monitor_sha256, rows, excluded, bindings, records, monitor["monitor_seed"])


def _record(document, family):
    record = family.record
    operator = record["operator_id"]
    if (document.bank_records.get(operator) != record or record["split"] != "train"
            or record["family"] in PROTECTED_TRAIN_CARRIERS):
        raise ValueError("Native family differs from its pinned monitor bank record")
    return operator


def _stage_metadata(family, index):
    metadata = family.sample_metadata(index)
    if metadata is None or metadata.get("eligible_for_training") is not True or metadata.get("split") != "train":
        raise ValueError("Native monitor or fit plan named a parent root or an ineligible stage")
    proof = metadata.get("stage_certificate") or {}
    closure = proof.get("original_closure_stage_relative")
    if (metadata["carrier"] in PROTECTED_TRAIN_CARRIERS or type(metadata["stage"]) not in (int, str)
            or metadata["stage"] not in STAGES or not _is_sha(metadata["stage_id"])
            or not _is_sha(metadata["recipe_id"]) or proof.get("resolved") is not True
            or type(closure) not in (float, int) or not 0 <= closure < STRICT_LIMIT):
        raise ValueError("Native recipe lacks strict TRAIN stage qualification")
    return metadata


def eligible_fit_indices(document, family):
    """Apply the full closure before sampler or replay planning."""
    operator = _record(document, family)
    return tuple(index for index in family.supervised_indices()
                 if (operator, family.sample_metadata(index)["parent_id"]) not in document.excluded_parents)


def _bind_population(document, batches):
    withheld = defaultdict(set)
    reserved = defaultdict(list)
    for recipe in document.recipes:
        reserved[recipe["operator_id"]].append(recipe)
    for operator, parent in document.excluded_parents:
        withheld[operator].add(parent)
    operators = set()
    grouped = []
    monitor_recipe_ids = set()
    for batch in batches:
        family = batch.family
        operator = _record(document, family)
        if operator in operators:
            raise ValueError("Duplicate native monitor operator link")
        operators.add(operator)
        targets = {row["parent_id"]: row for row in reserved[operator]}
        fit = document.fit_bindings[operator]
        excluded_roots = set()
        for index in range(family.record["parent_tasks"]):
            root = family.sample_metadata(index)
            if root["parent_id"] in withheld[operator]:
                excluded_roots.add(root["parent_id"])
        if (excluded_roots != withheld[operator]
                or family.record["parent_tasks"] - len(excluded_roots) != fit["fit_parents"]):
            raise ValueError("Full excluded-parent closure no longer binds native roots")
        minima = {}
        fit_stages = 0
        for index in family.supervised_indices():
            metadata = family.sample_metadata(index)
            parent = metadata["parent_id"]
            if parent not in excluded_roots:
                fit_stages += 1
            if parent in targets:
                key = _stage_order(document.monitor_seed, metadata, operator)
                if parent not in minima or key < minima[parent]:
                    minima[parent] = key
        if fit_stages != fit["fit_eligible_stages"]:
            raise ValueError("The fit eligibility mask differs from pinned stage counts")
        for row in reserved[operator]:
            index = row["recipe_index"]
            actual = _stage_metadata(family, index)
            if (any(actual[key] != row[key] for key in RECIPE_KEYS)
                    or type(actual["stage"]) is not type(row["stage"])
                    or family.sample_parent_index(index) != row["parent_index"]
                    or minima.get(row["parent_id"]) != row["stage_order_sha256"]):
                raise ValueError("A pinned monitor recipe differs from actual native metadata")
            if actual["stage"] in MODEL_STAGES:
                stage = family.hp_data.recipe(index)[1]
                if type(stage.get("vector_row")) is not int or stage["vector_row"] < 0:
                    raise ValueError("A monitor model-generated recipe lacks its saved native iterate")
            monitor_recipe_ids.add(actual["recipe_id"])
        if reserved[operator]:
            grouped.append((batch, tuple(reserved[operator])))
    if operators != document.bank_records.keys():
        raise ValueError("The exact monitor binding requires every original TRAIN operator link")
    return tuple(grouped), monitor_recipe_ids


def bind_monitor(document, batches, bound_plan):
    """Prove disjointness against the exact sole TRAIN order on the same bank."""
    batches = tuple(batches)
    population, recipes = _bind_population(document, batches)
    excluded_ids = {parent for _, parent in document.excluded_parents}
    if not _is_sha(bound_plan.plan_sha256) or not bound_plan.order:
        raise ValueError("COLD R2 requires a pinned non-empty fixed TRAIN plan")
    for update in bound_plan.order:
        if not update:
            raise ValueError("A fixed TRAIN update must contain its bound microbatches")
        for group, indices in update:
            if type(group) is not int or not 0 <= group < len(batches) or not indices:
                raise ValueError("A fit plan names an unknown native loader group")
            family = batches[group].family
            legal = family.supervised_indices()
            for index in indices:
                if type(index) is not int or index not in legal:
                    raise ValueError("A fit plan names an ineligible native index")
                row = _stage_metadata(family, index)
                if row["parent_id"] in excluded_ids or row["recipe_id"] in recipes:
                    raise ValueError("A fit plan reintroduces an excluded monitor parent or recipe")
    return BoundMonitor(document, bound_plan.plan_sha256, population)


def _summaries(rows):
    if not rows:
        raise ValueError("The numerical monitor requires all its pinned rows")
    values = {}
    for key in METRIC_KEYS:
        entries = [row[key] for row in rows]
        if key == "resolved_gain":
            if not all(type(value) is bool for value in entries):
                raise ValueError("Guard usefulness requires native Boolean flags")
        elif any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in entries):
            raise ValueError("A monitor metric is negative or nonfinite")
        values[key] = np.asarray(entries, dtype=np.float64)
    stats = {key: describe(values[key]) for key in METRIC_KEYS if key != "resolved_gain"}
    tail_count = min(TOP_K, len(rows))
    stats["raw_residual"]["tail_mean"] = float(np.sort(values["raw_residual"])[-tail_count:].mean())
    baseline, guarded = values["base_residual"], values["guarded_residual"]
    gain = np.divide(baseline - guarded, baseline, where=baseline > 0, out=np.zeros_like(baseline))
    return dict(metrics=stats, raw_tail_count=tail_count, guarded_gain_fraction=describe(gain),
                guarded_useful_count=int(values["resolved_gain"].sum()),
                guarded_useful_fraction=float(values["resolved_gain"].mean()))


@torch.no_grad()
def evaluate_monitor(bound, model, *, batch_size=2, energy_trace=False):
    """Use actual native FP64 selection rows for each pinned stage, once."""
    if type(energy_trace) is not bool:
        raise ValueError("Monitor energy tracing is a Boolean diagnostic switch")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Monitor batch size must be a positive integer")
    previous_mode = model.training
    model.eval()
    measured, traced = {}, {}
    try:
        for batch, recipes in bound.batches:
            for start in range(0, len(recipes), batch_size):
                chunk = recipes[start:start + batch_size]
                indices = torch.tensor([row["recipe_index"] for row in chunk], dtype=torch.long)
                records = [] if energy_trace else None
                columns = (batch.selection_rows(model, indices, epoch=1) if records is None
                           else batch.selection_rows(model, indices, epoch=1, energy_trace=records))
                for key in METRIC_KEYS:
                    tensor = columns[key]
                    dtype = torch.bool if key == "resolved_gain" else torch.float64
                    if tensor.shape != (len(chunk),) or tensor.dtype != dtype:
                        raise ValueError("Numerical monitor requires native FP64 metric vectors")
                for offset, recipe in enumerate(chunk):
                    key = (recipe["operator_id"], recipe["recipe_index"])
                    measured[key] = {**recipe, **{name: columns[name][offset].item() for name in METRIC_KEYS}}
                    if records is not None:
                        traced[key] = dict(records[offset], chunk_start=start)
    finally:
        model.train(previous_mode)
    rows = [measured[row["operator_id"], row["recipe_index"]] for row in bound.document.recipes]
    extra = {}
    if energy_trace:
        extra["energy_trace"] = [traced[row["operator_id"], row["recipe_index"]] for row in bound.document.recipes]
    return dict(**extra, policy=SCORE_POLICY, monitor_sha256=bound.document.monitor_sha256,
                bank_sha256=bound.document.bank_sha256, plan_sha256=bound.plan_sha256,
                task_count=len(rows), batch_size=batch_size, goal_status="NO_QUALIFIED_MONITOR_GOALS",
                rows=rows, **_summaries(rows))


def monitor_anchor_mismatches(snapshot, initial):
    """Return exact cold-anchor mismatches for a failed repeat receipt."""
    mismatches = []
    for position, (current, anchor) in enumerate(zip(snapshot["rows"], initial["rows"], strict=True)):
        identity = {
            key: {"initial": anchor[key], "repeat": current[key]}
            for key in (*RECIPE_KEYS, "operator_id", "recipe_index")
            if current[key] != anchor[key]
        }
        anchors = {}
        for key in ("base_residual", "base_energy"):
            absolute = abs(current[key] - anchor[key])
            scale = max(abs(current[key]), abs(anchor[key]))
            if not math.isclose(current[key], anchor[key], rel_tol=ANCHOR_TOLERANCE, abs_tol=0.):
                anchors[key] = dict(initial=anchor[key], repeat=current[key], absolute=absolute,
                                    relative=absolute / scale if scale else None,
                                    relative_tolerance=ANCHOR_TOLERANCE)
        if identity or anchors:
            mismatches.append(dict(selection_position=position,
                                   operator_id=current.get("operator_id"),
                                   recipe_index=current.get("recipe_index"),
                                   recipe_id=current.get("recipe_id"),
                                   identity_differences=identity, anchor_differences=anchors))
    return mismatches


def score_monitor(snapshot, initial, *, best_score=None):
    """Score only the fixed TRAIN monitor against its cold initial normalization."""
    identity = ("policy", "bank_sha256", "monitor_sha256", "plan_sha256", "task_count", "batch_size")
    if any(snapshot[key] != initial[key] for key in identity):
        raise ValueError("Cold normalization belongs to another fixed monitor execution")
    if snapshot["policy"] != SCORE_POLICY:
        raise ValueError("Unknown cold monitor score policy")
    for current, anchor in zip(snapshot["rows"], initial["rows"], strict=True):
        if (any(current[key] != anchor[key] for key in (*RECIPE_KEYS, "operator_id", "recipe_index"))
                or any(not math.isclose(current[key], anchor[key], rel_tol=ANCHOR_TOLERANCE, abs_tol=0.)
                       for key in ("base_residual", "base_energy"))):
            raise ValueError("Cold monitor no longer has the same stages or FP64 anchors")
    actual, reference = _summaries(snapshot["rows"]), _summaries(initial["rows"])

    def relative(arm, metric):
        before = reference["metrics"][arm][metric]
        after = actual["metrics"][arm][metric]
        return 1. + (after - before) / max(before, SCALE_FLOOR)

    components = dict(
        raw_tail=sum(relative("raw_residual", key) for key in ("p95", "max", "tail_mean")) / 3.,
        guarded_energy=sum(relative("guarded_energy", key) for key in ("mean", "p95")) / 2.,
        guarded_usefulness=1. + reference["guarded_useful_fraction"] - actual["guarded_useful_fraction"],
    )
    score = sum(components.values()) / len(components)
    if not math.isfinite(score) or best_score is not None and not math.isfinite(best_score):
        raise ValueError("Cold monitor score must be finite")
    return dict(policy=SCORE_POLICY, score=score, components=components,
                improved=best_score is None or score < best_score - ANCHOR_TOLERANCE)
