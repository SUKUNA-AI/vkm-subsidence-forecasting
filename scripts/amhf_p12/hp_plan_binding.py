"""Bind a qualified HP preparation receipt to the native trainer's loader.

The adapter opens no vectors and performs no model operations. A cursor is a
count of applied updates in one frozen plan. Only the trainer's durable
checkpoint can commit that count.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from scripts.amhf_p12 import hp_coverage as coverage, native_bank as bank
from scripts.amhf_p12.hp_checkpoint import CHECKPOINT_STEP, matches_selected_checkpoint
from scripts.amhf_p12.hp_goal_replay import replay_entries
from scripts.amhf_p12.hp_prepare_data import AUDIT_WINDOWS, SCHEMA as PREPARED_SCHEMA, audit_plan
from scripts.amhf_p12.hp_storage import MODEL_STAGES, STRICT_LIMIT
from scripts.amhf_p12.hp_training_window import RECIPE_FIELDS
from scripts.amhf_p12.sampling import HIERARCHICAL_REVISION, PROTECTED_TRAIN_CARRIERS


PLAN_SCHEMA = "vkm.amhf.hp-representative-window/1"
CURSOR_SCHEMA = "vkm.amhf.hp-plan-cursor/1"
IDENTITY_FIELDS = (*RECIPE_FIELDS, "origin", "complexity", "direction", "lineage", "state_sha256")
ALTERNATIVE_AUDIT_WINDOWS = (64, 256, 512)


@dataclass(frozen=True)
class HPPlanCursor:
    plan_sha256: str
    next_update: int
    presentations: int
    unique_parents: int
    terminal: bool

    def as_dict(self):
        return {"schema": CURSOR_SCHEMA, **asdict(self)}


@dataclass(frozen=True)
class BoundHPPlan:
    order: tuple[tuple[tuple[int, tuple[int, ...]], ...], ...]
    plan_sha256: str
    prepared_sha256: str
    audit_sha256: str
    schedule_sha256: str
    full_bank_recipes: int
    full_bank_parents: int
    _prefix: tuple[tuple[int, int], ...]
    plan_path: Path | None = None
    coverage_ref: tuple[Path, str] | None = None

    def cursor(self, next_update=0):
        """Describe a completed prefix, including the terminal offset."""
        if type(next_update) is not int or not 0 <= next_update <= len(self.order):
            raise ValueError("HP checkpoint cursor is outside the bound plan")
        presentations, unique_parents = self._prefix[next_update]
        return HPPlanCursor(self.plan_sha256, next_update, presentations, unique_parents,
                            next_update == len(self.order))

    def restore_cursor(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Expected an HP checkpoint cursor mapping")
        cursor = self.cursor(payload.get("next_update"))
        expected = cursor.as_dict()
        if (payload.keys() != expected.keys()
                or any(type(payload[key]) is not type(value) or payload[key] != value
                       for key, value in expected.items())):
            raise ValueError("HP checkpoint cursor differs from the exact committed prefix")
        return cursor

    def advance(self, cursor):
        current = self.restore_cursor(cursor.as_dict())
        if current.terminal:
            raise ValueError("The fixed HP training plan is exhausted")
        return self.cursor(current.next_update + 1)

    def coverage_at(self, next_update):
        cursor = self.cursor(next_update)
        return dict(population_scope="FOCUSED_SUBSET", optimizer_updates=cursor.next_update,
                    presentations=cursor.presentations, unique_recipes=cursor.presentations,
                    unique_parents=cursor.unique_parents, planned_updates=len(self.order),
                    planned_presentations=self._prefix[-1][0], planned_parents=self._prefix[-1][1],
                    full_bank_recipes=self.full_bank_recipes, full_bank_parents=self.full_bank_parents)


def _read_pinned(path, digest, label):
    content = Path(path).read_bytes()
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"{label} SHA-256 differs")
    result = json.loads(content)
    if not isinstance(result, dict):
        raise ValueError(f"{label} must be a JSON object")
    return result


def _expected_audit(plan, window_updates, published=None):
    primary = audit_plan(plan, window_updates)
    quota_config = plan["focus"].get("quota_config")
    if quota_config is None:
        primary.pop("quota_config", None)
        return primary
    primary.setdefault("quota_config", quota_config)
    # Old R1 receipts predate the added 128-update diagnostic. The R2 monitor
    # contract always requires all windows of the current preparation revision.
    formats = AUDIT_WINDOWS if plan.get("monitor") or str(128) in (published or {}) else ALTERNATIVE_AUDIT_WINDOWS
    alternatives = {}
    for size in formats:
        if size != window_updates:
            alternative = audit_plan(plan, size)
            alternative.setdefault("quota_config", quota_config)
            alternatives[str(size)] = alternative
    return {**primary, "alternative_window_audits": alternatives}


def _check_stage(family, index, planned, eligible):
    if type(index) is not int or index not in eligible:
        raise ValueError("The HP plan names a parent root or an ineligible recipe index")
    actual = family.sample_metadata(index)
    stage, proof = actual["stage"], actual["stage_certificate"]
    closure = proof["original_closure_stage_relative"]
    if (actual["split"] != "train" or actual["eligible_for_training"] is not True
            or actual["carrier"] in PROTECTED_TRAIN_CARRIERS or type(stage) not in (int, str)
            or stage not in (*bank.SOLVER_STAGES, *MODEL_STAGES) or not actual["stage_id"]
            or proof["resolved"] is not True
            or type(closure) not in (float, int) or not 0 <= closure < STRICT_LIMIT):
        raise ValueError("The HP plan names a recipe outside the strict TRAIN stage contract")
    expected = {key: actual[key] for key in IDENTITY_FIELDS if key in actual}
    expected["operator_id"] = family.record["operator_id"]
    supplied = {key: planned[key] for key in (*IDENTITY_FIELDS, "operator_id") if key in planned}
    if (expected.keys() != supplied.keys()
            or any(type(supplied[key]) is not type(value) or supplied[key] != value
                   for key, value in expected.items())):
        raise ValueError("A planned HP recipe differs from its native loader identity")
    if stage in MODEL_STAGES:
        vector_row = family.hp_data.recipe(index)[1].get("vector_row")
        if type(vector_row) is not int or vector_row < 0:
            raise ValueError("A planned model-generated stage has no saved iterate")
    return expected


def _bind_batches(runs, records, *, batch_size, accumulation, resolve_family):
    resolved, parents = {}, set()
    order, prefix = [], [(0, 0)]
    presentations = 0
    for update in runs:
        if not 1 <= len(update) <= accumulation:
            raise ValueError("An HP update has an invalid number of microbatches")
        group = update[0]["loader_group"]
        if type(group) is not int or not 0 <= group < len(records):
            raise ValueError("Unknown HP loader group")
        if group not in resolved:
            family = resolve_family(group)
            if (family.hp_data is None or family.record != records[group]
                    or family.record["split"] != "train"
                    or family.record["family"] in PROTECTED_TRAIN_CARRIERS):
                raise ValueError("HP loader group differs from the exact TRAIN manifest")
            resolved[group] = family, family.supervised_indices()
        family, eligible = resolved[group]
        micros = []
        for batch in update:
            indices = tuple(batch["indices"])
            if (type(batch["loader_group"]) is not int or batch["loader_group"] != group
                    or not 1 <= len(indices) <= batch_size):
                raise ValueError("An HP microbatch must use one bound operator and fit its batch size")
            for index, recipe in zip(indices, batch["recipes"], strict=True):
                _check_stage(family, index, recipe, eligible)
                parents.add(recipe["parent_id"])
            micros.append((group, indices))
            presentations += len(indices)
        order.append(tuple(micros))
        prefix.append((presentations, len(parents)))
    return tuple(order), tuple(prefix)


def load_hp_plan(prepared_path, prepared_sha256, *, bank_sha256, incumbent_sha256,
                 batch_size, accumulation, resolve_family, bank_path=None, sampler_seed=None):
    """Check one R1 prepared plan against independently pinned trainer inputs.

    The resolver must return the actual NativeFamily at the trainer's
    original TRAIN-loader ordinal. Supply bank_path if the trainer loads
    from an independent path or the bank was relocated since preparation.
    """
    if any(type(size) is not int or size < 1 for size in (batch_size, accumulation)):
        raise ValueError("HP microbatch and accumulation sizes must be positive integers")
    if not matches_selected_checkpoint(incumbent_sha256):
        raise ValueError("HP fine-tuning requires the frozen selected incumbent")
    prepared = _read_pinned(prepared_path, prepared_sha256, "HP PREPARED")
    try:
        if (prepared["schema"] != PREPARED_SCHEMA
                or prepared["status"] not in ("PLAN_READY_NOT_TRAINING_READY", "PARTIAL_PLAN")
                or type(prepared["optimizer_updates"]) is not int or prepared["optimizer_updates"] != 0
                or prepared["bank"]["sha256"] != bank_sha256
                or prepared["checkpoint"]["sha256"] != incumbent_sha256):
            raise ValueError("HP preparation does not bind the exact bank and incumbent")
        plan_pin, audit_pin = prepared["training_plan"], prepared["window_audit"]
        plan = _read_pinned(plan_pin["path"], plan_pin["sha256"], "HP TRAINING_PLAN")
        if sampler_seed is not None and (type(plan.get("seed")) is not int or plan["seed"] != sampler_seed):
            raise ValueError("The HP training plan sampler seed differs from the R2 launch contract")
        audit = _read_pinned(audit_pin["path"], audit_pin["sha256"], "HP WINDOW_AUDIT")
        source_path = prepared["bank"]["path"] if bank_path is None else bank_path
        source = _read_pinned(source_path, bank_sha256, "HP TRAIN bank")
        if (source["schema"] != bank.HP_SCHEMA or source["status"] != "DATA_ONLY"
                or source["no_field_targets"] is not True):
            raise ValueError("HP training requires the exact DATA-ONLY TRAIN view")
        bank.validate_split(source)
        coverage = plan["coverage"]
        schedule = coverage["schedule_sha256"]
        if (plan["schema"] != PLAN_SCHEMA or plan["bank"] != prepared["bank"]
                or plan["frozen_checkpoint"] != prepared["checkpoint"]
                or plan["frozen_checkpoint_step"] != CHECKPOINT_STEP
                or plan["sampler_revision"] != HIERARCHICAL_REVISION
                or plan["goal_replay"] != prepared["goal_index"]
                or plan["incoming_cursor"] is not None or plan["replay_percent"] != 0
                or plan["batch_size"] != batch_size or plan["accumulation"] != accumulation
                or coverage["bank_sha256"] != bank_sha256
                or coverage["revision"] != HIERARCHICAL_REVISION
                or coverage["batch_size"] != batch_size or coverage["accumulation"] != accumulation
                or coverage["cycle"] != plan["cycle"]
                or re.fullmatch(r"[a-f0-9]{64}", schedule) is None
                or coverage["total_updates"] != plan["scheduled_updates"]
                or coverage["next_cursor"] != dict(revision=HIERARCHICAL_REVISION,
                                                   schedule_sha256=schedule,
                                                   update_offset=plan["scheduled_updates"])):
            raise ValueError("HP plan does not bind the full focused schedule and trainer settings")
        if plan["goal_replay"] is not None:
            goal = plan["goal_replay"]
            replay_entries(_read_pinned(goal["path"], goal["sha256"], "HP GOAL_INDEX"), bank_sha256)
        records = source["families"]
        full_recipes = sum(row["tasks"] - row["parent_tasks"] for row in records)
        full_parents = sum(row["parent_tasks"] for row in records)
        if full_recipes != audit["full_bank_recipes"] or full_parents != audit["full_bank_parents"]:
            raise ValueError("HP coverage denominators disagree with the full TRAIN inventory")
        order, prefix = _bind_batches(plan["window"], records, batch_size=batch_size,
                                      accumulation=accumulation, resolve_family=resolve_family)
        if (_expected_audit(plan, audit["window_updates"], audit.get("alternative_window_audits")) != audit
                or prepared["selected_recipes"] != audit["unique_recipes"]
                or prepared["selected_parents"] != audit["unique_parents"]
                or prepared["quota_deficits"] != audit["quota_deficits"]):
            raise ValueError("HP planned coverage does not match the pinned audit")
        source_coverage = prepared.get("coverage_ledger")
        coverage_ref = ((Path(source_coverage["path"]), source_coverage["sha256"])
                        if source_coverage is not None else None)
        return BoundHPPlan(order, plan_pin["sha256"], prepared_sha256, audit_pin["sha256"],
                           schedule, full_recipes, full_parents, prefix, Path(plan_pin["path"]), coverage_ref)
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise ValueError("Malformed HP preparation, plan, audit or loader binding") from error


class HPCheckpointCoverage:
    """A fixed TRAIN plan projected locally from its authoritative last.pt."""

    REVISION = "HP_COVERAGE_CHECKPOINT_V1"
    PROJECTION_NAME = "RUNTIME_COVERAGE_LEDGER.json"
    PARENT_FIELD = "hp_coverage_projected_checkpoint_sha256"

    @classmethod
    def from_plan(cls, bound, output):
        if bound is None or bound.coverage_ref is None:
            return None
        return cls(bound, output)

    def __init__(self, bound, output):
        self.bound = bound
        self.path = Path(output) / self.PROJECTION_NAME
        self.plan = _read_pinned(bound.plan_path, bound.plan_sha256, "HP TRAINING_PLAN")
        source_path, self.seed_sha256 = bound.coverage_ref
        if self.path.resolve() == source_path.resolve():
            raise ValueError("HP checkpoint coverage requires a separate run-local ledger")
        self.seed = _read_pinned(source_path, self.seed_sha256, "HP prepared coverage ledger")
        if self.seed.get("schema") != coverage.SCHEMA:
            raise ValueError("HP prepared coverage has an incompatible schema")
        if self.seed["committed"]["presentations"] != 0 or self.seed["commits"]:
            raise ValueError("The fixed HP checkpoint projection currently requires an empty coverage seed")
        if "identity_revision" not in self.seed:
            self.seed = coverage.rebind_empty_ledger(self.seed, self.plan)
        expected = coverage.new_ledger(self.plan)
        for key in ("identity_revision", "bank", "policy", "plan_identity", "planned", "progress", "committed"):
            if self.seed.get(key) != expected[key]:
                raise ValueError("HP prepared coverage does not match the exact zero-actual plan")
        self.identity = expected["plan_identity"]
        self.projected_update = 0
        self.pending = []
        self.retained = {}

    def configuration(self):
        return dict(hp_coverage_revision=self.REVISION, hp_coverage_plan_identity=self.identity,
                    hp_coverage_seed_sha256=self.seed_sha256)

    def observe_microbatch(self, offset, micro, group, indices, family):
        """Read identity from the executed operator and actual input indices."""
        planned = self.plan["window"][offset][micro]
        if (type(group) is not int or group != planned["loader_group"] or indices != planned["indices"]
                or any(type(index) is not int for index in indices)):
            raise ValueError("Observed HP microbatch does not match the fixed plan")
        eligible = family.supervised_indices()
        actual = []
        for index, recipe in zip(indices, planned["recipes"], strict=True):
            metadata = _check_stage(family, index, recipe, eligible)
            actual.append({**recipe, **metadata})
        return dict(loader_group=group, indices=list(indices), recipes=actual)

    def completed(self, next_update, actual):
        """Called only after both optimizer and scheduler complete."""
        if (next_update != self.projected_update + len(self.pending) + 1
                or actual != self.plan["window"][next_update - 1]):
            raise ValueError("Completed HP update is not the next exact observed update")
        self.pending.append(actual)

    def checkpoint_fields(self, next_update):
        if next_update != self.projected_update + len(self.pending):
            raise ValueError("HP checkpoint cursor disagrees with observed completed updates")
        ledger = self._read_projection()
        if ledger["progress"]["update_offset"] != self.projected_update:
            raise ValueError("Run-local HP coverage advanced or disappeared before checkpoint")
        if self.projected_update:
            self._matching_receipt(ledger, self.retained["hp_coverage_boundary"],
                                   self.retained[self.PARENT_FIELD])
        if not self.pending:
            return self.retained
        commit_id = f"{self.bound.plan_sha256}:{self.projected_update}:{next_update}"
        actual = deepcopy(self.pending)
        return dict(hp_coverage_boundary=coverage.actual_boundary(self.plan, update_start=self.projected_update,
                                                                  actual_updates=actual, commit_id=commit_id,
                                                                  identity=self.identity),
                    hp_coverage_actual_updates=actual)

    def _read_projection(self):
        ledger = coverage.load(self.path) if self.path.exists() else self.seed
        if (ledger.get("identity_revision") != coverage.IDENTITY_REVISION
                or ledger.get("plan_identity") != self.identity
                or ledger.get("bank") != self.seed["bank"] or ledger.get("policy") != self.seed["policy"]):
            raise ValueError("Run-local HP coverage belongs to a different plan or bank")
        projected = ledger["progress"]["update_offset"]
        expected = self.bound.cursor(projected)
        progress = ledger["progress"]["cursor"]
        committed = ledger["committed"]
        if (type(progress["update_offset"]) is not int or progress["update_offset"] != projected
                or progress["schedule_sha256"] != self.bound.schedule_sha256
                or progress["revision"] != self.plan["coverage"]["revision"]
                or committed["presentations"] != expected.presentations
                or committed["unique_recipe_count"] != expected.presentations
                or len(committed["parents"]) != expected.unique_parents):
            raise ValueError("Run-local HP coverage disagrees with its exact cursor prefix")
        return ledger

    def _matching_receipt(self, ledger, boundary, *accepted_shas):
        if not ledger["commits"]:
            raise ValueError("Run-local HP coverage lacks a durable receipt")
        receipt = ledger["commits"][-1]
        if (any(receipt[key] != boundary[key]
                for key in ("commit_id", "plan_identity", "payload_sha256", "update_start", "update_end"))
                or receipt["checkpoint_sha256"] not in accepted_shas
                or receipt["checkpoint_plan_sha256"] != self.bound.plan_sha256):
            raise ValueError("Run-local HP coverage receipt differs from the durable checkpoint")
        return receipt

    def recover(self, checkpoint_path, checkpoint_sha, checkpoint):
        """Verify and catch up the projection before advancing last.pt again."""
        cursor = self.bound.restore_cursor(checkpoint["hp_plan_cursor"])
        ledger = self._read_projection()
        projected = ledger["progress"]["update_offset"]
        if projected > cursor.next_update:
            raise ValueError("Run-local HP coverage is ahead of the checkpoint cursor")
        boundary = checkpoint.get("hp_coverage_boundary")
        actual = checkpoint.get("hp_coverage_actual_updates")
        carried_sha = checkpoint.get(self.PARENT_FIELD)
        if cursor.next_update == 0:
            if boundary is not None or actual is not None or carried_sha is not None or ledger["commits"]:
                raise ValueError("A zero-step HP checkpoint cannot attest committed coverage")
            return ledger

        if (not isinstance(boundary, dict) or type(actual) is not list
                or boundary.get("update_end") != cursor.next_update
                or boundary != coverage.actual_boundary(self.plan, update_start=boundary["update_start"],
                                                         actual_updates=actual, commit_id=boundary["commit_id"],
                                                         identity=self.identity)):
            raise ValueError("HP checkpoint lacks the exact observed coverage boundary")
        if carried_sha is not None and (
                type(carried_sha) is not str or re.fullmatch(r"[a-f0-9]{64}", carried_sha) is None):
            raise ValueError("HP checkpoint has an invalid projected predecessor SHA")
        if projected < cursor.next_update:
            if projected != boundary["update_start"]:
                raise ValueError("Run-local HP coverage is behind the checkpoint's recoverable range")
            if not self.path.exists():
                coverage.save_atomic(self.path, self.seed)
            ledger, receipt = coverage.commit_completed_atomic(
                self.path, self.plan, plan_path=self.bound.plan_path, update_start=projected,
                update_end=cursor.next_update, actual_updates=actual, commit_id=boundary["commit_id"],
                checkpoint_path=checkpoint_path, checkpoint_sha256=checkpoint_sha, identity=self.identity)
        else:
            receipt = self._matching_receipt(ledger, boundary, checkpoint_sha, carried_sha)
        self.projected_update = cursor.next_update
        self.pending.clear()
        self.retained = dict(hp_coverage_boundary=deepcopy(boundary), hp_coverage_actual_updates=deepcopy(actual))
        self.retained[self.PARENT_FIELD] = receipt["checkpoint_sha256"]
        return ledger
