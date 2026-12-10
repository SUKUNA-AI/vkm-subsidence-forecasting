"""Committed cross-cycle HP coverage with checkpoint-authoritative publication.

Only exact observed batches in a durable trainer checkpoint can be published
by ``commit_completed_atomic``. Planning and offline simulation never publish
actual coverage.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

SCHEMA = "vkm.amhf.hp-coverage-ledger/1"
REVISION = "hp-cross-cycle-coverage/1"
IDENTITY_REVISION = 2
BOUNDARY_SCHEMA = "vkm.amhf.hp-coverage-boundary/1"
CURSOR_SCHEMA = "vkm.amhf.hp-plan-cursor/1"
DEFICIT_POLICY = "FILL_FROM_UNSEEN_BASE_THEN_REPORT_SHORTFALL"
PROTECTED = {"B08", "B20", "B23"}
RARE_TAGS = ("predictor", "small_parent", "small_stage", "hard", "goal", "interface_krylov")


def _encode(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("ascii")


def _digest(value):
    return sha256(_encode(value)).hexdigest()


def _identity_row(update):
    if any("recipe_id" not in row for batch in update for row in batch["recipes"]):
        raise ValueError("A coverage presentation is missing required recipe metadata")
    return [dict(loader_group=batch["loader_group"], indices=batch["indices"],
                 recipe_ids=[row["recipe_id"] for row in batch["recipes"]])
            for batch in update]


def _legacy_plan_identity(plan):
    """Read compatibility for an empty pre-checkpoint ledger only."""
    if plan.get("schema") != "vkm.amhf.hp-representative-window/1":
        raise ValueError("Coverage requires a registered HP representative window")
    coverage = plan["coverage"]
    identity = dict(bank_sha256=plan["bank"]["sha256"],
                    sampler_revision=plan["sampler_revision"], seed=plan["seed"], cycle=plan["cycle"],
                    batch_size=plan["batch_size"], accumulation=plan["accumulation"],
                    schedule_sha256=coverage["schedule_sha256"],
                    replay_percent=plan.get("replay_percent", 0),
                    goal_sha256=(plan.get("goal_replay") or {}).get("sha256"),
                    focus_request=plan.get("focus_request"),
                    updates=[_identity_row(update) for update in plan["window"]])
    return _digest(identity)


def _without_reference_paths(value):
    if isinstance(value, dict):
        return {key: _without_reference_paths(item) for key, item in value.items()
                if not (key == "path" and "sha256" in value)}
    if isinstance(value, list):
        return [_without_reference_paths(item) for item in value]
    return value


def _cursor_at(plan, local_offset):
    coverage = plan["coverage"]
    return dict(revision=coverage["revision"], schedule_sha256=coverage["schedule_sha256"],
                update_offset=coverage["offset"] + local_offset)


def plan_identity(plan):
    """Bind the whole verified semantic plan with type-preserving JSON."""
    if plan.get("schema") != "vkm.amhf.hp-representative-window/1":
        raise ValueError("Coverage requires a registered HP representative window")
    window, coverage = plan["window"], plan["coverage"]
    offset = coverage["offset"]
    if (type(window) is not list or type(offset) is not int or offset < 0
            or type(plan["scheduled_updates"]) is not int
            or plan["scheduled_updates"] != len(window)
            or type(plan["scheduled_presentations"]) is not int
            or type(plan["optimizer_updates"]) is not int or plan["optimizer_updates"] != 0
            or coverage["revision"] != plan["sampler_revision"]):
        raise ValueError("Invalid planned update counts, revision or offset")
    incoming = plan.get("incoming_cursor")
    if (incoming is None and offset != 0
            or incoming is not None and _encode(incoming) != _encode(_cursor_at(plan, 0))
            or _encode(coverage["next_cursor"]) != _encode(_cursor_at(plan, len(window)))):
        raise ValueError("Invalid planned incoming or terminal cursor")
    if sum(len(_update_rows(update)) for update in window) != plan["scheduled_presentations"]:
        raise ValueError("Planned presentation count differs from the exact window")
    return _digest(dict(identity_revision=IDENTITY_REVISION, plan=_without_reference_paths(plan)))


def _presentation(row):
    required = ("recipe_id", "parent_id", "operator_id", "origin", "stage", "stage_id", "carrier")
    if any(key not in row for key in required):
        raise ValueError("A coverage presentation is missing required recipe metadata")
    if (any(type(row[key]) is not str or not row[key] for key in required if key != "stage")
            or type(row["stage"]) not in (int, str) or row["stage"] == ""
            or row["carrier"] in PROTECTED):
        raise ValueError("Invalid or protected coverage presentation")
    tags = row.get("focus_tags", [])
    if (not isinstance(tags, list) or any(tag not in RARE_TAGS for tag in tags)
            or len(tags) != len(set(tags))):
        raise ValueError("Rare coverage requires explicit bounded focus tags")
    return dict(recipe_id=row["recipe_id"], parent_id=row["parent_id"],
                operator_id=row["operator_id"], origin=row["origin"], stage=str(row["stage"]),
                rare_tags=sorted(tags))


def _update_rows(update):
    if type(update) is not list or not update:
        raise ValueError("A coverage update requires nonempty physical microbatches")
    rows = []
    group = update[0]["loader_group"]
    for batch in update:
        indices, recipes = batch["indices"], batch["recipes"]
        if (type(batch["loader_group"]) is not int or batch["loader_group"] != group or group < 0
                or type(indices) is not list or type(recipes) is not list or not indices
                or len(indices) != len(recipes) or any(type(index) is not int or index < 0 for index in indices)):
            raise ValueError("Invalid loader group or indices for planned coverage")
        rows.extend(_presentation(row) for row in recipes)
    if len({row["operator_id"] for row in rows}) != 1:
        raise ValueError("A coverage update crosses a physical operator binding")
    return rows


def _empty_categories():
    return {name: dict(presentations={}, unique_recipes={})
            for name in ("operators", "origins", "stages", "rare_strata")}


def _empty_committed():
    return dict(status="NO_COMMITTED_PRESENTATIONS", presentations=0, unique_recipe_count=0,
                unique_recipes=[], parents={}, repeats=0, effective_parent_count=0.,
                categories=_empty_categories())


def _category_keys(row):
    yield "operators", row["operator_id"]
    yield "origins", row["origin"]
    yield "stages", row["stage"]
    for tag in row["rare_tags"]:
        yield "rare_strata", tag


def _planned_summary(plan):
    rows = [row for update in plan["window"] for row in _update_rows(update)]
    ids = [row["recipe_id"] for row in rows]
    parents = Counter(row["parent_id"] for row in rows)
    categories = _empty_categories()
    seen = set()
    for row in rows:
        new = row["recipe_id"] not in seen
        seen.add(row["recipe_id"])
        for category, key in _category_keys(row):
            counts = categories[category]
            counts["presentations"][key] = counts["presentations"].get(key, 0) + 1
            if new:
                counts["unique_recipes"][key] = counts["unique_recipes"].get(key, 0) + 1
    return dict(scheduled_updates=len(plan["window"]), scheduled_presentations=len(rows),
                unique_recipes=len(seen), unique_parents=len(parents), repeats=len(rows)-len(seen),
                max_presentations_per_parent=max(parents.values(), default=0), categories=categories)


def _initial_cursor(plan):
    coverage = plan["coverage"]
    incoming = plan.get("incoming_cursor")
    if incoming is not None:
        return deepcopy(incoming)
    return dict(revision=coverage["revision"], schedule_sha256=coverage["schedule_sha256"],
                update_offset=coverage["offset"])


def new_ledger(plan, *, previous=None, policy_revision=REVISION):
    """Bind a new plan while optionally carrying only prior committed coverage."""
    identity = plan_identity(plan)
    bank_sha = plan["bank"]["sha256"]
    policy = dict(revision=policy_revision, sampler_revision=plan["sampler_revision"],
                  focus_revision=(plan.get("focus_request") or {}).get("revision"))
    if previous is not None:
        _check_publishable(previous)
        if (previous.get("schema") != SCHEMA or previous["bank"]["sha256"] != bank_sha
                or previous["policy"] != policy):
            raise ValueError("Cannot carry coverage across a changed bank or policy")
        committed = deepcopy(previous["committed"])
        commits = deepcopy(previous["commits"])
        plans = deepcopy(previous["plans"])
    else:
        committed, commits, plans = _empty_committed(), [], []
    summary = dict(identity=identity, **_planned_summary(plan))
    if any(row["identity"] == identity for row in plans):
        raise ValueError("This plan is already bound to the coverage ledger")
    plans.append(summary)
    return dict(schema=SCHEMA, identity_revision=IDENTITY_REVISION, bank=dict(sha256=bank_sha), policy=policy,
                plan_identity=identity, plans=plans, planned=summary,
                progress=dict(update_offset=0, cursor=_initial_cursor(plan)),
                committed=committed, commits=commits,
                actual_scope="COMMITTED_UPDATES_ONLY; planned presentations are not actual coverage",
                rare_scope="explicit focus tags; an absent tag is not a negative measurement without classification",
                deficit_policy=DEFICIT_POLICY)


def rebind_empty_ledger(legacy, plan):
    """Rebind an exact legacy planned snapshot in memory, never its on-disk bytes."""
    if (legacy.get("schema") != SCHEMA or "identity_revision" in legacy
            or legacy["committed"] != _empty_committed() or legacy["commits"]):
        raise ValueError("Only a legacy empty coverage ledger can be rebound")
    old_identity = _legacy_plan_identity(plan)
    summary = dict(identity=old_identity, **_planned_summary(plan))
    if (legacy["plan_identity"] != old_identity or legacy["planned"] != summary
            or not legacy["plans"] or legacy["plans"][-1] != summary
            or legacy["bank"]["sha256"] != plan["bank"]["sha256"]
            or legacy["progress"] != dict(update_offset=0, cursor=_initial_cursor(plan))):
        raise ValueError("Legacy empty ledger does not match the explicitly supplied plan")
    result = deepcopy(legacy)
    identity = plan_identity(plan)
    result["identity_revision"] = IDENTITY_REVISION
    result["plan_identity"] = identity
    result["planned"]["identity"] = identity
    result["plans"][-1]["identity"] = identity
    return result


def preferences(ledger):
    """Read-only planning view; it never mutates the committed ledger."""
    if ledger.get("schema") != SCHEMA:
        raise ValueError("Unknown coverage ledger")
    _check_publishable(ledger)
    return dict(recipe_ids=frozenset(ledger["committed"]["unique_recipes"]),
                parent_counts=dict(ledger["committed"]["parents"]),
                max_recipe_repeats=0, parent_presentation_cap=None,
                deficit_policy=DEFICIT_POLICY)


def _apply(committed, rows):
    result = deepcopy(committed)
    seen = set(result["unique_recipes"])
    new_recipes = repeats = 0
    for row in rows:
        rid = row["recipe_id"]
        new = rid not in seen
        if new:
            seen.add(rid)
            new_recipes += 1
        else:
            repeats += 1
        result["presentations"] += 1
        result["parents"][row["parent_id"]] = result["parents"].get(row["parent_id"], 0) + 1
        for category, key in _category_keys(row):
            counts = result["categories"][category]
            counts["presentations"][key] = counts["presentations"].get(key, 0) + 1
            if new:
                counts["unique_recipes"][key] = counts["unique_recipes"].get(key, 0) + 1
    result["unique_recipes"] = sorted(seen)
    result["unique_recipe_count"] = len(seen)
    result["repeats"] += repeats
    total = result["presentations"]
    denominator = sum(count * count for count in result["parents"].values())
    result["effective_parent_count"] = total * total / denominator if denominator else 0.
    result["status"] = "COMMITTED_COVERAGE" if total else "NO_COMMITTED_PRESENTATIONS"
    return result, new_recipes, repeats


def _bound_actual(plan, update_start, actual_updates, commit_id, identity=None):
    if (type(commit_id) is not str or not commit_id.strip()
            or type(update_start) is not int or update_start < 0
            or type(actual_updates) is not list or not actual_updates):
        raise ValueError("A commit needs an ID and a nonempty actual update range")
    update_end = update_start + len(actual_updates)
    if update_end > len(plan["window"]):
        raise ValueError("Actual updates exceed the pinned plan")
    try:
        # Match batches, indices and all recipe metadata. JSON bytes preserve
        # distinctions such as 0 vs false and 48 vs "48".
        rows = [row for update in actual_updates for row in _update_rows(update)]
        if _encode(actual_updates) != _encode(plan["window"][update_start:update_end]):
            raise ValueError("Actual presentations differ from the pinned plan order or metadata")
    except (KeyError, TypeError) as error:
        raise ValueError("Malformed actual coverage microbatch") from error
    # A caller that already bound this exact plan object may pass its identity.
    # Durable commits still re-verify the plan's semantic bytes on every proof.
    identity = plan_identity(plan) if identity is None else identity
    boundary = dict(schema=BOUNDARY_SCHEMA, commit_id=commit_id, plan_identity=identity,
                    update_start=update_start, update_end=update_end)
    boundary["payload_sha256"] = _digest(dict(boundary=boundary, actual_updates=actual_updates))
    return boundary, rows


def actual_boundary(plan, *, update_start, actual_updates, commit_id, identity=None):
    """Build the trainer's evidence to write alongside actual batches in last.pt."""
    boundary, _ = _bound_actual(plan, update_start, actual_updates, commit_id, identity)
    return boundary


def _commit(ledger, plan, boundary, rows, proof=None):
    if (ledger.get("schema") != SCHEMA or ledger.get("identity_revision") != IDENTITY_REVISION
            or ledger["plan_identity"] != boundary["plan_identity"]):
        raise ValueError("Coverage ledger and current plan identity differ")
    commit_id = boundary["commit_id"]
    update_start, update_end = boundary["update_start"], boundary["update_end"]
    payload_sha256 = boundary["payload_sha256"]
    proof = {} if proof is None else proof
    for old in ledger["commits"]:
        if old["commit_id"] == commit_id:
            if (old["payload_sha256"] != payload_sha256
                    or any(old.get(key) != value for key, value in proof.items())
                    or (not proof and "checkpoint_sha256" in old)):
                raise ValueError("Commit ID was already used for a different payload or checkpoint")
            return ledger, dict(old, status="IDEMPOTENT_RETRY")
        if proof and old.get("checkpoint_sha256") == proof["checkpoint_sha256"]:
            raise ValueError("Checkpoint is already bound to another coverage commit")
    progress = ledger["progress"]
    start = dict(update_offset=update_start, cursor=_cursor_at(plan, update_start))
    if _encode(progress) != _encode(start):
        raise ValueError("Commit must resume at the exact uncommitted update offset and sampler cursor")
    committed, new_recipes, repeats = _apply(ledger["committed"], rows)
    cursor = _cursor_at(plan, update_end)
    if not proof:
        committed["status"] = "SIMULATED_COVERAGE"
    receipt = dict(commit_id=commit_id, plan_identity=ledger["plan_identity"],
                   update_start=update_start, update_end=update_end, payload_sha256=payload_sha256,
                   presentations=len(rows), new_recipes=new_recipes, repeats=repeats,
                   cursor=cursor, status="COMMITTED" if proof else "SIMULATED_ACTUAL", **proof)
    result = deepcopy(ledger)
    result["committed"] = committed
    result["commits"] = [*ledger["commits"], receipt]
    result["progress"] = dict(update_offset=update_end, cursor=cursor)
    return result, receipt


def commit_actual(ledger, plan, *, update_start, actual_updates, commit_id):
    """Simulate a coverage projection from explicit exact batches in memory."""
    boundary, rows = _bound_actual(plan, update_start, actual_updates, commit_id)
    return _commit(ledger, plan, boundary, rows)


def _check_publishable(document):
    if document.get("schema") != SCHEMA:
        return
    committed, receipts = document["committed"], document["commits"]
    if committed == _empty_committed() and not receipts:
        return
    if (document.get("identity_revision") != IDENTITY_REVISION or not receipts
            or committed["status"] != "COMMITTED_COVERAGE"
            or any(row["status"] != "COMMITTED" or not _is_sha(row.get("checkpoint_sha256"))
                   or not _is_sha(row.get("checkpoint_plan_sha256")) for row in receipts)):
        raise ValueError("Publishing actual coverage requires a durable checkpoint for every commit")


def _is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def save_atomic(path, ledger):
    """Publish a complete JSON snapshot; an old snapshot survives failures."""
    _check_publishable(ledger)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".partial", mode="w",
                                delete=False, encoding="utf-8") as stream:
            temporary = Path(stream.name)
            json.dump(ledger, stream, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load(path):
    with Path(path).open(encoding="utf-8") as stream:
        document = json.load(stream)
    if document.get("schema") != SCHEMA:
        raise ValueError("Unknown coverage ledger schema")
    _check_publishable(document)
    return document


class _exclusive:
    def __init__(self, path):
        self.path = Path(str(path) + ".lock")

    def __enter__(self):
        self.handle = self.path.open("a+b")
        self.handle.seek(0, os.SEEK_END)
        if not self.handle.tell():
            self.handle.write(b"\0")
            self.handle.flush()
        self.handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX)
        return self.handle

    def __exit__(self, *args):
        self.handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()


_PLAN_SEMANTICS = {}


def _checkpoint_proof(checkpoint_path, checkpoint_sha256, plan_path, plan, boundary, actual_updates):
    import torch

    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.name != "last.pt" or not _is_sha(checkpoint_sha256):
        raise ValueError("Coverage requires an exact SHA-256 of the durable trainer last.pt")
    raw_checkpoint = checkpoint_path.read_bytes()
    if sha256(raw_checkpoint).hexdigest() != checkpoint_sha256:
        raise ValueError("Coverage checkpoint SHA-256 differs")
    plan_bytes = Path(plan_path).read_bytes()
    plan_sha = sha256(plan_bytes).hexdigest()
    semantic = _PLAN_SEMANTICS.get(plan_sha)
    if semantic is None:
        # Content-addressed: the parsed semantics of exact bytes cannot change.
        semantic = _PLAN_SEMANTICS[plan_sha] = _digest(json.loads(plan_bytes))
    if semantic != _digest(plan):
        raise ValueError("Coverage plan bytes contain a different semantic plan")
    checkpoint = torch.load(BytesIO(raw_checkpoint), map_location="cpu", weights_only=True)
    end = boundary["update_end"]
    prefix = [row for update in plan["window"][:end] for row in _update_rows(update)]
    expected_cursor = dict(schema=CURSOR_SCHEMA, plan_sha256=plan_sha, next_update=end,
                           presentations=len(prefix), unique_parents=len({row["parent_id"] for row in prefix}),
                           terminal=end == len(plan["window"]))
    try:
        run = checkpoint["run_config"]
        complete_steps = checkpoint["cursor"]["completed_steps"]
        if (run["hp_plan_sha256"] != plan_sha or run["bank_sha256"] != plan["bank"]["sha256"]
                or run["hp_schedule_sha256"] != plan["coverage"]["schedule_sha256"]
                or type(complete_steps) is not int or complete_steps != _cursor_at(plan, end)["update_offset"]
                or _encode(checkpoint["hp_plan_cursor"]) != _encode(expected_cursor)
                or _encode(checkpoint["hp_coverage_boundary"]) != _encode(boundary)
                or _encode(checkpoint["hp_coverage_actual_updates"]) != _encode(actual_updates)
                or not all(isinstance(checkpoint[key], dict) for key in ("model", "optimizer", "scheduler", "rng"))):
            raise ValueError("Durable checkpoint does not attest the exact coverage boundary")
    except (KeyError, TypeError) as error:
        raise ValueError("Durable checkpoint lacks the exact coverage boundary") from error
    return dict(checkpoint_sha256=checkpoint_sha256, checkpoint_plan_sha256=plan_sha)


def commit_completed_atomic(path, plan, *, update_start, update_end, actual_updates, commit_id,
                            checkpoint_path, checkpoint_sha256, plan_path, identity=None):
    """Project one real checkpoint boundary into a separate atomic ledger."""
    boundary, rows = _bound_actual(plan, update_start, actual_updates, commit_id, identity)
    if type(update_end) is not int or boundary["update_end"] != update_end:
        raise ValueError("Coverage update_end differs from the actual range")
    path = Path(path).resolve()
    plan_path = Path(plan_path).resolve()
    if path in (plan_path, Path(checkpoint_path).resolve(), plan_path.with_name("COVERAGE_LEDGER.json")):
        raise ValueError("Coverage projection requires a separate runtime output path")
    proof = _checkpoint_proof(checkpoint_path, checkpoint_sha256, plan_path, plan, boundary, actual_updates)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive(path):
        current = load(path) if path.exists() else new_ledger(plan)
        result, receipt = _commit(current, plan, boundary, rows, proof)
        if receipt["status"] == "COMMITTED":
            save_atomic(path, result)
        return result, receipt
