"""Committed cross-cycle HP coverage; planning alone never changes actual state.

The trainer-owned commit boundary is a contiguous range of completed plan
updates. A commit is validated against the pinned plan and atomically published
by ``commit_completed_atomic``. No model, optimizer, or numerical shard is used.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

SCHEMA = "vkm.amhf.hp-coverage-ledger/1"
REVISION = "hp-cross-cycle-coverage/1"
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


def plan_identity(plan):
    """Bind semantic order and identities, not host-local artifact paths."""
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


def _presentation(batch, row):
    required = ("recipe_id", "parent_id", "operator_id", "origin", "stage", "stage_id", "carrier")
    if any(key not in row for key in required):
        raise ValueError("A coverage presentation is missing required recipe metadata")
    if (not isinstance(row["recipe_id"], str) or not row["recipe_id"]
            or not isinstance(row["parent_id"], str) or not row["parent_id"]
            or not isinstance(row["operator_id"], str) or not row["operator_id"]
            or not isinstance(row["origin"], str) or not row["origin"]
            or not row["stage_id"] or row["stage"] is None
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
    rows = []
    for batch in update:
        if len(batch["indices"]) != len(batch["recipes"]):
            raise ValueError("Planned indices and recipe metadata differ")
        rows.extend(_presentation(batch, row) for row in batch["recipes"])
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
    return dict(schema=SCHEMA, bank=dict(sha256=bank_sha), policy=policy,
                plan_identity=identity, plans=plans, planned=summary,
                progress=dict(update_offset=0, cursor=_initial_cursor(plan)),
                committed=committed, commits=commits,
                actual_scope="COMMITTED_UPDATES_ONLY; planned presentations are not actual coverage",
                rare_scope="explicit focus tags; an absent tag is not a negative measurement without classification",
                deficit_policy=DEFICIT_POLICY)


def preferences(ledger):
    """Read-only planning view; it never mutates the committed ledger."""
    if ledger.get("schema") != SCHEMA:
        raise ValueError("Unknown coverage ledger")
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


def commit_actual(ledger, plan, *, update_start, actual_updates, commit_id):
    """Commit actual presentations after their updates have completed.

    Returns ``(new_ledger, receipt)``. Retrying the same commit ID and exact
    payload returns the original ledger and an IDEMPOTENT_RETRY receipt.
    """
    if ledger.get("schema") != SCHEMA or ledger["plan_identity"] != plan_identity(plan):
        raise ValueError("Coverage ledger and current plan identity differ")
    if (not isinstance(commit_id, str) or not commit_id.strip()
            or type(update_start) is not int or update_start < 0
            or not isinstance(actual_updates, list) or not actual_updates):
        raise ValueError("A commit needs an ID and a nonempty actual update range")
    update_end = update_start + len(actual_updates)
    if update_end > len(plan["window"]):
        raise ValueError("Actual updates exceed the pinned plan")
    expected = [_update_rows(update) for update in plan["window"][update_start:update_end]]
    actual = [_update_rows(update) for update in actual_updates]
    if actual != expected:
        raise ValueError("Actual presentations differ from the pinned plan order or metadata")
    rows = [row for update in actual for row in update]
    payload_sha256 = _digest(dict(plan_identity=ledger["plan_identity"], update_start=update_start,
                                  update_end=update_end, presentations=rows))
    for old in ledger["commits"]:
        if old["commit_id"] == commit_id:
            if old["payload_sha256"] != payload_sha256:
                raise ValueError("Commit ID was already used for a different payload")
            return ledger, dict(old, status="IDEMPOTENT_RETRY")
    progress = ledger["progress"]
    if progress["update_offset"] != update_start:
        raise ValueError("Commit must resume at the exact uncommitted update offset")
    committed, new_recipes, repeats = _apply(ledger["committed"], rows)
    coverage = plan["coverage"]
    cursor = dict(revision=coverage["revision"], schedule_sha256=coverage["schedule_sha256"],
                  update_offset=coverage["offset"] + update_end)
    receipt = dict(commit_id=commit_id, plan_identity=ledger["plan_identity"],
                   update_start=update_start, update_end=update_end, payload_sha256=payload_sha256,
                   presentations=len(rows), new_recipes=new_recipes, repeats=repeats,
                   cursor=cursor, status="COMMITTED")
    result = deepcopy(ledger)
    result["committed"] = committed
    result["commits"] = [*ledger["commits"], receipt]
    result["progress"] = dict(update_offset=update_end, cursor=cursor)
    return result, receipt


def commit_completed(ledger, plan, *, update_start, update_end, commit_id):
    """Trainer assertion that this exact planned update range has completed."""
    if type(update_end) is not int or not 0 <= update_start < update_end <= len(plan["window"]):
        raise ValueError("Invalid completed update range")
    return commit_actual(ledger, plan, update_start=update_start,
                         actual_updates=plan["window"][update_start:update_end], commit_id=commit_id)


def save_atomic(path, ledger):
    """Publish a complete JSON snapshot; an old snapshot survives failures."""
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


def commit_completed_atomic(path, plan, *, update_start, update_end, commit_id):
    """Serialize writers, reload, commit once, and atomically replace the ledger."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive(path):
        current = load(path) if path.exists() else new_ledger(plan)
        result, receipt = commit_completed(current, plan, update_start=update_start,
                                           update_end=update_end, commit_id=commit_id)
        if receipt["status"] == "COMMITTED":
            save_atomic(path, result)
        return result, receipt
