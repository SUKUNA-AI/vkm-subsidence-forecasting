"""Read-only goal-sensitive replay index over an admitted HP TRAIN snapshot.

No new teachers, physical observations, or optimizer updates are produced.
Score only explicit materialized stages; never substitute a parent response
for a stage correction. Existing origin labels and immutable shards stay intact.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from pathlib import Path

import numpy as np

SCHEMA = "vkm.amhf.hp-goal-replay/1"
LIMIT = 1e-10
PROTECTED = {"B08", "B20", "B23"}


class GoalScorer:
    """Precompute the scaled covector norms once per operator binding."""

    def __init__(self, goals, scale):
        self.goals = g = np.asarray(goals, dtype=np.float64)
        self.scale = s = np.asarray(scale, dtype=np.float64)
        if (s.ndim != 1 or g.ndim != 2 or g.shape[1] != len(s)
                or not np.isfinite(g).all() or not np.isfinite(s).all()
                or np.any(s <= 0)):
            raise ValueError("Invalid native goal or diagonal scale")
        self.goal_norm = np.linalg.norm(g * s[None, :], axis=1)
        if not np.isfinite(self.goal_norm).all():
            raise ValueError("Nonfinite scaled goal norm")

    def __call__(self, correction):
        t = np.asarray(correction, dtype=np.float64)
        if t.shape != self.scale.shape or not np.isfinite(t).all():
            raise ValueError("Invalid native correction")
        response = np.abs(self.goals @ t)
        norm = self.goal_norm * np.linalg.norm(t / self.scale)
        if not np.isfinite(response).all() or not np.isfinite(norm).all():
            raise ValueError("Nonfinite goal sensitivity")
        if np.any((norm == 0.) & (response > 0.)):
            raise ArithmeticError("Scaled goal norm underflow")
        alignment = np.divide(response, norm, out=np.zeros_like(response), where=norm > 0)
        if np.any(alignment > 1. + 1e-10):
            raise ArithmeticError("Goal alignment violates Cauchy-Schwarz")
        return response, np.clip(alignment, 0., 1.)


def goal_scores(goals, scale, correction):
    """Absolute response and diagonal-scaled alignment, per pinned covector."""
    return GoalScorer(goals, scale)(correction)


def select_lanes(rows, goal_count, per_lane):
    """Round-robin absolute/alignment and classical/learned lanes.

    At most one replay recipe per parent within each operator binding.
    Scarce lanes go first, learned wins a supply tie, and the starting lane
    rotates on each subsequent round. No coverage guarantee for empty lanes.
    """
    if type(per_lane) is not int or not 1 <= per_lane <= 128:
        raise ValueError("per_lane must be in [1,128]")
    lanes = []
    for goal in range(goal_count):
        for kind in ("classical", "learned"):
            for metric in ("absolute_response", "scaled_alignment"):
                ranked = sorted(
                    (row for row in rows if row["kind"] == kind and row[metric][goal] > 0.),
                    key=lambda row: (-row[metric][goal], row["recipe_id"]),
                )
                if ranked:
                    lanes.append((goal, kind, metric, deque(ranked)))
    lanes.sort(key=lambda lane: (len({row["parent_id"] for row in lane[3]}),
                                 lane[1] != "learned", lane[0], lane[2]))
    seen = set()
    selected = []
    if not lanes:
        return selected
    for turn in range(per_lane):
        progress = False
        start = turn % len(lanes)
        for goal, kind, metric, queue in lanes[start:] + lanes[:start]:
            while queue and queue[0]["parent_id"] in seen:
                queue.popleft()
            if queue:
                row = queue.popleft()
                seen.add(row["parent_id"])
                selected.append(dict(row, selected_goal=goal, selected_metric=metric))
                progress = True
        if not progress:
            break
    return selected


def _identity(family, index):
    row = family.sample_metadata(index)
    proof = row.get("stage_certificate") or {}
    if (row["split"] != "train" or row["carrier"] in PROTECTED
            or row["stage"] is None or not row.get("stage_id")
            or row.get("eligible_for_training") is not True
            or proof.get("resolved") is not True
            or not 0 <= proof["original_closure_stage_relative"] < LIMIT):
        raise ValueError("Replay requires an admitted TRAIN stage")
    return {key: row[key] for key in ("parent_id", "recipe_id", "stage_id", "stage",
                                       "carrier", "operator_sha256", "dt_s", "origin")}


def _score_distributions(rows, goal_count):
    """Bounded per-operator summaries over every materialized admitted stage."""
    result = {}
    for metric in ("absolute_response", "scaled_alignment"):
        values = np.asarray([row[metric] for row in rows], dtype=np.float64).reshape(len(rows), goal_count)
        metrics = []
        for goal in range(goal_count):
            column = values[:, goal]
            if len(column):
                quantiles = np.quantile(column, [0., .25, .5, .75, 1.])
                summary = dict(count=len(column), nonzero=int(np.count_nonzero(column)),
                               minimum=float(quantiles[0]), p25=float(quantiles[1]),
                               median=float(quantiles[2]), p75=float(quantiles[3]),
                               maximum=float(quantiles[4]), mean=float(np.mean(column)))
            else:
                summary = dict(count=0, nonzero=0, minimum=None, p25=None, median=None,
                               p75=None, maximum=None, mean=None)
            metrics.append(dict(goal_index=goal, **summary))
        result[metric] = metrics
    return result


def _verify_iterate_certificate(family, index, iterate):
    from scripts.amhf_p12.hp_storage import _vector_sha

    _, stage, _ = family.hp_data.recipe(index)
    if stage is None or _vector_sha(iterate) != stage["iterate_sha256"]:
        raise ValueError("Materialized iterate does not match its iterate_sha256 certificate")


def scan_family(family, per_lane):
    if (family.hp_data is None or family.record["split"] != "train"
            or family.record["family"] in PROTECTED):
        raise ValueError("Goal replay requires an unprotected HP TRAIN family")
    goals = np.asarray(family.goals, dtype=np.float64)
    scale = np.asarray(family.diagonal_scale, dtype=np.float64)
    if goals.ndim != 2 or goals.shape[1] != family.matrix.shape[0]:
        raise ValueError("Goal covectors do not bind the native operator")
    scorer = GoalScorer(goals, scale)
    rows, counts = [], Counter()
    previous_parent = None
    teacher = None
    for index in family.supervised_indices():
        identity = _identity(family, index)
        kind = "learned" if str(identity["stage"]).startswith("model_") else "classical"
        counts["eligible"] += 1
        counts[f"eligible_{kind}"] += 1
        iterate = family.sample_cached_iterate(index)
        if iterate is None:
            counts["unmaterialized"] += 1
            counts[f"unmaterialized_{kind}"] += 1
            continue
        _verify_iterate_certificate(family, index, iterate)
        counts["materialized"] += 1
        counts[f"materialized_{kind}"] += 1
        if identity["parent_id"] != previous_parent:
            _, teacher = family.sample(index)
            previous_parent = identity["parent_id"]
        response, alignment = scorer(teacher - iterate)
        rows.append(dict(identity, recipe_index=index, kind=kind,
                         absolute_response=response.tolist(), scaled_alignment=alignment.tolist()))
    selected = select_lanes(rows, len(goals), per_lane)
    # Recheck the selected corrections on the original CSR, not a surrogate norm.
    for row in selected:
        index = row["recipe_index"]
        b, dstar = family.sample(index)
        iterate = family.sample_cached_iterate(index)
        residual = b - family.matrix @ iterate
        correction = dstar - iterate
        rnorm = float(np.linalg.norm(residual))
        closure = float(np.linalg.norm(residual - family.matrix @ correction))
        relative = closure / rnorm if rnorm > 0. else np.inf
        if not np.isfinite(relative) or relative >= LIMIT:
            raise ArithmeticError("Selected replay stage failed original FP64 closure")
        row["original_closure_stage_relative"] = relative
    return dict(operator_id=family.record["operator_id"], counts=dict(counts),
                goal_count=len(goals), nonzero_goal_count=int(np.count_nonzero(np.any(goals, axis=1))),
                selected=len(selected), selected_parent_count=len({row["parent_id"] for row in selected}),
                selected_rows=selected, selected_by_kind=dict(Counter(row["kind"] for row in selected)),
                materialized_score_distributions=_score_distributions(rows, len(goals)),
                score_distribution_scope="all materialized admitted stages in this operator; operator-local goal indices")


def build_index(manifest, expected_sha, per_lane=16):
    from scripts.amhf_p12 import native_bank as bank

    source = bank.pin(manifest)
    if source["sha256"] != expected_sha or bank.read(manifest)["schema"] != bank.HP_SCHEMA:
        raise ValueError("Goal replay requires the exact HP snapshot SHA-256")
    results = []
    for family in bank.load_family(manifest, "train"):
        result = scan_family(family, per_lane)
        results.append(result)
        print(f"{result['operator_id'][:12]} selected={result['selected']}", flush=True)
    if bank.pin(manifest) != source:
        raise ValueError("Source manifest changed during goal analysis")
    if not any(row["selected"] for row in results):
        raise ValueError("No qualified materialized stage has a nonzero goal response")
    return dict(schema=SCHEMA, status="FOCUS_INDEX_ONLY", bank=source, per_lane=per_lane,
                score_contract="abs(g @ (dstar - xk)); abs(g @ t)/(norm(g*D)*norm(t/D))",
                scope="existing TRAIN materialized stages, no observations or new teachers",
                optimizer_updates=0, operators=results,
                total_selected=sum(row["selected"] for row in results))


def replay_entries(document, bank_sha):
    """Validate the sidecar header and index its metadata only."""
    if (document.get("schema") != SCHEMA or document.get("status") != "FOCUS_INDEX_ONLY"
            or document.get("bank", {}).get("sha256") != bank_sha):
        raise ValueError("Goal replay does not bind this exact bank")
    by_operator = {}
    for entry in document["operators"]:
        key = entry["operator_id"]
        if key in by_operator or entry["selected"] != len(entry["selected_rows"]):
            raise ValueError("Duplicate replay operator or invalid count")
        by_operator[key] = entry["selected_rows"]
    if document.get("total_selected") != sum(map(len, by_operator.values())):
        raise ValueError("Goal replay total does not match operator counts")
    return by_operator


def bind_family_replay(by_operator, family):
    """Consume one operator binding without retaining other native families."""
    if (family.hp_data is None or family.record["split"] != "train"
            or family.record["family"] in PROTECTED):
        raise ValueError("Goal replay requires an unprotected HP TRAIN family")
    key = family.record["operator_id"]
    if key not in by_operator:
        raise ValueError("Replay index is missing an operator")
    eligible = set(family.supervised_indices())
    selected = set()
    parents = set()
    for row in by_operator.pop(key):
        index = row["recipe_index"]
        if type(index) is not int or index not in eligible or index in selected:
            raise ValueError("Replay contains a duplicate or ineligible recipe")
        expected = _identity(family, index)
        if (any(row.get(k) != v for k, v in expected.items())
                or row["parent_id"] in parents
                or not 0 <= row["original_closure_stage_relative"] < LIMIT):
            raise ValueError("Replay recipe identity or certificate changed")
        selected.add(index)
        parents.add(row["parent_id"])
    return selected


def bind_replay(document, bank_sha, families):
    """Resolve the sidecar to loader indices; reject stale or foreign identities."""
    by_operator = replay_entries(document, bank_sha)
    result = [bind_family_replay(by_operator, family) for family in families]
    if by_operator or not any(result):
        raise ValueError("Replay contains foreign operators or no qualified recipes")
    return result


def main():
    from scripts.amhf_p12 import native_bank as bank
    from scripts.amhf_p12.hp_coverage import save_atomic

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-sha256", required=True)
    parser.add_argument("--per-lane", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = build_index(args.bank, args.bank_sha256, args.per_lane)
    save_atomic(args.output, result)
    print(f"selected={result['total_selected']} sha256={bank.sha(args.output)}", flush=True)


if __name__ == "__main__":
    main()
