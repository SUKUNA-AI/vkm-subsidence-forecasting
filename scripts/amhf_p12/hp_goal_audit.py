"""Aggregate and independently compare real HP goal-index artifacts."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from scripts.amhf_p12.hp_coverage import save_atomic
from scripts.amhf_p12.hp_goal_replay import LIMIT, SCHEMA as GOAL_SCHEMA

SCHEMA = "vkm.amhf.hp-goal-audit/1"


def _read_snapshot(path):
    """Read JSON and hash one immutable byte snapshot, avoiding read/pin TOCTOU."""
    resolved = Path(path).resolve()
    payload = resolved.read_bytes()
    document = json.loads(payload.decode("utf-8"))
    return document, dict(path=str(resolved), sha256=hashlib.sha256(payload).hexdigest())


def _selection(document):
    return [dict(operator_id=operator["operator_id"], selected=operator["selected"],
                 selected_by_kind=operator["selected_by_kind"], selected_rows=operator["selected_rows"])
            for operator in document["operators"]]


def _summary(document):
    if document.get("schema") != GOAL_SCHEMA or document.get("status") != "FOCUS_INDEX_ONLY":
        raise ValueError("Not a qualified goal replay index")
    operators = document["operators"]
    rows = [row for operator in operators for row in operator["selected_rows"]]
    counts = Counter()
    for operator in operators:
        counts.update(operator["counts"])
    return dict(operators=len(operators), operator_ids=[row["operator_id"] for row in operators],
                eligible=counts["eligible"], materialized=counts["materialized"],
                unmaterialized=counts["unmaterialized"],
                materialized_fraction=counts["materialized"]/counts["eligible"] if counts["eligible"] else None,
                eligible_classical=counts["eligible_classical"], eligible_learned=counts["eligible_learned"],
                materialized_classical=counts["materialized_classical"],
                materialized_learned=counts["materialized_learned"],
                selected=len(rows), selected_parents=len({row["parent_id"] for row in rows}),
                selected_by_kind=dict(Counter(row["kind"] for row in rows)),
                goals=sum(row["goal_count"] for row in operators),
                nonzero_goals=sum(row["nonzero_goal_count"] for row in operators),
                maximum_selected_closure=max((row["original_closure_stage_relative"] for row in rows), default=None),
                selected_near_limit_count=sum(row["original_closure_stage_relative"] >= .99*LIMIT for row in rows),
                full_materialized_distributions=all("materialized_score_distributions" in row for row in operators),
                operator_summaries=[dict(operator_id=row["operator_id"], counts=row["counts"],
                                         selected=row["selected"],
                                         selected_parent_count=row.get("selected_parent_count"),
                                         selected_by_kind=row["selected_by_kind"],
                                         maximum_selected_closure=max((item["original_closure_stage_relative"]
                                                                       for item in row["selected_rows"]), default=None))
                                    for row in operators])


def audit(current, repeat=None, previous=None, expected_sha256=None):
    document, current_pin = _read_snapshot(current)
    if expected_sha256 is not None and current_pin["sha256"] != expected_sha256:
        raise ValueError("Current goal index does not match its expected SHA-256")
    summary = _summary(document)
    result = dict(schema=SCHEMA, status="GOAL_INDEX_AUDIT", bank=document["bank"], goal_index=current_pin,
                  per_lane=document["per_lane"], summary=summary,
                  score_scope="per-operator full materialized distributions are stored in GOAL_INDEX.json",
                  goal_sensitivity="NOT_MODEL_ERROR", optimizer_updates=0)
    if repeat is not None:
        repeated, repeat_pin = _read_snapshot(repeat)
        _summary(repeated)
        if repeated["bank"]["sha256"] != document["bank"]["sha256"] or repeated["per_lane"] != document["per_lane"]:
            raise ValueError("Repeat goal index changed bank or lane policy")
        selection_equal = _selection(document) == _selection(repeated)
        distributions_equal = all(row.get("materialized_score_distributions") == other.get("materialized_score_distributions")
                                  for row, other in zip(document["operators"], repeated["operators"], strict=True))
        result["repeat"] = dict(index=repeat_pin, selected_identities_scores_and_closure_equal=selection_equal,
                                full_materialized_distributions_equal=distributions_equal,
                                byte_identical=current_pin["sha256"] == repeat_pin["sha256"],
                                status="BYTE_IDENTICAL" if current_pin["sha256"] == repeat_pin["sha256"]
                                else "SELECTION_IDENTICAL_FORMAT_DIFFERS" if selection_equal and distributions_equal
                                else "REPRODUCIBILITY_FAILURE")
        if not selection_equal or not distributions_equal:
            raise ValueError("Goal index repeat changed scientific output")
    if previous is not None:
        old, previous_pin = _read_snapshot(previous)
        _summary(old)
        if old["bank"]["sha256"] != document["bank"]["sha256"] or old["per_lane"] != document["per_lane"]:
            raise ValueError("Previous goal index changed bank or lane policy")
        result["previous_format_selection_unchanged"] = _selection(document) == _selection(old)
        result["previous_index"] = previous_pin
        if not result["previous_format_selection_unchanged"]:
            raise ValueError("Extended goal distribution format changed selected scientific output")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeat", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--current-sha256")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(args.current, args.repeat, args.previous, args.current_sha256)
    save_atomic(args.output, result)
    print(json.dumps(result["summary"] | {"repeat": result.get("repeat", {}).get("status", "NOT_RUN")}), flush=True)


if __name__ == "__main__":
    main()
