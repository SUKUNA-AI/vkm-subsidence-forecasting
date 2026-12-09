"""Pin a representative HP training window without creating an optimizer."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.hp_checkpoint import CHECKPOINT_STEP, matches_selected_checkpoint
from scripts.amhf_p12.hp_goal_replay import bind_family_replay, replay_entries
from scripts.amhf_p12.sampling import HIERARCHICAL_REVISION, hierarchical_epoch, hierarchical_inputs


def build_window(manifest, checkpoint, *, updates, seed, batch_size, accumulation, cursor=None,
                 goal_replay=None, goal_replay_sha256=None, replay_percent=0):
    source = bank.pin(manifest)
    weights = bank.pin(checkpoint)
    if not matches_selected_checkpoint(weights["sha256"]):
        raise ValueError("An R1 window must bind the exact frozen selected checkpoint")
    document = bank.read(manifest)
    if document["schema"] != bank.HP_SCHEMA:
        raise ValueError("An R1 window requires a qualified HP view")
    if bool(goal_replay) != bool(goal_replay_sha256) or bool(goal_replay) != bool(replay_percent):
        raise ValueError("Goal replay requires its index, SHA-256 and explicit replay percent")
    replay_ref = bank.pin(goal_replay) if goal_replay is not None else None
    if replay_ref is not None and replay_ref["sha256"] != goal_replay_sha256:
        raise ValueError("Goal replay index SHA-256 changed")
    pending = (replay_entries(bank.read(goal_replay), source["sha256"])
               if replay_ref is not None else None)
    replay = [] if pending is not None else None
    metadata = []
    labels, groups, loader_groups = [], [], []
    for loader_index, family in enumerate(bank.load_family(manifest, "train")):
        eligible = family.supervised_indices()
        selected = bind_family_replay(pending, family) if pending is not None else None
        if not eligible:
            continue
        strata, operator = hierarchical_inputs([family], [eligible])
        labels.extend(strata)
        groups.extend(operator)
        loader_groups.append(loader_index)
        if replay is not None:
            replay.append(selected)
        metadata.append({index: family.sample_metadata(index) for index in eligible})
    if pending is not None and (pending or not any(replay)):
        raise ValueError("Replay contains foreign operators or no qualified recipes")
    if replay_ref is not None and bank.pin(goal_replay) != replay_ref:
        raise ValueError("Goal replay index changed during planning")
    order, coverage = hierarchical_epoch(labels, seed, 0, batch_size, accumulation, operator_groups=groups,
                                         max_updates=updates, cursor=cursor, bank_sha256=source["sha256"],
                                         replay_percent=replay_percent, replay_eligible=replay)

    def recipe(group_index, index):
        row = metadata[group_index][index]
        return {key: row[key] for key in ("layer", "parent_id", "recipe_id", "stage_id", "carrier",
                                          "operator_sha256", "dt_s", "stage")}

    runs = [[dict(loader_group=loader_groups[group], indices=indices, recipes=[recipe(group, index) for index in indices])
             for group, indices in update] for update in order]
    return dict(schema="vkm.amhf.hp-representative-window/1", bank=source, frozen_checkpoint=weights,
                frozen_checkpoint_step=CHECKPOINT_STEP, sampler_revision=HIERARCHICAL_REVISION, updates_limit=updates,
                seed=seed, batch_size=batch_size, accumulation=accumulation, incoming_cursor=cursor,
                coverage=coverage, scheduled_updates=len(runs),
                scheduled_presentations=sum(len(item["indices"]) for update in runs for item in update),
                optimizer_updates=0, window=runs, goal_replay=replay_ref,
                objective_inputs=dict(residual="b - A d_k", correction="d_star - d_k", parent_rhs="b",
                                      energy_operator="original constrained CSR FP64",
                                      goal_covectors="pinned operator payload", model_diagnostics="HARD certificates",
                                      residual_only_index=document.get("diagnostic_index"),
                                      supervised_selection="explicit resolved training stages only"),
                extensions=dict(development_binding="separate known B08 regression",
                                optimizer_route=None, loss_revision=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--updates", type=int, default=512)
    parser.add_argument("--seed", type=int, default=261211)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--previous-window", type=Path)
    parser.add_argument("--goal-replay", type=Path)
    parser.add_argument("--goal-replay-sha256")
    parser.add_argument("--replay-percent", type=int, default=0)
    args = parser.parse_args()
    cursor = bank.read(args.previous_window)["coverage"]["next_cursor"] if args.previous_window else None
    result = build_window(args.bank, args.checkpoint, updates=args.updates, seed=args.seed,
                          batch_size=args.batch_size, accumulation=args.accumulation, cursor=cursor,
                          goal_replay=args.goal_replay, goal_replay_sha256=args.goal_replay_sha256,
                          replay_percent=args.replay_percent)
    bank.put(args.output, result)
    print(result["scheduled_updates"], result["scheduled_presentations"], flush=True)


if __name__ == "__main__":
    main()
