"""Freeze an expanded scope for the same coarse model before independent evaluation."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from learned_coarse import algebraic_supports
from train_fixed_coarse import checked, load_operator, ref, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("interim", "interim-receipt", "earlier-bank", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prior = json.loads(args.interim.read_bytes())
    training = json.loads(args.interim_receipt.read_bytes())
    early = json.loads(args.earlier_bank.read_bytes())
    if (prior["status"] != "SCOPED_PASS" or training["status"] != "SCOPED_PASS"
            or training["recipe"]["sha256"] != ref(args.interim)["sha256"]
            or training["fresh_evaluation_opened"] is not False
            or early["status"] != "SCOPED_PASS" or early["geometry"] != prior["geometry"]
            or early["actual_post_origin_payloads_opened"] is not False):
        raise ValueError("The expansion requires a bound interim checkpoint and pre-origin early carrier")
    checkpoint = checked(training["checkpoint"])
    earlier, = [family for family in early["families"] if family["id"] == "B19_RETAINED_FIXED_SUPPORT"]
    if not earlier["nodes_are_not_interchangeable_with_B20_B23"] or earlier["through_clock_s"] >= prior["origin_clock_s"]:
        raise ValueError("The newly available operator family needs independent pre-origin support")
    early_ops = {row["id"]: row for row in earlier["operators"]}
    full, = [row["id"] for row in earlier["operators"] if row["role"] == "FULL"]
    half, = [row["id"] for row in earlier["operators"] if row["role"] == "HALF"]
    early_matrix, _ = load_operator(early_ops[full])
    early_rows = algebraic_supports(early_matrix, prior["target_block_rows"])
    if len(early_rows) != 24 or early_matrix.shape[0] == prior["operators"][prior["partition_reference"]]["matrix"]["shape"][0]:
        raise ValueError("Unexpected early support or no additional native carrier diversity")
    ordering = np.random.default_rng(2026120419).permutation(len(early_rows))
    early_hash = hashlib.sha256(b"".join(rows.astype("<i8").tobytes() for rows in early_rows)).hexdigest()

    recipe = copy.deepcopy(prior)
    recipe["scope"] = "PREREGISTERED_TYPED_PREORIGIN_COARSE_RECIPE_TWO_CARRIERS"
    recipe["operators"].update(early_ops)
    recipe["carrier_partitions"] = dict(
        B20_B23=dict(
            operators=list(prior["operators"]), partition_reference=prior["partition_reference"],
            partition_sha256=prior["partition_sha256"], groups=prior["groups"],
        ),
        B19=dict(
            operators=list(early_ops), partition_reference=full, partition_sha256=early_hash,
            groups=dict(train=sorted(map(int, ordering[:16])), dev=sorted(map(int, ordering[16:20])),
                        local_eval=sorted(map(int, ordering[20:]))),
        ),
    )
    recipe["split"]["train"]["operators"].append(full)
    recipe["split"]["dev"]["operators"].append(full)
    recipe["split"]["local_early_eval"] = dict(operators=[half], support_role="local_eval", seed=1_300_000,
                                                families=["coupled_bands", "smooth_random"])
    recipe["split"]["global_early_eval"] = dict(
        operators=[full, half], seed=1_500_000, families=["smooth_random", "tapered_bands", "coupled_bands"],
        scope="independent early numerical RHS; distinct native carrier from B20/B23; same B19 family",
    )
    recipe["tier_counts"]["expanded"]["local_eval"] = prior["tier_counts"]["base"]["local_eval"]
    recipe["tier_counts"]["expanded"]["local_early_eval"] = 256
    current = Path(__file__).parent
    recipe["sources"].extend([ref(args.interim), ref(args.interim_receipt), ref(args.earlier_bank),
                               ref(current / "train_fixed_coarse.py"), ref(Path(__file__))])
    recipe["tier_transition"] = dict(
        model_id=prior["model_id"], recipe=ref(args.interim), checkpoint=ref(checkpoint),
        interim_receipt=ref(args.interim_receipt), source_tier="base", destination_tier="expanded",
        some_late_train_seeds_reused=True, independent_late_test_definition_unchanged=True,
        qualification="Different native row carrier without changing the model or inherited state",
    )
    recipe["scaling_policy"] = "Same optimizer and network continue from the last base checkpoint; max 100 total epochs, development-only stop."
    recipe["numerical_family_diversity"] = (
        "B19 143946 DOF early carrier (B18 and B19 form one near-identical family), "
        "B20 and B23 146868 DOF late common addresses but distinct matrices; held half step per carrier."
    )
    save_json(args.output, recipe)
    print(json.dumps(ref(args.output)))


if __name__ == "__main__":
    main()
