"""Freeze native coarse development and independent evaluation splits before execution."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from learned_coarse import algebraic_supports
from train_fixed_coarse import checked, load_operator, ref, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b23", type=Path, required=True)
    parser.add_argument("--b20", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = args.b23.parent
    b23 = json.loads(args.b23.read_bytes())
    b20 = json.loads(args.b20.read_bytes())
    if (b23["status"] != "SCOPED_PASS" or b20["status"] != "SCOPED_PASS"
            or b20["future_fields_read"] is not False or b23["geometry"] != b20["geometry"]
            or b20["to_clock_s"] >= b23["clock_s"]):
        raise ValueError("Both pre-origin banks must bind the common physical world")
    items = {row["id"]: row for bank in (b23, b20) for row in bank["operators"]}
    if len(items) != 4 or len({row["matrix"]["matrix_digest"] for row in items.values()}) != 4:
        raise ValueError("Frozen operator identities must be distinct")
    full = [row["id"] for row in items.values() if row["role"] == "FULL"]
    half = [row["id"] for row in items.values() if row["role"] == "HALF"]
    reference = full[0]
    target = 6144
    matrix, _ = load_operator(items[reference])
    supports = algebraic_supports(matrix, target)
    partition_sha = hashlib.sha256(b"".join(rows.astype("<i8").tobytes() for rows in supports)).hexdigest()
    split_order = np.random.default_rng(2026120415).permutation(len(supports))
    current = Path(__file__).parent
    graph_source = args.public / "src/vkm_world/representations/world0/p03_neural.py"
    payload = dict(
        task="E18", status="SCOPED_PASS", scope="PREREGISTERED_TYPED_PREORIGIN_COARSE_RECIPE",
        model_id="P05_NATIVE_FIXED_COARSE_01", operators=items, partition_reference=reference,
        partition_sha256=partition_sha, target_block_rows=target,
        geometry=b23["geometry"], origin_year=2004, rank=4, width=16, processors=1,
        origin_clock_s=b23["clock_s"],
        B24_role="EXCLUDED_TRAIN_DEV_NORMALIZATION; optional future-geometry conditional transport test",
        physical_state_scope="read-only numerical operator factory; canonical U/Q/cohorts remain native",
        coordinate_scope="disjoint registered ALGB address blocks; neutral unknown geometric node channels",
        projection_model="FP64 symmetrize then Jacobi congruence and fixed additive SPD coarse solve",
        objective="minimize mean remaining A-energy after Galerkin coarse projection of known errors e",
        learned_input="fixed operator graph and deterministic modes only; no solve RHS",
        sources=[ref(current / "learned_coarse.py"), ref(current / "train_fixed_coarse.py"),
                 ref(graph_source), ref(args.b23), ref(args.b20), ref(Path(__file__))],
        groups=dict(train=sorted(map(int, split_order[:16])),
                    dev=sorted(map(int, split_order[16:20])),
                    local_eval=sorted(map(int, split_order[20:]))),
        split=dict(
            train=dict(operators=full, seed=500_000, families=["smooth_random", "tapered_bands"]),
            dev=dict(operators=full, seed=700_000, families=["smooth_random", "tapered_bands"]),
            local_eval=dict(operators=half, seed=900_000, families=["coupled_bands", "smooth_random"]),
            global_eval=dict(operators=list(items), seed=1_100_000,
                             families=["smooth_random", "tapered_bands", "coupled_bands"],
                             scope="global independent RHS sample seeds, overlapping spatial support; half operators cross-dt"),
        ),
        tier_counts=dict(technical=dict(train=256, dev=64, local_eval=0),
                         base=dict(train=2048, dev=256, local_eval=256),
                         expanded=dict(train=4096, dev=512, local_eval=512)),
        training=dict(max_epochs=150, technical_min_epochs=2, min_early_stop_epoch=12, patience=8,
                      model_seed=14101, sample_order_seed=15004, learning_rate=0.001,
                      weight_decay=0.0001, clip=1.0, min_dev_improvement=0.00005),
        scaling_policy="Base max 50 epochs. Expand only before evaluation after development evidence and independent useful diversity.",
        pcg_scope="only exact operator/factor-qualified SPD routes, full FP64 original A gate remains",
        native_rhs_acceptance=dict(relative_residual=1e-10, relative_energy_error=1e-6,
                                   pl12_goal_m_if_bound=1e-8, full_eval_rhs_minimum=24),
        numerical_family_diversity="B20 and B23 distinct physical-epoch matrices, same mesh and closely related support; both half operators held from model selection",
        post_origin_fields_opened=False, field_labels_opened=False,
        max_gpu_job_bytes=15 * 1024**3, windows_reserved_bytes=1024**3,
    )
    save_json(args.output, payload)
    print(json.dumps(ref(args.output)))


if __name__ == "__main__":
    main()
