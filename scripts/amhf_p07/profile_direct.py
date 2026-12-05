"""Time protected exact direct solves on the same E03 numerical cases."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.io import loadmat

from oracle_audit import checked
from vkm_world.representations.world0.batched_native_pcg import equilibrate, verify_original
from vkm_world.representations.world0.global_mechanics import native_operator_digest
from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch


def run(program, path):
    config = json.loads(program.read_text(encoding="utf-8-sig"))
    pack = json.loads(checked(config["pack"]).read_text(encoding="utf-8"))
    item, = (value for value in pack["operators"] if value["id"] == config["operator"])
    a = sparse.load_npz(checked(item["exact_matrix"])).tocsr()
    matrix_id = native_operator_digest(a)
    if matrix_id != item["exact_matrix"]["matrix_digest"]:
        raise ValueError("Exact direct profile has stale operator")
    goals = sparse.load_npz(checked(item["goals"])).tocsr()
    factor_path = checked(item["original_factor"])
    start = perf_counter()
    data = loadmat(factor_path, squeeze_me=True, spmatrix=True, variable_names=("L", "p", "d"))
    factor = NativeFactorBatch(data["L"], data["p"] - 1, data["d"])
    del data
    opened = perf_counter() - start
    _, d, _ = equilibrate(a)
    rng = np.random.default_rng(config["seed"])
    rng.standard_normal(a.shape[0])  # Same first draw as the registered shift-invert start.
    x_known = rng.standard_normal(a.shape[0]) / d
    cases = [("manufactured", a @ x_known, x_known)]
    with np.load(checked(item["rhs"]), allow_pickle=False) as archive:
        for i in item["qualified_oracle_rhs_indices"][:2]:
            cases.append((f"archive:{i}", archive["original_rhs"][:, i], archive["original_reference"][:, i]))
    traces = []
    for label, rhs, oracle in cases:
        for repetition in range(3):
            start = perf_counter()
            value = factor.solve(rhs)
            gate = verify_original(a, rhs[:, None], value[:, None], oracle[:, None], goals)
            traces.append({"case": label, "repetition": repetition, "seconds": perf_counter() - start, "gate": gate})
    accepted = all(item["gate"]["accepted"][0] for item in traces)
    path.write_text(json.dumps({
        "scope": "ARCHIVED_EXACT_FACTOR_SAME_E03_CASES",
        "matrix_sha256": matrix_id,
        "dt_s": int(config["operator"].rsplit("_", 1)[-1]),
        "source_program_sha256": hashlib.sha256(program.read_bytes()).hexdigest(),
        "cold_open_seconds": opened,
        "checked_direct_seconds_per_rhs": [entry["seconds"] for entry in traces],
        "all_original_gates_pass": accepted, "traces": traces,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(config["operator"], accepted, np.median([item["seconds"] for item in traces]), flush=True)
    return 0 if accepted else 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new exact direct timing attempt")
    raise SystemExit(run(args.program, args.output))
