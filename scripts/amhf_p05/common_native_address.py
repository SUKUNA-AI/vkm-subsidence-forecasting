"""Bind common natural algebraic coordinates on independently pinned epochs."""
import argparse
import json
from pathlib import Path

import numpy as np

from train_fixed_coarse import checked, ref, save_json


def run(b20_path, b23_path, output):
    b20 = json.loads(b20_path.read_bytes())
    b23 = json.loads(b23_path.read_bytes())
    if b20["status"] != "SCOPED_PASS" or b23["status"] != "SCOPED_PASS":
        raise ValueError("Both epochs require independent native acceptance")
    old_p = checked(b20["P_NATIVE_CSR"])
    new_p = checked(b23["pins"]["P_NATIVE_CSR"])
    if ref(old_p)["sha256"] != ref(new_p)["sha256"]:
        raise ValueError("Prolongations are not byte-identical")
    older = checked(b20["VECTORS"])
    newer = checked(b23["pins"]["ALGB_VECTORS"])
    keys = ("free_raw", "D_raw", "D_free", "interface_free")
    with np.load(older, allow_pickle=False) as left, np.load(newer, allow_pickle=False) as right:
        exact = {name: bool(np.array_equal(left[name], right[name])) for name in keys}
        dofs = int(right["free_raw"].size)
    if not all(exact.values()):
        raise ValueError("Native address, normalization or port index differs between epochs")
    save_json(output, dict(task="E19", status="SCOPED_PASS", scope="B20_B23_COMMON_ALGEBRAIC_ADDRESSES",
                           implementation=ref(Path(__file__)), older=ref(b20_path), newer=ref(b23_path),
                           prolongation_sha256=ref(old_p)["sha256"], exact=exact, fixed_algebraic_dofs=dofs,
                           material_operator_identical=False, physical_full_ownership_certified=False,
                           training_target_values_read=False))


if __name__ == "__main__":
    machine = argparse.ArgumentParser(description=__doc__)
    for name in ("b20", "b23", "output"):
        machine.add_argument("--" + name, type=Path, required=True)
    args = machine.parse_args()
    run(args.b20, args.b23, args.output)
