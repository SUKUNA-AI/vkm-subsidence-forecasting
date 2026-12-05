"""Compare established R0 and P0 native endpoints without accessing field labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from vkm_world.representations.world0.event_state_io import load_native_fields


P0_NATIVE = {
    2007: "87a892a06fde2bc90e9c198a2cc158f4bd1bb4e50976c7067058a9688cac2c7d",
    2010: "7f2c9c3f95b93092b19cfba7d0df09b1c649b0f14432dc5973a53a84f9dc0f80",
}


def pin(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path.resolve()), "sha256": digest}


def verified(ref):
    path = Path(ref["path"])
    if pin(path)["sha256"] != ref["sha256"]:
        raise ValueError(f"Native endpoint record changed: {path.name}")
    return path


def load(ref):
    path = verified(ref["data"])
    return load_native_fields(path, clock_s=ref["clock_s"], layout=ref["layout"],
                              identity=ref["identity"], scope=ref["scope"])


def compare(original, value):
    keys = set(original)
    if keys != set(value) or any(original[key].shape != value[key].shape or
                                 original[key].dtype != value[key].dtype for key in keys):
        raise ValueError("Own R0 endpoint layouts do not match established P0 comparison support")
    static = ("D", "active_global", "active_cut_fractions", "ep", "chi")
    if not all(np.array_equal(original[key], value[key]) for key in static):
        raise ValueError("Frozen masks, model scaling or material state changed at R0 endpoint")
    difference = {key: float(np.max(np.abs(original[key]-value[key]), initial=0.)) for key in sorted(keys)}
    return dict(
        fields=len(keys), byte_equal=sorted(key for key in keys if original[key].tobytes()==value[key].tobytes()),
        per_field_coefficient_maximum=difference,
        maximum_normalized_solver_U_over_D=float(np.max(np.abs((original["U"]-value["U"])/original["D"]))),
        maximum_normalized_solver_Q_over_D=float(np.max(np.abs((original["Q"]-value["Q"])/original["D"]))),
        maximum_observed_roof_gap_difference_m=max(difference[key] for key in keys if key.endswith("_roof_gap_m")),
        exact_installed_mass=all(difference[key] == 0. for key in keys if key.endswith("_active_mass_kg")),
    )


def main(args):
    r0_ref = pin(args.r0)
    if r0_ref["sha256"] != args.r0_sha256:
        raise ValueError("R0 comparison requires the exact frozen forecast receipt")
    r0 = json.loads(args.r0.read_bytes())
    if r0["status"] != "SCOPED_PASS" or r0["closed_b23_intervals"] != 43 or r0["closed_b24_intervals"] != 5:
        raise ValueError("R0 must already have both qualified forecast epochs")
    p0_receipt_paths = {
        2007: args.p03/"a1/p0_01/YEAR_2007.json",
        2010: args.p03/"a1/p0_b24_02/P0_PHYSICAL_FORECAST.json",
    }
    results = {}
    for year,path in sorted(p0_receipt_paths.items()):
        record = json.loads(path.read_bytes())
        old = record["native"] if year == 2007 else record["year_2010"]
        new = r0[f"own_native_{year}"]
        if old["clock_s"] != new["clock_s"] or old["data"]["sha256"] != P0_NATIVE[year]:
            raise ValueError("Published P0 and own R0 do not share the bound endpoint")
        results[year] = {
            "p0_receipt":pin(path), "p0_state":old["data"], "r0_state":new["data"],
            "clock_s":new["clock_s"], "comparison":compare(load(old), load(new)),
        }
    out = dict(status="SCOPED_PASS", r0_forecast=r0_ref, mode="diagnostic_endpoint_comparison_after_forecast",
               no_post_origin_state_used_for_model_or_forecast=True, field_labels_opened=False, epochs=results)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(out, stream, indent=2)
    print(json.dumps(pin(args.output)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--r0", required=True, type=Path)
    cli.add_argument("--r0-sha256", required=True)
    cli.add_argument("--p03", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    main(cli.parse_args())
