"""Read-only check of the October sensitivity study. Outputs stay in a private work directory."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics
import time

import numpy as np


TIMES = (0, .25, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40)
U = "uncertainty_budget_20261023"
G = "geology_ensemble_gpu_20261023"
SOLVER = "geology_misis_20261023"
G6 = SOLVER + "/solver_next_stage"
G7 = SOLVER + "/solver_creep_step7"


def check(ok, context):
    if not ok:
        raise ValueError(f"Unverified source or inconsistent state: {context}")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def keyed(rows, field="case_id"):
    idx = {r[field]: r for r in rows}
    check(len(idx) == len(rows) and len(idx), field)
    return idx


def verify_sources(root, pins):
    for key in [G + "/MANIFEST_SHA256.txt", U + "/receipt.json", G7 + "/ladder_receipts_creep.json",
                G6 + "/step6_cases/runs.json", G6 + "/ladder_receipts.json", G6 + "/step3_materials.json"]:
        check(digest(root / key) == pins[key], key)
    manifest = (root / G / "MANIFEST_SHA256.txt").read_text(encoding="utf-8").splitlines()
    for line in manifest:
        expected, file = line.split(" *./")
        check(digest(root / G / file) == expected, file)
    hashes = read(root / U / "receipt.json")["outputs_sha256"]
    for file, expected in hashes.items():
        check(digest(root / U / file) == expected, file)
    for file, reused in [(G6 + "/results.json", "results_G6_elastic.json"),
                         (G6 + "/results_table.csv", "results_table_G6_elastic.csv"),
                         (G7 + "/results_creep.json", "results_creep_G7.json")]:
        check(digest(root / file) == hashes["inputs/reused/" + reused], file)

    six = keyed(read(root / G6 / "step6_cases/runs.json"), "case")
    check(six.keys() == read(root / G6 / "results.json")["cases"].keys(), "G6 keys")
    check(all(r["exit_code"] == r["n_errors"] == 0 for r in six.values()), "G6 runs")
    check(keyed(read(root / G6 / "ladder_receipts.json")["steps"], "step")
          ["6_time_steps_staged_excavation"]["all_exit_0_no_errors"] is True, "G6 receipt")
    seven = read(root / G7 / "results_creep.json")["cases"]
    receipts = keyed(read(root / G7 / "ladder_receipts_creep.json")["receipts"], "id")
    for key, case in seven.items():
        check(tuple(case["times_yr"]) == TIMES and len(case["metrics"]) == len(TIMES), key)
        for kind in ("EXC", "REF"):
            r = receipts[f"7_mapdl_{key}_{kind}"]
            c = r["check"]
            check(r["exit_code"] == c["n_errors"] == 0 and c["pass"] is True
                  and c["no_unconverged_solution"] is True
                  and c["load_steps_written"] == c["expected_load_steps"], r["id"])
    geo = read(root / G / "receipts/receipt_grid_10000.json")["grid"]
    return dict(geology_only={k: v["realizations"] for k, v in geo.items()},
                verified_manifest_files=len(manifest), verified_receipt_files=len(hashes),
                elastic_exit0_no_errors=len(six), creep_paired_cases=len(seven),
                creep_converged_runs=2 * len(seven))


def width(x, s, half):
    idx = np.flatnonzero(s >= 10)
    if not idx.size:
        return None
    i, j = idx[0], idx[-1]
    left = x[0] if not i else np.interp(10, s[i-1:i+1], x[i-1:i+1])
    right = x[-1] if j == len(x)-1 else np.interp(10, s[[j+1, j]], x[[j+1, j]])
    return float(2 * right if half else right - left)


def extract(raw, case, run, geometry, raw_hashes):
    cid = case["case_id"]
    work = raw / "runs" / cid
    mesh = raw / "meshes" / case["mesh"] / "mesh.npz"
    meta = read(work / "case_meta.json")
    check(run["exit_code"] == run["n_errors"] == 0 and run["converged_all"] is True
          and run["license_problem"] is False, cid)
    check(run["inp_sha256"] == digest(work / "case.inp")
          and run["mesh_sha256"] == digest(mesh) == meta["mesh_sha256"], cid)
    check(meta["case"]["case_id"] == cid and all(case[k] == v for k, v in meta["case"].items()), cid)
    steps = meta["load_steps"]
    check(run["n_load_steps"] == run["n_load_steps_written"] == len(steps), cid)
    check([s["ls"] for s in steps] == list(range(1, len(steps)+1)), cid)
    raw_hashes[f"{cid}/case_meta.json"] = digest(work / "case_meta.json")
    with np.load(mesh, allow_pickle=False) as m:
        x = m["xs"]
        top = np.arange(len(x)) * (int(m["nz"]) + 1)
        n = len(m["nodes"])
    check(n == geometry["mesh"]["nodes"] and np.all(np.diff(x) > 0), cid)
    surfaces = {}
    for step in steps:
        path = work / f"u_ls{step['ls']}.txt"
        raw_hashes[f"{cid}/{path.name}"] = digest(path)
        fields = np.loadtxt(path)
        check(fields.shape == (n, 2) and np.isfinite(fields).all(), path)
        key = "origin" if step["ls"] == 1 else step["t_yr"]
        check(key not in surfaces, path)
        surfaces[key] = fields[top, 1]
    check(set(TIMES) <= surfaces.keys(), cid)
    return x, surfaces, meta["materials"]


def parameters(case, geometry, materials, transfer, zones):
    """Only inputs known before excavation. Keep provenance and ID columns out of features."""
    p = geometry["parameters"]
    row = {key: p[key] for key in ("seam_below_sz_m", "seam_thickness_m", "chamber_width_m",
                                   "axis_spacing_m", "pillar_width_m", "panel_length_m")}
    row.update(extraction=geometry["chambers"]["extraction_in_panel"], chambers=geometry["chambers"]["count"],
               seam_depth_m=geometry["seam_roof_depth_below_surface_at_centre_m"],
               stress_ratio=case["lam"], n=transfer["n"]["value"], p0_MPa=transfer["p0_MPa"])
    for i, thickness in enumerate(-np.diff(geometry["interfaces_at_centre_m"])):
        row[f"layer{i}_m"] = float(thickness)
    for zone in range(9):
        key = str(zone)
        E = zones[zone]["E_Pa"][case["elastic"]] * case.get("E_mult", {}).get(key, 1)
        check(np.isclose(materials[key]["E_Pa"], E, rtol=1e-12), case["case_id"])
        row[f"E{zone}_Pa"] = E
    for z in ("3", "4", "6"):
        name = materials[z]["lithology"]
        scenario = case["viscosity"].get(name, "FIELD")
        eta = transfer["eta_s_MPa_yr"][scenario][name]["value"]
        check(eta == materials[z]["eta_MPa_yr"], name)
        row[f"eta_{name}_MPa_yr"] = eta
    fill = case.get("backfill", {})
    check(bool(fill) == ("20" in materials) == ("backfill_fill_ratio" in p), case["case_id"])
    if fill:
        check(all(materials["20"][k] == fill[k] for k in ("E_Pa", "rho", "nu")), case["case_id"])
    row.update(fill_on=bool(fill), fill_ratio=p.get("backfill_fill_ratio"),
               fill_delay_yr=fill.get("t_yr"), fill_E_Pa=fill.get("E_Pa"),
               fill_nu=fill.get("nu"), fill_rho_kg_m3=fill.get("rho"),
               stages=len(case["stage_times"]), last_stage_yr=case["stage_times"][-1])
    return row


def verify_profile(c, x, surfaces, ref, t, metric):
    """Vertical displacement in m, positive upward. Report subsidence in mm, positive down."""
    y = (ref[t] if ref is not None else surfaces["origin"]) - surfaces[t]
    s = 1000 * y
    check(np.allclose(x, c["x_m"], atol=.000501, rtol=0), "surface support")
    check(np.allclose(s, c["profiles_mm"][f"{t:g}"], atol=.000051, rtol=0), "profile")
    actual = dict(s_max_mm=float(s.max()), tilt_max_mm_per_m=float(abs(np.gradient(y, x)).max()*1000),
                  w10mm_m=width(x, s, c["half_model"]))
    for key, value in actual.items():
        check(metric[key] is None if value is None else abs(metric[key] - value) < 1e-8, (c["case_id"], t, key))
    return actual


def describe(rows):
    result = {}
    for key in rows[0]:
        if key == "case_id":
            continue
        values = sorted({r[key] for r in rows if r[key] is not None})
        unit = next((u for u in ("MPa_yr", "kg_m3", "MPa", "Pa", "yr", "m") if key.endswith("_"+u)), "1")
        if key.startswith("eta_") or key in ("n", "p0_MPa"):
            source, status = "inputs/reused/creep_transfer_G7.json", "TRANSFER"
        elif key.startswith("E"):
            source, status = "G6/step3_materials.json + plan.json:E_mult", "MODEL_CHOICE"
        elif key in ("stages", "last_stage_yr", "stress_ratio") or key.startswith("fill_") and key != "fill_ratio":
            source, status = "plan.json", "MODEL_CHOICE"
        else:
            source, status = "meshes/{mesh}/section_sens.json", "DERIVATION/MODEL_CHOICE"
        result[key] = dict(unit=unit, source=source, status=status, observed_levels=values)
    result["horizon_yr"] = dict(unit="yr", source="tools/sens_post.py:T_STD",
                                status="MODEL_CHOICE", observed_levels=TIMES)
    return result


def audit(root, raw):
    u = root / U
    plan = keyed(read(u / "plan.json"))
    runs = keyed(read(u / "runs/runs.json"))
    cases = read(u / "results/metrics.json")["cases"]
    check(plan.keys() == runs.keys() and set(cases) == {k for k in plan if plan[k]["kind"] == "EXC"}, "join")
    transfer = read(u / "inputs/reused/creep_transfer_G7.json")
    zones = keyed(read(root / G6 / "step3_materials.json")["zones"], "zone")
    index, features, outputs, raw_hashes = [], [], [], {}
    surfaces = {}
    geometries = {}
    for cid, case in plan.items():
        g = read(u / "meshes" / case["mesh"] / "section_sens.json")
        geometries[cid] = g
        surfaces[cid] = extract(raw, case, runs[cid], g, raw_hashes)
    for cid, case in plan.items():
        g = geometries[cid]
        role = ("REFERENCE" if case["kind"] == "REF" else
                "REPRESENTATION" if case["uncertainty_class"] == "REPRESENTATION_CHOICE" else
                "INADMISSIBLE" if case["lam"] == 2 else "SENSITIVITY")
        index.append(dict(case_id=cid, role=role, converged=True, initial_state_excluded=case["lam"] == 2,
                          axisymmetric=case["axisym"], mesh=case["mesh"], factor=case["factor"],
                          geo_id=g["geometry"].get("realization"), stage_times_yr=case["stage_times"],
                          reference=cases[cid]["reference_subtracted"] if cid in cases else None,
                          runtime_s=runs[cid]["runtime_s"], load_steps=runs[cid]["n_load_steps"]))
        if role == "REFERENCE":
            continue
        x, data, materials = surfaces[cid]
        c = cases[cid]
        check((c["case_id"], c["mesh"], c["half_model"]) == (cid, case["mesh"], g["parameters"]["half_model"]), cid)
        name = cid.removesuffix("_EXC") + "_REF"
        ref = None
        if name in plan:
            check(runs[cid]["mesh_sha256"] == runs[name]["mesh_sha256"] and
                  c["reference_subtracted"] == name, cid)
            ref = surfaces[name][1]
        else:
            check(c["reference_subtracted"] == "LS1 of the same run", cid)
        check(tuple(m["t_yr"] for m in c["metrics"]) == TIMES, cid)
        values = {t: verify_profile(c, x, data, ref, t, m) for t, m in zip(TIMES, c["metrics"])}
        if role != "SENSITIVITY":
            continue
        features.append(dict(case_id=cid, **parameters(case, g, materials, transfer, zones)))
        rate = (values[40]["s_max_mm"] - values[35]["s_max_mm"]) / 5
        check(abs(rate - c["derived"]["rate_35_40_mm_per_yr"]) < 1e-8, cid)
        for t in TIMES:
            outputs.append(dict(case_id=cid, horizon_yr=t, **values[t], rate_35_40_mm_yr=rate if t == 40 else None))
    return index, features, outputs, raw_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("private", "raw", "pins", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    root = args.private / "12_work_exports"
    result = verify_sources(root, read(args.pins))
    index, features, outputs, raw_hashes = audit(root, args.raw)
    costs = [r["runtime_s"] for r in index if r["role"] == "SENSITIVITY"]
    for filename, rows in [("runs.csv", index), ("inputs.csv", features), ("targets.csv", outputs)]:
        with (args.out / filename).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def save(name, value):
        (args.out / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")

    save("parameters.json", describe(features))
    save("raw_sha256.json", raw_hashes)
    result.update(status="DIAGNOSTIC_ONLY", training="NOT_RUN_INSUFFICIENT_INDEPENDENT_FAMILIES",
                  receipt_pins_sha256=digest(args.pins), roles=Counter(r["role"] for r in index),
                  load_steps=sum(r["load_steps"] for r in index), converged=len(index),
                  profiles_checked=sum(r["role"] != "REFERENCE" for r in index) * len(TIMES),
                  missing_runs=0, failed_runs=0, undefined_widths=sum(r["w10mm_m"] is None for r in outputs),
                  sensitivity_rows=len(outputs), historical_all_s=sum(r["runtime_s"] for r in index),
                  historical_exc_s=dict(median=statistics.median(costs), minimum=min(costs), maximum=max(costs)),
                  outputs={p.name: digest(p) for p in args.out.iterdir()}, preparation_s=time.perf_counter()-start)
    save("audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
