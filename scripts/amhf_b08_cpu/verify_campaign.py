"""Recheck immutable inputs, paired outputs and SHA-256. Only the private OUT is written."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed input {path.name}")
    return path


def read(path):
    return json.loads(path.read_bytes())


def check_roles(root, out, state, plan):
    snapshots = read(state/"receipt.json")
    for f, h in snapshots["inputs"].items():
        checked(Path(f), h)
    for folder, pins in [(state, snapshots["outputs"]), (plan, read(plan/"receipt.json")["hashes"])]:
        for name, h in pins.items():
            checked(folder/name, h)
    with (plan/"inputs.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            checked(Path(row["path"]), row["sha256"])
    receipts = {}
    for series, run in [("R2B_27000","r2b-27000"), ("R2C","r2c-26998")]:
        t = read(root/"runs"/run/"model/TRAINING.json")
        file, = (root/series).glob("contracts_*/R2_RUN_CONTRACT_QUALIFIED*.json")
        contract = read(checked(file, t["run_config"]["r2_contract_sha256"]))
        pins = {}
        for role in ["gradient_calibration", "numerical_monitor_qualification", "exact_vector_proof_binding"]:
            pin = contract[role]
            checked(Path(pin["path"]),pin["sha256"])
            pins[role] = pin["sha256"]
        if contract["gradient_route"] != t["gradient_route"]:
            raise ValueError("Inconsistent route")
        for path, h in t["gradient_route"]["sources_sha256"].items():
            checked(REPO/path,h)
        for key in ["hp_plan_sha256","hp_schedule_sha256","hp_prepared_sha256","r2_contract_sha256"]:
            pins[key] = t["run_config"][key]
        receipts[series] = dict(commit=contract["public_commit"], pins=pins,
                                cadence=[k["optimizer_updates"] for k in t["b08_controls"]])
    return receipts


def check_tables(out):
    def data(name):
        return pd.read_csv(out/(name+".csv"), float_precision="round_trip")
    totals = data("gradient_groups").set_index(["group","model"]).sort_index()
    act = data("activation")
    sums = act.groupby(["group","model"])[["count","left8","right8"]].sum().sort_index()
    np.testing.assert_array_equal(totals.index.to_numpy(),sums.index.to_numpy())
    np.testing.assert_array_equal(totals.silu_count,sums["count"])
    np.testing.assert_allclose(totals.silu_abs_ge_8,(sums.left8+sums.right8)/sums["count"],atol=0.,rtol=1e-14)
    norms = data("reference_norms")
    den = norms[["stage","parent","weighted","energy","motion"]]
    if not (np.isfinite(den) & den.gt(0)).all().all():
        raise ValueError("invalid C1 reference")
    key = ["group","micro","index"]
    tasks = data("gradient_tasks").merge(norms.rename(columns={"stage":"force"}),on=key,validate="many_to_one")
    if len(tasks) != 78 or len(den) != 26 or tasks.duplicated(key+["model"]).any():
        raise ValueError("missing TRAIN pairs")
    for arm in ["raw","guarded"]:
        np.testing.assert_allclose(tasks[arm+"_stage"]*tasks.force,
                                   tasks[arm+"_parent"]*tasks.parent,atol=0.,rtol=1e-12)
    replay = data("replay")
    if replay.duplicated(["split","operator","model","index","metric"]).any():
        raise ValueError("duplicate replay")
    if len(data("comparison32")) != 32:
        raise ValueError("missing B08 pair")
    summary = replay.assign(error=replay.difference.abs()).groupby(["split","model","metric"]).error
    summary.agg(["size","median","max"]).to_csv(out/"replay_summary.csv")
    hist = data("monitor_paired")
    hist.assign(dt=hist.operator.str.rsplit("_", n=1).str[-1],q2=hist.guard_q**2).groupby(
        ["model","dt"]).agg(n=("index","size"), mean_q2=("q2","mean"), median_q=("guard_q","median")
        ).to_csv(out/"time_intervals.csv")
    b = data("b08_paired")
    b.assign(origin=np.where(b["index"]<8, "direct", np.take(["sine","bell","signs","memory"],b["index"]%4)),
             q2=b.guard_q**2).groupby(["model","origin"]).agg(n=("index","size"), median_R=("guard","median"),
             mean_q2=("q2","mean"), median_q=("guard_q","median")).to_csv(out/"origins.csv")
    return dict(train_rows=len(tasks), vjp_groups=len(totals), monitor_rows=len(hist), b08_rows=len(b))


def main(root,out,state,plan):
    receipt = check_roles(root,out,state,plan)
    counts = check_tables(out)
    hashes = {}
    for folder in (state,plan,out/"b08",out/"monitor",out/"gradient"):
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                hashes[path.relative_to(out).as_posix()] = digest(path)
    for file in sorted(out.iterdir()):
        if file.suffix in (".csv",".log",".json",".md") and file.name not in ("RESUME.json","evidence.json"):
            hashes[file.name] = digest(file)
    sources = {}
    for base in ["scripts/amhf_b08_cpu","docs/amhf/b08_cpu"]:
        for path in sorted((REPO/base).iterdir()):
            if path.is_file():
                sources[path.relative_to(REPO).as_posix()] = digest(path)
    record = dict(schema="amhf.b08.cpu-review/1", status="VERIFIED_CPU_ONLY", counts=counts,
                  receipts=receipt, outputs=hashes, sources=sources)
    with (out/"evidence.json").open("x", encoding="utf-8") as f:
        json.dump(record,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(counts, len(hashes), digest(out/"evidence.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","out","state","plan"):
        cli.add_argument(key,type=Path)
    main(**vars(cli.parse_args()))
