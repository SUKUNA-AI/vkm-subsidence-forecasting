"""Paired replay against saved receipts, without redefining official scores."""
from pathlib import Path
import json
import hashlib
import sys
import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_bytes())


def run(root,out,hp):
    a,b=[load(root/"runs"/run/"model/TRAINING.json") for run in ("r2b-27000","r2c-26998")]
    h=load(hp/"TRAINING.json")
    for d in [a,b]:
        for k,v in d["gradient_route"]["sources_sha256"].items():
            if hashlib.sha256((REPO/k).read_bytes()).hexdigest()!=v:
                raise ValueError(k)
    if a["incumbent"]["development"]!=b["incumbent"]["development"]:
        raise ValueError("two different reference receipts")
    pairs=[]
    for split,runs in [
        ("b08", {"HP":b["incumbent"]["development"],
                 "R2B":next(t["development"] for t in a["b08_controls"] if t["optimizer_updates"]==1024),
                 "legacy":next(t["development"] for t in h["development_steps"] if t["step"]==28160)}),
        ("monitor",{"init":b["initial_monitor"],"R2B":next(t["development"] for t in a["development_steps"] if t["step"]==1024),
                    "R2C":next(t["development"] for t in b["development_steps"] if t["step"]==3386)})]:
        csv=pd.read_csv(out/f"{split}_paired.csv",float_precision="round_trip")
        for model,data in runs.items():
            if split=="b08":
                block,=data["families"]
                anchors=[("B08_1972350",t["index"],block["operator_sha256"],t) for t in block["tasks"]]
            else:
                anchors=[(f"{t['carrier']}_{t['dt_s']}",t["recipe_index"],t["operator_sha256"],t) for t in data["rows"]]
            sample=csv[csv.model==model].set_index(["operator","index"])
            if not sample.index.is_unique:
                raise ValueError("duplicate task")
            if set(sample.index)!={(op,i) for op,i,_,_ in anchors} or len(sample)!=len(anchors):
                raise ValueError("different inventory")
            for op,i,digest,r in anchors:
                row=sample.loc[(op,i)]
                if digest!=row.matrix:
                    raise ValueError("operator mismatch")
                for k,v in r.items():
                    if k=="resolved_gain":
                        c=float(row.useful)
                    elif k.startswith(("base_","raw_","guarded_")) and k in row:
                        c=float(row[k])
                    else:
                        continue
                    pairs.append(dict(split=split,model=model,operator=op,index=i,metric=k,
                                      cpu=c,recorded=float(v),difference=c-v))
    df=pd.DataFrame(pairs)
    df.to_csv(out/"replay.csv",index=False)
    print(df.assign(error=df.difference.abs()).pivot_table(index=["split","model"],columns="metric",values="error",
          aggfunc="max")[["base_residual","raw_residual","guarded_residual","guarded_energy","resolved_gain"]].to_string())


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
