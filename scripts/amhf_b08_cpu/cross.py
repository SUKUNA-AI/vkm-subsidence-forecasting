"""Cross frozen branches to attribute the paired squared residual difference."""
import sys
import json
from pathlib import Path
import numpy as np
from scipy import sparse
if __package__:
    from .geometry import read_npz, write_csv, norm
else:
    from geometry import read_npz, write_csv, norm


def compare(out,split):
    from vkm_world.representations.world0.forecast_learning import best_residual_modes
    rows=[]
    for path in sorted((out/split).iterdir()):
        indices=json.loads((path/"input.json").read_bytes())["indices"]
        A=sparse.load_npz(path/"A.npz")
        for start in range(0,len(indices),2):
            data=read_npz(path/f"{start}.npz")
            models={name:read_npz(path/f"{start}_{name}.npz") for name in ("HP","R2C")}
            for i,key in enumerate(indices[start:start+2]):
                x,b=data["base"][i],data["b"][i]
                r=b-A@x
                rec=dict(operator=path.name,index=key)
                for local in models:
                    for coarse in models:
                        u=models[local]["fine"][i]
                        v=models[coarse]["coarse"][i]
                        d,info=best_residual_modes(A,b,x,(u,v))
                        rec[local+"_"+coarse]=norm(r-A@d)/norm(r)
                hh,hc,ch,cc=[rec[k]**2 for k in ("HP_HP","HP_R2C","R2C_HP","R2C_R2C")]
                rec["local_delta"]=.5*((cc-hc)+(ch-hh))
                rec["coarse_delta"]=.5*((cc-ch)+(hc-hh))
                rec["interaction"]=cc+hh-hc-ch
                rows.append(rec)
    if len(rows)!={"monitor":120,"b08":32}[split]:
        raise ValueError("unmatched tasks")
    write_csv(out/f"{split}_cross.csv",rows)


if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))
    for dataset in ("b08","monitor"):
        compare(Path(sys.argv[1]),dataset)
