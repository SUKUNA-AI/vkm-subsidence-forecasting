"""Bounded Jacobi-preconditioned CG. Diagnostic work counts, not a solver gate."""
from pathlib import Path
import json
import sys
import time
import numpy as np
if __package__:
    from .geometry import read_npz, write_csv, norm, Case, PRIMARY
else:
    from geometry import read_npz, write_csv, norm, Case, PRIMARY


def trajectory(A, b, x, base_norm, diag, cap):
    # Report direct original residuals; count verification products separately.
    t=time.perf_counter()
    x=x.copy()
    residual=b-A@x
    z=residual/diag
    rz=residual@z
    p=z.copy()
    for k in range(cap+1):
        q=norm(b-A@x)
        yield dict(k=k,q_anchor=q/base_norm,q_b=q/norm(b),elapsed=time.perf_counter()-t)
        if q<=1e-10*norm(b) or k==cap:
            return
        ap=A@p
        curvature=p@ap
        if min(curvature,rz)<=0:
            raise ArithmeticError("loss of positive definiteness")
        alpha=rz/curvature
        x+=alpha*p
        residual-=alpha*ap
        z=residual/diag
        new_rz=residual@z
        p=z+(new_rz/rz)*p
        rz=new_rz


def main(out):
    from vkm_world.representations.world0.forecast_learning import best_residual_modes
    path,=(out/"b08").iterdir()
    case=Case(path)
    rows=[]
    for start in range(0,32,2):
        data=read_npz(path/f"{start}.npz")
        models={name:read_npz(path/f"{start}_{name}.npz") for name in PRIMARY}
        for i in range(2):
            b,x=[data[s][i] for s in ["b","base"]]
            r=b-case.A@x
            d,_=best_residual_modes(case.A,b,x,(data["local"][i],data["coarse"][i]))
            seeds={"anchor":x,"classical":x+d}
            for name,m in models.items():
                a,c=m["coeff"][i]
                seeds[name]=x+a*m["fine"][i]+c*m["coarse"][i]
            for key,seed in seeds.items():
                rows.extend(dict(model=key,index=start+i,**row) for row in
                            trajectory(case.A,b,seed,norm(r),case.diag,24))
        print(start,flush=True)
    write_csv(out/"pcg.csv",rows)


if __name__=="__main__":
    main(Path(sys.argv[1]))
