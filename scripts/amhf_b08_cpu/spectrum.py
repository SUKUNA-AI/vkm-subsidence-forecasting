"""Sparse CPU spectral diagnostics. No dense global eigensolve."""
from pathlib import Path
import json
import sys
import time
import numpy as np
from scipy import sparse
from scipy.linalg import eigh_tridiagonal
if __package__:
    from .geometry import Case, read_npz, write_csv, norm, ratio, PRIMARY
else:
    from geometry import Case, read_npz, write_csv, norm, ratio, PRIMARY


def ritz(A, v, k):
    q = v/norm(v)
    a, b = [], []
    prev = np.zeros_like(q)
    beta = 0.
    for i in range(k):
        w = A@q-beta*prev
        alpha = q@w
        w -= alpha*q
        beta = norm(w)
        a.append(alpha)
        if i+1 == k or beta == 0:
            break
        b.append(beta)
        prev, q = q, w/beta
    values, vecs = eigh_tridiagonal(a,b)
    return values, vecs[0]**2, beta*np.abs(vecs[-1])


def matrix_stats(A):
    v=np.random.default_rng(261211).standard_normal(A.shape[0])
    lam,_,err=ritz(A,v,48)
    return dict(min48=lam[0],max48=lam[-1],cond48=lam[-1]/lam[0],min_defect=err[0],
                max_defect=err[-1],upper=float(np.abs(A).sum(1).max()))


def probe(path):
    case=Case(path)
    A=case.A
    h=read_npz(path/"layout.npz")
    L=sparse.load_npz(path/"L.npz").tocsr()
    if not np.all(np.diff(L.indptr)==1) or len(np.unique(L.indices))!=A.shape[0]:
        raise ValueError("expected a permutation with lift factors")
    owner=h["owner"][L.indices]
    mat=A.tocoo(copy=False)
    cross=owner[mat.row]!=owner[mat.col]
    scale=1/np.sqrt(case.diag)
    normalized=A.copy()
    normalized.data*=scale[mat.row]*scale[mat.col]
    H=L.T@normalized@L
    # Undo the lift amplitudes, retaining only permutation and signs.
    u=1/np.sqrt(H.diagonal())
    H=(sparse.diags(u)@H@sparse.diags(u)).tocsr()
    ptr=h["ptr"]
    local=[]
    for j in np.linspace(0,len(ptr)-2,min(64,len(ptr)-1),dtype=int):
        start,end=ptr[j:j+2]
        if start==end:
            continue
        ev=np.linalg.eigvalsh(H[start:end,start:end].toarray())
        local.append((ev[0],ev[-1],ev[-1]/ev[0]))
    stats={}
    for prefix,B in [("A",A),("H",normalized)]:
        stats.update({prefix+"_"+k:v for k,v in matrix_stats(B).items()})
    return dict(operator=path.name,n=A.shape[0],nnz=A.nnz,parts=len(ptr)-1,
                d_contrast=case.diag.max()/case.diag.min(),protected=case.P.shape[1],
                coupling=norm(A.data[cross])/norm(A.data),scaled_coupling=norm(normalized.data[cross])/norm(normalized.data),
                local_cond_median=np.median(np.array(local)[:,2]),local_cond_max=np.max(np.array(local)[:,2]),
                local_min=min(x[0] for x in local),local_max=max(x[1] for x in local),
                U_norm=norm(h["U"]), Q_norm=norm(h["Q"]),**stats),case,normalized,owner


def band(A, v, ref, radius, k):
    lam, w, _ = ritz(A,v,k)
    z=lam/radius
    # Fixed positive spectral windows, sum to one.
    low = (1-z)**12
    high=1-(1-z)**2
    mid=1-low-high
    f=(norm(v)/norm(ref))**2
    return dict(low=f*(w@low),middle=f*(w@mid),high=f*(w@high),centroid=w@z)


def spectra(out, split, resume=False):
    stats,rows=[],[]
    if resume:
        import csv
        for key,dest in [("operators",stats),("bands",rows)]:
            with (out/f"{split}_{key}.csv").open() as stream:
                dest.extend(csv.DictReader(stream))
    done={x["operator"] for x in stats}
    for path in sorted((out/split).iterdir()):
        if path.name in done:
            continue
        info=json.loads((path/"input.json").read_bytes())
        meta,case,H,owner=probe(path)
        stats.append(meta)
        A=case.A
        for start in range(0,len(info["indices"]),2):
            data=read_npz(path/f"{start}.npz")
            models={name:read_npz(path/f"{start}_{name}.npz") for name in PRIMARY}
            for i,index in enumerate(info["indices"][start:start+2]):
                b,x,y=[data[s][i] for s in ["b","base","target"]]
                r=b-A@x
                fixed=dict(operator=path.name,index=index)
                trials={"anchor": np.zeros_like(x)}
                for name,model in models.items():
                    a,c=model["coeff"][i]
                    d1,d2=model["fine"][i],model["coarse"][i]
                    trials[name]=a*d1+c*d2
                    if split=="b08" and name in ("R2C","HP"):
                        for suffix,d in [("local",d1),("coarse",d2)]:
                            v=A@d
                            trials[name+"_"+suffix]=d*max(0.,(r@v)/(v@v)) if norm(v) else d
                for arm,d in trials.items():
                    z=y-x-d
                    v=r-A@d
                    group=np.bincount(owner,weights=v*v)/float(v@v)
                    obs=dict(**fixed,model=arm,top_block=group.max(),effective_blocks=1/(group@group),
                             peak_share=(np.abs(v).max()/norm(v))**2,stage_res=norm(v)/norm(r),
                             energy_rayleigh=(z@(A@z))/(z@z),energy_error_squared=z@(A@z))
                    for prefix,B,vec,ref in [("A",A,v,r),("H",H,v/np.sqrt(case.diag),r/np.sqrt(case.diag))]:
                        # k=8 integrates polynomials up to degree 15 in exact arithmetic.
                        values=band(B,vec,ref,meta[prefix+"_upper"],8)
                        obs.update({prefix+"_"+k:w for k,w in values.items()})
                    rows.append(obs)
        print(path.name,len(rows),flush=True)
    if (len(stats),len(rows))!={"monitor":(20,600),"b08":(1,288)}[split]:
        raise ValueError("incomplete spectrum")
    write_csv(out/f"{split}_operators.csv",stats)
    write_csv(out/f"{split}_bands.csv",rows)


if __name__=="__main__":
    spectra(Path(sys.argv[1]),sys.argv[2], "--resume" in sys.argv)
