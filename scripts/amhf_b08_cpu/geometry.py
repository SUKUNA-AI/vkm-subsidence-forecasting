"""Private paired decomposition, all vectors remain outside the repository."""
import csv
from decimal import Decimal as D, localcontext
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

norm = np.linalg.norm
PRIMARY = ("init", "HP", "R2B", "R2C")


def ratio(a, b):
    return float(a / b) if b else None


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def precise_dot(a, b):
    # Error-free split for ordinary binary64 ranges. Use exact integer ratios
    # for exceptional exponents (including underflow of even the low word).
    a, b = np.asarray(a), np.asarray(b)
    take = (a != 0) & (b != 0)
    a, b = a[take], b[take]
    regular = ((np.abs(a) > 2.**-450) & (np.abs(b) > 2.**-450) &
               (np.abs(a) < 2.**450) & (np.abs(b) < 2.**450))
    tail = sum((D.from_float(x) * D.from_float(y) for x, y in zip(a[~regular], b[~regular])), D(0))
    a, b = a[regular], b[regular]
    def split(x):
        c = 134217729. * x
        hi = c - (c - x)
        return hi, x - hi
    u, v = split(a)
    w, z = split(b)
    p = a*b
    lo = (((u*w-p) + v*w) + u*z) + v*z
    # Compensate products and the rounded sum. Summation of all low words in fsum.
    high = math.fsum(p)
    low = math.fsum(np.concatenate((p, [-high], lo)))
    return D(high) + D(low) + tail


def oracle(r, u, v):
    """Enumerate faces in extended precision independently of the QR/SVD guard."""
    with localcontext() as ctx:
        ctx.prec = 78
        a, b, c, e, f, rr = [precise_dot(x,y) for x,y in
                              [(u,u),(u,v),(v,v),(u,r),(v,r),(r,r)]]
        det = a*c-b*b
        zero = D(0)
        points = [(zero,zero)]
        if a and e > 0:
            points.append((e/a,zero))
        if c and f > 0:
            points.append((zero,f/c))
        if det > 0:
            x,y = (e*c-b*f)/det,(a*f-e*b)/det
            if min(x,y) >= 0:
                points.append((x,y))
        def cost(pt):
            x,y=pt
            return rr+x*x*a+2*x*y*b+y*y*c-2*(x*e+y*f)
        best = min(points,key=cost)
        return np.array([float(t) for t in best]), str(det)


def signature(a):
    return hashlib.sha256(np.ascontiguousarray(a).view('u1')).hexdigest()


def read_npz(path):
    with np.load(path,allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


class Case:
    def __init__(self, path):
        self.A, self.P = [sparse.load_npz(path/(k+".npz")) for k in ("A","P")]
        self.G = sparse.load_npz(path/"G.npz") if (path/"G.npz").exists() else None
        if self.G is not None and self.G.shape[1] != self.A.shape[0]:
            self.G = self.G.T
        self.chol = cho_factor((self.P.T @ (self.A @ self.P)).toarray())
        self.diag = self.A.diagonal()

    def project(self, d):
        return d-self.P@cho_solve(self.chol,self.P.T@(self.A@d))

    def describe(self, x, ax, r, star, target, rhs):
        n = norm(x)
        ar = norm(ax)
        nr = norm(r)
        res = r-ax
        delta = x-star
        e = x@ax
        dg = self.G@delta if self.G is not None else None
        p = self.P.T@ax
        return dict(norm=n, energy_norm=math.sqrt(max(0.,e)), force_norm=ar,
                    force_ratio=ratio(ar,nr), scale_error=ratio(n-norm(star),norm(star)),
                    dot_target=x@star, cos_motion=ratio(x@star,n*norm(star)),
                    cos_force=ratio(r@ax,nr*ar), protected_work=norm(p),
                    protected_energy_fraction=ratio(p@cho_solve(self.chol,p),e),
                    stage_res=ratio(norm(res),nr), parent_res=ratio(norm(res),norm(rhs)),
                    rel_correction_error=ratio(norm(delta),norm(star)),
                    energy_error=math.sqrt(max(0.,delta@(ax-self.astar))/self.ref_energy),
                    relative_energy_step=math.sqrt(max(0.,delta@(ax-self.astar))/self.star_energy),
                    surface_max_m=np.abs(dg).max() if dg is not None else None,
                    surface_rel=ratio(norm(dg),norm(self.G@target)) if dg is not None else None)

    def evaluate(self, task, data, i, models, detailed):
        b,x,y = (data[k][i] for k in ("b","base","target"))
        A = self.A
        r = b-A@x
        nr = norm(r)
        star = y-x
        self.astar = A@star
        self.star_energy = star@self.astar
        self.ref_energy = y@(A@y)
        if min(nr,self.ref_energy,self.star_energy)<=0:
            raise ArithmeticError("undefined reference")
        common = dict(**task,r_norm=nr,b_norm=norm(b),base=nr/norm(b),
                      closure=norm(self.astar-r)/nr,teacher_closure=norm(A@y-b)/norm(b),
                      rhs_sha=signature(b), x_sha=signature(x), target_sha=signature(y),
                      r_sha=signature(r), csr_delta=norm(data["r_torch"][i]-r)/nr)
        directions, result = [], []
        def emit(label, kind, u, au):
            directions.append(dict(**task,model=label,direction=kind,**self.describe(u,au,r,star,y,b)))
        emit("reference","star",star,self.astar)
        # Two projected directions with the same final two-column constraint.
        from vkm_world.representations.world0.forecast_learning import best_residual_modes
        for label in ["classical","jacobi2",*models]:
            t=time.perf_counter()
            if label == "classical":
                d1,d2 = data["local"][i],data["coarse"][i]
            elif label == "jacobi2":
                d1=self.project(r/self.diag)
                a1=A@d1
                d2=self.project((r-a1*max(0.,(a1@r)/(a1@a1)))/self.diag)
            else:
                d1,d2 = (models[label][k][i] for k in ("fine","coarse"))
            if label not in models:
                _, receipt=best_residual_modes(A,b,x,(d1,d2))
                w=np.array([receipt["fine_weight"],receipt["coarse_weight"]])
                train_delta=None
            else:
                w=models[label]["coeff"][i]
                train_delta=norm(models[label]["train_coeff"][i]-w)/max(1.,norm(w))
            elapsed=time.perf_counter()-t
            a1,a2=A@d1,A@d2
            n1,n2=norm(a1),norm(a2)
            v=np.column_stack([a1,a2])
            ns=np.array([n1,n2])
            u=v/np.where(ns>0,ns,1.)
            z,_,rank,sigma=np.linalg.lstsq(u,r,rcond=1e-10)
            dots=u.T@r
            solo=np.maximum(dots,0.)/np.where(ns>0,ns,1.)
            line=np.array([norm(r-a*q)/nr for a,q in zip((a1,a2),solo)])
            span=norm(r-u@z)/nr
            guarded=d1*w[0]+d2*w[1]
            ag=a1*w[0]+a2*w[1]
            q=norm(r-ag)/nr
            s=a1+a2
            opt=max(0.,(r@s)/(s@s)) if norm(s) else 0.
            q_scale=norm(r-opt*s)/nr
            record=dict(**common,model=label,active="".join(str(int(t>0)) for t in w),
                        l1=w[0],l2=w[1],coef_train_gap=train_delta,local_opt=solo[0],coarse_opt=solo[1],
                        local_q=line[0],coarse_q=line[1],raw_q=norm(r-s)/nr,guard_q=q,
                        raw=norm(r-s)/norm(b),guard=norm(r-ag)/norm(b),gain=1-q,
                        raw_scale=norm(s)/nr,cos_sum=ratio(s@r,norm(s)*nr),
                        scale_only=opt,scale_q=q_scale,span_q=span,sign_cost=q-span,
                        mixing_gain=q_scale-q,joint_gain=min(line)-q,correlation=u[:,0]@u[:,1],
                        sigma_max=sigma[0],sigma_min=sigma[1],rank=rank,
                        prep_or_forward_s=(float(models[label]["forward_s"])/len(data["b"]) if label in models else
                                           elapsed+(float(data["classical_s"])/len(data["b"]) if label=="classical" else 0.)))
            # Sensitivity to log-scale for the frozen weighted coefficients.
            # The fully re-solved positive-cone prediction is scale invariant.
            if label in PRIMARY:
                err=guarded-star
                rem=ag-r
                def derivative(numerator2, denom2, dot):
                    return 2*dot/denom2/math.sqrt(1+numerator2/denom2)
                record.update(
                    logscale_res=derivative(rem@rem,r@r,rem@ag),
                    logscale_energy=derivative(err@(ag-self.astar),self.star_energy,err@ag),
                    logscale_motion=derivative(err@err,star@star,err@guarded),
                    logscale_weighted=derivative(rem@(rem/self.diag),r@(r/self.diag),rem@(ag/self.diag)))
            if detailed and label in PRIMARY:
                oracle_w,det=oracle(r,a1,a2)
                record.update(oracle_q=norm(r-v@oracle_w)/nr,oracle_l1=oracle_w[0],oracle_l2=oracle_w[1],
                              determinant=det,oracle_gap=q-norm(r-v@oracle_w)/nr)
            if label in models:
                rec=models[label]
                record.update({k:rec[k][i] for k in rec if k.startswith(("base_","raw_","guarded_")) or k=="useful"})
            for kind,d,ad in [("local",d1,a1),("coarse",d2,a2),("sum",d1+d2,s),("guard",guarded,ag)]:
                emit(label,kind,d,ad)
            result.append(record)
        return result,directions


def collect(out,split):
    result,directions=[],[]
    for path in sorted((out/split).iterdir()):
        info=json.loads((path/"input.json").read_bytes())
        case=Case(path)
        for start in range(0,len(info["indices"]),2):
            data=read_npz(path/f"{start}.npz")
            models={f.stem.split("_",1)[1]:read_npz(f) for f in path.glob(f"{start}_*.npz")}
            if not set(PRIMARY)<=models.keys():
                raise ValueError(f"Incomplete input at {path}, {start}")
            for i,key in enumerate(info["indices"][start:start+2]):
                task=dict(operator=path.name,matrix=info["matrix"],index=key)
                metrics,arms=case.evaluate(task,data,i,models,split=="b08")
                result.extend(metrics)
                directions.extend(arms)
        print(path.name,len(result),flush=True)
    if len(result)!={"monitor":120*6,"b08":32*14}[split]:
        raise ValueError("incomplete replay")
    for name,rows in [("paired",result),("directions",directions)]:
        write_csv(out/f"{split}_{name}.csv",rows)


if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))
    collect(Path(sys.argv[2]),sys.argv[3])
