"""Finite-dimensional forecast supports for bounded linear scenario inversions.

The inputs describe a particular forward representation and observation design.
This module does not access observations or screen physical worlds.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, null_space, qr
from scipy.optimize import linprog


@dataclass(frozen=True)
class ObservationEquations:
    matrix: np.ndarray
    values: np.ndarray
    exact_matrix: np.ndarray
    exact_values: np.ndarray


def observation_equations(matrix, values, covariance, nuisance=None, *, rtol=1e-12):
    """Eliminate free datum columns and preserve deterministic observations.

    The covariance threshold is relative to its eigenvalue scale. Returned
    stochastic coordinates have unit covariance. An infinity-norm band in
    these coordinates is a declared choice of axes, unlike a chi-square ball.
    """
    a, y, c = (np.asarray(v, dtype=float) for v in (matrix, values, covariance))
    if a.ndim != 2 or y.shape != (len(a),) or c.shape != (len(a),len(a)) or not len(a):
        raise ValueError("incompatible observation dimensions")
    if not all(np.isfinite(v).all() for v in (a,y,c)) or not 0 < rtol < 1:
        raise ValueError("finite observations and positive relative tolerance required")
    scale = max(float(np.max(abs(c))), np.finfo(float).tiny)
    if np.max(abs(c-c.T)) > rtol*scale:
        raise ValueError("asymmetric covariance")
    c = (c+c.T)/2
    if np.min(np.linalg.eigvalsh(c)) < -rtol*np.linalg.norm(c,2):
        raise ValueError("indefinite covariance")
    z = np.eye(len(a))
    if nuisance is not None:
        n = np.asarray(nuisance,dtype=float)
        if n.ndim != 2 or len(n)!=len(a) or not np.isfinite(n).all():
            raise ValueError("invalid nuisance basis")
        z = null_space(n.T,rcond=rtol)
    ac, yc = z.T@a, z.T@y
    if not z.shape[1]:
        return ObservationEquations(ac,yc,ac.copy(),yc.copy())
    projected = z.T@c@z
    ev, v = eigh((projected+projected.T)/2)
    directions = z@v
    cancellation = 16*np.finfo(float).eps*np.sum(
        abs(directions)*(abs(c)@abs(directions)),axis=0
    )
    projected_tol = np.maximum(rtol*np.max(abs(ev)),cancellation)
    if np.any(ev < -projected_tol):
        raise ValueError("indefinite projected covariance")
    positive = ev > projected_tol
    # Preserve physical deterministic rows even when every variance vanishes.
    whiten = v[:,positive].T / np.sqrt(ev[positive])[:,None]
    exact = v[:,~positive].T
    return ObservationEquations(whiten@ac,whiten@yc,exact@ac,exact@yc)


@dataclass(frozen=True)
class SupportPoint:
    parameters: np.ndarray
    value: float
    dual_upper: float
    max_violation: float


def bounded_support(goal, matrix, rhs, bounds, *, exact_matrix=None, exact_rhs=None):
    """Maximize a linear goal. Return a primal witness and independent dual evaluation.

    Empty feasible sets return None. Solver failures raise. The dual upper
    evaluation includes the box support of any stationarity residual.
    """
    c,a,b,box=(np.asarray(v,dtype=float) for v in (goal,matrix,rhs,bounds))
    if c.ndim!=1 or box.shape!=(len(c),2) or a.ndim!=2 or a.shape[1]!=len(c) or b.shape!=(len(a),):
        raise ValueError("incompatible bounded support dimensions")
    if (exact_matrix is None)!=(exact_rhs is None):
        raise ValueError("provide both exact equations and their values")
    e=np.zeros((0,len(c))) if exact_matrix is None else np.asarray(exact_matrix,dtype=float)
    f=np.zeros(0) if exact_rhs is None else np.asarray(exact_rhs,dtype=float)
    if e.ndim!=2 or e.shape[1]!=len(c) or f.shape!=(len(e),):
        raise ValueError("incompatible exact equations")
    if not all(np.isfinite(v).all() for v in (c,a,b,box,e,f)) or np.any(box[:,0]>box[:,1]):
        raise ValueError("finite constraints and ordered bounds required")
    # HiGHS may ignore extremely small absolute objective coefficients in SI.
    # Scaling a nonzero objective does not change its maximizers.
    norm=float(np.max(abs(c),initial=0.))
    obj=c/norm if norm else c
    a_scale=np.max(abs(a),axis=1,initial=0.)
    e_scale=np.max(abs(e),axis=1,initial=0.)
    if np.any((a_scale==0)&(b<0)) or np.any((e_scale==0)&(f!=0)):
        return None
    a_scale[a_scale==0]=1.
    e_scale[e_scale==0]=1.
    res=linprog(-obj,A_ub=a/a_scale[:,None],b_ub=b/a_scale,
                A_eq=e/e_scale[:,None],b_eq=f/e_scale,bounds=box,method="highs",
                options={"dual_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9})
    if res.status==2:
        return None
    if not res.success:
        raise RuntimeError(res.message)
    lam=np.maximum(0.,-res.ineqlin.marginals)*norm/a_scale
    mu=-res.eqlin.marginals*norm/e_scale
    rest=c-a.T@lam-e.T@mu
    upper=float(b@lam+f@mu+np.sum(np.maximum(rest*box[:,0],rest*box[:,1])))
    p=res.x
    # Refine the active vertex in the original normalized rows. The LP engine
    # internally drops small coefficients; a full-size goal can amplify this.
    system=np.vstack((a/a_scale[:,None],np.eye(len(c)),-np.eye(len(c))))
    limits=np.r_[b/a_scale,box[:,1],-box[:,0]]
    active=abs(system@p-limits)<1e-7
    rows=np.vstack((e/e_scale[:,None],system[active]))
    values=np.r_[f/e_scale,limits[active]]
    if len(rows)>=len(c):
        _,r,pivot=qr(rows.T,pivoting=True,mode="economic")
        if np.min(abs(np.diag(r)))>1e-12:
            use=pivot[:len(c)]
            trial=np.linalg.solve(rows[use],values[use])
            if (np.max(system@trial-limits,initial=0.)<2e-12
                    and np.max(abs(e@trial-f)/e_scale,initial=0.)<2e-12
                    and abs(upper-c@trial)<=abs(upper-c@p)+norm*1e-9):
                p=np.clip(trial,box[:,0],box[:,1])
    if max(np.max((a@p-b)/a_scale,initial=0.),np.max(abs(e@p-f)/e_scale,initial=0.))>1e-7:
        raise ArithmeticError("scaled primal feasibility failed")
    violation=max(0.,float(np.max(a@p-b,initial=0.)),float(np.max(abs(e@p-f),initial=0.)),
                  float(np.max(box[:,0]-p,initial=0.)),float(np.max(p-box[:,1],initial=0.)))
    return SupportPoint(p,float(c@p),upper,violation)
