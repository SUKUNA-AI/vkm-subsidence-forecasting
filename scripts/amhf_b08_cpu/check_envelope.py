"""Two-mode NNLS differential checks. Only synthetic dimensionless CPU inputs."""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for key in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "BLIS"):
        os.environ[key + "_NUM_THREADS"] = "1"

import mpmath as mp
import numpy as np
from scipy import sparse
from scipy.optimize import nnls
import torch


A = np.array([[4., 0, 0], [0, 3, 1], [0, 1, 3]])
H = np.array([[1., 1, 2]])
EPS = 2.**-10
# Columns are force images; dyadic entries and dyadic inverse of A.
GENERAL = [[1., 0], [0, 1], [1, 0]]
CHANGE = [[.25, 1], [.5, 0], [-.25, 1]]
AXES = [[1., 0], [0, 1], [0, 0]]
TILT = [[0., 0], [0, 0], [0, 1]]
CASES = {
    "both": (GENERAL, CHANGE, [2., 1, 1], (0, 1)),
    "edge": (GENERAL, CHANGE, [2., -1, 1], (0,)),
    "zero": (GENERAL, CHANGE, [-2., -1, -1], ()),
    "near": ([[1., 1], [0, EPS], [0, 0]], TILT, [2., EPS, .5], (0, 1)),
}
WEIGHTS = dict(raw=.25, guarded=.25, growth=.15, weighted=.10,
               energy=.15, motion=.05, goal=.05)
FILES = ("sparse_train", "hp_objective", "deterministic_csr", "hp_preparation_cache")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(root):
    root = Path(root).resolve()
    if not (root / "scripts/amhf_p12/sparse_train.py").is_file():
        root = root / "research_b08"
    paths = {key: root / "scripts/amhf_p12" / (key + ".py") for key in FILES}
    hashes = {key: digest(path) for key, path in paths.items()}
    sys.path.insert(0, str(root))
    try:
        modules = {}
        for key, path in paths.items():
            module = importlib.import_module("scripts.amhf_p12." + key)
            require(Path(module.__file__).resolve() == path, "wrong import " + key)
            modules[key] = module
    finally:
        sys.path.pop(0)
    hp = modules["hp_objective"]
    require(hp.C1_REVISION == "AMHF_R2_C1_PSEUDO_HUBER_V1"
            and hp.c1_weights() == WEIGHTS, "unexpected C1")
    return modules["sparse_train"], hp, hashes


def problem(name):
    B, D, r, support = CASES[name]
    return np.array(B), np.array(D), np.array(r), support


def kkt(B, D, r, support):
    """Residual convention w = r - B x. Differentiate the saddle system."""
    x = nnls(B, r)[0]
    require(tuple(np.flatnonzero(x)) == support, "unexpected NNLS face")
    w = r - B @ x
    dual = -B.T @ w
    inactive = sorted(set(range(2)) - set(support))
    I = list(support)
    require(np.all(dual[inactive] > 0), "no strict complementarity")
    dx = np.zeros(2)
    if I:
        C = B[:, I]
        K = np.block([[np.eye(3), C], [C.T, np.zeros((len(I), len(I)))]])
        rhs = np.r_[-D @ x, -D[:, I].T @ w]
        dx[I] = np.linalg.solve(K, rhs)[3:]
    dw = -D @ x - B @ dx
    defect = max([0., *abs(dual[I]), *abs((D.T @ w + B.T @ dw)[I])])
    require(defect <= 1e-10, "KKT defect")
    return x, dx, defect, dual


def quadratic_forms():
    # For exact synthetic teacher t=A^-1 r all numerators are forms in w.
    S = np.linalg.inv(A)
    return dict(stage=np.eye(3), weighted=np.diag(1 / A.diagonal()),
                energy=S, motion=S.T @ S, goal=S.T @ H.T @ H @ S)


def analytic(B, D, r, x, dx):
    """Values and directional derivatives; dx=0 gives the detached path."""
    w, dw = r - B @ x, -D @ x - B @ dx
    raw, draw = r - B.sum(1), -D.sum(1)
    values, deriv = {}, {}

    def add(key, y, dy, M, factor=1.):
        ref = factor * (r @ M @ r)
        require(ref > 0, "zero reference")
        values[key], deriv[key] = (y @ M @ y) / ref, 2 * (dy @ M @ y) / ref

    forms = quadratic_forms()
    for key, M in forms.items():
        add(key, w, dw, M)
    add("parent", w, dw, forms["stage"], 4.)
    add("raw_stage", raw, draw, forms["stage"])
    add("raw_parent", raw, draw, forms["stage"], 4.)
    add("raw_weighted", raw, draw, forms["weighted"])
    y, dy = B.sum(1), D.sum(1)
    a = max(0., (y @ r) / (y @ y))
    add("L_dir", r - a*y, -a*dy, forms["stage"])
    values["L_cone"], deriv["L_cone"] = values["stage"], deriv["stage"]
    q = math.sqrt(values["raw_stage"])
    values["excess"] = max(q-1, 0.)**2
    deriv["excess"] = (1-1/q)*deriv["raw_stage"] if q > 1 else 0.
    pairs = dict(raw=["raw_stage", "raw_parent"], guarded=["stage", "parent"],
                 growth=["excess"], weighted=["raw_weighted", "weighted"],
                 energy=["energy"], motion=["motion"], goal=["goal"])
    for term, keys in pairs.items():
        values["term_"+term] = sum(2*(math.sqrt(1+values[k])-1) for k in keys)/len(keys)
        deriv["term_"+term] = sum(deriv[k]/math.sqrt(1+values[k]) for k in keys)/len(keys)
    for table in (values, deriv):
        table["C1"] = sum(v*table["term_"+k] for k, v in WEIGHTS.items())
        table.update(x0=x[0] if table is values else dx[0], x1=x[1] if table is values else dx[1])
    return values, deriv


def direct(B, r, x, S, Hrow, sqrt):
    """Independent displacement-space evaluation for tensors and mp matrices."""
    def dot(u, v):
        return sum(u[i]*v[i] for i in range(len(r) if isinstance(r, torch.Tensor) else r.rows))

    def ratio(u, v):
        return dot(u, u)/dot(v, v)

    def weighted(u):
        return u[0]**2/4 + (u[1]**2 + u[2]**2)/3

    def huber(s):
        return 2*(sqrt(1+s)-1)

    y = B[:, 0] + B[:, 1]
    a = max(dot(y, r)/dot(y, y), 0.)
    w, raw = r-B@x, r-y
    e, t = S@(B@x)-S@r, S@r
    v = dict(x0=x[0], x1=x[1], stage=ratio(w, r), raw_stage=ratio(raw, r),
             weighted=weighted(w)/weighted(r), raw_weighted=weighted(raw)/weighted(r),
             energy=dot(e, -w)/dot(t, r), motion=ratio(e, t), goal=((Hrow@e)[0]/(Hrow@t)[0])**2,
             L_dir=ratio(r-a*y, r), L_cone=ratio(w, r))
    v.update(parent=v["stage"]/4, raw_parent=v["raw_stage"]/4,
             excess=max(sqrt(v["raw_stage"])-1, 0*v["raw_stage"])**2)
    v.update(term_raw=(huber(v["raw_stage"])+huber(v["raw_parent"]))/2,
             term_guarded=(huber(v["stage"])+huber(v["parent"]))/2,
             term_growth=huber(v["excess"]),
             term_weighted=(huber(v["weighted"])+huber(v["raw_weighted"]))/2,
             term_energy=huber(v["energy"]), term_motion=huber(v["motion"]),
             term_goal=huber(v["goal"]))
    v["C1"] = sum(c*v["term_"+k] for k, c in WEIGHTS.items())
    return v


def grad(values, theta):
    return {k: float(torch.autograd.grad(v, theta, retain_graph=True)[0])
            if isinstance(v, torch.Tensor) and v.requires_grad else 0. for k, v in values.items()}


def autodiff(B, D, r, support, frozen=False):
    theta = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    b = torch.from_numpy(B) + theta*torch.from_numpy(D)
    f = torch.from_numpy(r)
    x = torch.zeros_like(b[0])
    if support:
        I = list(support)
        Q, R = torch.linalg.qr(b[:, I], mode="reduced")
        x[I] = torch.linalg.solve(R, Q.T@f)
    if frozen:
        x = x.detach()
    v = direct(b, f, x, torch.linalg.inv(torch.from_numpy(A)), torch.from_numpy(H), torch.sqrt)
    return grad(v, theta)


def actual(st, hp, B, D, r, observe=True):
    """Execute the unmodified sparse pair and C1 including their backward."""
    theta = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    b = torch.from_numpy(B) + theta*torch.from_numpy(D)
    f = torch.from_numpy(r)[None]
    S = torch.linalg.inv(torch.from_numpy(A))
    decoder = SimpleNamespace(matrix=sparse.csr_matrix(A), lift=sparse.eye(3, format="csr"),
                              protected=sparse.csr_matrix([[1.], [0.], [0.]]), lower=[[2.]])
    physics = st.SparseObjective(decoder, device="cpu", goals=H)
    modes = (S@b).T
    result, trial = physics.protected_pair(
        modes[:1], modes[1:], f, f@S, hp_config=hp.C1_REVISION, parent_rhs=2*f,
        goal_eligible=torch.tensor([observe]))
    x = st._scales_from_images(f, b.T[None])[0]
    require(not x.requires_grad, "guard changed differentiation policy")
    require(torch.allclose(trial[0], x@modes, rtol=1e-11, atol=1e-11), "guard action")
    v = {"term_"+k: val[0] for k, val in result.terms.items()}
    v["C1"] = result.loss
    return x.tolist(), {k: float(val.detach()) for k, val in v.items()}, grad(v, theta)


def high_precision(B, D, r, support):
    """Enumerate faces anew; joint QR fit, no differentiated normal equations."""
    with mp.workdps(80):
        b, d, f, K, hrow = (mp.matrix(a.tolist()) for a in (B, D, r, A, H))
        S = K**-1

        def evaluate(z):
            C = b + z*d
            candidates = [mp.zeros(2, 1)]
            for j in range(2):
                ray = C[:, j]
                x = mp.zeros(2, 1)
                x[j] = max(mp.fdot(ray, f)/mp.fdot(ray, ray), 0)
                candidates.append(x)
            joint = mp.qr_solve(C, f)[0]
            if min(joint) > 0:
                candidates.append(joint)
            x = min(candidates, key=lambda a: mp.norm(f-C@a))
            require(tuple(i for i in range(2) if x[i] > 0) == support, "mp face change")
            return direct(C, f, x, S, hrow, mp.sqrt)

        def difference(h):
            plus, minus = evaluate(h), evaluate(-h)
            return {k: (v-minus[k])/(2*h) for k, v in plus.items()}

        p, q = difference(mp.mpf("1e-20")), difference(mp.mpf("1e-25"))
        drift = max(abs(p[k]-v)/(1+abs(v)) for k, v in q.items())
        require(drift <= mp.mpf("1e-25"), "mp step refinement")
        return {k: mp.nstr(v, 42) for k, v in q.items()}, float(drift)


def finite(B, D, r, support, h):
    def evaluate(z):
        C = B + z*D
        x = nnls(C, r)[0]
        require(tuple(np.flatnonzero(x)) == support, "FD face change")
        return analytic(C, D, r, x, x*0)[0]
    p, m = evaluate(h), evaluate(-h)
    return {k: (v-m[k])/(2*h) for k, v in p.items()}


def compare(test, ref, tol, label):
    errors = {k: abs(v-float(ref[k]))/(1+abs(float(ref[k]))) for k, v in test.items()}
    for key, err in errors.items():
        require(err <= tol, f"{label} {key} error={err}: {test[key]} vs {ref[key]}")
    return max(errors.values())


def verify_case(name, st, hp):
    B, D, r, I = problem(name)
    x, dx, defect, dual = kkt(B, D, r, I)
    v, full = analytic(B, D, r, x, dx)
    _, detached = analytic(B, D, r, x, 0*dx)
    ad = autodiff(B, D, r, I)
    frozen = autodiff(B, D, r, I, frozen=True)
    ref, drift = high_precision(B, D, r, I)
    near = name == "near"
    h = 2.**(-27 if near else -17)
    fd = [finite(B, D, r, I, step) for step in (h, h/2)]
    scales, vals, c1 = actual(st, hp, B, D, r)
    require(tuple(np.flatnonzero(scales)) == I, "C1 support")
    require(np.allclose(scales, x, rtol=1e-10, atol=1e-10), "C1 coefficients")
    require(full.keys() == ref.keys() == ad.keys() == frozen.keys(), "missing derivative")
    tol, fd_tol = (1e-7, 3e-6) if near else (1e-9, 1e-7)
    envelope = -2*((r-B@x)@(D@x))/(r@r)
    errors = dict(kkt=compare(full, ref, tol, name+" kkt"),
                  ad=compare(ad, ref, tol, name+" ad"),
                  detached=compare(frozen, detached, tol, name+" frozen"),
                  envelope=compare({"stage": envelope}, ref, tol, name+" envelope"),
                  actual_value=compare(vals, v, tol, name+" C1 values"),
                  actual_grad=compare(c1, detached, tol, name+" C1 detached"),
                  fd=[compare(g, ref, fd_tol, name+" fd") for g in fd])
    require(v["L_cone"] <= v["L_dir"]+1e-13 <= 1+2e-13, "cone inclusion")
    if name == "both":
        for key in ("weighted", "energy", "motion", "goal", "C1"):
            require(abs(full[key]-detached[key]) > 1e-5, "no witness for "+key)
    if name == "zero":
        require(np.all(dx == 0) and full["C1"] != 0 and full["stage"] == 0, "zero step")
    return dict(support=I, x=x.tolist(), dx=dx.tolist(), dual=dual.tolist(),
                condition=float(np.linalg.cond(B)), defect=defect, value=v, kkt=full,
                envelope=envelope, detached=detached, ad=ad, ad_detached=frozen,
                mp80=ref, mp_drift=drift, h=h, fd=fd, actual=c1, errors=errors)


def boundaries(st):
    B, D, r = np.array(AXES), np.array(TILT), np.array([2., 0, 1])

    def scales(C, f):
        return st._scales_from_images(torch.from_numpy(f)[None],
                                      torch.from_numpy(C.T)[None])[0].numpy()

    def evaluate(z):
        C = B + z*D
        x = scales(C, r)
        require(np.allclose(x, [2., max(z, 0.)/(1+z*z)], atol=1e-14, rtol=1e-12), "switch")
        return analytic(C, D, r, x, 0*x)[0]

    base = evaluate(0.)
    slopes = []
    for h in (2.**-12, 2.**-18):
        for z in (-h, h):
            v = evaluate(z)
            row = {k: (v[k]-base[k])/z for k in ("x1", "stage", "energy", "motion", "goal", "C1")}
            require(abs(row["x1"]-float(z > 0)) <= h*h, "one-sided slope")
            require(abs(row["stage"]) < h, "envelope at switch")
            slopes.append(dict(step=z, **row))
    require(abs(slopes[-1]["energy"]-slopes[-2]["energy"]) > .1, "energy kink")
    ranks = []
    for eps in (2.**-31, 2.**-34, 0.):
        C = np.array([[1., 1], [0, eps], [0, 0]])
        f = C.sum(1)
        x = scales(C, f)
        gap = float(np.linalg.norm(f-C@x))
        require((gap == 0 if eps != 2.**-34 else gap == eps), "rank threshold")
        ranks.append(dict(eps=eps, x=x.tolist(), norm=gap, ideal_norm=0.))
    return dict(switch=slopes, rank=ranks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="public checkout or its parent")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    st, hp, hashes = source(args.root)
    np.linalg.cholesky(A)
    cases = {key: verify_case(key, st, hp) for key in CASES}
    data = dict(cases=cases, boundaries=boundaries(st), sha256=hashes,
                program=digest(Path(__file__)), cpu_threads=torch.get_num_threads(),
                interop=torch.get_num_interop_threads(), seconds=time.perf_counter()-start)
    payload = json.dumps(data, indent=2, allow_nan=False)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/"envelope.json").open("x", encoding="utf-8") as handle:
        handle.write(payload+"\n")
    print("PASS", len(cases), "synthetic cases + support and rank boundaries", data["seconds"])


if __name__ == "__main__":
    main()
