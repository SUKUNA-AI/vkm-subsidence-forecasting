"""Synthetic CPU only. Set ENVELOPE_PUBLIC_ROOT for a separate checkout."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest


def module_path():
    for parent in Path(__file__).resolve().parents:
        for location in ("check_envelope.py", "scripts/amhf_b08_cpu/check_envelope.py"):
            candidate = parent / location
            if candidate.is_file():
                return candidate
    raise FileNotFoundError("check_envelope.py")


spec = importlib.util.spec_from_file_location("check_envelope", module_path())
env = importlib.util.module_from_spec(spec)
spec.loader.exec_module(env)


@pytest.fixture(scope="module")
def public():
    root = os.getenv("ENVELOPE_PUBLIC_ROOT") or next(
        p for p in module_path().parents if (p/"scripts/amhf_p12/sparse_train.py").exists())
    return env.source(root)


@pytest.fixture(scope="module")
def report(public):
    st, hp, hashes = public
    path = os.getenv("ENVELOPE_RECEIPT")
    if path:
        result = json.loads(Path(path).read_text(encoding="utf-8"))
        assert result["sha256"] == hashes
        assert result["program"] == env.digest(module_path())
        assert result["cpu_threads"] == result["interop"] == 1
        return result
    return dict(cases={k: env.verify_case(k, st, hp) for k in env.CASES},
                boundaries=env.boundaries(st))


@pytest.mark.parametrize("name", env.CASES)
def test_fixed_face(name, report):
    case = report["cases"][name]
    assert tuple(case["support"]) == env.CASES[name][3]
    assert case["defect"] <= 1e-10
    assert case["mp_drift"] <= 1e-25
    for key in ("stage", "parent", "term_guarded", "L_cone", "L_dir"):
        assert case["kkt"][key] == pytest.approx(case["detached"][key], abs=1e-10)
    for k in case["kkt"]:
        ref = float(case["mp80"][k])
        for method in ("ad", "kkt"):
            assert abs(case[method][k]-ref) <= (1e-7 if name == "near" else 1e-9)*(1+abs(ref))
        for fd in case["fd"]:
            assert abs(fd[k]-ref) <= (3e-6 if name == "near" else 1e-7)*(1+abs(ref))
    for k, v in case["actual"].items():
        assert v == pytest.approx(case["detached"][k], rel=1e-9, abs=1e-9)


def test_auxiliary_differentials(report):
    c = report["cases"]["both"]
    for k in ("weighted", "energy", "motion", "goal", "C1"):
        assert abs(c["kkt"][k]-c["detached"][k]) > 1e-5
    assert c["value"]["L_cone"] < c["value"]["L_dir"]
    assert report["cases"]["near"]["condition"] > 2000


def test_zero_and_switch(report):
    zero = report["cases"]["zero"]
    assert zero["value"]["stage"] == 1
    assert zero["kkt"]["term_growth"] != 0
    assert all(zero["kkt"][k] == 0 for k in ("stage", "weighted", "energy", "motion", "goal"))
    left, right = report["boundaries"]["switch"][-2:]
    assert left["x1"] == 0 and right["x1"] == pytest.approx(1)
    # w(0)=e3, w'(0+)=-e2 and inv(A)[1,2]=-1/8.
    inv = np.linalg.inv(env.A)
    r = np.array([2., 0, 1])
    limit = -2*inv[1, 2]/(r@inv@r)
    assert limit == pytest.approx(2/11)
    assert left["energy"] == 0 and right["energy"] == pytest.approx(limit, abs=1e-5)
    assert abs(left["C1"]-right["C1"]) > .03
    assert abs(left["stage"]-right["stage"]) < 1e-6
    above, below, singular = report["boundaries"]["rank"]
    assert above["norm"] == singular["norm"] == 0 < below["norm"]


def test_optional_goal(public):
    st, hp, _ = public
    B, D, r, _ = env.problem("both")
    _, v, g = env.actual(st, hp, B, D, r, observe=False)
    _, val, grad = env.actual(st, hp, B, D, r, observe=True)
    for off, on in ((v, val), (g, grad)):
        assert off["term_goal"] == 0
        assert off["C1"] == pytest.approx(on["C1"]-.05*on["term_goal"])


def test_rescaling_and_exact_match(public):
    st, hp, _ = public
    B, _, r, support = env.problem("both")
    D = B * np.array([1., -2.])
    x, dx, _, _ = env.kkt(B, D, r, support)
    _, g = env.analytic(B, D, r, x, dx)
    np.testing.assert_allclose(dx, [-1.5, 2.], atol=1e-14)
    for k in ("stage", "energy", "weighted", "motion", "goal"):
        assert abs(g[k]) < 1e-14
    assert abs(g["L_dir"]) > 1e-3
    _, vals, deriv = env.actual(st, hp, B, D, B.sum(1))
    assert abs(vals["C1"]) < 1e-25
    assert abs(deriv["C1"]) < 1e-12


def test_wrong_support_fails():
    B, D, r, _ = env.problem("edge")
    with pytest.raises(AssertionError, match="face"):
        env.kkt(B, D, r, (0, 1))


def test_sign_reversal_and_no_gradient_on_zero_step(report):
    near = report["cases"]["near"]
    assert near["kkt"]["C1"] > 0 > near["actual"]["C1"]
    assert near["dx"] == pytest.approx([-2**19, 2**19])
    c = report["cases"]["both"]
    assert c["kkt"]["goal"] < 0 < c["detached"]["goal"]
    assert c["kkt"]["term_guarded"] == pytest.approx(c["actual"]["term_guarded"])
    assert report["cases"]["zero"]["actual"]["term_guarded"] == 0.


def test_observation_reference_must_be_nonzero(public):
    st, hp, _ = public
    # t=(1,-1,0) implies Ht=0 for an otherwise valid target.
    r = env.A @ np.array([1., -1, 0])
    B, D, _, _ = env.problem("both")
    with pytest.raises(FloatingPointError, match="reference"):
        env.actual(st, hp, B, D, r)
    env.actual(st, hp, B, D, r, observe=False)
