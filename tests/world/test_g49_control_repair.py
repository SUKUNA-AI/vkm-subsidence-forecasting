import importlib
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def native_modules(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "scripts" / "amhf_p04"
    monkeypatch.syspath_prepend(str(scripts))
    return importlib.import_module("native_g49_bridge_r3"), importlib.import_module("native_hook")


def test_numpy_warm_start_flags_have_json_types(native_modules):
    bridge, _ = native_modules
    gate = {"warm_admitted": np.bool_(True), "tested_warm_start_difference_vs_deterministic": 0.5}
    bridge.check_warm_before_schur(gate, 1.0)
    assert json.loads(json.dumps(gate, allow_nan=False))["learned_effect_above_fp64_floor"] is True
    gate["tested_warm_start_difference_vs_deterministic"] = 0.0
    with pytest.raises(RuntimeError, match="original factor"):
        bridge.check_warm_before_schur(gate, 1.0)
    assert json.loads(json.dumps(gate, allow_nan=False))["learned_effect_above_fp64_floor"] is False


def test_rejected_warm_path_calls_only_adopted_factor(native_modules):
    bridge, hook = native_modules
    touched = []
    gate = {"warm_admitted": np.bool_(False), "tested_warm_start_difference_vs_deterministic": 0.0}

    def candidate(rhs):
        bridge.check_warm_before_schur(gate, 1.0)
        touched.append("Schur")
        return rhs

    def factor(rhs):
        touched.append("adopted factor")
        return rhs / 2.0

    calls = []
    solve = hook.guarded_solver(
        2.0 * np.eye(2), "bound-matrix", 1, factor,
        hook.LinearCandidate("learned", "bound-matrix", candidate), calls,
    )
    np.testing.assert_array_equal(solve(np.array([2.0, 4.0])), [1.0, 2.0])
    assert touched == ["adopted factor"]
    assert calls[-1]["factor_fallback"] is True
