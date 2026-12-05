import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "amhf_p07" / "integrate_causal.py"
SPEC = importlib.util.spec_from_file_location("p07_causal_integration", SCRIPT)
causal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(causal)


def test_native_rhs_gate_preserves_c01_order_under_strong_cancellation():
    p = sparse.eye(1, format="csr")
    model = {
        "free": np.array([0]), "P": p, "D": np.ones(1), "raw_forms": {"S": p},
        "forms": {"S": p, "F": np.array([1.e16])},
    }
    physics = SimpleNamespace(RATE=0., check_virtual_memory=lambda *_: np.zeros(1))
    bound = SimpleNamespace(model=model, cohorts=[], engine=SimpleNamespace(physics=physics))
    context = SimpleNamespace(dt_s=1, parent_fields={}, scaled_uq=lambda _: (np.array([1.e16]), np.ones(1)))
    ordered, structural, affine = causal.split_native_rhs(bound, {"A": p}, context)
    assert ordered[0] == 0.
    assert (structural+affine)[0] == -1.


def test_pair_readback_rejects_reuse_of_origin_q_for_second_half():
    initial, next_half, selected = {"Q": "q0"}, {"Q": "q1"}, {"Q": "q2"}
    def row(phase, start, end, parent, result, digest):
        return dict(phase=phase, begin_s=start, end_s=end, recipe_sha256="b",
                    operator_sha256=digest, parent_sha256=parent["Q"],
                    parent_field_sha256=parent, result_field_sha256=result)
    rows = [
        row("FULL", 10, 30, initial, {"Q": "trial"}, "full"),
        row("HALF1", 10, 20, initial, next_half, "half"),
        row("HALF2", 20, 30, next_half, selected, "half"),
    ]
    assert causal.compare_context_chain({"substep_contexts": rows}, rows, initial, selected)["half2_Q_changed"]
    rows[2] = row("HALF2", 20, 30, initial, selected, "half")
    with pytest.raises(ValueError, match="HALF2"):
        causal.compare_context_chain({"substep_contexts": rows}, rows, initial, selected)
