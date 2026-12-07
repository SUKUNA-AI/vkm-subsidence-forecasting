from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0.forecast_learning import PhysicalPseAction, PseBinding
from vkm_world.representations.world0.pse_decoder import ResidentPrecisionError
from vkm_world.representations.world0.step_context import StepContext


@pytest.mark.parametrize("useful, expected", [(True, "RAW_ACCEPTED"), (False, "FULL_EXACT_FALLBACK")])
def test_pse_placement_does_not_attribute_an_exact_fallback_to_learning(useful, expected):
    matrix = sparse.diags([2., 4.], format="csr")
    decoder = SimpleNamespace(matrix=matrix, protected=None)
    carrier = SimpleNamespace(binding=SimpleNamespace(decoder=decoder))
    digest = "d" * 64
    fields = {"U": np.zeros(2), "Q": np.ones(2), "D": np.ones(2)}
    native = StepContext("HALF2", 4, 8, "a" * 64, digest, 1, fields, ("fill",))
    recovered = []

    def propose(bound, parent_q, residual, *, operator_sha256, global_action):
        assert bound is carrier and operator_sha256 == digest
        recovered.append(parent_q.copy())
        lifted = residual / matrix.diagonal() if useful else np.zeros(2)
        return SimpleNamespace(global_seed=np.zeros(2), protected_bypass=np.zeros(2),
                               learned_complement=lifted)

    model = SimpleNamespace(propose=propose)
    action = PhysicalPseAction(PseBinding(model, carrier, digest, lambda ctx: ctx.parent_fields["Q"]),
                                exact=lambda rhs: rhs / matrix.diagonal())
    rhs = np.array([3., 9.])
    np.testing.assert_array_equal(action(rhs, native), rhs / matrix.diagonal())
    np.testing.assert_array_equal(recovered[0], fields["Q"])
    row, = action.witnesses
    assert row["learned_linear"] is useful
    assert row["selected"]["route"] == expected
    assert row["raw"]["route"] == ("RAW_ACCEPTED" if useful else "RAW_REJECTED")


def test_pse_precision_rejection_runs_the_guarded_exact_fallback():
    matrix = sparse.diags([2., 4.], format="csr")
    decoder = SimpleNamespace(matrix=matrix, protected=None)
    carrier = SimpleNamespace(binding=SimpleNamespace(decoder=decoder))
    digest = "d" * 64
    fields = {"U": np.zeros(2), "Q": np.ones(2), "D": np.ones(2)}
    context = StepContext("HALF2", 4, 8, "a" * 64, digest, 1, fields, ())

    def rejected(*args, **kwargs):
        raise ResidentPrecisionError("Residual cannot be represented")

    action = PhysicalPseAction(PseBinding(SimpleNamespace(propose=rejected), carrier, digest, lambda ctx: None),
                                exact=lambda rhs: rhs / matrix.diagonal())
    rhs = np.array([3., 9.])
    np.testing.assert_array_equal(action(rhs, context), rhs / matrix.diagonal())
    row, = action.witnesses
    assert row["raw"]["route"] == "RAW_REJECTED"
    assert row["raw"]["error"] == "Residual cannot be represented"
    assert row["selected"]["route"] == "FULL_EXACT_FALLBACK"
    assert not row["learned_linear"]
