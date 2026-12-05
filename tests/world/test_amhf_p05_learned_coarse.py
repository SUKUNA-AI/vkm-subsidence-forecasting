"""Controls for the fixed positive native coarse preconditioner."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
from scipy import sparse

torch = pytest.importorskip("torch")

_scripts = Path(__file__).resolve().parents[2] / "scripts" / "amhf_p05"
with patch.object(sys, "path", [str(_scripts), *sys.path]):
    from learned_coarse import additive_inverse, checked_gram


def test_native_additive_coarse_inverse_matches_exact_small_matrix():
    matrix = sparse.csr_matrix([[8.0, -2.0, 0.0], [-2.0, 6.0, -1.0], [0.0, -1.0, 3.0]])
    basis = sparse.csr_matrix([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    factor = checked_gram(matrix, basis)
    apply = additive_inverse(matrix, basis, factor, device="cpu")
    response = apply(torch.eye(3, dtype=torch.float64)).numpy()
    z = basis.toarray()
    expected = np.diag(1.0 / matrix.diagonal()) + z @ np.linalg.solve(z.T @ matrix @ z, z.T)
    np.testing.assert_allclose(response, expected, atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(response, response.T, atol=1e-14, rtol=0.0)
    assert np.linalg.eigvalsh(response).min() > 0.0


def test_rank_deficient_coarse_operator_is_rejected_before_application():
    matrix = sparse.eye(3, format="csr")
    duplicate = sparse.csr_matrix([[1.0, 1.0], [3.0, 3.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="singular"):
        checked_gram(matrix, duplicate)
