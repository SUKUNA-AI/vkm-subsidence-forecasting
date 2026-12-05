import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy import sparse

from scripts.amhf_p07.hypre_benchmark import (
    bridge_path,
    bridge_report,
    digest,
    factor_congruence,
    native_functions,
    native_gate,
    prepare_stream,
)


def test_stale_cholesky_witness_fails():
    matrix = sparse.diags([4.0, 9.0, 16.0], format="csr")
    factor = sparse.diags([3.0, 4.0, 2.0], format="csc")
    order = np.array([1, 2, 0])
    assert max(factor_congruence(matrix, factor, order, np.ones(3))) < np.finfo(float).eps
    with pytest.raises(ValueError, match="congruence"):
        factor_congruence(matrix, factor, np.arange(3), np.ones(3))


def test_nodal_binding_rejects_partially_constrained_native_nodes(tmp_path):
    basis = sparse.csr_matrix((np.ones(3), ([0, 1, 5], [0, 1, 2])), shape=(6, 3))
    basis_path, free_path = tmp_path / "basis.npz", tmp_path / "free.npz"
    sparse.save_npz(basis_path, basis)
    np.savez(free_path, free_raw=[0, 1, 5])
    source = {"sha256": "a", "matrix_digest": "b"}
    binding = {
        "classification": "SPD_QUALIFIED_ADOPTED_CHOLESKY_SCOPE",
        "outputs": {
            "A_NATIVE_CSR": source, "A_HALF_NATIVE_CSR": source,
            "ALGB_VECTORS": {"path": str(free_path), "sha256": digest(free_path)},
            "P_NATIVE_CSR": {"path": str(basis_path), "sha256": digest(basis_path)},
        },
    }
    with pytest.raises(ValueError, match="Partially constrained"):
        native_functions(binding, {"exact_matrix": source, "matrix_shape": [3, 3]})


@pytest.mark.native_source
@pytest.mark.skipif("AMHF_HYPRE_BRIDGE" not in os.environ, reason="External hypre bridge not configured")
def test_real_ij_bridge_qualifies_scaled_manufactured_spd(tmp_path):
    # Native answer and goals are analytical; a nontrivial diagonal congruence is in the stream.
    n = 96
    h = np.geomspace(1., 1000., n)
    matrix = sparse.diags([-h[:-1] * h[1:], 2.2 * h * h, -h[:-1] * h[1:]], [-1, 0, 1],
                         shape=(n, n), format="csr")
    oracle = np.column_stack((np.sin(np.arange(n) / n), np.cos(np.arange(n) / n)))
    rhs = matrix @ oracle
    src, dst, tsv = (tmp_path / name for name in ("in.bin", "out.bin", "receipt.tsv"))
    scale = prepare_stream(src, matrix, matrix.diagonal(), rhs, repeats=2)
    distro = os.environ.get("AMHF_HYPRE_WSL")
    command = [bridge_path(path, distro) for path in
               (Path(os.environ["AMHF_HYPRE_BRIDGE"]), src, dst, tsv)]
    if distro:
        command = ["wsl.exe", "-d", distro, "--", "env", "OMP_NUM_THREADS=2",
                   "OMP_DYNAMIC=FALSE", *command]
    proc = subprocess.run([*command, "100"], check=True, capture_output=True, text=True,
                          env={**os.environ, "OMP_NUM_THREADS": "2", "OMP_DYNAMIC": "FALSE"},
                          timeout=30)
    profile = bridge_report(tsv, proc.stdout)
    assert profile["preconditioner_probe_pass"]
    assert profile["grid_sizes"][0] == n
    assert profile["level_nnz"][0] == matrix.nnz
    assert profile["actual_relax_down_up_coarse"][:2] == [6, 6]
    assert all(row["converged"] and row["iterations"] < 100 for row in profile["rhs"])
    result = np.fromfile(dst, dtype="<f8").reshape(2, 2, n)
    np.testing.assert_array_equal(result[0], result[1])
    assert all(row["accepted"] for row in native_gate(
        matrix, rhs, result[0].T * scale[:, None], oracle, sparse.eye(n, format="csr")))
