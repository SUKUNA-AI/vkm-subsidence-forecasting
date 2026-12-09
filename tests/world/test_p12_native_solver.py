import numpy as np
import pytest
from scipy import sparse

from scripts.amhf_p11.run_hybrid_b23 import EquilibratedPcg
from vkm_world.representations.world0.forecast_learning import best_residual_modes, refine_learned_seed
from vkm_world.representations.world0.solver_capability import classify


def test_safeguarded_residual_updates_improve_original_system_without_mutating_input():
    matrix = sparse.diags([1., 5., 12., 20.], format="csr")
    rhs = np.array([3., 7., 1., 2.])
    base = np.array([3., 0., 0., 0.])
    original = base.copy()
    proposal = np.array([0., .1, 0., 0.])
    saved_proposal = proposal.copy()
    solved, evidence = refine_learned_seed(matrix, rhs, base, proposal,
        propose=lambda residual: np.r_[0., residual[1:] / matrix.diagonal()[1:]], updates=2)
    np.testing.assert_array_equal(base, original)
    np.testing.assert_array_equal(proposal, saved_proposal)
    assert evidence[0]["accepted"]
    assert np.linalg.norm(rhs - matrix @ (base + solved)) < 1e-14
    unchanged, evidence = refine_learned_seed(matrix, rhs, base, proposal,
        propose=lambda residual: -residual.copy(), updates=1)
    np.testing.assert_array_equal(unchanged, saved_proposal)
    assert evidence == []


def test_partition_pcg_keeps_fixed_spd_preconditioner_in_original_coordinates():
    pytest.importorskip("torch")
    from vkm_world.representations.world0.pse_full_domain import build_full_domain

    n = 21
    a = sparse.diags([np.ones(n-1) * -.5, np.arange(2, n+2), np.ones(n-1) * -.5],
                     offsets=[-1, 0, 1], format="csr")
    g = sparse.csr_matrix((np.ones(1), ([0], [0])), shape=(n, 1))
    case = build_full_domain(a, np.arange(n), protected=g, partition_size=6)
    active = EquilibratedPcg(a, classify(a), 64, partition_mechanics=case.mechanics)
    rhs = np.linspace(-1., 2., n)
    answer = active(rhs, np.zeros_like(rhs))
    np.testing.assert_allclose(a @ answer, rhs, rtol=2e-11, atol=1e-11)
    assert active.last_run["preconditioner"] == "FIXED_SPD_BLOCK_JACOBI"
    with pytest.raises(ValueError, match="exact qualified SPD carrier"):
        EquilibratedPcg(a * 2, classify(a * 2), 64, partition_mechanics=case.mechanics)


def test_original_residual_safeguard_uses_both_compatible_modes_and_falls_back_on_rank_loss():
    a = sparse.diags([10., 2., 1.], format="csr")
    r = np.array([3., 4., 1.])
    base = np.array([0., 0., 1.])
    fine, coarse = np.array([1., 0., 0.]), np.array([0., 1., 0.])
    step, report = best_residual_modes(a, r, base, [fine, coarse])
    np.testing.assert_allclose(a @ (base + step), r, rtol=0., atol=1e-14)
    assert report["fine_weight"] > 0. and report["coarse_weight"] > 0.
    fallback, report = best_residual_modes(a, r, base, [fine, -fine])
    np.testing.assert_allclose(fallback, [.3, 0., 0.])
    assert report["coarse_weight"] == 0.



def test_evicted_partition_pcg_releases_mechanics_without_cyclic_gc():
    import gc
    import weakref

    pytest.importorskip("torch")
    from scripts.amhf_p12.sparse_train import ResidentCache
    from vkm_world.representations.world0.pse_full_domain import build_full_domain

    n = 21
    matrix = sparse.diags([np.ones(n - 1) * -.5, np.arange(2, n + 2), np.ones(n - 1) * -.5],
                          offsets=[-1, 0, 1], format="csr")
    protected = sparse.csr_matrix((np.ones(1), ([0], [0])), shape=(n, 1))
    capability = classify(matrix)
    cache = ResidentCache(1)

    def build():
        domain = build_full_domain(matrix, np.arange(n), protected=protected, partition_size=6)
        pcg = EquilibratedPcg(matrix, capability, 64, partition_mechanics=domain.mechanics)
        return domain, pcg

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        entry = cache.get_host("first", 1, build)
        old_pcg = weakref.ref(entry[1])
        old_mechanics = weakref.ref(entry[0].mechanics)
        del entry
        next_entry = cache.get_host("second", 1, build)
        assert cache.host_evictions == 1
        assert old_pcg() is None
        assert old_mechanics() is None
        rhs = np.linspace(-1., 2., n)
        answer = next_entry[1](rhs, np.zeros_like(rhs))
        np.testing.assert_allclose(matrix @ answer, rhs, rtol=2e-11, atol=1e-11)
    finally:
        if was_enabled:
            gc.enable()
