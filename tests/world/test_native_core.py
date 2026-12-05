"""Native extension qualification only when an isolated built library is supplied."""
import os

import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0.native_core import Backend, Layout, NativeCore, NativeCoreError


pytestmark = pytest.mark.native_source


@pytest.fixture(scope="module")
def core():
    path = os.environ.get("AMHF_NATIVE_CORE_LIBRARY")
    if not path:
        pytest.skip("Set AMHF_NATIVE_CORE_LIBRARY to an isolated build")
    cuda_dir = os.environ.get("AMHF_NATIVE_DLL_DIRECTORY")
    return NativeCore(path, dll_directories=[cuda_dir] if cuda_dir else [])


@pytest.fixture()
def csr():
    # Rectangular, signed and containing a genuine empty row.
    return sparse.csr_matrix(np.array([[2., 0., -1.], [0., 0., 0.], [0., 7., 4.], [1., 0., 0.]]))


@pytest.mark.parametrize("layout", list(Layout))
def test_cpu_abi_lifetime_and_precision(core, csr, layout):
    assert core.runtime()["abi_version"] == 1
    original = csr.copy()
    rhs = np.arange(6, dtype=np.float64).reshape(3, 2)
    with core.csr_plan(csr, 2, layout=layout) as plan:
        with pytest.raises(NativeCoreError, match="missing completed result"):
            plan.download()
        csr.data *= 3.
        # The native plan owns the original matrix bytes.
        assert plan.resident_bytes > 0
        np.testing.assert_array_equal(plan.apply(rhs), original @ rhs)
        np.testing.assert_array_equal(plan.apply(-rhs), original @ -rhs)
        assert plan.execute(2) >= 0.
        with pytest.raises(NativeCoreError, match="expected finite"):
            plan.upload(np.full((3, 2), np.nan))
        with pytest.raises(NativeCoreError, match="missing completed result"):
            plan.download()
    with pytest.raises(RuntimeError, match="closed"):
        plan.apply(rhs)
    plan.close()


def test_cpu_rejects_bad_operator_without_reinterpreting_buffers(core, csr):
    malformed = csr.copy()
    malformed.indptr[1] = -1
    with pytest.raises(OverflowError, match="int32"):
        core.csr_plan(malformed, 2)
    duplicated = csr.copy()
    duplicated.indices[1] = duplicated.indices[0]
    with pytest.raises(NativeCoreError, match="sorted and duplicate-free"):
        core.csr_plan(duplicated, 2)
    unsorted = csr.copy()
    unsorted.indices[:2] = unsorted.indices[:2][::-1]
    with pytest.raises(NativeCoreError, match="sorted and duplicate-free"):
        core.csr_plan(unsorted, 2)
    overflow = csr.copy()
    overflow.indices = np.array([2**31, 0, 0, 0, 0], dtype=np.int64)
    with pytest.raises(OverflowError, match="int32"):
        core.csr_plan(overflow, 2)
    with pytest.raises(TypeError, match="FP64"):
        core.csr_plan(csr.astype(np.float32), 2)
    with pytest.raises(TypeError, match="CSR"):
        core.csr_plan(csr.tocoo(), 2)


def test_cpu_only_build_reports_cuda_unavailable(core):
    if core.runtime()["cuda_enabled"]:
        pytest.skip("CUDA backend present in this build")
    with pytest.raises(NativeCoreError, match="not compiled") as caught:
        core.runtime(Backend.CUDA_SPMM)
    assert caught.value.status == 2


@pytest.mark.parametrize(("backend", "layout"), [
    (Backend.CUDA_SPMM, Layout.ROW_MAJOR),
    (Backend.CUDA_SPMM, Layout.COLUMN_MAJOR),
    (Backend.CUDA_INDEPENDENT_SPMV, Layout.COLUMN_MAJOR),
])
def test_cuda_native_sm120_and_original_buffers(core, csr, backend, layout):
    if os.environ.get("AMHF_NATIVE_GPU_TESTS") != "1":
        pytest.skip("CUDA execution must be enabled within the shared device lease")
    runtime = core.runtime(backend)
    assert (runtime["device_major"], runtime["device_minor"]) == (12, 0)
    assert core.cuda_probe() == {"binary_version": 120, "value": 3.25}
    rhs = np.array([[1., 0.], [0., 0.], [-3., 0.]])
    with core.csr_plan(csr, 2, backend=backend, layout=layout) as plan:
        assert plan.resident_bytes > 0
        np.testing.assert_array_equal(plan.apply(rhs), csr @ rhs)
        np.testing.assert_array_equal(plan.apply(-rhs), csr @ -rhs)
    with pytest.raises(NativeCoreError, match="allocation limit") as caught:
        core.csr_plan(csr, 2, backend=backend, layout=layout, allocation_limit=1)
    assert caught.value.status == 2

@pytest.fixture(params=[None, 0], ids=["cpu", "cuda"])
def device(request):
    if request.param == 0 and os.environ.get("AMHF_NATIVE_GPU_TESTS") != "1":
        pytest.skip("CUDA execution must be enabled within the shared device lease")
    return request.param


def test_native_maxwell_trial_and_energy_match_fixed_support_reference(core, device):
    from vkm_world.representations.world0.maxwell_coefficients import MaxwellGroup, update, work_terms

    old = np.array([[[-0., 1.], [1., -2.]], [[1., 1.], [.5, 1.5]]])
    drive = np.array([[.25, 2.], [1., -1.]])
    previous = np.array([[1., 2.], [.25, -.25]])
    ratios = np.array([[0., 0.], [1e-14, 1e4]])
    original_old = old.copy()
    expected = np.stack([update(q, u, r) for q, u, r in zip(old, drive, ratios, strict=True)])
    actual, _ = core.maxwell_be_trial(old, drive, ratios, device=device)
    np.testing.assert_array_equal(actual[0].view(np.uint64), old[0].view(np.uint64))
    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=2e-16)
    np.testing.assert_array_equal(old.view(np.uint64), original_old.view(np.uint64))
    elastic = np.array([[3., .25], [.25, 4.]])
    groups = np.array([[[1., -.25], [-.25, .75]], [[.5, 0.], [0., .9]]])
    packed_groups = [MaxwellGroup(1., sparse.csr_matrix(s)) for s in groups]
    expected_work = np.array([
        work_terms(sparse.csr_matrix(elastic), packed_groups, h, u0, u1, q0, q1)
        for h, u0, u1, q0, q1 in zip(ratios, previous, drive, old, expected, strict=True)
    ])
    ledger, _ = core.maxwell_work_dense(elastic, groups, previous, drive, old, actual, ratios, device=device)
    np.testing.assert_allclose(ledger, expected_work, rtol=1e-12, atol=1e-14)
    invalid = actual.copy()
    invalid[0, 0, 0] = 2.
    with pytest.raises(NativeCoreError, match="zero ratio"):
        core.maxwell_work_dense(elastic, groups, previous, drive, old, invalid, ratios, device=device)
    ratios[0, 0] = -1.
    with pytest.raises(NativeCoreError, match="nonnegative Maxwell"):
        core.maxwell_be_trial(old, drive, ratios, device=device)


def test_native_compensated_signed_work_and_schur_from_lower(core, device):
    from scipy.linalg import solve_triangular

    offsets = np.array([0, 1, 4, 4, 6], dtype=np.int64)
    force = np.array([3., 1e17, 1., -1e17, -2., 4.])
    trace = np.ones(6)
    weight = np.array([.5, 1., 1., 1., 2., .25])
    out, _ = core.segment_work(offsets, force, trace, weight, device=device)
    np.testing.assert_array_equal(out, np.array([1.5, 1., 0., -3.]))
    offsets[2] = 7
    with pytest.raises(NativeCoreError, match="offset"):
        core.segment_work(offsets, force, trace, weight, device=device)
    lower = np.array([[[2., 0.], [.25, 1.]], [[1.5, 0.], [-.75, 4.]]])
    coupling = np.array([[[.1, -.2], [.4, .5]], [[.125, .3], [-.4, .8]]])
    remaining = np.array([[[5., 2.], [2., 4.]], [[7., 2.], [2., 4.]]])
    transforms = [solve_triangular(l, g, lower=True) for l, g in zip(lower, coupling, strict=True)]
    expected = np.stack([r-t.T @ t for r, t in zip(remaining, transforms, strict=True)])
    reduced, _ = core.schur_from_lower(lower, coupling, remaining, device=device)
    np.testing.assert_allclose(reduced, expected, rtol=2e-15, atol=2e-15)
    lower[0, 1, 1] = -1.
    with pytest.raises(NativeCoreError, match="positive diagonal"):
        core.schur_from_lower(lower, coupling, remaining, device=device)


def test_native_affine_prefix_preserves_chronology_and_restart(core, device):
    a = np.array([[1., 0.], [2., 1.], [3., -2.], [0., 1.], [1., 1.]])
    b = np.array([[0., -0.], [1., 0.], [4., 1.], [-0., 0.], [-0., 0.]])
    initial = np.array([-0., 2.])
    expected = np.array([[-0., -0.], [1., -0.], [7., 1.], [-0., 1.], [-0., 1.]])
    states, _ = core.affine_prefix(a, b, initial, device=device)
    np.testing.assert_array_equal(states.view(np.uint64), expected.view(np.uint64))
    before, _ = core.affine_prefix(a[:2], b[:2], initial, device=device)
    after, _ = core.affine_prefix(a[2:], b[2:], before[-1], device=device)
    np.testing.assert_array_equal(after.view(np.uint64), expected[2:].view(np.uint64))

    with pytest.raises(NativeCoreError, match="finite|normal FP64"):
        core.affine_prefix(np.full((2, 1), 1e308), np.zeros((2, 1)), np.ones(1), device=device)


def test_native_affine_prefix_does_not_narrow_product_range(core, device):
    a = np.array([[1e-200, 1e200], [1e-200, 1e200]])
    b = np.zeros_like(a)
    initial = np.array([1e300, 1e-300])
    states, _ = core.affine_prefix(a, b, initial, device=device)
    np.testing.assert_allclose(states, np.array([[1e100, 1e-100], [1e-100, 1e100]]),
                               rtol=2e-15, atol=0.)

    a = np.array([[1e-200], [1e-200], [1e200]])
    b = np.zeros_like(a)
    initial = np.ones(1)
    if device is None:
        states, _ = core.affine_prefix(a, b, initial)
        np.testing.assert_array_equal(states[:, 0], np.array([1e-200, 0., 0.]))
    else:
        with pytest.raises(NativeCoreError, match="normal FP64") as unsupported:
            core.affine_prefix(a, b, initial, device=device)
        assert unsupported.value.status == 2

    a = np.full((2, 1), 1e200)
    b = np.array([[-1e200], [1.]])
    if device is None:
        states, _ = core.affine_prefix(a, b, initial)
        np.testing.assert_array_equal(states[:, 0], np.array([0., 1.]))
    else:
        with pytest.raises(NativeCoreError, match="normal FP64") as unsupported:
            core.affine_prefix(a, b, initial, device=device)
        assert unsupported.value.status == 2
