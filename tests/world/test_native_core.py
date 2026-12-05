"""Native extension qualification only when an isolated built library is supplied."""
import os

import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0.native_core import Backend, Layout, NativeCore, NativeCoreError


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
