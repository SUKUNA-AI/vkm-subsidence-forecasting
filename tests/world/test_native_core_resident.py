"""Practical tests for the optional native Torch dispatcher under the shared lease."""
import os

import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import solve_triangular

from vkm_world.representations.world0.native_core import ResidentCSR, load_resident_ops

pytestmark = pytest.mark.native_source

torch = pytest.importorskip("torch")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    library = os.environ.get("AMHF_NATIVE_RESIDENT_LIBRARY")
    if not library:
        pytest.skip("Optional Torch-enabled native library is not configured")
    if request.param == "cuda" and os.environ.get("AMHF_NATIVE_GPU_TESTS") != "1":
        pytest.skip("CUDA tests require the shared GPU lease")
    load_resident_ops(library)
    return request.param


def block(values, device):
    return torch.tensor(values, dtype=torch.float64, device=device)


def test_resident_csr_adjoint_gradcheck_and_rejection(device):
    csr = sparse.csr_matrix(np.array([[0., -3., 1., 0.], [2., 0., 0., -.5], [0., 0., 0., 0.]]))
    plan = ResidentCSR.from_scipy(csr, device=device)
    x = block([[.4, .9], [0., 2.], [1., -1.], [2., -2.]], device).requires_grad_()
    force = block([[1., -.5], [0., 2.], [-1., 2.]], device)
    energy = torch.sum(plan.apply(x) * force)
    torch.testing.assert_close(plan.transpose(force), block(csr.T @ force.cpu().numpy(), device))
    torch.testing.assert_close(torch.autograd.grad(energy, x)[0], plan.transpose(force))
    assert torch.autograd.gradcheck(plan.apply, (x,))
    checks = torch.library.opcheck(torch.ops.amhf_native.csr_apply.default, (*plan._direct, x, *plan._adjoint))
    assert set(checks.values()) == {"SUCCESS"}
    with pytest.raises(RuntimeError, match="FP64"):
        plan.apply(x.detach().float())
    with pytest.raises(RuntimeError, match="contiguous"):
        plan.apply(x.detach().transpose(0, 1).contiguous().transpose(0, 1))
    with pytest.raises(ValueError, match="operator"):
        plan.apply(torch.zeros(5, device=device, dtype=torch.float64))
    if device == "cuda":
        with pytest.raises(RuntimeError, match="same-device"):
            plan.apply(x.detach().cpu())
    plan._direct[2].add_(0.)
    with pytest.raises(RuntimeError, match="modified"):
        plan.apply(x.detach())


def test_resident_maxwell_zero_tiny_invalid_and_ledger(device):
    from vkm_world.representations.world0.maxwell_coefficients import MaxwellGroup, update, work_terms

    q0 = block([[[-0., 1.], [.5, -2.]], [[1., 1.], [.5, 1.5]]], device)
    u0 = block([[1., 2.], [.25, -.25]], device)
    u1 = block([[.25, 2.], [1. + 1e-8, -1.]], device)
    h = block([[0., 0.], [.3, 1e4]], device)
    elastic = block([[3., .25], [.25, 4.]], device)
    stiffness = block([[[1., -.25], [-.25, .75]], [[.5, 0.], [0., .9]]], device)
    expected = np.stack([update(q, u, r) for q, u, r in zip(q0.cpu().numpy(), u1.cpu().numpy(),
                                      h.cpu().numpy(), strict=True)])
    op = torch.ops.amhf_native.be_trial.default
    q1 = op(q0, u1, h)
    q1_host = q1.cpu().numpy()
    np.testing.assert_array_equal(q1_host[0].view(np.uint64), q0.cpu().numpy()[0].view(np.uint64))
    np.testing.assert_allclose(q1_host, expected, rtol=2e-15, atol=2e-16)
    assert abs((q1_host[1, 0, 0] - 1.) - (.3 / 1.3) * (1. + 1e-8 - 1.)) < 5e-16
    assert set(torch.library.opcheck(op, (q0, u1, h)).values()) == {"SUCCESS"}
    groups = [MaxwellGroup(1., sparse.csr_matrix(s)) for s in stiffness.cpu().numpy()]
    direct = sparse.csr_matrix(elastic.cpu().numpy())
    expected_work = np.array([work_terms(direct, groups, r, a, b, q, p)
                    for r, a, b, q, p in zip(h.cpu().numpy(), u0.cpu().numpy(), u1.cpu().numpy(),
                                            q0.cpu().numpy(), expected, strict=True)])
    work = torch.ops.amhf_native.maxwell_work.default
    torch.testing.assert_close(work(elastic, stiffness, u0, u1, q0, q1, h),
                               block(expected_work, device), rtol=1e-12, atol=1e-14)
    assert set(torch.library.opcheck(work, (elastic, stiffness, u0, u1, q0, q1, h)).values()) == {"SUCCESS"}
    inconsistent = q1.clone()
    inconsistent[0, 0, 0] = 1.
    assert torch.isnan(work(elastic, stiffness, u0, u1, q0, inconsistent, h)[0]).all()
    bad_h = h.clone()
    bad_h[0, 0] = -1.
    assert torch.isnan(op(q0, u1, bad_h)[0, 0]).all()
    with pytest.raises(RuntimeError, match="autograd"):
        op(q0.clone().requires_grad_(), u1, h)


def test_resident_schur_uses_original_load_and_rejects_bad_factor(device):
    lower = block([[[2., 0.], [.25, 1.]], [[1.5, 0.], [-.75, 4.]]], device)
    coupling = block([[[.1, -.2], [.4, .5]], [[.125, .3], [-.4, .8]]], device)
    retained = block([[[5., 2.], [2., 4.]], [[7., 2.], [2., 4.]]], device)
    f = block([[[.2, -.8], [-.5, 1.5]], [[.35, 1.1], [1.4, 1.8]]], device)
    g = block([[[2., -.5], [.5, 4.]], [[.7, .4], [.2, 1.1]]], device)
    a = [value.cpu().numpy() for value in (lower, coupling, retained, f, g)]
    op = torch.ops.amhf_native.schur_affine.default
    result, affine = op(lower, coupling, retained, f, g)
    transform = [solve_triangular(l, c, lower=True) for l, c in zip(*a[:2], strict=True)]
    rhs = [solve_triangular(l, d, lower=True) for l, d in zip(a[0], a[3], strict=True)]
    np.testing.assert_allclose(result.cpu(), [s - t.T @ t for s, t in zip(a[2], transform, strict=True)])
    np.testing.assert_allclose(affine.cpu(), [g - t.T @ r for g, t, r in zip(a[4], transform, rhs, strict=True)])
    assert set(torch.library.opcheck(op, (lower, coupling, retained, f, g)).values()) == {"SUCCESS"}
    bad = lower.clone()
    bad[0, 1, 1] = -1.
    invalid, invalid_rhs = op(bad, coupling, retained, f, g)
    assert torch.isnan(invalid[0]).all() and torch.isnan(invalid_rhs[0]).all()


def test_resident_cuda_current_stream_and_input_allocator_lifetime(device):
    if device != "cuda":
        pytest.skip("The stream and allocator test is CUDA-specific")
    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()
    csr = sparse.diags(np.array([1., -2., 3., -4.]), format="csr")
    with torch.cuda.stream(producer):
        plan = ResidentCSR.from_scipy(csr, device=device)
        x = torch.arange(64, device=device, dtype=torch.float64).reshape(4, 16)
        old = torch.arange(4096, device=device, dtype=torch.float64).reshape(512, 2, 4)
        d = torch.ones((512, 4), device=device, dtype=torch.float64)
        h = torch.zeros((512, 2), device=device, dtype=torch.float64)
    with torch.cuda.stream(consumer):
        consumer.wait_stream(producer)
        csr_result = plan.apply(x)
        be_result = torch.ops.amhf_native.be_trial.default(old, d, h)
        available = torch.cuda.Event()
        available.record(consumer)
    del plan, x, old, d, h
    with torch.cuda.stream(producer):
        scratch = torch.full((512, 2, 4), -2., device=device, dtype=torch.float64)
    torch.cuda.current_stream().wait_event(available)
    ref = np.arange(64, dtype=np.float64).reshape(4, 16)
    np.testing.assert_array_equal(csr_result.cpu().numpy(), csr @ ref)
    np.testing.assert_array_equal(be_result.cpu().numpy().reshape(-1), np.arange(4096, dtype=np.float64))
    assert scratch.shape == be_result.shape

def test_resident_ordered_affine_status_and_extreme_ranges(device):
    if not hasattr(torch.ops.amhf_native, "affine_prefix"):
        pytest.skip("This optional native library did not register the resident affine ABI")
    a = block([[1e-200, 1e200], [1e-200, 1e200]], device)
    b = torch.zeros_like(a)
    initial = block([1e300, 1e-300], device)
    op = torch.ops.amhf_native.affine_prefix.default
    y, ok = op(a, b, initial)
    assert ok.device == y.device and ok.dtype == torch.bool and bool(ok)
    torch.testing.assert_close(y, block([[1e100, 1e-100], [1e-100, 1e100]], device), rtol=2e-15, atol=0.)
    assert set(torch.library.opcheck(op, (a, b, initial)).values()) == {"SUCCESS"}

    a = block([[1.], [.5], [0.], [1.]], device)
    b = block([[0.], [1.], [-0.], [0.]], device)
    initial = block([-0.], device)
    whole, valid = op(a, b, initial)
    np.testing.assert_array_equal(whole.cpu().numpy()[:, 0].view(np.uint64),
                                  np.array([-0., 1., -0., -0.]).view(np.uint64))
    prefix, prefix_valid = op(a[:2], b[:2], initial)
    suffix, suffix_valid = op(a[2:], b[2:], prefix[-1])
    assert bool(valid & prefix_valid & suffix_valid)
    np.testing.assert_array_equal(suffix.cpu().numpy().view(np.uint64),
                                  whole[2:].cpu().numpy().view(np.uint64))
    bad = a.clone()
    bad[1, 0] = float("nan")
    assert not bool(op(bad, b, initial)[1])
    with pytest.raises(RuntimeError, match="autograd"):
        op(a.clone().requires_grad_(), b, initial)

    a = block([[1e-200], [1e-200], [1e200]], device)
    b = torch.zeros_like(a)
    y, ok = op(a, b, block([1.], device))
    if device == "cuda":
        assert not bool(ok) and torch.isnan(y[1, 0])
    else:
        assert bool(ok)
        torch.testing.assert_close(y, block([[1e-200], [0.], [0.]], device), rtol=2e-15, atol=0.)

def test_cute_local_port_shape_and_resident_fp64(device):
    if device != "cuda" or not hasattr(torch.ops.amhf_native, "cute_port_apply"):
        pytest.skip("Optional CuTe CUDA port tile unavailable")
    op = torch.ops.amhf_native.cute_port_apply.default
    matrix = block(np.stack((np.eye(18)*2., np.eye(18)*-3.)), device)
    u = block(np.linspace(-.25, 2., 2*18*5).reshape(2, 18, 5), device)
    f = block(np.full((2, 18, 5), -.5), device)
    got = op(matrix, u, f)
    torch.testing.assert_close(got, torch.bmm(matrix, u) + f)
    assert set(torch.library.opcheck(op, (matrix, u, f)).values()) == {"SUCCESS"}
    with pytest.raises(RuntimeError, match="18 coordinates"):
        op(matrix[:, :17, :17].contiguous(), u[:, :17, :].contiguous(), f[:, :17, :].contiguous())
    with pytest.raises(RuntimeError, match="detached"):
        op(matrix, u.requires_grad_(), f)
