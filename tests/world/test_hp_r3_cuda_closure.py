"""GPU lease tests for the pinned R3 verifier."""
import os

import numpy as np
import pytest
import scipy.sparse as sp

from scripts.amhf_p12.hp_r3_closure import CudaVerifier, certify

pytestmark = [pytest.mark.native_source, pytest.mark.skipif(
    os.environ.get("AMHF_NATIVE_GPU_TESTS") != "1" or not os.getenv("AMHF_R3_VERIFIER"),
    reason="Requires leased R3 verification library")]


def test_cuda_sum_and_reanchor():
    import torch
    from scripts.amhf_p12.sparse_train import CSRAction

    verifier = CudaVerifier(os.environ["AMHF_R3_VERIFIER"], os.environ["AMHF_R3_VERIFIER_SHA"])
    n = 10082
    a = sp.diags([-.5, 2., -.5], [-1, 0, 1], shape=(n, n), format="csr")
    op = CSRAction(a, "cuda")
    rng = np.random.default_rng(42)
    t = torch.as_tensor(rng.normal(size=(2, n)), device="cuda")
    d = torch.as_tensor(rng.normal(size=(2, n))*128., device="cuda")
    images = op(torch.cat((t, d, t-d)))
    r = images[:2].clone()
    r[1] *= 1 + 2e-10
    results = verifier(op.matrix, t, d, r, images)
    assert results[0].max() < 1e-10 < results[1].min()
    host = certify(a, t[0].cpu().numpy(), d[0].cpu().numpy(), r[0].cpu().numpy(),
                   images[::2].T.cpu().numpy())
    assert np.allclose(host, results[0].cpu().numpy(), rtol=2e-7, atol=0)
    assert torch.equal(results, verifier(op.matrix, t, d, r, images))
    images[1, 3] += .125
    with pytest.raises(FloatingPointError):
        verifier(op.matrix, t, d, r, images)
