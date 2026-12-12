"""Secondary high-accuracy certificate for cancellation-prone CSR products.

Only the teacher verifier uses this arithmetic. The model still sees the
original device r. CPU bank admission and the input hashes remain mandatory.
"""
import ctypes
import hashlib
from pathlib import Path

import numpy as np

from scripts.amhf_p12.hp_storage import STRICT_LIMIT


class CudaVerifier:
    """Same TwoSum verifier with exact FMA residual, one thread per CSR row."""
    def __init__(self, path, sha256):
        source = Path(path).resolve(strict=True)
        if hashlib.sha256(source.read_bytes()).hexdigest() != sha256:
            raise ValueError("Unpinned R3 verification library")
        self.module = ctypes.CDLL(str(source))
        self.launch = self.module.amhf_r3_closure
        self.launch.argtypes = [ctypes.c_int]*2 + [ctypes.c_void_p]*9
        self.launch.restype = ctypes.c_int

    def __call__(self, matrix, target, anchor, residual, images):
        import torch
        from scripts.amhf_p12.hp_r3_action import relative_norm

        n = target.shape[-1]
        if (not matrix.is_cuda or matrix.layout != torch.sparse_csr or matrix.shape != (n, n)
                or matrix.crow_indices().dtype != torch.int32 or matrix.col_indices().dtype != torch.int32
                or target.ndim != 2 or images.shape != (3*len(target), n)
                or not target.shape == anchor.shape == residual.shape
                or any(x.dtype != torch.float64 or x.device != matrix.device for x in
                       (matrix, target, anchor, residual, images))):
            raise ValueError("Invalid CSR verification operands")
        with torch.cuda.device(matrix.device):
            out = torch.empty_like(images[:2*len(target)], memory_format=torch.contiguous_format)
            arrays = [v.contiguous() for v in (matrix.crow_indices(), matrix.col_indices(), matrix.values(),
                                               target, anchor, residual, images, out)]
            err = self.launch(n, target.numel(), *(v.data_ptr() for v in arrays),
                              torch.cuda.current_stream().cuda_stream)
            if err:
                raise RuntimeError(f"CUDA verification launch error {err}")
            upper = relative_norm(out, residual.repeat(2, 1)).reshape(2, -1).T
            upper = upper * (1 + 8*n*torch.finfo(torch.float64).eps)
            if not bool(torch.isfinite(upper).all()):
                raise FloatingPointError("Nonfinite input or inconsistent device SpMV")
            return torch.nextafter(upper, torch.full_like(upper, torch.inf))


def _sum(a, b):
    hi = a + b
    z = hi - a
    return hi, (a - (hi - z)) + (b - z)


def _split(a):
    t = (2.**27 + 1.) * a
    hi = t - (t - a)
    return hi, a - hi


def compensated(matrix, v):
    """TwoProduct and TwoSum over each CSR row and each FP64 right-hand side."""
    if v.ndim != 2 or v.dtype != np.float64 or matrix.dtype != v.dtype or matrix.format != "csr":
        raise TypeError("Expected FP64 CSR and a dense array of FP64 columns")
    width = np.diff(matrix.indptr)
    total = np.zeros((matrix.shape[0], v.shape[1]))
    tail = np.zeros_like(total)
    with np.errstate(over="raise", invalid="raise", under="raise"):
        for k in range(int(width.max())):
            rows = np.flatnonzero(width > k)
            ix = matrix.indptr[rows] + k
            a = matrix.data[ix, None]
            x = v[matrix.indices[ix]]
            ah, al = _split(a)
            xh, xl = _split(x)
            h = a * x
            l = (((ah * xh - h) + ah * xl) + al * xh) + al * xl
            total[rows], err = _sum(total[rows], h)
            tail[rows] += err + l
    return total, tail


def certify(matrix, target, anchor, residual, direct_images):
    # The learning objective never rounds the remaining teacher to a single
    # displacement. Preserve the exact t-d using two FP64 words, including
    # when the classical action is much larger than the correction.
    rem, low = _sum(target, -anchor)
    v = np.column_stack((target, anchor, rem, low))
    hi, tail = compensated(matrix, v)
    width = int(np.diff(matrix.indptr).max())
    eps = np.finfo(float).eps
    absolute = abs(matrix) @ abs(v)
    # Check that the *actual* device products lie inside the componentwise
    # summation bound. A wrong operator must never pass via host recomputation.
    k = (2*width + 4) * eps
    if k >= .01 or not np.isfinite(absolute).all():
        raise FloatingPointError("Unresolved CSR error majorant")
    radius = k / (1 - 2*k) * absolute[:, :3] + (2*width+4)*np.finfo(float).tiny
    if not np.all(abs((direct_images-hi[:, :3])-tail[:, :3]) <= radius):
        raise FloatingPointError("Device SpMV is inconsistent with the original CSR")
    direct = (hi[:, 0]-residual) + tail[:, 0]
    summed, defect = _sum(hi[:, 1], hi[:, 2])
    rest = (summed-residual) + (defect + tail[:, 1] + tail[:, 2] + hi[:, 3] + tail[:, 3])
    # Charge second-order accumulation of exact-product/sum errors and the
    # final first-order sum of low parts. Bound rounding of the norms too.
    norm = np.linalg.norm
    mag = norm(absolute.sum(axis=1) + abs(residual))
    den = norm(residual)
    if not (den > 0 and np.isfinite([den, mag]).all()):
        raise FloatingPointError("Invalid stage denominator")
    rel = np.array([norm(direct), norm(rest)]) / den
    upper = np.nextafter((rel + (8*k*k * mag)/den) * (1 + 8*len(target)*eps), np.inf)
    if not np.all(np.isfinite(upper) & (upper < STRICT_LIMIT)):
        raise FloatingPointError(f"Unresolved compensated closure {upper.tolist()}")
    return upper
