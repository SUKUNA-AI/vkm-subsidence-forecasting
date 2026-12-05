"""Class-safe FP64 batched PCG for pinned equilibrated AMHF trial systems."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import time

import numpy as np
from scipy import sparse
import torch

RTOL = 1e-10
ENERGY_RTOL = 1e-6
GOAL_ATOL_M = 1e-8
INNER_TARGET = 2e-11

@dataclass(frozen=True)
class PcgResult:
    solution: torch.Tensor
    iterations: list[int]
    reason: list[str]
    scaled_true_relative_residual: list[float]

def csr_to_device(matrix, dtype=torch.float64):
    m = sparse.csr_matrix(matrix, copy=False)
    if not m.has_canonical_format or not np.isfinite(m.data).all() or m.nnz >= 2**31:
        raise ValueError('CUDA CSR requires finite canonical data and int32 index range')
    return torch.sparse_csr_tensor(
        torch.as_tensor(m.indptr.astype(np.int32,copy=False),device='cuda'),
        torch.as_tensor(m.indices.astype(np.int32,copy=False),device='cuda'),
        torch.as_tensor(m.data,dtype=dtype,device='cuda'),size=m.shape,
    )

def csr_matmul(matrix, block, *, layout="row"):
    """Apply the same CSR operator with a qualified dense block layout.

    Alternative layouts are selected by measured operator/device/width scope.
    """
    if layout == "row":
        return torch.sparse.mm(matrix, block)
    if layout == "column":
        return torch.sparse.mm(matrix, block.T.contiguous().T)
    if layout == "matvec_columns":
        return torch.stack([matrix @ col.contiguous() for col in block.unbind(dim=1)], dim=1)
    raise ValueError("Unknown sparse right-hand-side layout")


def equilibrate(matrix):
    original = sparse.csr_matrix(matrix,copy=False)
    symmetric = ((original+original.T)*0.5).tocsr()
    symmetric.sort_indices()
    error = float(abs(symmetric-original).sum(axis=1).max() / abs(original).sum(axis=1).max())
    if not np.isfinite(error) or error > 32*np.finfo(np.float64).eps:
        raise ValueError('Symmetry restoration exceeds FP64 arithmetic budget')
    diag = symmetric.diagonal()
    if not np.isfinite(diag).all() or np.any(diag <= 0):
        raise ValueError('SPD artifact must retain positive diagonal')
    scale = np.sqrt(diag)
    inv = sparse.diags(1.0/scale,format='csr')
    equilibrated = (inv@symmetric@inv).tocsr()
    scaled_error = float(abs(equilibrated-equilibrated.T).sum(axis=1).max() / abs(equilibrated).sum(axis=1).max())
    if not np.isfinite(scaled_error) or scaled_error > 32*np.finfo(np.float64).eps:
        raise ValueError('Equilibrated SPD operator exceeds FP64 symmetry budget')
    equilibrated = ((equilibrated+equilibrated.T)*0.5).tocsr()
    equilibrated.eliminate_zeros()
    equilibrated.sort_indices()
    return equilibrated, scale, error

def stopping():
    marker = os.environ.get('P05_STOP_FILE')
    deadline = os.environ.get('P05_JOB_DEADLINE_UNIX_S')
    return bool((marker and Path(marker).exists()) or (deadline and time.time() >= float(deadline)))

def solve(matvec, precondition, rhs, *, initial=None, tolerance=INNER_TARGET,
          max_iterations=8096, check_every=32, replace_every=16384,
          residual_weights=None, original_target=5e-11, resident_optimized=False):
    """Simultaneously solve independent columns with a fixed, SPD preconditioner.

    The caller must qualify the original matrix/factor binding and fixed
    preconditioner. Residual replacement restarts affected Krylov recurrences.
    Every column is verified against the original system outside this routine.
    """
    if (rhs.ndim != 2 or not rhs.numel() or max_iterations < 1 or check_every < 1
            or replace_every < check_every or replace_every % check_every):
        raise ValueError('A nonempty RHS matrix and compatible positive iteration bounds are required')
    solution = torch.zeros_like(rhs) if initial is None else initial.clone()
    residual = rhs.clone() if initial is None else rhs-matvec(solution)
    rhs_norm = torch.linalg.vector_norm(rhs,dim=0)
    # A homogeneous system uses an absolute tolerance on its initial residual.
    norm = torch.where(rhs_norm>0,rhs_norm,1.0)
    if residual_weights is None:
        converged=lambda value:torch.linalg.vector_norm(value,dim=0)<=tolerance*norm
    else:
        if residual_weights.shape!=(rhs.shape[0],1) or residual_weights.dtype!=rhs.dtype:
            raise ValueError('Residual weights must be the exact original congruence scale')
        original_rhs_norm=torch.linalg.vector_norm(rhs*residual_weights,dim=0)
        original_rhs_norm=torch.where(original_rhs_norm>0,original_rhs_norm,1.0)
        def converged(value):
            return ((torch.linalg.vector_norm(value,dim=0)<=tolerance*norm)
                    & (torch.linalg.vector_norm(value*residual_weights,dim=0)<=original_target*original_rhs_norm))
    active = ~converged(residual)
    # status codes: unfinished/ceiling, target, bad curvature, cooperative stop.
    code = torch.where(active,0,1).to(torch.int32)
    iterations = torch.zeros_like(code)
    ones = torch.ones_like(norm)
    zero = torch.zeros_like(norm)
    z = precondition(residual)
    gamma = (residual*z).sum(dim=0)
    p = z.clone()
    for step in range(1,max_iterations+1):
        ap = matvec(p)
        curvature = (p*ap).sum(dim=0)
        valid = torch.isfinite(curvature)&(curvature>0)&torch.isfinite(gamma)&(gamma>0)
        code = torch.where(active&~valid,2,code)
        active = active & valid
        alpha = torch.where(active,gamma,zero)/torch.where(active,curvature,ones)
        # Clear failed columns before multiply: 0*NaN is still NaN.
        masked_p = torch.where(active, p, 0.0)
        masked_ap = torch.where(active, ap, 0.0)
        if resident_optimized:
            solution.addcmul_(masked_p, alpha)
            residual.addcmul_(masked_ap, alpha, value=-1)
        else:
            solution.add_(masked_p * alpha)
            residual.sub_(masked_ap * alpha)
        iterations += active.to(iterations.dtype)

        if step % check_every == 0 or step == max_iterations:
            need_check = torch.any(active & converged(residual))
            forced_replace = step % replace_every == 0 or step == max_iterations
            has_active = None
            if resident_optimized and not forced_replace:
                check_now, has_active = torch.stack((need_check, torch.any(active))).tolist()
                replace = check_now
            else:
                replace = bool(need_check.item()) or forced_replace
            if replace:
                exact = rhs-matvec(solution)
                reached = active & converged(exact)
                code = torch.where(reached,1,code)
                active = active & ~reached
                residual = torch.where(active,exact,0.0)
            if has_active is None or replace:
                has_active = bool(torch.any(active).item())
            if not has_active:
                break
            if stopping():
                code = torch.where(active,3,code)
                break
            if replace:
                p = precondition(residual)
                if resident_optimized:
                    p = p.clone()
                gamma = (residual*p).sum(dim=0)
                continue
        z = precondition(residual)
        next_gamma = (residual*z).sum(dim=0)
        beta = torch.where(active,next_gamma,zero)/torch.where(active,gamma,ones)
        if resident_optimized:
            p.mul_(beta).add_(z).masked_fill_(~active, 0.0)
        else:
            p = torch.where(active, p, 0.0) * beta + torch.where(active, z, 0.0)
        gamma = next_gamma
    rel = torch.linalg.vector_norm(rhs-matvec(solution),dim=0)/norm
    labels = ('iteration_ceiling','target','curvature_or_preconditioner_breakdown','stop_requested')
    return PcgResult(solution,iterations.cpu().tolist(),[labels[i] for i in code.cpu().tolist()],rel.cpu().tolist())

def verify_original(matrix, rhs, candidate, reference, goals):
    """Numerical gates on exact original A, with independent reference and native goal."""
    error = candidate-reference
    rhs_norm = np.linalg.norm(rhs,axis=0)
    residual = np.linalg.norm(rhs-matrix@candidate,axis=0)/np.where(rhs_norm>0,rhs_norm,1.0)
    error_energy = np.sum(error*(matrix@error),axis=0)
    reference_energy = np.sum(reference*(matrix@reference),axis=0)
    energy = np.full(rhs.shape[1],np.inf)
    positive = (error_energy>=0)&(reference_energy>0)
    energy[positive] = np.sqrt(error_energy[positive]/reference_energy[positive])
    energy[(error_energy==0)&(reference_energy==0)] = 0.0
    goal_error = np.max(np.abs(goals@error),axis=0) if goals is not None else None
    good_goal = True if goal_error is None else (np.isfinite(goal_error)&(goal_error<=GOAL_ATOL_M))
    accepted = np.isfinite(residual)&(residual<=RTOL)&np.isfinite(energy)&(energy<=ENERGY_RTOL)&good_goal
    finite = lambda x:[float(item) if np.isfinite(item) else None for item in x]
    return {'relative_residual':finite(residual),'relative_energy_norm_error':finite(energy),
            'goal_max_abs_error_m':None if goal_error is None else finite(goal_error),
            'goal_gate_applicable':goals is not None,'accepted':accepted.tolist()}
