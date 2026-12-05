"""CUDA evaluation of exactly bound native packed mechanical port solves."""
import numpy as np
import torch

from .batched_native_pcg import csr_to_device


class PackedPortAction:
    """Fixed groups of identical sizes; no null padding in local solves."""
    def __init__(self,ports):
        self.batches=[]
        self.device_coupling=csr_to_device(ports.coupling)
        self.device_dual=csr_to_device(ports.coupling.T.tocsr())
        widths=sorted({len(indices) for indices,_,_ in ports.blocks})
        for width in widths:
            records=[record for record in ports.blocks if len(record[0])==width]
            indices,scale,lowers=map(list,zip(*records))
            g=torch.as_tensor(np.asarray(indices),device='cuda')
            d=torch.as_tensor(np.asarray(scale),device='cuda').unsqueeze(-1)
            lower=torch.as_tensor(np.array([np.tril(factor[0]) for factor in lowers]),device='cuda')
            self.batches.append((g,d,lower))

    def solve(self,rhs):
        solution=torch.empty_like(rhs)
        for indices,scale,lower in self.batches:
            packed=rhs[indices,:]*scale
            intermediate=torch.linalg.solve_triangular(lower,packed,upper=False)
            result=torch.linalg.solve_triangular(lower.transpose(-1,-2),intermediate,upper=True)
            solution[indices,:]=result*scale
        return solution

    def execute(self,rhs,trace):
        dual=torch.sparse.mm(self.device_dual,trace)
        inside=self.solve(rhs-dual)
        return inside,torch.sparse.mm(self.device_coupling,inside),dual
