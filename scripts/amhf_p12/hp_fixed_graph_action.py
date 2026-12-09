"""Profile-only sparse neural action with a fixed FP32 reduction tree."""

from collections import OrderedDict
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch


class FixedGraphAction:
    """Reuse canonical row runs and sum adjacent products in a fixed binary tree.

    The stored sparse graph is immutable. Differentiation is with respect to the
    dense input; the deterministic qualification is limited to frozen forward.
    """

    def __init__(self, *, product_limit=4 * 1024**2, maximum_plans=None):
        if product_limit <= 0:
            raise ValueError("The fixed graph action needs a positive workspace bound")
        if maximum_plans is not None and (type(maximum_plans) is not int or maximum_plans < 1):
            raise ValueError("The fixed graph action needs a positive plan cache bound")
        self.product_limit = product_limit
        self.maximum_plans = maximum_plans
        self.plans = OrderedDict()

    def prepare(self, matrix):
        if matrix.layout != torch.sparse_coo or matrix.dim() != 2 or matrix.dtype != torch.float32:
            raise ValueError("The fixed B08 graph action requires a two-dimensional FP32 COO operator")
        sparse = matrix.coalesce()
        indices = sparse.indices()
        rows = indices[0].detach().cpu().numpy()
        counts = np.bincount(rows, minlength=sparse.shape[0])
        starts = np.cumsum(counts, dtype=np.int64) - counts
        order = np.argsort(counts, kind="stable")
        degrees, boundaries = np.unique(counts[order], return_index=True)
        groups = []
        for degree, begin, end in zip(degrees, boundaries, (*boundaries[1:], len(order)), strict=True):
            if degree:
                row_ids = order[begin:end]
                groups.append((int(degree), torch.as_tensor(row_ids, device=sparse.device),
                               torch.as_tensor(starts[row_ids], device=sparse.device),
                               torch.arange(int(degree), device=sparse.device)))
        return matrix, sparse, tuple(groups)

    def __call__(self, matrix, rhs):
        if rhs.dim() != 2 or rhs.shape[0] != matrix.shape[1] or rhs.device != matrix.device:
            raise ValueError("Dense graph input must align with the fixed sparse operator")
        key = id(matrix)
        if key not in self.plans:
            if self.maximum_plans is not None and len(self.plans) == self.maximum_plans:
                self.plans.popitem(last=False)
            self.plans[key] = self.prepare(matrix)
        self.plans.move_to_end(key)
        _, sparse, groups = self.plans[key]
        from vkm_world.representations.world0.structured_pse import _FP64_SIGNED_PATH

        # The FP64 signed path keeps its FP64 input; FP32 coefficients widen exactly.
        dtype = torch.float64 if _FP64_SIGNED_PATH.get() and rhs.dtype == torch.float64 else sparse.dtype
        with torch.autocast(device_type=rhs.device.type, enabled=False):
            return self.apply(sparse, groups, rhs.to(dtype=dtype))

    def apply(self, matrix, groups, rhs):
        width = rhs.shape[1]
        answer = rhs.new_zeros((matrix.shape[0], width))
        if not groups or not width:
            return answer + rhs[:0].sum()
        columns = matrix.indices()[1]
        entries = matrix.values().detach().to(dtype=rhs.dtype)
        for degree, output_rows, starts, offsets in groups:
            chunk_rows = self.product_limit // (degree * width)
            if chunk_rows == 0:
                raise ValueError("One sparse graph row exceeds the diagnostic workspace bound")
            for rows, base in zip(output_rows.split(chunk_rows), starts.split(chunk_rows), strict=True):
                positions = (base[:, None] + offsets).reshape(-1)
                values = entries.index_select(0, positions).reshape(-1, degree, 1)
                selected = rhs.index_select(0, columns.index_select(0, positions)).reshape(-1, degree, width)
                terms = selected * values
                while terms.shape[1] > 1:
                    pairs = 2 * (terms.shape[1] // 2)
                    reduced = terms[:, :pairs:2] + terms[:, 1:pairs:2]
                    terms = torch.cat((reduced, terms[:, pairs:]), dim=1) if pairs < terms.shape[1] else reduced
                # Every row is written once. There is no racing accumulation across rows.
                answer.index_copy_(0, rows, terms[:, 0])
        return answer

    def summary(self):
        return [
            dict(shape=list(matrix.shape), nnz=matrix._nnz(),
                 row_degree_groups=len(groups), max_row_degree=groups[-1][0] if groups else 0)
            for _, matrix, groups in self.plans.values()
        ]


@contextmanager
def fixed_graph_evaluation():
    """Keep the verified summation order for a frozen assessment scope."""
    from vkm_world.representations.world0 import structured_pse

    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    # Full validation may visit many evicted/rebuilt carriers in the shared resident cache.
    action = FixedGraphAction(maximum_plans=8)
    try:
        torch.use_deterministic_algorithms(True)
        with patch.object(structured_pse, "_graph_spmm", new=action):
            yield action
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
