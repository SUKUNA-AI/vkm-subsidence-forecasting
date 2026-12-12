"""Opt-in index compilation for the immutable FixedGraphAction graph.

Only constant COO gathers are hoisted. The dense gather must stay separate
per original chunk: merging even adjacent degrees can change the grouping of
contributions to a repeated column in index_select backward.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import torch

from scripts.amhf_p12.hp_fixed_graph_action import FixedGraphAction


@dataclass(slots=True)
class _Plan:
    source: torch.Tensor
    version: int | None
    groups: tuple
    signature: tuple | None = None
    chunks: tuple = ()

    # Retain the degree sequence expected by FixedGraphAction.summary().
    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        return self.groups[index]

    def compile(self, sparse, width, dtype, product_limit):
        signature = (width, dtype, product_limit)
        if self.version is not None and self.source._version != self.version:
            raise ValueError("The fixed R3 graph was modified in place")
        if signature == self.signature:
            return self.chunks

        # Keep one layout per LRU entry, independent of how many RHS widths
        # are visited. Saved tensors from a live backward retain their storage.
        self.signature, self.chunks = None, ()
        chunks = []
        # Warm-up in inference mode must not create indices that autograd
        # cannot save when the same plan is used for a subsequent VJP.
        with torch.inference_mode(False), torch.no_grad():
            columns = sparse.indices()[1]
            entries = sparse.values().detach().to(dtype=dtype)
            for degree, output_rows, starts, offsets in self.groups:
                chunk_rows = product_limit // (degree * width)
                if chunk_rows == 0:
                    raise ValueError("One sparse graph row exceeds the diagnostic workspace bound")
                for rows, base in zip(output_rows.split(chunk_rows), starts.split(chunk_rows), strict=True):
                    positions = (base[:, None] + offsets).reshape(-1)
                    values = entries.index_select(0, positions).reshape(-1, degree, 1)
                    indices = columns.index_select(0, positions)
                    chunks.append((degree, rows, indices, values))
        self.chunks = tuple(chunks)
        self.signature = signature
        return self.chunks


class CachedFixedGraphAction(FixedGraphAction):
    """Reuse one exact chunk layout per graph with the original LRU and dtype policy.

    Persistent payload beyond the ordinary plan is one int64 column and one
    coefficient of the selected dtype per coalesced entry, plus chunk views.
    As in FixedGraphAction the graph must be immutable, including inference
    tensors without version counters. The caller owns stream ordering.
    """

    def __init__(self, *, product_limit=4 * 1024**2, maximum_plans=8):
        super().__init__(product_limit=product_limit, maximum_plans=maximum_plans)

    def prepare(self, matrix):
        with torch.inference_mode(False), torch.no_grad():
            source, sparse, groups = super().prepare(matrix)
        version = None if source.is_inference() else source._version
        return source, sparse, _Plan(source, version, groups)

    def apply(self, matrix, groups, rhs):
        width = rhs.shape[1]
        answer = rhs.new_zeros((matrix.shape[0], width))
        if not groups or not width:
            return answer + rhs[:0].sum()
        # The differentiable operations, their creation order and shapes
        # match the reference, including its carry of an unpaired last term.
        for degree, rows, indices, values in groups.compile(matrix, width, rhs.dtype, self.product_limit):
            selected = rhs.index_select(0, indices).reshape(-1, degree, width)
            terms = selected * values
            while terms.shape[1] > 1:
                pairs = 2 * (terms.shape[1] // 2)
                reduced = terms[:, :pairs:2] + terms[:, 1:pairs:2]
                terms = torch.cat((reduced, terms[:, pairs:]), dim=1) if pairs < terms.shape[1] else reduced
            answer.index_copy_(0, rows, terms[:, 0])
        return answer


@contextmanager
def cached_graph_evaluation():
    """Explicit R3 scope. Importing the module leaves the R2 route intact."""
    from vkm_world.representations.world0 import structured_pse

    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    action = CachedFixedGraphAction()
    try:
        torch.use_deterministic_algorithms(True)
        with patch.object(structured_pse, "_graph_spmm", new=action):
            yield action
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
