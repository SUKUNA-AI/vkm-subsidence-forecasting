"""Opt-in R3 chunk fusion. No registration or production patch on import.

For finite intermediates the native forward preserves the cached graph's
ordered tree and signs of zero. It never pads or merges degrees. A single
autograd node replaces exactly one chunk, keeping the index_copy chain and
the deterministic index_select adjoints separate across chunks.
"""

from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path
from threading import RLock
from unittest.mock import patch

import torch

from scripts.amhf_p12.hp_r3_graph import CachedFixedGraphAction

_lock = RLock()
_library = None


def load_fused_graph(path, sha256):
    """Pin this sidecar independently of the normalization and R2 binaries."""
    global _library
    path = Path(path).resolve(strict=True)
    with _lock:
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != sha256.lower():
            raise ValueError("R3 fused graph SHA256 mismatch")
        if _library is not None:
            if _library != (path, digest):
                raise RuntimeError("Another R3 fused graph library is already loaded")
            return
        if hasattr(torch.ops.amhf_r3_graph, "chunk_"):
            raise RuntimeError("Unpinned R3 graph operator already registered")
        torch.ops.load_library(str(path))
        _library = (path, digest)


def _require_deterministic():
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError("R3 fused graph needs strict deterministic algorithms through backward")


class _Chunk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, answer, rhs, rows, indices, values):
        ctx.mark_dirty(answer)
        ctx.save_for_backward(rows, indices, values)
        ctx.rhs_shape = rhs.shape
        torch.ops.amhf_r3_graph.chunk_.default(answer, rhs, rows, indices, values)
        return answer

    @staticmethod
    def backward(ctx, grad):
        _require_deterministic()
        rows, indices, values = ctx.saved_tensors
        # Same two edges as index_copy_. A later chunk must hand its
        # untouched rows to the previous chunk before that node can run.
        previous = grad.index_fill(0, rows, 0) if ctx.needs_input_grad[0] else None
        incoming = grad.index_select(0, rows)
        # Each leaf sees the row derivative exactly once. For degree > 1
        # the slice adjoints also add at least one +0 from disjoint siblings,
        # turning -0 into +0. No additions occur for a singleton.
        if values.shape[1] > 1:
            incoming = incoming + 0.
        terms = incoming.unsqueeze(1) * values
        # Use the framework's own deterministic gather adjoint. Concatenating
        # chunks would change the summation of repeated columns.
        dense = torch.ops.aten.index_select_backward.default(
            terms.reshape(-1, ctx.rhs_shape[1]), ctx.rhs_shape, 0, indices)
        return previous, dense, None, None, None


class FusedFixedGraphAction(CachedFixedGraphAction):
    """Reuse the original plan, row partitions, coefficient casts and LRU."""

    def prepare(self, matrix):
        source, sparse, plan = super().prepare(matrix)
        # The private mutation kernel trusts unique rows and in-range
        # columns. Validate once on plan creation, outside the hot path.
        torch.sparse_coo_tensor(sparse.indices(), sparse.values().detach(), sparse.shape,
                                is_coalesced=True, check_invariants=True)
        return source, sparse, plan

    def apply(self, matrix, groups, rhs):
        if _library is None:
            raise RuntimeError("Load a pinned R3 fused graph library first")
        _require_deterministic()
        width = rhs.shape[1]
        answer = rhs.new_zeros((matrix.shape[0], width))
        if not groups or not width:
            return answer + rhs[:0].sum()
        chunks = groups.compile(matrix, width, rhs.dtype, self.product_limit)
        if torch.is_grad_enabled() and rhs.requires_grad:
            for _, rows, indices, values in chunks:
                answer = _Chunk.apply(answer, rhs, rows, indices, values)
        else:
            chunk = torch.ops.amhf_r3_graph.chunk_.default
            for _, rows, indices, values in chunks:
                chunk(answer, rhs, rows, indices, values)
        return answer


@contextmanager
def fused_graph_evaluation():
    """Explicit qualification scope. Enclose both forward and backward."""
    from vkm_world.representations.world0 import structured_pse

    if _library is None:
        raise RuntimeError("Load a pinned R3 fused graph library first")
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    action = FusedFixedGraphAction()
    try:
        torch.use_deterministic_algorithms(True)
        with patch.object(structured_pse, "_graph_spmm", new=action):
            yield action
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
