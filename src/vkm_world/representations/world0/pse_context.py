"""Causal feature binding and separate proposal, corrector and fallback readbacks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .p03_neural import gate_candidate
from .physical_ports import PortField
from .pse_decoder import DecodedCorrection, finite_vector
from .pse_features import PhysicalFeatures, readonly
from .step_context import StepContext


class CausalFeatureBinding:
    """Rebuild signed features from the current native parent on every substep."""

    def __init__(self, graph, specs, free_rows, *, recipe_sha256, dt_s, local_fields,
                 port_memory=None):
        rows = np.asarray(free_rows)
        if (rows.shape != (graph.decoder.matrix.shape[0],) or rows.dtype.kind not in "iu"
                or np.any(rows < 0) or len(np.unique(rows)) != len(rows)):
            raise ValueError("Exact distinct native addresses required for the current substep")
        if not isinstance(dt_s, int) or dt_s <= 0 or not callable(local_fields):
            raise ValueError("A positive pinned tangent duration and a physical field provider are required")
        self.graph = graph
        self.specs = tuple(specs)
        self.free_rows = readonly(rows, np.int64)
        self.recipe_sha256 = recipe_sha256
        self.dt_s = dt_s
        self.local_fields = local_fields
        if port_memory is not None and not callable(port_memory):
            raise ValueError("Port memory requires an explicit current-parent projection")
        self.port_memory = port_memory

    def __call__(self, context):
        if (not isinstance(context, StepContext) or context.recipe_sha256 != self.recipe_sha256
                or context.operator_sha256 != self.graph.decoder.operator_sha256 or context.dt_s != self.dt_s):
            raise ValueError("PSE requires the actual current-substep context for this exact operator")
        u, q = context.scaled_uq(self.free_rows)
        ports = self.graph.ports
        # An affine heredity component can lie outside the displacement lift.
        # A caller must supply a qualified memory projection or preserve UNKNOWN.
        memory = {} if self.port_memory is None else {
            "memory_trace": PortField.available(self.port_memory(context, q), "m")
        }
        packet = ports.sample(u, fields=memory, dt_s=context.dt_s)
        local = self.local_fields(context, u, q)
        return PhysicalFeatures(self.graph.decoder.layout, packet, local, self.specs)


@dataclass(frozen=True)
class ProposalAudit:
    value: np.ndarray
    raw: DecodedCorrection | None
    raw_relative_residual: float | None
    corrected_relative_residual: float | None
    final_relative_residual: float
    route: str
    alpha: float
    reason: str


def audit_original_correction(decoder, residual, make_proposal, exact_solve, *, gate=None, rtol=1e-10):
    """An explicit diagnostic path using the same original operator and numerical authority."""
    matrix = decoder.matrix
    r = finite_vector(residual, matrix.shape[0], "Physical residual")
    if not np.isfinite(rtol) or rtol <= 0.:
        raise ValueError("Positive original residual tolerance required")
    if not np.any(r):
        return ProposalAudit(readonly(np.zeros_like(r)), None, 0., 0., 0., "ZERO_NO_OP", 0., "ZERO_RESIDUAL")
    scale = max(1., np.linalg.norm(r))

    def relative(value):
        return float(np.linalg.norm(r - matrix @ value) / scale)

    def admitted(value, residual_norm):
        return np.isfinite(residual_norm) and residual_norm <= rtol and (gate is None or bool(gate(value)))

    raw, raw_residual, corrected_residual = None, None, None
    alpha = 0.
    try:
        raw = make_proposal(r.copy())
        if not isinstance(raw, DecodedCorrection):
            raise ValueError("Candidate must disclose the original physical correction and its components")
        trial = finite_vector(raw.value, len(r), "Raw native correction")
        raw_residual = relative(trial)
        report = gate_candidate(matrix, r, np.zeros_like(r), lambda _: trial)
        reason = report.reason
        if report.accepted:
            alpha = report.scale
            corrected = report.value + finite_vector(exact_solve(r - matrix @ report.value), len(r),
                                                       "Original solve of the remaining residual")
            corrected_residual = relative(corrected)
            if admitted(corrected, corrected_residual):
                return ProposalAudit(readonly(corrected), raw, raw_residual, corrected_residual,
                                     corrected_residual, "CORRECTED", alpha, "ORIGINAL_GATES_PASSED")
            reason = "CORRECTED_ORIGINAL_GATE_REJECTED"
    except (ValueError, RuntimeError, TypeError, ArithmeticError, MemoryError) as error:
        reason = f"{type(error).__name__}: {error}"
    fallback = finite_vector(exact_solve(r.copy()), len(r), "Exact authoritative fallback")
    final = relative(fallback)
    if not admitted(fallback, final):
        raise ValueError(f"Original authority failed its acceptance gates after {reason}")
    return ProposalAudit(readonly(fallback), raw, raw_residual, corrected_residual, final,
                         "EXACT_FALLBACK", alpha, reason)
