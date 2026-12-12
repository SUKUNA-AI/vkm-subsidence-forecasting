"""PhysicsNeMo graph proposal on signed physical fibers and an original tangent."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import weakref
from contextvars import ContextVar
from dataclasses import dataclass
from importlib import import_module
from itertools import combinations
from math import log, log1p

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from scipy import sparse

from .p03_neural import _torch_sparse
from .pse_block import normalize_residual
from .pse_decoder import ResidentPrecisionError, finite_vector
from .pse_features import readonly, slots
from .pse_schema import model_signature, physical_pse_schema
from .solver_capability import Capability


TRACE_CHANNELS = ("displacement", "increment", "velocity", "effort", "memory_trace")
ODD_GATED_ARCHITECTURE = "PhysicsNeMo_BiStride_signed_gates_full_domain_v1"


class PhysicalGraphBinding:
    """Keep the existing typed graph as messaging topology and bind a separate native lift."""

    def __init__(self, graph, decoder, ports, *, effort_scale, coefficient_scale):
        size = len(decoder.layout.kernel_ids)
        if graph.system.shape != (size, size) or ports.trace.shape[1] != decoder.matrix.shape[0]:
            raise ValueError("Graph nodes, physical fibers and original coordinates disagree")
        self.graph = graph
        self.decoder = decoder
        self.ports = ports
        widths = decoder.layout.d_i
        self.coefficient_owners = readonly(np.repeat(np.arange(size), widths), np.int64)
        self.coefficient_slots = readonly(slots(decoder.layout.d_ptr))
        p_count = len(self.coefficient_owners)
        self.effort_scale = readonly(finite_vector(effort_scale, p_count, "Canonical effort scales"))
        self.coefficient_scale = readonly(finite_vector(coefficient_scale, p_count, "Mechanical output scales"))
        if np.any(self.effort_scale <= 0.) or np.any(self.coefficient_scale <= 0.):
            raise ValueError("Use positive fixed scales on every represented coordinate")
        self.port_feature_map = (ports.trace @ decoder.lift).T.tocsr()
        self.port_alignment = self._alignment()
        self._port_tensors = {}

    def _alignment(self):
        """Only explicitly compatible tied/contact incidences create physical pair messages."""
        graph = self.graph
        support = graph.system if graph.message_support is None else graph.message_support
        coo = support.tocoo()
        row, col = coo.row, coo.col
        kind = graph.edge_kinds.get("shared_physical_port")
        edge_ids = {} if kind is None else {
            (int(row[i]), int(col[i])): i
            for i in np.flatnonzero(np.asarray(kind[row, col]).ravel())
        }
        by_port = defaultdict(list)
        kernel = {value: index for index, value in enumerate(self.decoder.layout.kernel_ids)}
        for index, incidence in enumerate(self.ports.incidences):
            if incidence.kernel_id not in kernel:
                raise ValueError("Port ownership does not use this graph's declared kernel scope")
            by_port[incidence.port_id].append(index)
        i_left, i_right, i_edge, tags = [], [], [], []
        seen = set()
        for incidences in by_port.values():
            for first, second in combinations(incidences, 2):
                a, b = self.ports.incidences[first], self.ports.incidences[second]
                src, dst = kernel[a.kernel_id], kernel[b.kernel_id]
                if (src, dst) not in edge_ids and (dst, src) not in edge_ids:
                    continue
                first, second = (first, second) if a.side == 1 else (second, first)
                plus, minus = self.ports.incidences[first], self.ports.incidences[second]
                first_slice, second_slice = self.ports.aligned_incidence_slices(first, second)
                count = first_slice.stop - first_slice.start
                left = np.arange(first_slice.start, first_slice.stop)
                right = np.arange(second_slice.start, second_slice.stop)
                oriented = slots(np.array([0, count]))
                boundary = float(plus.boundary.value == "CONTACT")
                for ii, jj, source, target in (
                    (left, right, plus, minus), (right, left, minus, plus),
                ):
                    pair = (kernel[source.kernel_id], kernel[target.kernel_id])
                    if pair not in edge_ids:
                        raise ValueError("Qualified physical edge requires both message directions")
                    i_edge.extend([edge_ids[pair]] * count)
                    i_left.extend(ii)
                    i_right.extend(jj)
                    tags.extend(zip(oriented, np.full(count, boundary), np.full(count, source.side), strict=True))
                    seen.add(pair)
        if seen != set(edge_ids):
            raise ValueError("An asserted physical message edge lacks a qualified common port frame")
        return (readonly(i_left, np.int64), readonly(i_right, np.int64), readonly(i_edge, np.int64),
                readonly(np.asarray(tags, dtype=np.float32).reshape(-1, 3)))

    def port_tensors(self, device, dtype):
        key = (device, dtype)
        if key not in self._port_tensors:
            left, right, edges, metadata = self.port_alignment
            self._port_tensors[key] = (
                _torch_sparse(self.port_feature_map, device=device, dtype=dtype),
                torch.tensor(left, device=device), torch.tensor(right, device=device), torch.tensor(edges, device=device),
                torch.tensor(metadata, device=device, dtype=dtype),
            )
        return self._port_tensors[key]

    def validate(self, features):
        d = self.decoder.layout
        p = features.layout
        if (d.kernel_ids != p.kernel_ids or not np.array_equal(d.d_ptr, p.d_ptr)
                or not np.array_equal(d.m_ptr, p.m_ptr) or features.packet.map_id != self.ports.map_id):
            raise ValueError("PSE data addresses differ from the bound original carrier")


def mean_by_owner(values, owner, active, groups):
    weight = active.reshape(-1, 1).to(values.dtype)
    sum_by_owner = values.new_zeros((groups, values.shape[1])).index_add_(0, owner, values * weight)
    counts = weight.new_zeros((groups, 1)).index_add_(0, owner, weight)
    return sum_by_owner / counts.clamp_min(1.)


def mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class PhysicsStructuredEncoder(nn.Module):
    """Encode variable-width fields, run MeshGraphNet/BiStride, decode one value per native basis column."""

    def __init__(self, feature_specs, *, row_mask_names=(), edge_kind_names=(), coarse_levels=2, width=16,
                 processor_size=1):
        super().__init__()
        from physicsnemo.models.meshgraphnet.bsms_mgn import BiStrideMeshGraphNet

        self.specs = tuple(feature_specs)
        self.row_mask_names = tuple(row_mask_names)
        self.edge_kind_names = tuple(edge_kind_names)
        self.coarse_levels = coarse_levels
        self.field_encoders = nn.ModuleList(mlp(3, width, width) for _ in self.specs)
        self.kernel_encoder = mlp(width * len(self.specs) + 5 + len(self.row_mask_names), width, width)
        self.port_edge_encoder = mlp(5 * len(TRACE_CHANNELS) + 3, width, width)
        self.network = BiStrideMeshGraphNet(
            input_dim_nodes=width, input_dim_edges=4 + len(self.edge_kind_names) + width, output_dim=width,
            processor_size=processor_size, num_mesh_levels=coarse_levels, num_layers_bistride=1,
            hidden_dim_processor=width, hidden_dim_node_encoder=width,
            hidden_dim_edge_encoder=width, hidden_dim_node_decoder=width,
        )
        n_mechanical = sum(spec.carrier == "mechanical" for spec in self.specs)
        self.coordinate_decoder = mlp(width + 3 + 2 * len(TRACE_CHANNELS) + 2 * n_mechanical, width, 1)

    def forward(self, binding, features, residual, *, global_seed=None):
        binding.validate(features)
        if self.specs != features.specs:
            raise ValueError("PSE field specifications and fixed physics scales differ")
        parameter = next(self.parameters())
        device, dtype = parameter.device, parameter.dtype
        tensor = lambda value: torch.tensor(np.asarray(value), device=device, dtype=dtype)
        decoder = binding.decoder
        r = finite_vector(residual, decoder.matrix.shape[0], "Original residual")
        if not np.any(r):
            return parameter.new_zeros(decoder.lift.shape[1])
        view = binding.graph.tensors(device, dtype)
        if (len(view.mesh_ids) != self.coarse_levels or view.row_mask_names != self.row_mask_names
                or view.edge_kind_names != self.edge_kind_names):
            raise ValueError("PSE topology schema differs from the verified graph")
        shape = len(binding.decoder.layout.kernel_ids)
        model_rows = {}
        latents = []
        for spec, encode in zip(self.specs, self.field_encoders, strict=True):
            rows = features.rows[spec.name]
            local = tensor(rows.model_inputs())
            valid = local[:, 1] > 0.
            owner = torch.tensor(rows.owners, device=device)
            latents.append(mean_by_owner(encode(local), owner, valid, shape))
            model_rows[spec.name] = local
        kernels = self.kernel_encoder(torch.cat((view.static_features, *latents), dim=1))
        trace_map, left, right, edge_id, ports = binding.port_tensors(device, dtype)
        channels = [model_rows[name] for name in TRACE_CHANNELS]
        aligned = []
        for source in channels:
            a, b = source[left, :2], source[right, :2]
            jump = (a[:, :1] - b[:, :1]) * a[:, 1:] * b[:, 1:]
            aligned.extend((a, b, jump))
        pair = torch.cat((*aligned, ports), dim=1)
        known = torch.stack([((source[left, 1] + source[right, 1]) > 0) for source in channels]).any(dim=0)
        edge_latents = mean_by_owner(self.port_edge_encoder(pair), edge_id, known, view.edges.shape[1])
        message = self.network(kernels, torch.cat((view.edge_features, edge_latents), dim=1),
                               view.graph, view.mesh_edges, view.mesh_ids)
        owner = torch.tensor(binding.coefficient_owners, device=device)
        physical_r = decoder.restrict_effort(r) / binding.effort_scale
        seed_r = np.zeros_like(physical_r) if global_seed is None else (
            decoder.restrict_effort(decoder.matrix @ global_seed) / binding.effort_scale
        )
        # Numerical component features use the same canonical support. The
        # authoritative effort pullback remains the separate B-layer operation.
        projected = [torch.sparse.mm(trace_map, array[:, :2]) for array in channels]
        local_fields = [model_rows[spec.name][:, :2] for spec in self.specs if spec.carrier == "mechanical"]
        rows = torch.cat((message[owner], tensor(physical_r[:, None]), tensor(seed_r[:, None]),
                          tensor(binding.coefficient_slots[:, None]), *local_fields, *projected), dim=1)
        return self.coordinate_decoder(rows).flatten() * tensor(binding.coefficient_scale)

    @torch.no_grad()
    def propose(self, binding, features, residual, *, operator_sha256, global_action=None):
        if operator_sha256 != binding.decoder.operator_sha256:
            raise ValueError("PSE proposal would use a stale or mismatched original operator")
        binding.validate(features)
        r = finite_vector(residual, binding.decoder.matrix.shape[0], "Original residual")
        seed = None
        if global_action is not None:
            if global_action.operator_sha256 != operator_sha256:
                raise ValueError("Global action spans a different original correction operator")
            if np.any(r):
                seed = finite_vector(global_action(r.copy(), operator_sha256=operator_sha256),
                                     len(r), "Array from the whole-operator global action")
        learned = self(binding, features, r, global_seed=seed).detach().cpu().double().numpy()
        return binding.decoder.components(r, learned, global_seed=seed)


@dataclass(frozen=True)
class ResidentFrames:
    fields: tuple
    effort: torch.Tensor
    residual_amplitude: torch.Tensor | None = None
    carrier_token: object | None = None
    temporal: torch.Tensor | None = None
    share_signed_context: bool = False

    def select(self, rows):
        amplitude = self.residual_amplitude
        return ResidentFrames(tuple(field.index_select(0, rows) for field in self.fields),
                              self.effort.index_select(0, rows),
                              None if amplitude is None else amplitude.index_select(0, rows), self.carrier_token,
                              None if self.temporal is None else self.temporal.index_select(0, rows),
                              self.share_signed_context)


@dataclass(frozen=True)
class StagedPhysicalFrame:
    """Device copy of one validated, immutable physical feature frame."""

    fields: tuple[torch.Tensor, ...]
    temporal: torch.Tensor | None
    carrier_token: object


def _require_resident(valid, message):
    # A CUDA device assertion invalidates the process context used by the physical fallback.
    if not bool(valid):
        raise ResidentPrecisionError(message)


def _graph_spmm(matrix, rhs):
    """Keep signed graph actions at their declared precision under dense autocast."""
    with torch.autocast(device_type=rhs.device.type, enabled=False):
        if _FP64_SIGNED_PATH.get() and rhs.dtype == torch.float64 and matrix.dtype == torch.float32:
            return torch.sparse.mm(_fp64_operator(matrix), rhs)
        return torch.sparse.mm(matrix, rhs.to(dtype=matrix.dtype))


_FP64_OPERATORS = {}


def _fp64_operator(matrix):
    """Exact FP64 copy of an immutable FP32 graph operator, cached for the operator's lifetime."""
    key = id(matrix)
    entry = _FP64_OPERATORS.get(key)
    if entry is not None and entry[0]() is matrix:
        return entry[1]

    def forget(reference, key=key):
        if _FP64_OPERATORS.get(key, (None,))[0] is reference:
            del _FP64_OPERATORS[key]

    copy = matrix.to(dtype=torch.float64)
    _FP64_OPERATORS[key] = (weakref.ref(matrix, forget), copy)
    return copy


_FP64_SIGNED_PATH = ContextVar("amhf_fp64_signed_path", default=None)
FP64_SIGNED_PATH_REVISION = "amhf-v4-fp64-signed-path/1"


@contextmanager
def fp64_signed_path(enabled=True, *, full=False):
    """Evaluate the residual-conditioned signed graph response of both branches in FP64.

    The two opposite-sign branches share an even component that exceeds the odd
    response by up to five orders of magnitude, so FP32 rounding of either branch
    destroys the odd mode before antisymmetrization. With this switch every
    computation that sees the signed effort runs in FP64 with exact FP64 views of
    the FP32 parameters and carrier operators; the odd mode is formed in FP64 and
    gradients reach the FP32 parameters through one cast per parameter. Only the
    sign-independent field encoders stay FP32 (``full=True`` lifts them too and
    gives the full FP64 neural reference). Architecture and weights are unchanged.
    """
    if type(enabled) is not bool or type(full) is not bool:
        raise ValueError("The FP64 signed-path switches must be Boolean")
    token = _FP64_SIGNED_PATH.set(("full" if full else "signed") if enabled else None)
    try:
        yield
    finally:
        _FP64_SIGNED_PATH.reset(token)


@contextmanager
def _fp64_parameters(model, *, include_fields):
    from torch.nn.utils.stateless import _reparametrize_module

    lifted = {name: parameter.double() for name, parameter in model.named_parameters()
              if include_fields or not name.startswith("fields.")}
    with _reparametrize_module(model, lifted):
        yield


_FP64_HEAD_GRADIENT = ContextVar("amhf_fp64_head_gradient", default=False)
FP64_HEAD_GRADIENT_REVISION = "amhf-v4-fp64-head-gradient/1"


@contextmanager
def fp64_head_gradient(enabled=True):
    """Differentiate the antisymmetrized mechanical head in FP64 without changing forward bits.

    The forward values remain the native FP32 results. Only the gradient path
    from the FP64 modal boundary through the odd projection, the coefficient
    gather and the mechanical decoder uses FP64; the cotangent is rounded to
    FP32 once, at the graph network output. Parameters are unchanged.
    """
    if type(enabled) is not bool:
        raise ValueError("The FP64 head-gradient switch must be Boolean")
    token = _FP64_HEAD_GRADIENT.set(enabled)
    try:
        yield
    finally:
        _FP64_HEAD_GRADIENT.reset(token)


class _ExactValue(torch.autograd.Function):
    """Expose given value bits while differentiating an independent path of the same dtype."""

    @staticmethod
    def forward(ctx, value, path):
        if value.shape != path.shape or value.dtype != path.dtype:
            raise ValueError("Exact value and gradient path must have one shape and dtype")
        return value.view_as(value)

    @staticmethod
    @once_differentiable
    def backward(ctx, cotangent):
        return None, cotangent


def _fp64_head_active(model, values):
    return (_FP64_HEAD_GRADIENT.get() and torch.is_grad_enabled() and not model.odd_gated
            and values.dtype == torch.float32 and not torch.is_autocast_enabled(values.device.type))


def _fp64_mlp(layers, values):
    first, activation, last = layers
    if type(first) is not nn.Linear or type(activation) is not nn.SiLU or type(last) is not nn.Linear:
        raise ValueError("The FP64 head gradient supports only the Linear-SiLU-Linear decoder")
    hidden = F.linear(values, first.weight.double(), first.bias.double())
    return F.linear(F.silu(hidden), last.weight.double(), last.bias.double())


def _odd_mode(mode):
    pos, neg = mode.chunk(2)
    if mode.dtype != torch.float64 or not _FP64_HEAD_GRADIENT.get():
        return (pos - neg) * .5
    # Native FP32 arithmetic on the exact FP32 values reproduces the original bits.
    value = ((pos.detach().float() - neg.detach().float()) * .5).double()
    return _ExactValue.apply(value, (pos - neg) * .5)


def _mechanical_head(layers, values):
    if not torch.is_autocast_enabled(values.device.type):
        return layers(values)
    hidden = layers[1](layers[0](values))
    # Keep the final projection at master precision before subtracting opposite
    # signed predictions to recover a possibly small mechanical correction.
    with torch.autocast(device_type=values.device.type, enabled=False):
        return layers[2](hidden.to(dtype=layers[2].weight.dtype))


class ResidentPSECarrier:
    """Prepare tensors once for compatible RHS batches on one immutable physical carrier."""

    def __init__(self, schema, binding, blocks, *, device, dtype=torch.float32, capability=None):
        if blocks.decoder is not binding.decoder:
            raise ValueError("Signed block features must bind the original decoder")
        if schema.residual_scaled and (
            not isinstance(capability, Capability) or capability.system_class != "SPD"
            or capability.matrix_sha256 != binding.decoder.operator_sha256
        ):
            raise ValueError("Residual-scaled PSE requires SPD qualification on the original operator")
        if schema.residual_scaled and dtype != torch.float32:
            raise ValueError("Residual-scaled PSE requires the declared FP32 graph precision")
        self.binding, self.blocks, self.schema = binding, blocks, schema
        self.device, self.dtype = torch.device(device), dtype
        self._frame_token = object()
        self.inverse_stiffness_root = (
            torch.tensor(blocks.inverse_stiffness_root, device=self.device, dtype=torch.float64)
            if schema.residual_scaled else None
        )
        self.view = binding.graph.tensors(self.device, dtype)
        view = self.view
        if view.row_mask_names != schema.node_masks or view.edge_kind_names != schema.edge_types:
            raise ValueError("Stable typed graph schema required on every carrier")
        self.port_map, self.left, self.right, self.edge_id, self.port_tags = binding.port_tensors(self.device, dtype)
        left, right = view.edges.detach().cpu().numpy()
        self.block_edges = self.tensor(blocks.summary(left, right))
        self.action = _torch_sparse(blocks.unit_matrix, device=self.device, dtype=dtype)
        self.coefficient_owner = torch.tensor(binding.coefficient_owners, device=self.device)
        self.slots = self.tensor(binding.coefficient_slots[:, None])
        self.level_sizes = (view.graph.num_nodes, *(len(ids) for ids in view.mesh_ids))
        self._hierarchies = {}
        self._owners = None
        self._host_owners = None
        self._owner_segments = None
        self._device_restriction = None
        self._native_residual = None
        self._inference_frame = None
        self._pooled_overlap_basis = None
        self.two_level = blocks.two_level is not None
        if self.two_level:
            two_level = blocks.two_level
            self.overlap_basis = _torch_sparse(two_level.basis, device=self.device, dtype=dtype)
            self.overlap_dual = self.overlap_basis.transpose(0, 1).coalesce()
            self.overlap_action = _torch_sparse(two_level.matrix, device=self.device, dtype=dtype)
            self.partition_inverses = tuple(
                (torch.tensor(rows, device=self.device), self.tensor(inverse))
                for rows, inverse in two_level.local_groups
            )
            if not all(torch.isfinite(inverse).all() for _, inverse in self.partition_inverses):
                raise ValueError("A local partition inverse is outside model precision")
        if schema.residual_conditioned:
            count, labels = blocks.kernel_components()
            self.component_count = count
            self.kernel_component = torch.tensor(labels, device=self.device, dtype=torch.int64)
            self.kernel_owned = torch.tensor(binding.decoder.layout.d_i > 0, device=self.device)
            # The signed work-dual trace becomes a dimensionless directional feature.
            # State projection and guard calculations continue to use the original map.
            trace = (binding.port_feature_map.T @ sparse.diags(blocks.inverse_stiffness_root)).tocsr()
            trace.eliminate_zeros()
            norms = np.sqrt(np.asarray(trace.power(2).sum(axis=1)).ravel())
            valid = np.diff(trace.indptr) > 0
            if not np.isfinite(norms).all() or np.any(valid & (norms == 0.)):
                raise ValueError("Signed residual port trace is outside the working metric")
            trace.data /= np.repeat(np.where(valid, norms, 1.), np.diff(trace.indptr))
            working = trace.data.astype(np.float32)
            if not np.isfinite(working).all() or np.any((trace.data != 0.) & (working == 0.)):
                raise ValueError("Signed residual port trace is outside FP32 model precision")
            self.residual_to_port = _torch_sparse(trace, device=self.device, dtype=dtype)
            self.residual_port_known = torch.tensor(valid, device=self.device)

    def tensor(self, values):
        return torch.tensor(values, device=self.device, dtype=self.dtype)

    def _bind_feature_owners(self, frame):
        if self._owners is None:
            self._host_owners = tuple(frame.physical.rows[spec.name].owners for spec in self.schema.specs)
            self._owners = tuple(torch.tensor(owner, device=self.device) for owner in self._host_owners)

    def feature_pool(self, field, values, active, fast_graph):
        if fast_graph:
            if self._owner_segments is None:
                from .p12_cuda_native import OwnerSegments, owner_pool_available

                self._owner_segments = (
                    tuple(OwnerSegments.from_owner(owner, self.level_sizes[0], device=self.device)
                          for owner in self._host_owners) if owner_pool_available(self.device) else ()
                )
            if self._owner_segments and values.dtype != torch.float64:
                # The native owner kernel pools FP32/BF16/FP16 only; the full FP64
                # reference falls back to the exact deterministic index_add mean.
                return self._owner_segments[field].mean(values, active.contiguous())
        return pooled_rows(values, self._owners[field], active, self.level_sizes[0])

    def pooled_overlap(self, encoded):
        """Compose the immutable owner mean with prolongation before applying it."""
        owners = self.binding.coefficient_owners
        groups = self.level_sizes[0]
        if self._pooled_overlap_basis is None:
            count = np.bincount(owners, minlength=groups)
            mean = sparse.csr_matrix((1. / count[owners], (owners, np.arange(len(owners)))),
                                     shape=(groups, len(owners)))
            composed = mean @ self.blocks.two_level.basis
            self._pooled_overlap_basis = _torch_sparse(composed, device=self.device, dtype=self.dtype)
        batch, slots, hidden = encoded.shape
        packed = encoded.transpose(0, 1).reshape(slots, batch * hidden)
        return _graph_spmm(self._pooled_overlap_basis, packed).reshape(groups, batch, hidden).transpose(0, 1)

    def partition_solve(self, effort):
        solved = torch.empty_like(effort)
        for rows, inverse in self.partition_inverses:
            packed = effort.T[rows]
            with torch.autocast(device_type=effort.device.type, enabled=False):
                # FP32 inverses widen exactly for an FP64 signed effort.
                local = torch.bmm(inverse.to(dtype=packed.dtype), packed).flatten(0, 1).T
            solved.index_copy_(1, rows.flatten(), local)
        return solved

    def validate_frame(self, frame):
        if frame.schema_sha256 != self.schema.digest or frame.physical.specs != self.schema.specs:
            raise ValueError("Frame has a different feature schema")
        self.binding.validate(frame.physical)

    def _init_device_restriction(self):
        if self._device_restriction is not None:
            return
        lift_columns = self.binding.decoder.lift.tocsc()
        if np.all(np.diff(lift_columns.indptr) == 1):
            rows = torch.tensor(lift_columns.indices, device=self.device, dtype=torch.int64)
            weights = torch.tensor(lift_columns.data, device=self.device, dtype=torch.float64)
            self._device_restriction = rows, weights
            if (self.device.type == "cuda" and self.schema.residual_scaled and
                    lift_columns.shape[0] == lift_columns.shape[1] and
                    len(np.unique(lift_columns.indices)) == lift_columns.shape[0]):
                module_name = f"{__package__}.p12_cuda_native"
                try:
                    native = import_module(module_name)
                except ModuleNotFoundError as error:
                    if error.name != module_name:
                        raise
                else:
                    if native.available(self.device):
                        self._native_residual = native.prepare_residual
        else:
            self._device_restriction = _torch_sparse(lift_columns.T, device=self.device, dtype=torch.float64)
        if not self.schema.residual_scaled:
            self._device_denominator = torch.tensor(self.blocks.diagonal * self.schema.coordinate_scale_m,
                                                    dtype=torch.float64, device=self.device)

    def stage_frame(self, frame, *, time_step_s=None):
        """Validate a host frame once and stage its masked FP32 graph features."""
        self.validate_frame(frame)
        steps = self._time_steps(time_step_s, 1)
        self._init_device_restriction()
        self._bind_feature_owners(frame)
        packed = []
        precision_checks = []
        for spec in self.schema.specs:
            row = frame.physical.rows[spec.name]
            source = row.source
            values = torch.tensor(source.values, device=self.device)
            valid = torch.tensor(source.valid, device=self.device)
            unknown_zero = torch.where(valid, values, 0.)
            scaled = (unknown_zero / spec.scale).float()
            precision_checks.append((torch.isfinite(scaled) & ((unknown_zero == 0.) | (scaled != 0.))).all())
            packed.append(torch.stack((scaled, valid, torch.tensor(row.row_slots, device=self.device,
                                      dtype=torch.float32), torch.tensor(frame.structural_absent[spec.name],
                                      device=self.device)), dim=1).to(self.dtype))
        _require_resident(torch.stack(precision_checks).all(),
                          "The fixed feature scale is outside the working precision range")
        temporal = None
        if self.schema.residual_conditioned:
            size = self.level_sizes[0]
            dt = steps[0]
            if dt is None:
                temporal = torch.zeros((size, 3), device=self.device, dtype=self.dtype)
            else:
                rate = frame.physical.rows["maxwell_rate"].source
                available = torch.tensor(rate.valid, device=self.device)
                rate_values = torch.tensor(rate.values, device=self.device)
                exposure = torch.zeros_like(rate_values)
                if dt:
                    exposure = torch.where(available & (rate_values > 0.),
                                           torch.logaddexp(exposure, rate_values.log() + log(dt)), 0.)
                temporal = torch.stack((torch.full_like(exposure, log1p(dt)),
                                        torch.ones_like(exposure), exposure), dim=1).float().to(self.dtype)
        return StagedPhysicalFrame(tuple(packed), temporal, self._frame_token)

    def _time_steps(self, steps, count):
        if steps is None:
            return (None,) * count
        if not self.schema.residual_conditioned:
            raise ValueError("Explicit temporal context requires a residual-conditioned carrier")
        if isinstance(steps, (int, np.integer)):
            steps = (steps,) * count
        elif isinstance(steps, (tuple, list, np.ndarray)):
            steps = tuple(steps)
        else:
            raise ValueError("Temporal inputs require one exact nonnegative time step per parent")
        if len(steps) != count or any(
                isinstance(dt, (bool, np.bool_)) or not isinstance(dt, (int, np.integer))
                or not 0 <= dt <= np.iinfo(np.int64).max for dt in steps):
            raise ValueError("Temporal inputs require one exact nonnegative time step per parent")
        return steps

    def _resident_effort(self, residual):
        restriction = self._device_restriction
        if isinstance(restriction, tuple):
            rows, weights = restriction
            if self._native_residual is not None and self.schema.residual_scaled and not residual.requires_grad:
                return self._native_residual(residual.contiguous(), rows, weights, self.inverse_stiffness_root)
            covector = residual.index_select(1, rows) * weights
        else:
            covector = torch.sparse.mm(restriction, residual.T.contiguous()).T
        valid = torch.isfinite(residual).all(1)
        if not self.schema.residual_scaled:
            return covector / self._device_denominator, None, valid
        whitened = covector * self.inverse_stiffness_root
        valid = valid & (torch.isfinite(whitened) & ((covector == 0.) | (whitened != 0.))).all(1)
        peak = whitened.abs().amax(dim=1, keepdim=True)
        scaled = whitened / torch.where(peak > 0., peak, 1.)
        norm = torch.linalg.vector_norm(scaled, dim=1, keepdim=True)
        amplitude = (peak * norm).flatten()
        direction = scaled / torch.where(norm > 0., norm, 1.)
        valid = valid & torch.isfinite(amplitude) & ((whitened == 0.) | (direction != 0.)).all(1)
        return direction, amplitude, valid

    def pack_device(self, frames, complement_rhs, *, time_step_s=None):
        """Prepare on-device residuals while retaining this carrier's precision and masks."""
        frames = tuple(frames)
        num_rows = self.binding.decoder.matrix.shape[0]
        if (not frames or not isinstance(complement_rhs, torch.Tensor)
                or complement_rhs.shape != (len(frames), num_rows) or complement_rhs.dtype != torch.float64
                or complement_rhs.device != self.view.edges.device):
            raise ValueError("Device packing requires one native FP64 residual per physical frame on this device")
        if all(isinstance(frame, StagedPhysicalFrame) for frame in frames):
            if time_step_s is not None or any(frame.carrier_token is not self._frame_token for frame in frames):
                raise ValueError("Device frames must bind this carrier and their staged time step")
        else:
            if any(isinstance(frame, StagedPhysicalFrame) for frame in frames):
                raise ValueError("Pack staged physical inputs or raw frames together")
            steps = self._time_steps(time_step_s, len(frames))
            frames = tuple(self.stage_frame(frame, time_step_s=dt) for frame, dt in zip(frames, steps, strict=True))

        direction, amplitude, valid = self._resident_effort(complement_rhs)
        effort = direction.to(self.dtype)
        valid = valid & torch.isfinite(effort).all(1)
        if self.schema.residual_scaled:
            if self.two_level:
                fp32 = torch.finfo(torch.float32)
                roundtrip = torch.where(effort.abs() < fp32.tiny, 0., effort).double()
                error = torch.linalg.vector_norm(roundtrip - direction, dim=1)
                valid = valid & (error <= (4. * fp32.eps) * torch.linalg.vector_norm(direction, dim=1))
            else:
                valid = valid & ((direction == 0.) | (effort != 0.)).all(1)
        _require_resident(valid.all(), "Device residual is outside the physical precision contract")

        def batch(rows):
            if all(row is rows[0] for row in rows):
                return rows[0][None].expand(len(rows), -1, -1)
            return torch.stack(rows)

        fields = tuple(batch(field) for field in zip(*(frame.fields for frame in frames), strict=True))
        temporal = batch(tuple(frame.temporal for frame in frames)) if self.schema.residual_conditioned else None
        return ResidentFrames(fields, effort, amplitude, self._frame_token, temporal, share_signed_context=True)

    def pack_proposal(self, frame, complement_rhs, *, time_step_s):
        """Reuse only the current physical parent's staged features between proposals."""
        dt = self._time_steps(time_step_s, 1)[0]
        cached = self._inference_frame
        if cached is None or cached[0] is not frame or cached[1] != dt:
            cached = (frame, dt, self.stage_frame(frame, time_step_s=dt))
            self._inference_frame = cached
        on_device = torch.as_tensor(complement_rhs, dtype=torch.float64, device=self.device)
        return self.pack_device((cached[2],), on_device[None, :])

    def pack(self, frames, complement_rhs, *, time_step_s=None):
        frames = tuple(frames)
        if not frames or len(frames) != len(complement_rhs):
            raise ValueError("Every residual requires exactly one current physical parent")
        packed = [[] for _ in self.schema.specs]
        for frame in frames:
            self.validate_frame(frame)
            for entries, spec in zip(packed, self.schema.specs, strict=True):
                row = frame.physical.rows[spec.name]
                missing = frame.structural_absent[spec.name].astype(np.float32)
                entries.append(np.column_stack((row.model_inputs(), missing)))
        self._bind_feature_owners(frames[0])
        if self.schema.residual_scaled and np.iscomplexobj(complement_rhs):
            raise ValueError("Remaining RHS must be real")
        r_c = np.asarray(complement_rhs, dtype=np.float64)
        decoder = self.binding.decoder
        if r_c.shape != (len(frames), decoder.matrix.shape[0]) or not np.isfinite(r_c).all():
            raise ValueError("Remaining RHS must cover the original correction coordinates")
        covector = (decoder.lift.T @ r_c.T).T
        amplitude = None
        if self.schema.residual_scaled:
            effort, scale = normalize_residual(covector, self.blocks.inverse_stiffness_root)
            if self.two_level:
                # Only the graph feature is quantized. Bound its perturbation
                # also on devices that flush FP32 subnormals to zero.
                with np.errstate(under="ignore"):
                    working_effort = effort.astype(np.float32)
                fp32 = np.finfo(np.float32)
                roundtrip = working_effort.astype(np.float64)
                roundtrip[np.abs(working_effort) < fp32.tiny] = 0.
                limit = (4. * fp32.eps) * np.linalg.norm(effort, axis=1)
                if not np.isfinite(working_effort).all() or np.any(
                    np.linalg.norm(roundtrip - effort, axis=1) > limit
                ):
                    raise ValueError("Full-domain FP32 residual features exceed the normwise error bound")
            else:
                working_effort = effort.astype(np.float32)
                if np.any((effort != 0.) & (working_effort == 0.)):
                    raise ValueError("Normalized Galerkin residual is outside FP32 model precision")
            effort = working_effort
            amplitude = torch.tensor(scale, device=self.device, dtype=torch.float64)
        else:
            effort = covector / (self.blocks.diagonal * self.schema.coordinate_scale_m)
        result = self.tensor(effort)
        if not torch.isfinite(result).all():
            raise ValueError("Physical residual scale is outside model precision")
        temporal = None
        if self.schema.residual_conditioned:
            temporal = self._pack_temporal(frames, time_step_s)
        elif time_step_s is not None:
            raise ValueError("Explicit temporal context requires a residual-conditioned carrier")
        return ResidentFrames(tuple(self.tensor(np.stack(group)) for group in packed), result, amplitude,
                              self._frame_token, temporal)

    def _pack_temporal(self, frames, steps):
        size = self.level_sizes[0]
        encoded = np.zeros((len(frames), size, 3), dtype=np.float32)
        if steps is None:
            return self.tensor(encoded)
        steps = self._time_steps(steps, len(frames))
        for out, frame, dt in zip(encoded, frames, steps, strict=True):
            rate = frame.physical.rows["maxwell_rate"].source
            out[:, 0] = np.log1p(dt)
            out[:, 1] = 1.
            # Rate and dt are read only. The physical solver exclusively evolves Q.
            out[rate.valid, 2] = _rate_exposure(dt, rate.values[rate.valid])
        return self.tensor(encoded)

    def hierarchy(self, batch):
        from torch_geometric.data import Data

        if batch not in self._hierarchies:
            view = self.view
            shifts = torch.arange(batch, device=self.device)
            edges = tuple((edge[None, :, :] + (size * shifts)[:, None, None]).transpose(0, 1).reshape(2, -1)
                          for edge, size in zip(view.mesh_edges, self.level_sizes, strict=True))
            ids = tuple((idx[None, :] + (size * shifts)[:, None]).reshape(-1)
                        for idx, size in zip(view.mesh_ids, self.level_sizes[:-1], strict=True))
            data = Data(edge_index=edges[0], pos=view.graph.pos.repeat((batch, 1)),
                        num_nodes=batch * self.level_sizes[0])
            self._hierarchies[batch] = data, edges, ids
        return self._hierarchies[batch]


def pooled_rows(values, owner, active, groups):
    if values.dtype in (torch.float16, torch.bfloat16):
        values = values.float()
    weight = active.to(values.dtype)
    mean = values.new_zeros((values.shape[0], groups, values.shape[-1]))
    count = weight.new_zeros((weight.shape[0], groups))
    mean.index_add_(1, owner, values * weight[:, :, None])
    count.index_add_(1, owner, weight)
    return mean / count[:, :, None].clamp_min(1.)


def _rate_exposure(dt, rate):
    result = np.zeros_like(rate)
    if dt:
        active = rate > 0.
        result[active] = np.logaddexp(0., np.log(float(dt)) + np.log(rate[active]))
    return result


class UnifiedPhysicsPSE(nn.Module):
    """Same versioned physical ABI and BiStride model on native and manufactured carriers."""

    R3_ADDITION = "amhf-r3-native-residual-addition/1"

    def __init__(self, *, width=16, levels=2, processor_size=1, residual_scaled=False,
                 residual_conditioned=False, full_domain=False, odd_gated=False):
        super().__init__()
        from physicsnemo.models.meshgraphnet.bsms_mgn import BiStrideMeshGraphNet

        if full_domain and not residual_conditioned:
            raise ValueError("Full-domain weights use the signed residual-conditioned architecture")
        if odd_gated and not full_domain:
            raise ValueError("Odd gated action requires the full-domain mechanical basis")
        self.full_domain = full_domain
        self.odd_gated = odd_gated
        self.schema = physical_pse_schema(residual_scaled=residual_scaled,
                                          residual_conditioned=residual_conditioned)
        self.signature = model_signature(self.schema, width=width, levels=levels, processor_size=processor_size)
        self.fields = nn.ModuleList(mlp(4, width, width) for _ in self.schema.specs)
        early_context = 0
        if residual_conditioned:
            self.residual_encoder = mlp(4 if full_domain else 3, width, width)
            self.coarse_residual = mlp(width, width, width)
            early_context = 2 * width + 3
        if full_domain:
            self.signature.update(
                architecture="PhysicsNeMo_BiStride_signed_energy_overlap_full_domain_v3",
                coarse_policy="local SPD partitions, unity-weighted sparse trials, original Galerkin action",
            )
            if odd_gated:
                self.signature.update(architecture=ODD_GATED_ARCHITECTURE,
                                      parity="one even context graph with signed local and overlap actions")
            self.overlap_encoder = mlp(2, width, width)
            self.overlap_decoder = mlp(width, width, 1)
            nn.init.uniform_(self.overlap_decoder[-1].weight, -1e-3, 1e-3)
            nn.init.zeros_(self.overlap_decoder[-1].bias)
            early_context += width
        self.kernels = mlp(width * len(self.fields) + 5 + len(self.schema.node_masks) + early_context, width, width)
        self.edge_port = mlp(7 * len(TRACE_CHANNELS) + 3 + (3 if residual_conditioned else 0), width, width)
        self.network = BiStrideMeshGraphNet(
            input_dim_nodes=width, input_dim_edges=7 + len(self.schema.edge_types) + width, output_dim=width,
            processor_size=processor_size, num_mesh_levels=levels, num_layers_bistride=1,
            hidden_dim_processor=width, hidden_dim_node_encoder=width, hidden_dim_edge_encoder=width,
            hidden_dim_node_decoder=width,
        )
        self.decode = mlp(width + 6 + 3 * len(TRACE_CHANNELS), width, 3 if odd_gated else 1)
        if residual_conditioned:
            nn.init.uniform_(self.decode[-1].weight, -1e-3, 1e-3)
            nn.init.zeros_(self.decode[-1].bias)

    def r3_addition_model(self):
        """Fork a signed full-domain model before optimizer creation, without consuming RNG.

        Keep the two latent paths and zero only their output projections. This
        gives an exact classical start with a live derivative at both heads.
        For resume, create the fork first and then load its R3 checkpoint.
        """
        from copy import deepcopy

        if not self.full_domain or "addition" in self.signature:
            raise ValueError("R3 requires an original full-domain model")
        model = deepcopy(self)
        model.signature.update(addition=self.R3_ADDITION,
                               original_policy="native additive displacement before external H projection")
        for head in (model.decode, model.overlap_decoder):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        return model

    def r3_addition(self, carrier, prepared, *, lift_action, neural_precision="fp32", fast_graph=False):
        """Return FP64 native delta. The caller applies H once and supplies both classical rays."""
        if self.signature.get("addition") != self.R3_ADDITION:
            raise ValueError("Use r3_addition_model() before decoding an R3 addition")
        local, overlap = self(carrier, prepared, separate_overlap=True,
                              neural_precision=neural_precision, fast_graph=fast_graph)
        delta = lift_action(local + overlap)
        if (delta.shape != (local.shape[0], carrier.binding.decoder.matrix.shape[0])
                or delta.dtype != torch.float64 or delta.device != local.device):
            raise ValueError("R3 lift must return native FP64 displacement rows")
        return delta

    def forward(self, carrier, prepared, *, ablate_overlap=False, separate_overlap=False, neural_precision=None,
                fast_graph=False):
        """Predict canonical coefficients. Optionally unpack the two full-domain heads in one graph pass."""
        if neural_precision is None:
            return self._forward(carrier, prepared, ablate_overlap=ablate_overlap, separate_overlap=separate_overlap,
                                 fast_graph=fast_graph)
        self._validate_precision(neural_precision)
        with torch.autocast(device_type=carrier.device.type, dtype=torch.bfloat16, enabled=neural_precision == "bf16"):
            return self._forward(carrier, prepared, ablate_overlap=ablate_overlap, separate_overlap=separate_overlap,
                                 static_bf16=neural_precision == "bf16-static", fast_graph=fast_graph)

    def _validate_precision(self, precision):
        if precision not in ("fp32", "bf16", "bf16-static"):
            raise ValueError("Neural proposal precision must be fp32 or bf16 or bf16-static")
        if precision == "bf16-static" and not self.schema.residual_conditioned:
            raise ValueError("Static BF16 requires a residual-conditioned signed graph")

    def _forward(self, carrier, prepared, *, ablate_overlap, separate_overlap, static_bf16=False, fast_graph=False):
        if carrier.schema != self.schema or len(carrier.view.mesh_ids) != self.signature["levels"]:
            raise ValueError("Resident graph schema differs from the frozen model")
        if carrier.two_level != self.full_domain:
            raise ValueError("The checkpoint and sparse full-domain layout must agree")
        if (ablate_overlap or separate_overlap) and not self.full_domain:
            raise ValueError("Only the full-domain model has the learned overlap channel")
        if self.schema.residual_scaled and (
            prepared.carrier_token is not carrier._frame_token or prepared.residual_amplitude is None
        ):
            raise ValueError("Packed FP64 amplitude and graph fields must bind the current carrier")
        effort = prepared.effort
        if self.schema.residual_conditioned:
            if prepared.temporal is None:
                raise ValueError("Residual-conditioned frame lacks masked temporal context")
            if self.odd_gated:
                coordinates = self._coordinates(carrier, prepared.fields, effort, prepared.temporal,
                    ablate_overlap=ablate_overlap, separate_overlap=separate_overlap,
                    static_bf16=static_bf16, fast_graph=fast_graph)
                scale = carrier.inverse_stiffness_root * prepared.residual_amplitude[:, None]
                if separate_overlap:
                    return tuple(mode.double() * scale for mode in coordinates)
                return coordinates.double() * scale
            # Antisymmetrize the complete graph response at fixed physical context.
            # Both signs share one graph invocation and the same weights and masks.
            fields = prepared.fields
            context = prepared.temporal
            share = prepared.share_signed_context
            if not share:
                fields = tuple(torch.cat((x, x), dim=0) for x in fields)
                context = torch.cat((context, context), dim=0)
            signed_path = _FP64_SIGNED_PATH.get()
            if signed_path is not None:
                if static_bf16 or torch.is_autocast_enabled(effort.device.type):
                    raise ValueError("The FP64 signed path excludes reduced-precision neural modes")
                with _fp64_parameters(self, include_fields=signed_path == "full"):
                    both = self._coordinates(carrier, fields, torch.cat((effort, -effort), dim=0), context,
                                             ablate_overlap=ablate_overlap, separate_overlap=self.full_domain,
                                             share_signed_context=share, fast_graph=fast_graph,
                                             signed_path=signed_path)
            else:
                both = self._coordinates(carrier, fields, torch.cat((effort, -effort), dim=0), context,
                                         ablate_overlap=ablate_overlap, separate_overlap=self.full_domain,
                                         share_signed_context=share, static_bf16=static_bf16,
                                         fast_graph=fast_graph)
            if self.full_domain:
                modes = []
                for mode in both:
                    odd = _odd_mode(mode)
                    modes.append((odd.double() * carrier.inverse_stiffness_root) * prepared.residual_amplitude[:, None])
                return tuple(modes) if separate_overlap else modes[0] + modes[1]
            pos, neg = both.chunk(2)
            coordinates = (pos - neg) * .5
        else:
            coordinates = self._coordinates(carrier, prepared.fields, effort, None)
        if not self.schema.residual_scaled:
            return coordinates * self.schema.coordinate_scale_m
        return (coordinates.double() * carrier.inverse_stiffness_root) * prepared.residual_amplitude[:, None]

    def _coordinates(self, carrier, fields, effort, temporal, *, ablate_overlap=False, separate_overlap=False,
                     share_signed_context=False, static_bf16=False, fast_graph=False, signed_path=None):
        view = carrier.view
        batch, width_d = effort.shape
        if signed_path is not None:
            # Exact widening of the packed FP32 effort; all signed arithmetic below is FP64.
            effort = effort.double()
        dtype = effort.dtype

        def lift(value):
            return value.to(dtype=dtype) if value.is_floating_point() else value
        data, edges, ids = carrier.hierarchy(batch)
        nodes = carrier.level_sizes[0]
        physical_batch = batch // 2 if share_signed_context else batch

        def signed_context(value):
            return torch.cat((value, value), dim=0) if share_signed_context else value

        channels = {spec.name: rows for spec, rows in zip(self.schema.specs, fields, strict=True)}
        latent = []
        for field, (encode, rows) in enumerate(zip(self.fields, fields, strict=True)):
            known_or_absent = (rows[:, :, 1] + rows[:, :, 3]) > 0.
            if static_bf16:
                # The physical context is common to both signs; all subsequent
                # pooling, residual conditioning and cancellation stay FP32.
                with torch.autocast(device_type=effort.device.type, dtype=torch.bfloat16):
                    encoded = encode(rows)
            else:
                encoded = encode(rows.double() if signed_path == "full" else rows)
            latent.append(lift(signed_context(carrier.feature_pool(field, encoded, known_or_absent, fast_graph))))
        static = lift(view.static_features[None].expand(batch, -1, -1))
        signed_block_action = _graph_spmm(carrier.action, effort.T).T
        effort_context = effort.abs() if self.odd_gated else effort
        action_context = signed_block_action.abs() if self.odd_gated else signed_block_action
        residual_port = None
        coarse_correction = None
        if self.schema.residual_conditioned:
            slots = lift(carrier.slots[None, :, 0].expand(batch, -1))
            valid = torch.ones_like(effort, dtype=torch.bool)
            local_features = (effort_context, action_context, slots)
            if self.full_domain:
                partition = carrier.partition_solve(effort)
                local_features += (partition.abs() if self.odd_gated else partition,)
                if ablate_overlap:
                    latent.append(static.new_zeros((batch, nodes, self.signature["width"])))
                else:
                    dual = _graph_spmm(carrier.overlap_dual, effort.T).T
                    action = _graph_spmm(carrier.overlap_action, dual.T).T
                    coarse_channels = (dual.abs(), action.abs()) if self.odd_gated else (dual, action)
                    encoded = self.overlap_encoder(torch.stack(coarse_channels, dim=-1))
                    weights = _mechanical_head(self.overlap_decoder, encoded).squeeze(-1)
                    if self.odd_gated:
                        weights = weights.tanh() * dual
                    coarse_correction = _graph_spmm(carrier.overlap_basis, weights.T).T
                    if fast_graph:
                        latent.append(carrier.pooled_overlap(encoded))
                    else:
                        packed = encoded.transpose(0, 1).reshape(dual.shape[1], -1)
                        aligned = _graph_spmm(carrier.overlap_basis, packed)
                        aligned = aligned.reshape(width_d, batch, -1).transpose(0, 1)
                        latent.append(pooled_rows(aligned, carrier.coefficient_owner, valid, nodes))
            local = self.residual_encoder(torch.stack(local_features, dim=-1))
            local = pooled_rows(local, carrier.coefficient_owner, valid, nodes)
            coarse = pooled_rows(local, carrier.kernel_component,
                                 carrier.kernel_owned[None].expand(batch, -1), carrier.component_count)
            coarse = self.coarse_residual(coarse)[:, carrier.kernel_component]
            latent.extend((local, coarse, lift(signed_context(temporal))))
            residual_port = _graph_spmm(carrier.residual_to_port, effort.T).T
        kernels = self.kernels(torch.cat((static, *latent), dim=2)).flatten(0, 1)
        aligned = []
        for name in TRACE_CHANNELS:
            rows = channels[name][:, :, (0, 1, 3)]
            left, right = rows[:, carrier.left], rows[:, carrier.right]
            jump = (left[..., :1] - right[..., :1]) * left[..., 1:2] * right[..., 1:2]
            aligned.extend((left, right, jump))
        if share_signed_context:
            aligned = [signed_context(torch.cat(aligned, dim=2))]
        aligned = [lift(value) for value in aligned]
        tags = lift(carrier.port_tags[None].expand(batch, -1, -1))
        if residual_port is not None:
            left = residual_port[:, carrier.left, None]
            right = residual_port[:, carrier.right, None]
            signed_ports = (left, right, left - right)
            aligned.extend(tuple(value.abs() for value in signed_ports) if self.odd_gated else signed_ports)
        pairs = self.edge_port(torch.cat((*aligned, tags), dim=2))
        known = torch.stack([channels[name][:, carrier.left, 1] + channels[name][:, carrier.right, 1] > 0.
                             for name in TRACE_CHANNELS]).any(dim=0)
        known = signed_context(known)
        if residual_port is not None:
            known = known | (carrier.residual_port_known[carrier.left] | carrier.residual_port_known[carrier.right])
        edge_count = view.edges.shape[1]
        pair_features = pooled_rows(pairs, carrier.edge_id, known, edge_count)
        edge_static = lift(torch.cat((view.edge_features, carrier.block_edges), dim=1)[None].expand(batch, -1, -1))
        message = self.network(kernels, torch.cat((edge_static, pair_features), dim=2).flatten(0, 1), data, edges, ids)
        coord_latent = message.reshape(batch, nodes, -1)[:, carrier.coefficient_owner]
        physical_port = []
        for name in TRACE_CHANNELS:
            values = channels[name][:, :, (0, 1, 3)].permute(1, 0, 2).reshape(carrier.port_map.shape[1],
                                                                             physical_batch * 3)
            projected = _graph_spmm(carrier.port_map, values)
            physical_port.append(lift(signed_context(projected.reshape(width_d, physical_batch, 3).permute(1, 0, 2))))
        u = lift(signed_context(channels["local_U"][:, :, (0, 1, 3)]))
        inputs = torch.cat((coord_latent, effort_context[:, :, None], action_context[:, :, None],
                            lift(carrier.slots[None].expand(batch, -1, -1)), u, *physical_port), dim=2)
        if separate_overlap and _fp64_head_active(self, inputs):
            # Native FP32 value bits; FP64 gather/decoder gradient path rounded once at the network output.
            context = inputs[..., coord_latent.shape[-1]:]
            latent64 = message.double().reshape(batch, nodes, -1)[:, carrier.coefficient_owner]
            path = _fp64_mlp(self.decode, torch.cat((latent64, context.double()), dim=2)).squeeze(-1)
            with torch.no_grad():
                native = _mechanical_head(self.decode, inputs).squeeze(-1)
            correction = _ExactValue.apply(native.double(), path)
            coarse = torch.zeros_like(native) if coarse_correction is None else coarse_correction
            return correction, coarse.double()
        correction = _mechanical_head(self.decode, inputs)
        if self.odd_gated:
            signed_basis = torch.stack((effort, signed_block_action, partition), dim=-1)
            correction = (correction.tanh() * signed_basis).sum(dim=-1)
        else:
            correction = correction.squeeze(-1)
        if separate_overlap:
            return correction, torch.zeros_like(correction) if coarse_correction is None else coarse_correction
        return correction if coarse_correction is None else correction + coarse_correction

    @torch.no_grad()
    def propose(self, carrier, frame, residual, *, operator_sha256, global_action=None, time_step_s=None,
                ablate_overlap=False, separate_overlap=False, neural_precision="fp32", resident_inference=None,
                fast_graph=False):
        """Return the guarded native trial, optionally with its independent fine and coarse directions."""
        self._validate_precision(neural_precision)
        if resident_inference is None:
            resident_inference = self.full_domain and carrier.device.type == "cuda"
        elif type(resident_inference) is not bool:
            raise ValueError("Resident inference must select an explicit Boolean route")
        if neural_precision in ("bf16", "bf16-static") and carrier.device.type == "cuda":
            with torch.cuda.device(carrier.device):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise ValueError("BF16 neural proposal requires a BF16-capable CUDA device")
        decoder = carrier.binding.decoder
        if operator_sha256 != decoder.operator_sha256 or (global_action is not None
                and global_action.operator_sha256 != operator_sha256):
            raise ValueError("Original operator, feature carrier and global action must match")
        r = finite_vector(residual, decoder.matrix.shape[0], "Original residual")
        if carrier.schema != self.schema:
            raise ValueError("Resident graph schema differs from the frozen model")
        if separate_overlap and not self.full_domain:
            raise ValueError("Only the full-domain model has the learned overlap channel")
        if not np.any(r):
            if self.schema.residual_scaled:
                carrier.validate_frame(frame)
            zero = np.zeros(decoder.lift.shape[1])
            return decoder.components(r, (zero, zero) if separate_overlap else zero, separate_overlap=separate_overlap)
        seed = global_action(r, operator_sha256=operator_sha256) if global_action is not None else None
        _, r_c = carrier.blocks.complement_rhs(r, seed)
        if resident_inference and self.schema.residual_scaled and not np.any(r_c):
            carrier.validate_frame(frame)
            carrier._time_steps(time_step_s, 1)
            zero = np.zeros(decoder.lift.shape[1])
            return decoder.components(r, (zero, zero) if separate_overlap else zero, global_seed=seed,
                                      separate_overlap=separate_overlap)
        if resident_inference:
            prepared = carrier.pack_proposal(frame, r_c, time_step_s=time_step_s)
        else:
            prepared = carrier.pack((frame,), r_c[None, :], time_step_s=time_step_s)
            if self.schema.residual_scaled and prepared.residual_amplitude.item() == 0.:
                zero = np.zeros(decoder.lift.shape[1])
                return decoder.components(r, (zero, zero) if separate_overlap else zero, global_seed=seed,
                                          separate_overlap=separate_overlap)
        result = self(carrier, prepared, ablate_overlap=ablate_overlap, separate_overlap=separate_overlap,
                      neural_precision=neural_precision, fast_graph=fast_graph)
        if separate_overlap:
            coefficients = torch.stack(result)[:, 0].to(device="cpu", dtype=torch.float64).numpy()
        else:
            coefficients = result[0].to(device="cpu", dtype=torch.float64).numpy()
        return decoder.components(r, coefficients, global_seed=seed, separate_overlap=separate_overlap)
