"""CPU graph and physical losses of the R32F joint forecast.

Mechanical inputs use SI units. The forecast head and its targets use millimetres.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse

from vkm_world.representations.world0 import structured_pse
from vkm_world.representations.world0.physical_ports import PortField
from vkm_world.representations.world0.pse_full_domain import NativeMaterialContext, build_full_domain
from vkm_world.representations.world0.solver_capability import classify

YEAR_S = 365.2425 * 86400
SURVEY_CHANNELS = 100


def as_tensor(value):
    return torch.as_tensor(np.asarray(value), dtype=torch.float64, device="cpu")


def new_model(seed):
    """Instantiate the signed R3.2 architecture with the original parameter layout."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = structured_pse.UnifiedPhysicsPSE(
            width=24, levels=2, processor_size=2, residual_conditioned=True, full_domain=True,
        ).r3_addition_model()
    return model.eval()


@dataclass(frozen=True)
class SurveyWindow:
    """Two chronological residual velocity profiles as displacements over one year."""

    signals_m: np.ndarray
    lift: np.ndarray
    features: np.ndarray
    baseline_mm: np.ndarray
    scales_mm: np.ndarray
    target_mm: np.ndarray | None = None

    def validate(self, nodes):
        _array(self.signals_m, (2, nodes), "survey signals")
        marks = np.asarray(self.baseline_mm).size
        if marks == 0:
            raise ValueError("a survey window requires at least one mark")
        _array(self.baseline_mm, (marks,), "baseline")
        _array(self.lift, (marks, nodes), "survey lift")
        _array(self.features, (marks, 9), "survey features")
        scales = _array(self.scales_mm, (2,), "common and shape scales")
        if np.any(scales <= 0):
            raise ValueError("common and shape scales must be positive")


@dataclass(frozen=True)
class PhysicsPacket:
    """One fixed tangent system at a mechanical state, before AMHF correction.

    active marks only rows with Maxwell memory. A non-Maxwell row can still
    contribute through its tangent, force and strain.
    """

    stiffness: np.ndarray
    xyz_m: np.ndarray
    active: np.ndarray
    tau_years: np.ndarray
    displacement_m: np.ndarray
    memory_m: np.ndarray
    stress_pa: np.ndarray
    strain: np.ndarray
    effort_n: np.ndarray
    increment_m: np.ndarray
    rhs_n: np.ndarray
    duration_s: float = round(YEAR_S / 8)
    increment_duration_s: float = YEAR_S / 4


def _array(value, shape, name):
    values = np.asarray(value, dtype=np.float64)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return values


class _Domain:
    def __init__(self, model, stiffness, xyz, active, tau):
        self.size = n = len(stiffness)
        matrix = _array(stiffness, (n, n), "stiffness")
        coordinates = _array(xyz, (n, 3), "coordinates")
        if n < 3 or not np.allclose(matrix, matrix.T, atol=1e-10, rtol=1e-10):
            raise ValueError("a graph needs at least three nodes and symmetric stiffness")
        matrix = (matrix + matrix.T) / 2
        if np.linalg.eigvalsh(matrix)[0] <= 0:
            raise ValueError("stiffness must be positive definite")
        active = np.asarray(active, dtype=bool)
        tau = np.asarray(tau, dtype=np.float64)
        if active.shape != (n,) or tau.shape != (n,):
            raise ValueError("material channels must have one row per node")
        if not np.isfinite(tau[active]).all() or np.any(tau[active] <= 0):
            raise ValueError("active Maxwell rows require finite positive tau in years")
        rate = np.full(n, np.nan)
        rate[active] = 1 / (tau[active] * YEAR_S)
        context = NativeMaterialContext(active, np.ones(n, dtype=bool), np.full(n, np.nan), rate)
        system = sparse.csr_matrix(matrix)
        self.domain = domain = build_full_domain(
            system, np.arange(n), protected=np.ones((n, 1)), xyz=coordinates,
            partition_size=1, coarse_rank=2, overlap_limit=4, levels=2, material_context=context,
        )
        self.carrier = domain.resident(model, device="cpu", capability=classify(system))
        self.owner = domain.binding.coefficient_owners[np.argsort(domain.permuted_rows)]
        if not np.array_equal(np.sort(self.owner), np.arange(n)):
            raise RuntimeError("the decoder owners do not cover the graph nodes")
        lift = domain.binding.decoder.lift
        self.lift = as_tensor(lift.toarray() if sparse.issparse(lift) else lift)
        self.stiffness = as_tensor(matrix)

    def frame(self, displacement, memory, duration_s, extras):
        domain = self.domain
        physical = domain.frame(displacement, memory, dt_s=duration_s)
        fields = {
            name: physical.physical.rows[name].source
            for name in ("local_U", "local_Q", "shear_modulus", "maxwell_rate", "plastic_strain", "damage")
        }
        ports = domain.binding.ports
        if not np.array_equal(ports.gather(np.arange(self.size, dtype=float)), domain.permuted_rows):
            raise RuntimeError("physical port rows disagree with the graph ordering")
        source_memory = fields["local_Q"]
        port_fields = {"memory_trace": PortField(source_memory.values, source_memory.valid, "m")}
        port_fields.update({
            name: PortField.available(ports.gather(values), unit) for name, values, unit in extras
        })
        packet = ports.sample(displacement, fields=port_fields, dt_s=duration_s)
        return domain.schema.frame(
            domain.binding.decoder.layout, packet, fields, structural_absent=physical.structural_absent,
        )

    def forward(self, model, packets, batch_size):
        decoder_outputs = []
        decoder = model.network.node_decoder
        with structured_pse.fp64_signed_path(full=True):
            handle = decoder.register_forward_hook(lambda _, __, output: decoder_outputs.append(output))
            try:
                local, overlap = model(self.carrier, packets, separate_overlap=True)
            finally:
                handle.remove()
        if len(decoder_outputs) != 1 or decoder_outputs[0].dtype != torch.float64:
            raise RuntimeError("expected one FP64 output from the signed decoder")
        signed = decoder_outputs[0].reshape(2, batch_size, self.size, 24)[:, :, self.owner, :]
        plus, minus = signed.unbind(0)
        local = self._project(local)
        overlap = self._project(overlap)
        features = torch.cat((
            (plus + minus) / 2, (plus - minus) / 2,
            1000 * local[..., None], 1000 * overlap[..., None],
        ), dim=-1)
        if not torch.isfinite(features).all():
            raise FloatingPointError("non-finite signed AMHF features")
        return features, local + overlap

    def _project(self, values):
        lifted = values @ self.lift.T
        return lifted - (lifted @ self.stiffness).sum(dim=1, keepdim=True) / self.stiffness.sum()


class SurveyGraph:
    """Shared surface graph. The late state is never an input to a forecast."""

    def __init__(self, model, stiffness, xyz_m):
        self.nodes = len(stiffness)
        xyz = _array(xyz_m, (self.nodes, 3), "survey coordinates")
        self._domain = _Domain(
            model, stiffness, xyz - xyz[0], np.zeros(self.nodes, dtype=bool), np.ones(self.nodes),
        )

    def prepare(self, window):
        window.validate(self.nodes)
        domain = self._domain
        stiffness = domain.stiffness.numpy()
        frames = []
        for signal in np.asarray(window.signals_m, dtype=np.float64):
            rhs = stiffness @ signal
            _, residual = domain.carrier.blocks.complement_rhs(rhs)
            if np.linalg.norm(residual) < 1e-11 * max(1.0, np.linalg.norm(rhs)):
                frames.append(None)
                continue
            extras = (("increment", signal, "m"), ("velocity", signal / YEAR_S, "m/s"))
            frame = domain.frame(signal, np.zeros(self.nodes), round(YEAR_S), extras)
            frames.append((frame, residual))
        return frames

    def forward(self, model, prepared):
        domain = self._domain
        indices = []
        frames = []
        residuals = []
        for index, frame in enumerate(part for pair in prepared for part in pair):
            if frame is not None:
                indices.append(index)
                frames.append(frame[0])
                residuals.append(frame[1])
        features = torch.zeros((2 * len(prepared), self.nodes, 50), dtype=torch.float64)
        if indices:
            packets = domain.carrier.pack(frames, np.stack(residuals), time_step_s=round(YEAR_S))
            valid, _ = domain.forward(model, packets, len(indices))
            features = features.index_copy(0, torch.tensor(indices), valid)
        early, late = features.reshape(len(prepared), 2, self.nodes, 50).unbind(1)
        return torch.cat((late, late - early), dim=-1)


class MechanicalProbe:
    """R32F force residual and energy-norm losses against the exact tangent solve."""

    def __init__(self, model, packet):
        if not all(np.isfinite(value) and value > 0 for value in (packet.duration_s, packet.increment_duration_s)):
            raise ValueError("mechanical durations must be finite and positive")
        self.domain = domain = _Domain(model, packet.stiffness, packet.xyz_m, packet.active, packet.tau_years)
        shape = (domain.size,)
        displacement = _array(packet.displacement_m, shape, "displacement")
        memory = _array(packet.memory_m, shape, "memory")
        increment = _array(packet.increment_m, shape, "increment")
        extras = (
            ("increment", increment, "m"), ("velocity", increment / packet.increment_duration_s, "m/s"),
            ("effort", _array(packet.effort_n, shape, "effort"), "N"),
            ("stress", _array(packet.stress_pa, shape, "stress"), "Pa"),
            ("strain", _array(packet.strain, shape, "strain"), "1"),
        )
        # World-0 packs time on a whole-second grid. The packet's physical
        # increment duration remains unrounded in the velocity above.
        duration_s = max(1, round(packet.duration_s))
        frame = domain.frame(displacement, memory, duration_s, extras)
        rhs = _array(packet.rhs_n, shape, "force right-hand side")
        _, residual = domain.carrier.blocks.complement_rhs(rhs)
        if np.linalg.norm(residual) == 0:
            raise ValueError("the mechanical packet has no force in the complementary subspace")
        self.packet = domain.carrier.pack([frame], residual[None, :], time_step_s=duration_s)
        self.residual = as_tensor(residual)
        self.exact = torch.linalg.solve(domain.stiffness, self.residual)
        self.force_squared = self.residual.square().sum()
        self.energy = self.exact @ domain.stiffness @ self.exact

    def losses(self, model):
        _, (predicted,) = self.domain.forward(model, self.packet, 1)
        stiffness = self.domain.stiffness
        error = predicted - self.exact
        return torch.stack((
            (predicted @ stiffness - self.residual).square().sum() / self.force_squared,
            (error @ stiffness @ error) / self.energy,
        ))
