"""Versioned feature contract shared by the manufactured and native PSE adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from types import MappingProxyType

import numpy as np

from .pse_features import PORT_UNITS, FieldSpec, PhysicalFeatures, readonly

FIXED_SCALE_VERSION = "amhf.physical-feature-schema/1.0.0"
RESIDUAL_SCALE_VERSION = "amhf.physical-feature-schema/2.0.0"
RESIDUAL_GRAPH_VERSION = "amhf.physical-feature-schema/3.0.0"


@dataclass(frozen=True)
class PhysicalField:
    field: FieldSpec
    components: str
    frame: str
    source: str
    clock: str = "IMMUTABLE_CURRENT_SUBSTEP_PARENT"
    sign: str = "PRESERVE_SIGN"
    mask: str = "FINITE_AVAILABLE_OR_UNKNOWN_OR_STRUCTURAL_ABSENT"


@dataclass(frozen=True)
class PhysicalFeatureSchema:
    version: str
    fields: tuple[PhysicalField, ...]
    edge_types: tuple[str, ...]
    node_masks: tuple[str, ...]
    coordinate_scale_m: float

    @property
    def specs(self):
        return tuple(record.field for record in self.fields)

    @property
    def residual_scaled(self):
        return self.version in (RESIDUAL_SCALE_VERSION, RESIDUAL_GRAPH_VERSION)

    @property
    def residual_conditioned(self):
        return self.version == RESIDUAL_GRAPH_VERSION

    def manifest(self):
        scaling = "z=D^(-1/2) V^T r_c; alpha=||z||_2; input=z/alpha; output=alpha D^(-1/2) c"
        if not self.residual_scaled:
            scaling = "(V^T r_c)_i/(diag(V^T A V)_i * displacement_scale_m)"
        manifest = {
            "version": self.version, "fields": [asdict(item) for item in self.fields],
            "edge_types": list(self.edge_types), "node_masks": list(self.node_masks),
            "coordinate_scale_m": self.coordinate_scale_m,
            "packing": "ordered registry; port incidence, local coordinate and memory addresses independent",
            "basis_mapping": "canonical declared physical frame; effort transforms by dual, original lift V",
            "coordinate_residual_scaling": scaling,
            "learned_working_dtype": "float32", "physical_dtype": "float64",
        }
        if self.residual_conditioned:
            manifest.update(
                residual_message_policy="signed energy-whitened coordinates and aligned port rows before BiStride",
                temporal_context_policy="immutable parent fields and masked log1p(dt_s * Maxwell rate)",
            )
        return manifest

    @property
    def digest(self):
        return sha256(json.dumps(self.manifest(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def require(self, manifest):
        if manifest != self.manifest():
            raise ValueError("Physical schema fields, units, order, scaling or provenance differ")

    def frame(self, layout, packet, fields, *, structural_absent=()):
        frame = PhysicalFeatures(layout, packet, fields, self.specs)
        absent = dict(structural_absent)
        if absent.keys() - frame.rows.keys():
            raise ValueError("Unregistered structural absence declaration")
        for definition in self.fields:
            key = definition.field.name
            row = frame.rows[key]
            values = row.source.values[row.source.valid]
            if definition.sign == "NONNEGATIVE" and np.any(values < 0.):
                raise ValueError(f"Negative value in positive physical field {key}")
            if key == "damage" and np.any(values > 1.):
                raise ValueError("Damage fraction outside the physical range")
            mask = np.asarray(absent.get(key, np.zeros(len(row.source.valid), dtype=bool)))
            if mask.dtype != np.bool_ or mask.shape != row.source.valid.shape or np.any(mask & row.source.valid):
                raise ValueError("An available value cannot be structurally absent")
            absent[key] = readonly(mask)
        return SchemaFrame(self.digest, frame, MappingProxyType(absent))


@dataclass(frozen=True)
class SchemaFrame:
    schema_sha256: str
    physical: PhysicalFeatures
    structural_absent: MappingProxyType


def _record(name, carrier, group, unit, scale, components, frame, source, **metadata):
    return PhysicalField(FieldSpec(name, carrier, group, unit, scale), components, frame, source, **metadata)


def physical_pse_schema(*, residual_scaled=False, residual_conditioned=False):
    """Fixed physical fields and a versioned policy for mechanical residual coordinates."""
    scales = dict(displacement=0.01, increment=0.01, velocity=1e-8, effort=1e6,
                  memory_trace=0.01, strain=0.01, stress=1e6)
    port = tuple(_record(key, "port", "port", unit, scales[key], "declared ragged port components",
                         "qualified incidence frame", "signed immutable physical port packet")
                 for key, unit in PORT_UNITS.items())
    fields = port + (
        _record("local_U", "mechanical", "kinematic", "m", 0.01, "displacement coefficient",
                "declared work-conjugate coordinate basis", "owned parent displacement"),
        _record("local_Q", "memory", "hereditary", "m", 0.01, "affine Maxwell auxiliary trace",
                "declared owned branch basis", "committed parent memory"),
        _record("shear_modulus", "kernel", "operator", "Pa", 1e9, "positive scalar", "frame invariant",
                "source-qualified carrier constitutive card", sign="NONNEGATIVE"),
        _record("maxwell_rate", "kernel", "hereditary", "1/s", 1e-7, "positive scalar", "frame invariant",
                "source-qualified carrier constitutive card", sign="NONNEGATIVE"),
        _record("plastic_strain", "kernel", "hereditary", "1", 0.01, "equivalent accumulated strain",
                "frame invariant", "declared plastic branch only", sign="NONNEGATIVE"),
        _record("damage", "kernel", "hereditary", "1", 1., "scalar damage fraction", "frame invariant",
                "declared damage branch only", sign="NONNEGATIVE"),
    )
    version = RESIDUAL_SCALE_VERSION if residual_scaled else FIXED_SCALE_VERSION
    if residual_conditioned:
        version = RESIDUAL_GRAPH_VERSION
    return PhysicalFeatureSchema(version, fields,
                                 ("contact_trace", "operator_induced", "shared_native_address", "shared_physical_port"),
                                 ("has_history", "owned_mechanics"), 0.01)


def model_signature(schema, *, width, levels, processor_size):
    architecture = "PhysicsNeMo_BiStride_signed_block_complement_v2" if schema.residual_scaled else (
        "PhysicsNeMo_BiStride_signed_block_complement_v1"
    )
    coordinates = "FP64 residual amplitude in the original V metre basis" if schema.residual_scaled else (
        "original V in metre coefficient basis"
    )
    if schema.residual_conditioned:
        architecture = "PhysicsNeMo_BiStride_residual_odd_component_coarse_v3"
    return dict(schema_sha256=schema.digest, architecture=architecture,
                width=width, levels=levels, processor_size=processor_size, tensor_dtype="float32",
                original_policy="float64 original A, fixed full-domain global action, protected energy complement",
                coordinate_policy=coordinates, graph_policy="typed physical and operator edges")


def load_schema_checkpoint(model, checkpoint):
    """No inference or adaptation until architecture, field semantics and strict weights agree."""
    model.schema.require(checkpoint["schema"])
    if checkpoint["signature"] != model.signature:
        raise ValueError("Checkpoint architecture or physical policy differs")
    model.load_state_dict(checkpoint["model"], strict=True)
