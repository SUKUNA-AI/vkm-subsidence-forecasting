"""Pinned P12 optimizer routes with a single scheduler and checkpoint boundary."""

import math

import torch

from scripts.amhf_p12.optimizer_soap import MatrixSOAP


OPTIMIZER_ROUTES = ("adamw-reference", "adamw-tuned", "muon-adamw", "soap-adamw")
R2_ADAMW_REVISION = "p12-hp-r2-cold-adamw-v1"
R2_ADAMW_BETAS = (.9, .995)
R2_ADAMW_DECAY = 1e-3
ADAMW_PROFILES = {
    "physical_context": (.65, 1., (.9, .995)),
    "signed_residual": (1.15, 1., (.9, .98)),
    "graph_processor": (1., 1., (.9, .98)),
    "coarse_global": (.8, 1., (.9, .99)),
    "mechanical_decoder": (.4, 0., (.9, .99)),
    "normalization_scaling": (.5, 0., (.9, .99)),
    "unclassified": (1., 1., (.9, .999)),
}
PREFIX_GROUPS = {"fields": "physical_context", "kernels": "physical_context", "edge_port": "physical_context",
                 "residual_encoder": "signed_residual", "network": "graph_processor",
                 "coarse_residual": "coarse_global", "overlap_encoder": "coarse_global",
                 "decode": "mechanical_decoder", "overlap_decoder": "mechanical_decoder"}
MATRIX_GROUPS = {"physical_context", "signed_residual", "graph_processor", "coarse_global"}


def _role(name, parameter):
    parts = name.lower().split(".")
    if parameter.ndim < 2 or parts[-1] in ("bias", "scale", "gain") or any("norm" in part for part in parts[:-1]):
        return "normalization_scaling"
    return PREFIX_GROUPS.get(parts[0], "unclassified")


def _matrix_route(route, role, name, parameter, soap_max_dim):
    suitable = (role in MATRIX_GROUPS and name.endswith(".weight") and parameter.ndim == 2
                and min(parameter.shape) >= 2 and parameter.dtype == torch.float32)
    if suitable and route == "muon-adamw":
        return "muon"
    if suitable and route == "soap-adamw" and max(parameter.shape) <= soap_max_dim:
        return "soap"
    return "adamw"


class SplitOptimizer(torch.optim.Optimizer):
    """Present disjoint optimizer groups as one state and learning rate schedule."""

    def __init__(self, named_optimizers):
        self.parts = dict(named_optimizers)
        super().__init__(self._part_groups(), {})

    def _part_groups(self):
        return [group for optimizer in self.parts.values() for group in optimizer.param_groups]

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        else:
            loss = None
        for optimizer in self.parts.values():
            optimizer.step()
        return loss

    def state_dict(self):
        return dict(version=1, parts={name: optimizer.state_dict() for name, optimizer in self.parts.items()})

    def load_state_dict(self, state_dict):
        if state_dict.get("version") != 1 or tuple(state_dict["parts"]) != tuple(self.parts):
            raise ValueError("Checkpoint optimizer routes differ from the requested configuration")
        for name, optimizer in self.parts.items():
            state = state_dict["parts"][name]
            expected = [group["param_names"] for group in optimizer.param_groups]
            if [group["param_names"] for group in state["param_groups"]] != expected:
                raise ValueError(f"Checkpoint parameter groups differ for {name}")
        for name, optimizer in self.parts.items():
            optimizer.load_state_dict(state_dict["parts"][name])
        self.param_groups = self._part_groups()


def build_optimizer(model, route="adamw-reference", *, lr=7.5e-4, weight_decay=1e-4, fused=False,
                    clip_norm=1., soap_refresh=16, soap_max_dim=64, _cold_r2=False):
    """Return an optimizer and a JSON-safe manifest for trainer state binding."""
    if _cold_r2 and (route != "adamw-tuned" or weight_decay != R2_ADAMW_DECAY):
        raise ValueError("The cold R2 contract requires tuned AdamW and its fixed matrix decay")
    if route not in OPTIMIZER_ROUTES:
        raise ValueError(f"Unknown P12 optimizer route {route!r}")
    if not all(math.isfinite(value) for value in (lr, weight_decay, clip_norm)) or min(lr, clip_norm) <= 0. or weight_decay < 0.:
        raise ValueError("Invalid P12 optimizer rates or gradient clipping threshold")
    if type(soap_refresh) is not int or type(soap_max_dim) is not int or soap_refresh < 1 or not 2 <= soap_max_dim <= 128:
        raise ValueError("SOAP experiment needs an integer refresh period and matrix bound up to 128")
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not named:
        raise ValueError("P12 requires trainable optimizer parameters")
    receipt = dict(route=route, revision="p12-hp-v1", torch_version=str(torch.__version__),
                   clip_norm=clip_norm, base_lr=lr, base_weight_decay=weight_decay, fused_adamw=bool(fused), groups=[])
    if _cold_r2:
        receipt.update(revision=R2_ADAMW_REVISION, state_initialization="EMPTY",
                       weight_decay_policy="TRAINABLE_2D_EXCLUDING_NORMALIZATION_SCALING")
    if route == "adamw-reference":
        parameters = [parameter for _, parameter in named]
        receipt["groups"].append(dict(role="legacy", backend="adamw", lr=lr, weight_decay=weight_decay,
                                      betas=[.9, .999], parameters=[name for name, _ in named],
                                      numel=sum(parameter.numel() for parameter in parameters)))
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay, fused=True if fused else None), receipt

    assigned = {}
    for ordinal, (name, parameter) in enumerate(named):
        role = _role(name, parameter)
        backend = _matrix_route(route, role, name, parameter, soap_max_dim)
        decay = ADAMW_PROFILES[role][1]
        if _cold_r2:
            decay = float(parameter.ndim == 2 and role != "normalization_scaling")
        assigned.setdefault((backend, role, decay), []).append((name, parameter, ordinal))
    groups_by_backend = {backend: [] for backend in ("adamw", "muon", "soap")}
    for (backend, role, decay), rows in assigned.items():
        scale, _, betas = ADAMW_PROFILES[role]
        names, parameters, ordinals = map(list, zip(*rows, strict=True))
        group = dict(params=parameters, param_names=names, lr=lr * scale, weight_decay=weight_decay * decay)
        if _cold_r2:
            betas = R2_ADAMW_BETAS
            group.update(r2_role=role, r2_lr_multiplier=scale, r2_gradient_ordinals=ordinals)
        if backend != "muon":
            group["betas"] = betas
        groups_by_backend[backend].append(group)
        row = dict(role=role, backend=backend, lr=group["lr"], weight_decay=group["weight_decay"],
                   parameters=names, numel=sum(parameter.numel() for parameter in parameters))
        if backend != "muon":
            row["betas"] = list(betas)
        if _cold_r2:
            row["lr_multiplier"] = scale
            row["eps"] = 1e-8
        receipt["groups"].append(row)

    parts = {}
    if groups_by_backend["adamw"]:
        parts["adamw"] = torch.optim.AdamW(groups_by_backend["adamw"], fused=True if fused else None)
    if route == "muon-adamw":
        if not groups_by_backend["muon"] or not hasattr(torch.optim, "Muon"):
            raise ValueError("Muon requires the installed torch.optim.Muon and eligible hidden matrices")
        spec = dict(momentum=.95, nesterov=True, ns_steps=5, adjust_lr_fn="match_rms_adamw")
        parts["muon"] = torch.optim.Muon(groups_by_backend["muon"], **spec)
        receipt["muon"] = {**spec, "orthogonalization_dtype": "bfloat16", "master_dtype": "float32"}
    if route == "soap-adamw":
        if not groups_by_backend["soap"]:
            raise ValueError("SOAP requires at least one bounded hidden matrix")
        spec = dict(refresh=soap_refresh, max_dim=soap_max_dim, covariance_beta=.98, eps=1e-8)
        parts["soap"] = MatrixSOAP(groups_by_backend["soap"], **spec)
        receipt["soap"] = {**spec, "statistics_dtype": "float32", "grouped_execution": False,
                           "first_gradient": "basis_only"}
    return (parts["adamw"] if route == "adamw-tuned" else SplitOptimizer(parts)), receipt


def build_cold_adamw(model, *, lr, fused=False, clip_norm=1.):
    """Use the established tuned AdamW roles with the pinned cold R2 policy."""
    return build_optimizer(model, "adamw-tuned", lr=lr, weight_decay=R2_ADAMW_DECAY,
                           fused=fused, clip_norm=clip_norm, _cold_r2=True)
