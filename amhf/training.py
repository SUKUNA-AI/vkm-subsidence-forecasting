"""CPU training and inference for the R32F forecast head and shared AMHF graph."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
import math
import os

import numpy as np
import torch

from .graph import SURVEY_CHANNELS, MechanicalProbe, SurveyGraph, as_tensor, new_model

MODES = {"joint", "fields", "frozen", "forecast_only", "random_joint"}
CHECKPOINT_FORMAT = "amhf-r32f-inference-v1"


class _ForecastExample:
    def __init__(self, window):
        self.lift = as_tensor(window.lift)
        self.features = as_tensor(window.features)
        self.baseline = as_tensor(window.baseline_mm)
        self.scales = as_tensor(window.scales_mm)

    def parts(self, embedding, head, location, scale, use_graph):
        if use_graph:
            channels = (self.lift @ embedding - location) / scale
        else:
            channels = torch.zeros((len(self.features), SURVEY_CHANNELS), dtype=torch.float64)
        intercept = torch.ones((len(channels), 1), dtype=torch.float64)
        inputs = torch.cat((self.features / 3, channels.tanh() / math.sqrt(SURVEY_CHANNELS), intercept), dim=1)
        output = inputs @ head
        common = 0.25 * self.scales[0] * output[:, 0].mean().tanh()
        shape = 0.25 * self.scales[1] * output[:, 1].tanh()
        return common.expand_as(self.baseline), shape - shape.mean()

    def score(self, prediction, target):
        valid = target.isfinite()
        error = (prediction[valid] - target[valid]) / self.scales[0]
        mean = error.mean()
        return 0.5 * _huber(mean) + 0.5 * _huber(error - mean)


def _huber(error):
    magnitude = error.abs()
    return torch.where(magnitude < 1, 0.5 * error.square(), magnitude - 0.5).mean()


@dataclass
class TrainingResult:
    model: torch.nn.Module
    head: torch.Tensor
    location: torch.Tensor
    scale: torch.Tensor
    survey_stiffness: np.ndarray
    survey_xyz_m: np.ndarray
    history: list
    metadata: dict

    @torch.no_grad()
    def predict_components(self, window):
        """Return signed contributions in mm. Inference ignores target_mm."""
        window.validate(len(self.survey_stiffness))
        use_graph = self.metadata["mode"] != "fields"
        embedding = None
        if use_graph:
            graph = SurveyGraph(self.model, self.survey_stiffness, self.survey_xyz_m)
            embedding = graph.forward(self.model, [graph.prepare(window)])[0]
        example = _ForecastExample(window)
        common, spatial = example.parts(embedding, self.head, self.location, self.scale, use_graph)
        correction = common + spatial
        return {
            "baseline_mm": example.baseline.numpy().copy(),
            "common_mm": common.numpy().copy(),
            "spatial_mm": spatial.numpy(),
            "correction_mm": correction.numpy(),
            "forecast_mm": (example.baseline + correction).numpy(),
        }

    def predict(self, window):
        return self.predict_components(window)["forecast_mm"]

    @torch.no_grad()
    def score_mechanics(self, packets):
        """Score separate tangent packets without updating the model or the head."""
        return [
            tuple(float(value.sqrt()) for value in MechanicalProbe(self.model, packet).losses(self.model))
            for packet in packets
        ]

    def save(self, path):
        """Save the inference artifact atomically and return its SHA-256."""
        path = Path(path)
        payload = {
            "format": CHECKPOINT_FORMAT,
            "model": self.model.state_dict(),
            "head": self.head,
            "location": self.location,
            "scale": self.scale,
            "survey_stiffness": as_tensor(self.survey_stiffness),
            "survey_xyz_m": as_tensor(self.survey_xyz_m),
            "history": self.history,
            "metadata": self.metadata,
        }
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                stream.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            with temporary.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return digest


def _read_weights(path, expected_sha256):
    # Hash and deserialize the same open stream. Weight-only loading excludes
    # pickled Python objects and is used even for a trusted local artifact.
    with Path(path).open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
        if expected_sha256 is not None and digest != expected_sha256.lower():
            raise ValueError("checkpoint SHA-256 mismatch")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True)


def load(path, *, expected_sha256=None):
    """Load a previously saved inference artifact without running any training."""
    saved = _read_weights(path, expected_sha256)
    if not isinstance(saved, dict) or saved.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("unrecognized R32F inference checkpoint")
    model = new_model(saved["metadata"]["seed"])
    model.load_state_dict(saved["model"], strict=True)
    model.requires_grad_(False)
    return TrainingResult(
        model, saved["head"], saved["location"], saved["scale"],
        saved["survey_stiffness"].numpy(), saved["survey_xyz_m"].numpy(),
        saved["history"], saved["metadata"],
    )


def _gradient_size(loss, parameters):
    if not loss.requires_grad:
        raise ValueError("the R32F objective cannot reach the shared graph parameters")
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    squares = [value.double().square().sum() for value in gradients if value is not None]
    size = float(torch.stack(squares).sum().sqrt().detach()) if squares else 0.0
    if not math.isfinite(size) or size <= 0:
        raise ValueError("both R32F objectives must reach the shared graph parameters")
    return size


def _update(loss, optimizer, parameters):
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite R32F training objective")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(norm)


def _log(history, phase, step, survey, mechanics, weight, loss, norm, *, windows=(), packet=None):
    history.append({
        "phase": phase, "step": step, "survey_loss": float(survey.detach()),
        "mechanical_loss": float(mechanics.detach()), "physics_weight": float(weight),
        "loss": float(loss.detach()), "gradient_norm": norm,
        "development_indices": [int(index) for index in windows], "mechanical_index": packet,
    })


def _head_loss(example, target, embedding, head, location, scale, use_graph):
    common, spatial = example.parts(embedding, head, location, scale, use_graph)
    return example.score(example.baseline + common + spatial, target)


def fit(
    survey_stiffness, survey_xyz_m, development, mechanics, *, seed=216201,
    pretrain_steps=2, head_steps=12, joint_steps=48, batch_size=8,
    checkpoint=None, checkpoint_sha256=None, mode="joint", survey_weights=None,
):
    """Fit on development windows and training tangents, without future/evaluation inputs.

    The default R32F joint phase updates the entire graph and the forecast head.
    The graph starts from a SHA-256-pinned, compatible checkpoint or from a small
    mechanics-only CPU pretraining stage. Supply synthetic training tangents for
    the latter when using the public example. Evaluation is a separate API call.
    """
    if mode not in MODES:
        raise ValueError(f"unknown R32F training mode: {mode}")
    if pretrain_steps < 0 or head_steps < 1 or joint_steps < 1 or batch_size < 1:
        raise ValueError("step counts must be non-negative with positive head, joint and batch sizes")
    if not development:
        raise ValueError("training requires development windows")
    if (checkpoint is None) != (checkpoint_sha256 is None):
        raise ValueError("provide both the trusted checkpoint and its SHA-256")
    if checkpoint is not None and mode == "random_joint":
        raise ValueError("the random initialization control cannot use a checkpoint")
    if mode == "joint" and checkpoint is None and pretrain_steps == 0:
        raise ValueError("joint training requires pretraining or a trusted checkpoint; use random_joint for the control")
    weights = np.ones(len(development)) if survey_weights is None else np.asarray(survey_weights, dtype=float)
    if weights.shape != (len(development),) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("survey_weights must be finite non-negative weights, one per window")
    if not np.isfinite(weights.sum()) or weights.sum() == 0:
        raise ValueError("development windows require a positive finite sum of weights")
    weights = weights / weights.sum()
    eligible = np.flatnonzero(weights)
    stiffness = np.array(survey_stiffness, dtype=np.float64, copy=True)
    coordinates = np.array(survey_xyz_m, dtype=np.float64, copy=True)
    for window in development:
        window.validate(len(stiffness))
    examples = [_ForecastExample(window) for window in development]
    targets = []
    for index, window in enumerate(development):
        if weights[index] == 0:
            targets.append(None)
            continue
        if window.target_mm is None:
            raise ValueError("every selected development window requires target_mm")
        target = as_tensor(window.target_mm)
        if target.shape != examples[index].baseline.shape or not target.isfinite().any() or target.isinf().any():
            raise ValueError("development targets require aligned rows, finite values or missing (NaN)")
        targets.append(target)

    use_graph = mode != "fields"
    opened = mode not in ("fields", "frozen")
    joint = mode in ("joint", "random_joint")
    pretrain = use_graph and mode != "random_joint" and checkpoint is None and pretrain_steps > 0
    if (pretrain or joint) and not mechanics:
        raise ValueError("pretraining and joint training require mechanical packets")
    model = new_model(seed)
    initialization = "seeded_random" if use_graph else "no_graph"
    if checkpoint is not None:
        original = _read_weights(checkpoint, checkpoint_sha256)
        if not isinstance(original, dict) or "model" not in original:
            raise ValueError("the trusted checkpoint must contain the original R32F model state")
        model.load_state_dict(original["model"], strict=True)
        initialization = "trusted_checkpoint"
    parameters = tuple(model.parameters())
    graph = SurveyGraph(model, stiffness, coordinates) if use_graph else None
    prepared = [graph.prepare(window) for window in development] if use_graph else None
    probes = [MechanicalProbe(model, packet) for packet in mechanics] if pretrain or joint else []
    zero = torch.zeros((), dtype=torch.float64)
    history = []
    if pretrain:
        initialization = "mechanics_pretrained"
        optimizer = torch.optim.Adam(parameters, lr=1e-5)
        for step in range(pretrain_steps):
            packet = step % len(probes)
            mechanical = probes[packet].losses(model).log1p().mean()
            norm = _update(mechanical, optimizer, parameters)
            _log(history, "pretrain", step + 1, zero, mechanical, 1, mechanical, norm, packet=packet)

    cache = {}
    location = torch.zeros(SURVEY_CHANNELS, dtype=torch.float64)
    scale = torch.ones_like(location)
    if use_graph:
        with torch.no_grad():
            for start in range(0, len(eligible), batch_size):
                indices = eligible[start:start + batch_size]
                embeddings = graph.forward(model, [prepared[index] for index in indices])
                cache.update(zip(indices, embeddings.unbind(0)))
            channels = torch.cat([examples[index].lift @ cache[index] for index in eligible])
            location = channels.mean(dim=0)
            scale = channels.std(dim=0, correction=int(len(channels) > 1)).clamp_min(1e-5)

    head = torch.zeros((9 + SURVEY_CHANNELS + 1, 2), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([head], lr=0.012)
    for step in range(head_steps):
        survey = sum(
            weights[index] * _head_loss(examples[index], targets[index], cache.get(index), head, location, scale, use_graph)
            for index in eligible
        )
        norm = _update(survey, optimizer, [head])
        _log(history, "head", step + 1, survey, zero, 0, survey, norm, windows=eligible)

    model.requires_grad_(opened)
    before = [parameter.detach().clone() for parameter in parameters] if opened else []
    groups = [{"params": [head], "lr": 0.002}]
    if opened:
        groups.append({"params": parameters, "lr": 1e-5})
    optimizer = torch.optim.Adam(groups)
    trained = (head, *parameters) if opened else (head,)
    physics_weight = survey_norm = mechanical_norm = 0.0
    rng = np.random.default_rng(seed)
    for step, indices in enumerate(rng.choice(len(development), size=(joint_steps, batch_size), p=weights), 1):
        if opened:
            embeddings = graph.forward(model, [prepared[index] for index in indices])
        else:
            embeddings = [cache.get(index) for index in indices]
        survey = torch.stack([
            _head_loss(examples[index], targets[index], embedding, head, location, scale, use_graph)
            for index, embedding in zip(indices, embeddings)
        ]).mean()
        mechanical = zero
        packet = None
        if joint:
            packet = (step - 1) % len(probes)
            mechanical = probes[packet].losses(model).log1p().mean()
            if step == 1:
                survey_norm = _gradient_size(survey, parameters)
                mechanical_norm = _gradient_size(mechanical, parameters)
                physics_weight = min(100.0, 0.25 * survey_norm / mechanical_norm)
        loss = survey + physics_weight * mechanical
        norm = _update(loss, optimizer, trained)
        _log(history, "joint", step, survey, mechanical, physics_weight, loss, norm, windows=indices, packet=packet)

    changed = {
        name: int(torch.count_nonzero(parameter.detach() - original))
        for (name, parameter), original in zip(model.named_parameters(), before)
    }
    metadata = {
        "mode": mode, "seed": int(seed), "initialization": initialization,
        "network_changed_parameters": sum(changed.values()),
        "node_decoder_changed_parameters": sum(value for name, value in changed.items() if "node_decoder" in name),
        "bistride_processor_changed_parameters": sum(value for name, value in changed.items() if "bistride_processor" in name),
        "survey_gradient_norm": survey_norm, "mechanical_gradient_norm": mechanical_norm,
        "source_checkpoint_sha256": checkpoint_sha256,
        "steps": {"pretrain": pretrain_steps if pretrain else 0, "head": head_steps, "joint": joint_steps},
        "batch_size": batch_size, "development_weights": weights.tolist(),
        "numpy": np.__version__, "torch": str(torch.__version__),
    }
    model.requires_grad_(False)
    return TrainingResult(model, head.detach(), location, scale, stiffness, coordinates, history, metadata)
