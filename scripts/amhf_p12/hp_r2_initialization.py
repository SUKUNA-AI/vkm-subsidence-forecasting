"""Bind AMHF v4's first learnable state without reading a prior model checkpoint."""

from __future__ import annotations

from hashlib import sha256
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import platform
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE


SCHEMA = "vkm.amhf.v4-training-initialization/1"
REVISION = "amhf-v4-canonical-cpu-fp32/1"
ROLE = "training_initialization"
V4_MODEL = dict(width=24, levels=2, processor_size=2, residual_conditioned=True, full_domain=True)


def tensor_digest(state):
    digest = sha256()
    for name, value in state.items():
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(value.dtype).encode("ascii") + b"\0")
        digest.update(repr(tuple(value.shape)).encode("ascii") + b"\0")
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _validate_plan(plan, model_seed, sampler_seed):
    if plan.get("architecture") != "v4" or not _same_metadata(plan.get("model"), V4_MODEL):
        raise ValueError("R2 initialization requires the canonical full-domain AMHF v4 plan")
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in (model_seed, sampler_seed)):
        raise ValueError("R2 requires fixed unsigned 32-bit model and sampler seeds")


def _initial_state(plan, plan_sha256, model_seed, sampler_seed):
    _validate_plan(plan, model_seed, sampler_seed)
    if torch.get_default_dtype() != torch.float32 or torch.get_default_device().type != "cpu":
        raise ValueError("Construct the canonical new AMHF model on CPU with FP32 defaults")
    prior_python, prior_numpy = random.getstate(), np.random.get_state()
    try:
        random.seed(model_seed)
        np.random.seed(model_seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(model_seed)
            model = UnifiedPhysicsPSE(**plan["model"])
            state = model.state_dict()
            rng = torch.get_rng_state()
        numpy_kind, numpy_keys, numpy_position, numpy_gauss, numpy_cached = np.random.get_state()
        rng_python = random.getstate()
        rng_numpy = (numpy_kind, numpy_keys.tolist(), numpy_position, numpy_gauss, numpy_cached)
    finally:
        random.setstate(prior_python)
        np.random.set_state(prior_numpy)

    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Canonical initialization produced nonfinite parameters or buffers")
    if any(value.dtype != torch.float32 or not value.requires_grad for value in parameters.values()):
        raise ValueError("All canonical trainable v4 parameters must be FP32")
    return dict(schema=SCHEMA, revision=REVISION, checkpoint_role=ROLE, optimizer_updates=0,
                plan_sha256=plan_sha256, model_seed=model_seed, sampler_seed=sampler_seed,
                neural_dtype="float32", mechanics_dtype="float64", signature=model.signature,
                model_schema=model.schema.manifest(), parameter_count=sum(p.numel() for p in parameters.values()),
                tensor_sha256=tensor_digest(state), model=dict(state), rng_torch_cpu=rng,
                rng_python=rng_python, rng_numpy=rng_numpy,
                runtime=dict(python=platform.python_version(), torch=str(torch.__version__),
                             numpy=np.__version__, physicsnemo=version("nvidia-physicsnemo")),
                buffers={name: dict(shape=list(value.shape), dtype=str(value.dtype),
                                    stored_in_state=name in state, origin="canonical v4 constructor")
                         for name, value in buffers.items()})


def _pinned_plan(plan_path, expected_sha256):
    content = Path(plan_path).read_bytes()
    if sha256(content).hexdigest() != expected_sha256:
        raise ValueError("R2 architecture plan SHA-256 differs")
    return json.loads(content)


def _same_metadata(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_same_metadata(actual[k], v) for k, v in expected.items())
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(_same_metadata(a, b) for a, b in zip(actual, expected, strict=True))
    return actual == expected


def materialize_initialization(plan_path, plan_sha256, output, *, model_seed, sampler_seed):
    """Publish an immutable CPU initialization before creating an optimizer."""
    path = Path(output)
    plan = _pinned_plan(plan_path, plan_sha256)
    initial = _initial_state(plan, plan_sha256, model_seed, sampler_seed)
    # A same-volume hard link publishes a complete file exclusively. A pre-existing
    # artifact remains intact even when another process writes concurrently.
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".pending", delete=False) as stream:
            temporary_path = Path(stream.name)
            torch.save(initial, stream)
            stream.flush()
            os.fsync(stream.fileno())
        content = temporary_path.read_bytes()
        readback = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
        if tensor_digest(readback["model"]) != initial["tensor_sha256"]:
            raise ValueError("R2 initialization readback differs from canonical weights")
        os.link(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return sha256(content).hexdigest(), initial


def load_initialization(path, expected_sha256, plan, plan_sha256, *, model_seed, sampler_seed):
    """Reject trained payloads even when supplied with a new hash or step zero."""
    content = Path(path).read_bytes()
    if sha256(content).hexdigest() != expected_sha256:
        raise ValueError("R2 training initialization SHA-256 differs")
    saved = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
    expected = _initial_state(plan, plan_sha256, model_seed, sampler_seed)
    if type(saved) is not dict or set(saved) != set(expected):
        raise ValueError("R2 training initialization has an unexpected payload")
    cpu_rng = saved["rng_torch_cpu"]
    if (tensor_digest(saved["model"]) != expected["tensor_sha256"]
            or not isinstance(cpu_rng, torch.Tensor) or cpu_rng.dtype != torch.uint8
            or not torch.equal(cpu_rng, expected["rng_torch_cpu"])
            or any(not _same_metadata(saved[key], value) for key, value in expected.items()
                   if key not in ("model", "rng_torch_cpu"))):
        raise ValueError("R2 training initialization differs from the canonical seeded constructor")
    return saved
