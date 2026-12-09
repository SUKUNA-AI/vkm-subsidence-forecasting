"""One versioned gradient execution route for R2 qualification, calibration, benchmark and training.

The four-group CUDA proof, the 64-group calibration, the runtime benchmark
and the real training loop must differentiate the same computation. This
module names that computation, lists the sources that define it and enters
it as one context. A receipt binds to ``route_identity()``; the launch loader
rejects receipts whose route, revision or source hashes differ.
"""

from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path

import torch

ROUTE = "linear-layernorm-fp64full"
SCHEMA = "amhf.r2.gradient-route/5"
CUBLAS_WORKSPACE = ":4096:8"
ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    "scripts/amhf_p12/hp_gradient_route.py",
    "scripts/amhf_p12/hp_parameter_vjp.py",
    "scripts/amhf_p12/hp_parameter_vjp_probe.py",
    "scripts/amhf_p12/hp_fixed_graph_action.py",
    "scripts/amhf_p12/deterministic_csr.py",
    "scripts/amhf_p12/sparse_train.py",
    "src/vkm_world/representations/world0/structured_pse.py",
)
PRECISION_POLICY = {
    "forward_values": ("FP64 neural forward and backward with exact FP64 views of the FP32 parameters "
                       "(fp64_signed_path(full=True)): field encoders, both antisymmetric branches and the odd "
                       "projection; FP64 mechanics and objective. The signed-only variant failed 15/64 "
                       "calibration groups (max closure 6.05e-5)"),
    "mechanical_action": "FP64 CSR rows via cuSPARSE SpMV CSR_ALG2, one call per row vector (CUDA)",
    "parameter_vjp": "FP64 autograd through one exact FP64 view per FP32 parameter; one cast to FP32 .grad",
    "signed_path_revision": "amhf-v4-fp64-signed-path/1",
    "graph_reduction": "fixed binary reduction tree (FP64 on the signed path), at most 8 cached plans",
    "accumulation_dtype": "float32 parameter .grad",
    "accumulation_order": "bound plan microbatch order, weight = microbatch examples / group examples",
    "clipping": "FP64 global norm at the accumulation boundary",
    "deterministic_algorithms": True,
    "float32_matmul_precision": "highest",
    "cublas_workspace_config": CUBLAS_WORKSPACE,
    "autocast": False,
}


def route_sources_sha256(root=ROOT):
    root = Path(root)
    return {name: sha256((root / name).read_bytes()).hexdigest() for name in SOURCES}


def route_identity(root=ROOT):
    """The identity every route receipt and the launch contract must carry."""
    sources = route_sources_sha256(root)
    revision = sha256(repr((SCHEMA, ROUTE, sorted(sources.items()),
                            sorted(PRECISION_POLICY.items()))).encode("utf-8")).hexdigest()
    return dict(schema=SCHEMA, route=ROUTE, route_revision=revision, sources_sha256=sources,
                precision_policy=dict(PRECISION_POLICY), mechanical_runtime=mechanical_runtime())


def mechanical_runtime():
    """Library identity of the CUDA mechanical action; None where CUDA is unavailable."""
    if not torch.cuda.is_available():
        return None
    from scripts.amhf_p12.deterministic_csr import library_identity

    return library_identity()


def check_route_identity(recorded, *, root=ROOT, role="receipt"):
    """Reject a receipt or contract pin that does not name the live route."""
    live = route_identity(root)
    if not isinstance(recorded, dict) or any(recorded.get(key) != live[key]
                                             for key in ("schema", "route", "route_revision", "sources_sha256",
                                                         "mechanical_runtime")):
        raise ValueError(f"The {role} does not bind the live R2 gradient route")
    return live


def _check_runtime(device):
    if torch.is_autocast_enabled(device.type):
        raise ValueError("The R2 gradient route excludes autocast")
    if torch.get_float32_matmul_precision() != PRECISION_POLICY["float32_matmul_precision"]:
        raise ValueError("The R2 gradient route requires highest FP32 matmul precision")
    if device.type == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != CUBLAS_WORKSPACE:
        raise ValueError("The R2 gradient route requires the fixed cuBLAS workspace")


@contextmanager
def production_gradient_route(model, *, implementation=None):
    """Enter the qualified route: fixed graph reduction, FP64 parameter and head VJP.

    ``implementation`` may supply the pinned route module object used by the
    four-group proof; by default the imported module is used.
    """
    from scripts.amhf_p12.hp_fixed_graph_action import fixed_graph_evaluation

    if implementation is None:
        from scripts.amhf_p12 import hp_parameter_vjp_probe as implementation
    device = next(model.parameters()).device
    _check_runtime(device)
    identity = route_identity()
    with fixed_graph_evaluation() as action:
        if action.maximum_plans != 8:
            raise ValueError("The R2 gradient route requires the bounded eight-plan graph cache")
        with implementation._route(model, ROUTE, implementation.DEFAULT_BLOCK_ROWS) as (selected, calls):
            yield dict(identity=identity, action=action, selected=selected, calls=calls)
