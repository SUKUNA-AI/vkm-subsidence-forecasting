"""Load the pinned local diagnostic in the isolated GPU probe worktree."""

from hashlib import sha256
import os
from pathlib import Path
from types import ModuleType


def run_fixed_vjp(*args, **kwargs):
    configured = os.environ.get("AMHF_R2_FIXED_VJP_PROBE")
    if not configured:
        raise ValueError("Set AMHF_R2_FIXED_VJP_PROBE to the pinned local diagnostic")
    path = Path(configured).resolve()
    source = path.read_bytes()
    if sha256(source).hexdigest() != "868f79df41571bda57d042fd95a2c875135264863ac53dca0f91028ce923af36":
        raise ValueError("Pinned fixed graph probe bytes differ")
    module = ModuleType("r2_pinned_fixed_four_vjp")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module.run_fixed_four_vjp_probe(*args, **kwargs)
