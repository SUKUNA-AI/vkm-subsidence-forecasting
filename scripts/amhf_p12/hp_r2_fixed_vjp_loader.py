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
    if sha256(source).hexdigest() not in {
        "a94efd5061e61cb4c8739548f4f1ebc92a1099f79790a720a57d3617e55fd6ff",
        "d385b3f105b99884e2cb37288985312edf6854884493a54f231b9b6f8bf058f7",
        "43ce9403e5fdacef40021d7b860fa7a3e991b55bf5e834d20732eb105c7cd8ac",
    }:
        raise ValueError("Pinned fixed graph probe bytes differ")
    module = ModuleType("r2_pinned_fixed_four_vjp")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module.run_fixed_four_vjp_probe(*args, **kwargs)
