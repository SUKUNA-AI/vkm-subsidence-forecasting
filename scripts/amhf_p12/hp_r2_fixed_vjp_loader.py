"""Load the pinned local diagnostic in the isolated GPU probe worktree."""

from hashlib import sha256
from pathlib import Path
from types import ModuleType


def run_fixed_vjp(*args, **kwargs):
    path = Path("E:/Codex/runs/amhf-v4-r2-from-scratch-20261209/R2_FIXED_GRAPH_FOUR_VJP_PROBE.py")
    source = path.read_bytes()
    if sha256(source).hexdigest() != "d5066b136979472380d0c690e0f8656b7d1af8b65023d221a8bbb858adf899c1":
        raise ValueError("Pinned fixed graph probe bytes differ")
    module = ModuleType("r2_pinned_fixed_four_vjp")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module.run_fixed_four_vjp_probe(*args, **kwargs)
