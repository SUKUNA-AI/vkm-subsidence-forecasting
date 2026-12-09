"""Load the pinned local diagnostic in the isolated GPU probe worktree."""

from hashlib import sha256
from pathlib import Path
from types import ModuleType


def run_fixed_vjp(*args, **kwargs):
    path = Path("E:/Диплом/work/amhf_r2_20261209/R2_FIXED_GRAPH_FOUR_VJP_PROBE.py")
    source = path.read_bytes()
    if sha256(source).hexdigest() != "284cbbd86ac8b6dde5bb9bace149b7b166509e2762f21bc252a983d3547a8feb":
        raise ValueError("Pinned fixed graph probe bytes differ")
    module = ModuleType("r2_pinned_fixed_four_vjp")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module.run_fixed_four_vjp_probe(*args, **kwargs)
