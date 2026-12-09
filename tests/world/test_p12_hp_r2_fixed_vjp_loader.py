from types import SimpleNamespace

import pytest

from scripts.amhf_p12 import hp_r2_fixed_vjp_loader as loader


def test_fixed_vjp_loader_requires_explicit_local_path(monkeypatch):
    monkeypatch.delenv("AMHF_R2_FIXED_VJP_PROBE", raising=False)
    with pytest.raises(ValueError, match="AMHF_R2_FIXED_VJP_PROBE"):
        loader.run_fixed_vjp()


def test_fixed_vjp_loader_executes_only_pinned_local_bytes(tmp_path, monkeypatch):
    path = tmp_path / "probe.py"
    path.write_text(
        "def run_fixed_four_vjp_probe(*args, **kwargs):\n"
        "    return args, kwargs\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AMHF_R2_FIXED_VJP_PROBE", str(path))
    monkeypatch.setattr(loader, "sha256", lambda _: SimpleNamespace(
        hexdigest=lambda: "a94efd5061e61cb4c8739548f4f1ebc92a1099f79790a720a57d3617e55fd6ff"))
    assert loader.run_fixed_vjp(1, named=2) == ((1,), {"named": 2})
    path.write_text("raise AssertionError('bytes changed')\n", encoding="utf-8")
    monkeypatch.undo()
    monkeypatch.setenv("AMHF_R2_FIXED_VJP_PROBE", str(path))
    with pytest.raises(ValueError, match="bytes differ"):
        loader.run_fixed_vjp()
