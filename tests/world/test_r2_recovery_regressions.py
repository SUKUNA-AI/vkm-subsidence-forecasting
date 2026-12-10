"""R2 recovery regressions: checkpoint metadata, B08 reference isolation, terminal report.

Three defects stopped or could invalidate the first R2 run:

* the route identity carries ``torch.__version__`` (a ``TorchVersion``), which
  ``torch.load(weights_only=True)`` rejects when it is stored in last.pt;
* ``deepcopy(model)`` inside the active production route copies the patched
  forward closures, so the copied "reference" still reads the trained weights;
* the epoch-end report read ``resolved_useful_count`` from the R2 monitor,
  which reports ``guarded_useful_count``.
"""

from copy import deepcopy
from io import BytesIO
from pathlib import Path
import pickle
import sys

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "amhf_p11")]
import train_residual_pse as training  # noqa: E402
from scripts.amhf_p12 import hp_gradient_route  # noqa: E402
from scripts.amhf_p12 import hp_parameter_vjp_probe as probe  # noqa: E402
from scripts.amhf_p12.hp_r2_monitor import METRIC_KEYS, SCORE_POLICY, _summaries  # noqa: E402
from scripts.amhf_p12.sparse_train import write_checkpoint  # noqa: E402


def live_identity():
    identity = hp_gradient_route.route_identity()
    # On CPU the mechanical runtime is None; on CUDA it is library_identity(),
    # whose "torch" entry is the real torch.__version__ object.
    identity["mechanical_runtime"] = dict(revision="test", torch=torch.__version__, torch_cuda=torch.version.cuda)
    return identity


def test_torch_version_is_not_a_plain_string():
    assert type(torch.__version__) is torch.torch_version.TorchVersion
    assert type(torch.__version__) is not str


def test_raw_route_identity_breaks_weights_only_readback(tmp_path):
    path = tmp_path / "raw.pt"
    write_checkpoint(path, dict(report=dict(gradient_route=live_identity())))
    assert torch.serialization.get_unsafe_globals_in_checkpoint(str(path)) == ["torch.torch_version.TorchVersion"]
    with pytest.raises(pickle.UnpicklingError, match="TorchVersion"):
        torch.load(path, map_location="cpu", weights_only=True)


def test_plain_route_identity_round_trips_a_full_checkpoint(tmp_path):
    identity = live_identity()
    plain = training.plain_metadata(identity)
    assert type(plain["mechanical_runtime"]["torch"]) is str
    assert plain == identity  # same values; only the Python class is normalized
    torch.manual_seed(5)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.LayerNorm(4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.randn(2, 3)).square().sum().backward()
    optimizer.step()
    payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), cursor=dict(completed_steps=1),
                   rng=dict(torch_cpu=torch.get_rng_state()),
                   report=dict(gradient_route=plain, torch_version=str(torch.__version__)))
    path = tmp_path / "last.pt"
    write_checkpoint(path, payload)
    assert torch.serialization.get_unsafe_globals_in_checkpoint(str(path)) == []
    loaded = torch.load(BytesIO(path.read_bytes()), map_location="cpu", weights_only=True)
    assert loaded["report"]["gradient_route"] == identity
    for key, value in model.state_dict().items():
        assert torch.equal(loaded["model"][key], value)
    state = optimizer.state_dict()["state"]
    for index, entry in state.items():
        for name, value in entry.items():
            assert torch.equal(loaded["optimizer"]["state"][index][name], value)
    assert torch.equal(loaded["rng"]["torch_cpu"], payload["rng"]["torch_cpu"])


def test_plain_metadata_rejects_nonfinite_values():
    with pytest.raises(ValueError):
        training.plain_metadata({"bad": float("nan")})


class ToyPSE(torch.nn.Module):
    """Linear and native LayerNorm modules: the classes the production route replaces."""

    signature = "toy-pse/1"

    class schema:  # noqa: N801 - mirrors UnifiedPhysicsPSE.schema.manifest()
        @staticmethod
        def manifest():
            return {"toy": 1}

    def __init__(self, **_):
        super().__init__()
        self.encode = torch.nn.Linear(3, 5)
        self.norm = torch.nn.LayerNorm(5)
        self.decode = torch.nn.Linear(5, 2)

    def forward(self, inputs):
        return self.decode(self.norm(self.encode(inputs)))


INPUTS = torch.linspace(-1., 1., 12).reshape(4, 3)


def native(weights):
    model = ToyPSE()
    model.load_state_dict(weights)
    with torch.no_grad():
        return model(INPUTS)


def weights(seed):
    torch.manual_seed(seed)
    return ToyPSE().state_dict()


def test_deepcopy_inside_the_route_reads_the_original_parameters():
    """Documents the defect: the copy's forward is the original's closure."""
    trained, incumbent = weights(1), weights(2)
    model = ToyPSE()
    model.load_state_dict(trained)
    with probe._route(model, probe.FP64_FULL_ROUTE, probe.DEFAULT_BLOCK_ROWS):
        copy = deepcopy(model)
        copy.load_state_dict(incumbent)
        output = copy(INPUTS).detach()
    assert torch.allclose(output, native(trained), atol=1e-6)
    assert not torch.allclose(output, native(incumbent), atol=1e-3)


def test_r2_reference_uses_its_own_weights_and_leaves_the_trained_model(tmp_path, monkeypatch):
    trained, incumbent = weights(1), weights(2)
    incumbent_path = tmp_path / "incumbent.pt"
    torch.save(dict(signature=ToyPSE.signature, schema=ToyPSE.schema.manifest(), model=incumbent), incumbent_path)
    model = ToyPSE()
    model.load_state_dict(trained)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    seen = []

    def evaluate(batches, candidate, batch_size):
        assert candidate is not model and batches == "dev" and batch_size == 2
        # The fresh instance runs under its own replaced forwards.
        assert all("forward" in vars(module) for module in (candidate.encode, candidate.norm, candidate.decode))
        output = candidate(INPUTS)
        seen.append(output.detach())
        return {"output": output.detach()}

    monkeypatch.setattr(training, "UnifiedPhysicsPSE", ToyPSE)
    monkeypatch.setattr(training, "evaluate_full_development", evaluate)
    with hp_gradient_route.production_gradient_route(model):
        torch.manual_seed(77)
        rng = torch.get_rng_state()
        result = training.evaluate_r2_reference({}, model, incumbent_path, "dev", 2, torch.device("cpu"))
        assert torch.equal(torch.get_rng_state(), rng)  # construction draws were restored
        trained_output = model(INPUTS).detach()
    assert torch.allclose(result["output"], native(incumbent), atol=1e-6)
    assert not torch.allclose(result["output"], native(trained), atol=1e-3)
    assert torch.allclose(trained_output, native(trained), atol=1e-6)
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])
    assert all("forward" not in vars(module) for module in (model.encode, model.norm, model.decode))


def test_r2_reference_rejects_a_different_incumbent_architecture(tmp_path, monkeypatch):
    path = tmp_path / "incumbent.pt"
    torch.save(dict(signature="other/1", schema=ToyPSE.schema.manifest(), model=weights(2)), path)
    monkeypatch.setattr(training, "UnifiedPhysicsPSE", ToyPSE)
    with pytest.raises(ValueError, match="incumbent does not match"):
        training.evaluate_r2_reference({}, ToyPSE(), path, "dev", 2, torch.device("cpu"))


def r2_monitor_result():
    rows = []
    for index in range(5):
        row = dict(operator_id=f"op{index}", recipe_index=index)
        for key in METRIC_KEYS:
            row[key] = index % 2 == 0 if key == "resolved_gain" else 0.1 + index
        rows.append(row)
    # Same envelope as hp_r2_monitor.evaluate_monitor.
    return dict(policy=SCORE_POLICY, task_count=len(rows), batch_size=2,
                goal_status="NO_QUALIFIED_MONITOR_GOALS", rows=rows, **_summaries(rows))


def test_terminal_control_reads_the_r2_monitor_schema():
    metrics = r2_monitor_result()
    assert "resolved_useful_count" not in metrics
    assert training.terminal_control(metrics, r2=True, full_dev=True) == {
        "frozen_tasks": 5, "guarded_useful_count": 3, "guarded_useful_fraction": 0.6}


def test_terminal_control_never_substitutes_a_missing_metric():
    metrics = r2_monitor_result()
    del metrics["guarded_useful_count"]
    with pytest.raises(KeyError):
        training.terminal_control(metrics, r2=True, full_dev=True)


def test_terminal_control_keeps_the_full_development_branch():
    assert training.terminal_control({"task_count": 32, "resolved_useful_count": 7}, r2=False, full_dev=True) == {
        "frozen_tasks": 32, "resolved_useful_count": 7}
    with pytest.raises(KeyError):
        training.terminal_control(r2_monitor_result(), r2=False, full_dev=True)
