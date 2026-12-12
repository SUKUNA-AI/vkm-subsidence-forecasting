"""Only owner-pinned R3 states may enter the physical route."""
import hashlib
from types import SimpleNamespace
import pytest
import torch

from scripts.amhf_p12.hp_r3_forecast import _restore


def test_forecast_checkpoint_readback_and_reject_wrong_geometry(tmp_path):
    model = torch.nn.Linear(2, 1)
    model.signature = dict(addition="R3")
    model.schema = SimpleNamespace(manifest=lambda: dict(constraints=4))
    checkpoint = tmp_path/"frozen.pt"
    data = dict(signature=model.signature, schema=model.schema.manifest(), model=model.state_dict(),
                run_config=dict(identity={"route":"R3"}), cursor=dict(completed_steps=64))
    torch.save(data, checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="pin mismatch"):
        _restore(model, checkpoint, "0"*64, {"route":"R3"})
    with pytest.raises(ValueError, match="Incompatible"):
        _restore(model, checkpoint, digest, {"route":"HP"})
    assert _restore(model, checkpoint, digest, {"route":"R3"}) == 64
    assert not model.training
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("steps", [0, -1])
def test_untrained_is_not_a_forecast(tmp_path, steps):
    model = torch.nn.Linear(2, 1)
    model.signature = dict(addition="R3")
    model.schema = SimpleNamespace(manifest=lambda: {})
    path = tmp_path/"frozen.pt"
    torch.save(dict(signature=model.signature, schema={}, model=model.state_dict(),
                    run_config=dict(identity={}), cursor=dict(completed_steps=steps)), path)
    with pytest.raises(ValueError, match="untrained"):
        _restore(model, path, hashlib.sha256(path.read_bytes()).hexdigest(), {})
