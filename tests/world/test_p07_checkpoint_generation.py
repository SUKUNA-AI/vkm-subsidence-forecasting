import json

import numpy as np
import pytest

from test_checkpoint_storage import born_state
from vkm_world.representations.world0.checkpoint_generation import resolve_generation, write_history_generation


def test_generation_uses_the_legacy_reader_and_keeps_stale_reader(tmp_path):
    model, state = born_state()
    assert resolve_generation(tmp_path) is None
    old = write_history_generation(model,tmp_path,state,expected_parent=None)
    next_state,_ = model.advance(state,4.)
    new = write_history_generation(model,tmp_path,next_state,expected_parent=old.generation)
    assert new.parent == old.generation and resolve_generation(tmp_path) == new
    assert model.reopen(old.payload).time_s == state.time_s
    cold = model.reopen(new.payload)
    for physical, expected in zip(cold.materials,next_state.materials,strict=True):
        for key in physical.memory:
            np.testing.assert_array_equal(physical.memory[key],expected.memory[key])
    with pytest.raises(ValueError,match="stale"):
        write_history_generation(model,tmp_path,state,expected_parent=old.generation)
    assert resolve_generation(tmp_path) == new


def test_corrupt_link_refuses_to_guess_an_older_generation(tmp_path):
    model, state = born_state()
    old = write_history_generation(model,tmp_path,state,expected_parent=None)
    newer,_ = model.advance(state,4.)
    new = write_history_generation(model,tmp_path,newer,expected_parent=old.generation)
    with new.payload.open("ab") as file:
        file.write(b"altered generation")
    assert old.payload.is_file()
    with pytest.raises(ValueError,match="file hash mismatch"):
        resolve_generation(tmp_path)
    current = json.loads((tmp_path/"CURRENT.json").read_bytes())
    assert current["generation"] == new.generation
