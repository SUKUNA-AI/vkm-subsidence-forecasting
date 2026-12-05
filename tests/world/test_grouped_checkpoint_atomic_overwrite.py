import json
import os

import numpy as np
import pytest

from test_r3_history import make
from vkm_world.representations.world0 import checkpoint_storage


@pytest.mark.parametrize('compressed', [True, False])
@pytest.mark.parametrize('fault', ['payload', 'binding'])
@pytest.mark.parametrize('has_previous', [True, False])
def test_grouped_checkpoint_fault_preserves_previous(tmp_path, monkeypatch, compressed, fault, has_previous):
    model = make(events=True)
    state, _ = model.initial()
    trial, _ = model.advance(state, 1.)
    path = tmp_path / 'accepted.npz'
    sidecar = path.with_suffix('.npz.binding.json')

    def save(value):
        if compressed:
            model.checkpoint(path, value)
        else:
            checkpoint_storage.write_raw_checkpoint(model, path, value)

    if has_previous:
        save(state)
        old_payload = path.read_bytes()
        old_binding = sidecar.read_bytes()

    def interrupt_serialization(stream, **payload):
        stream.write(b'interrupted after writing payload bytes')
        raise OSError('injected checkpoint interruption')

    original_replace = os.replace

    def interrupt_binding(source, destination):
        if destination == sidecar:
            raise OSError('injected checkpoint interruption')
        return original_replace(source, destination)

    with monkeypatch.context() as inject:
        if fault == 'payload':
            serializer = 'savez_compressed' if compressed else 'savez'
            inject.setattr(np, serializer, interrupt_serialization)
        else:
            inject.setattr(os, 'replace', interrupt_binding)
        with pytest.raises(OSError, match='injected checkpoint interruption'):
            save(trial)

    if has_previous:
        assert path.read_bytes() == old_payload
        assert sidecar.read_bytes() == old_binding
        assert sorted(tmp_path.iterdir()) == sorted((path, sidecar))
        assert model.reopen(path).time_s == state.time_s
    else:
        assert not list(tmp_path.iterdir())

    save(trial)
    assert model.reopen(path).time_s == trial.time_s
    assert json.loads(sidecar.read_text(encoding='utf-8'))['accepted']


def test_reader_parses_the_same_bytes_it_hashes(tmp_path, monkeypatch):
    model = make(events=True)
    state, _ = model.initial()
    trial, _ = model.advance(state, 1.)
    accepted = tmp_path / 'accepted.npz'
    rejected = tmp_path / 'rejected.npz'
    model.checkpoint(accepted, state)
    model.checkpoint(rejected, trial, accepted=False)
    original_load = np.load

    def change_path_before_load(source, **options):
        if isinstance(source, (str, os.PathLike)):
            return original_load(rejected, **options)
        return original_load(source, **options)

    monkeypatch.setattr(np, 'load', change_path_before_load)
    np.testing.assert_array_equal(model.reopen(accepted).displacement_m, state.displacement_m)


def test_commit_survives_backup_cleanup_failure(tmp_path, monkeypatch, caplog):
    model = make(events=True)
    state, _ = model.initial()
    trial, _ = model.advance(state, 1.)
    path = tmp_path / 'accepted.npz'
    model.checkpoint(path, state)
    original_unlink = type(path).unlink

    def fail_backup_cleanup(file, *args, **kwargs):
        if file.suffix == '.previous':
            raise PermissionError('injected cleanup failure')
        return original_unlink(file, *args, **kwargs)

    monkeypatch.setattr(type(path), 'unlink', fail_backup_cleanup)
    model.checkpoint(path, trial)
    assert 'Could not remove prior checkpoint payload' in caplog.text
    np.testing.assert_array_equal(model.reopen(path).displacement_m, trial.displacement_m)
