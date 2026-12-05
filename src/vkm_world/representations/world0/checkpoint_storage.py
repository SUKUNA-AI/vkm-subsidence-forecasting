"""Same grouped-history state schema with lossless uncompressed NPZ storage.

Only serialization differs from ConstitutiveHistory.checkpoint. This writer does
not mutate model/state, change physical identity, or manufacture compatibility.
Use the normal model.reopen for validation and restoration.
"""
from pathlib import Path
import hashlib
import json
import logging
import os
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np


def write_bound_checkpoint(path, arrays, binding, *, compressed, on_phase=None):
    """Stage both files before installing the existing grouped checkpoint format.

    Each replacement is atomic. If the second replacement raises, restore the
    prior payload (or remove the new payload for a previously absent checkpoint).
    An abruptly killed writer between replacements can leave a binding mismatch.
    """
    path = Path(path)
    binding_path = Path(str(path) + '.binding.json')
    backup = None
    keep_backup = False
    try:
        with TemporaryDirectory(dir=path.parent, prefix='.' + path.name + '.') as folder:
            staged = Path(folder)
            pending_payload = staged / 'payload.npz'
            pending_binding = staged / 'binding.json'
            serialize = np.savez_compressed if compressed else np.savez
            with pending_payload.open('wb') as stream:
                serialize(stream, **arrays)
                if on_phase is not None:
                    on_phase('payload_staged')
                stream.flush()
                os.fsync(stream.fileno())
                if on_phase is not None:
                    on_phase('payload_flushed')
            with pending_payload.open('rb') as stream:
                payload_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
            with pending_binding.open('w', encoding='utf-8') as stream:
                json.dump({**binding, 'sha256': payload_sha}, stream, ensure_ascii=False, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
                if on_phase is not None:
                    on_phase('binding_flushed')

            if path.exists():
                with NamedTemporaryFile(dir=path.parent, prefix='.' + path.name + '.',
                                        suffix='.previous', delete=False) as previous:
                    backup = Path(previous.name)
                    with path.open('rb') as original:
                        shutil.copyfileobj(original, previous)
                    previous.flush()
                    os.fsync(previous.fileno())
            os.replace(pending_payload, path)
            try:
                os.replace(pending_binding, binding_path)
            except BaseException as error:
                try:
                    if backup is None:
                        path.unlink()
                    else:
                        os.replace(backup, path)
                except OSError as restore_error:
                    keep_backup = backup is not None
                    if keep_backup:
                        error.add_note(f'Checkpoint rollback failed: {restore_error}. Prior payload: {backup}')
                    else:
                        error.add_note(f'Unbound checkpoint payload could not be removed: {restore_error}')
                raise
    finally:
        if backup is not None and not keep_backup:
            try:
                backup.unlink(missing_ok=True)
            except OSError:
                logging.getLogger(__name__).warning('Could not remove prior checkpoint payload %s', backup)


def write_raw_checkpoint(model, path, state, *, accepted=True, on_phase=None):
    if type(accepted) is not bool:
        raise ValueError('accepted must be bool')
    model._check_state(state)
    path = Path(path)
    arrays = dict(time_s=state.time_s, displacement_m=state.displacement_m, support=state.support, event_cursor=state.event_cursor, identity=model.identity, domain_cells=model.domain)
    metadata = dict(schema='vkm.grouped-history-state/1', identity=model.identity, materials=[], cohorts=[])
    for i, (group, s) in enumerate(zip(model.groups, state.materials, strict=True)):
        arrays[f'm{i}_strain'] = s.strain
        arrays[f'm{i}_stress'] = s.stress
        for k, v in s.memory.items():
            arrays[f'm{i}_memory_{k}'] = v
        metadata['materials'].append(dict(id=group.identifier, signature=s.signature, keys=list(s.memory)))
    for i, c in enumerate(state.cohorts):
        metadata['cohorts'].append(dict(identifier=c.identifier, birth_s=c.birth_s))
        for k in ('cells', 'reference_strain', 'stiffness_pa', 'mass_kg', 'capacity_reference_fraction'):
            arrays[f'c{i}_{k}'] = getattr(c, k)
    if state.water is not None:
        arrays.update(pressure_increment_pa=state.water.pressure_pa, dilation_increment_m3=state.water.dilation_m3)
        metadata['water_topology_id'] = state.water.topology_id
    arrays['metadata_json'] = json.dumps(metadata, sort_keys=True)
    sidecar = dict(schema='vkm.grouped-history-binding/1', identity=model.identity, accepted=accepted, sha256=None, dependencies=model.identity_payload)
    if on_phase is None:
        write_bound_checkpoint(path, arrays, sidecar, compressed=False)
    else:
        write_bound_checkpoint(path, arrays, sidecar, compressed=False, on_phase=on_phase)
