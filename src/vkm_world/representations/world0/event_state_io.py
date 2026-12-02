"""Exact restart identity and integrity for the finite-event mechanical state."""
import hashlib,json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np


def _atomic_save(path, **payload):
    path = Path(path)
    if not path.name.endswith(".npz"):
        path = path.with_name(path.name + ".npz")
    with NamedTemporaryFile(dir=path.parent, prefix="."+path.name+".", suffix=".tmp",
                            delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **payload)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def array_digest(value):
    a=np.ascontiguousarray(value);h=hashlib.sha256()
    h.update(json.dumps([a.dtype.str,a.shape]).encode());h.update(a.tobytes());return h.hexdigest()
def sparse_digest(a):
    a=a.tocsr();return dict(shape=a.shape,data=array_digest(a.data),indices=array_digest(a.indices),indptr=array_digest(a.indptr))
def signature(payload):return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def _native_payload(fields, layout):
    if not isinstance(fields, Mapping) or not layout or set(fields) != set(layout):
        raise ValueError('native fields differ from the declared layout')
    result = {}
    for name, shape in layout.items():
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', name):
            raise ValueError('invalid native field name')
        value = np.asarray(fields[name])
        if value.dtype != np.float64 or value.shape != tuple(shape) or not np.isfinite(value).all():
            raise ValueError(f'invalid native field: {name}')
        result[name] = value
    return result


def _native_metadata(fields, clock_s, identity, scope):
    if type(clock_s) is not int or clock_s < 0 or clock_s > np.iinfo(np.int64).max:
        raise ValueError('native calendar clock must be an exact nonnegative int64 second')
    if not all(isinstance(value, str) and value for value in (identity, scope)):
        raise ValueError('native state requires a dependency identity and scope')
    return {'schema': 'vkm.native-physical-state/1', 'clock_s': clock_s, 'identity': identity,
            'scope': scope, 'field_sha256': {name: array_digest(value) for name, value in fields.items()}}


def save_native_fields(path, fields, *, layout, clock_s, identity, scope):
    """Durably write all declared native FP64 fields as one checkpoint payload."""
    payload = {name: value.copy() for name, value in _native_payload(fields, layout).items()}
    metadata = _native_metadata(payload, clock_s, identity, scope)
    _atomic_save(path, metadata_json=json.dumps(metadata, sort_keys=True),
                 **{f'field_{name}': value for name, value in payload.items()})


def load_native_fields(path, *, layout, clock_s, identity, scope):
    """Verify exact fields, dependency identity, phase and physical clock before reopening."""
    with np.load(path, allow_pickle=False) as data:
        names = {'metadata_json', *(f'field_{name}' for name in layout)}
        if len(data.files) != len(names) or set(data.files) != names:
            raise ValueError('native checkpoint schema mismatch')
        payload = _native_payload({name: data[f'field_{name}'] for name in layout}, layout)
        expected = _native_metadata(payload, clock_s, identity, scope)
        if data['metadata_json'].item() != json.dumps(expected, sort_keys=True):
            raise ValueError('native state clock, scope, dependencies or field hashes changed')
    return payload


def state_digest(x,v,flux,step,identity):
    return signature(dict(x=array_digest(x),v=array_digest(v),flux=array_digest(flux),step=int(step),identity=identity))
def save(path,x,v,flux,step,identity):
    x=np.asarray(x);v=np.asarray(v);flux=np.asarray(flux)
    if x.ndim!=1 or v.shape!=x.shape or flux.shape!=(4,) or not all(np.isfinite(a).all() for a in (x,v,flux)) or type(step) is not int or step<0:
        raise ValueError('invalid checkpoint state')
    _atomic_save(path,x=x,v=v,flux=flux,step=step,signature=identity,payload_sha256=state_digest(x,v,flux,step,identity))
def load(path,identity,shape,end_step):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!={'x','v','flux','step','signature','payload_sha256'}:raise ValueError('checkpoint schema')
        x=z['x'];v=z['v'];flux=z['flux'];rawstep=z['step']
        if rawstep.shape!=() or rawstep.dtype.kind not in 'iu':raise ValueError('checkpoint step')
        step=int(rawstep)
        if str(z['signature'])!=identity:raise ValueError('restart actual operators/source/dt/law identity differs')
        if x.shape!=shape or v.shape!=shape or flux.shape!=(4,) or not 0<=step<end_step:raise ValueError('restart dimensions/time')
        if not all(a.dtype.kind=='f' and np.isfinite(a).all() for a in (x,v,flux)):raise ValueError('nonfinite/nonfloat restart')
        if str(z['payload_sha256'])!=state_digest(x,v,flux,step,identity):raise ValueError('checkpoint payload changed')
    return x.copy(),v.copy(),flux.copy(),step

def save_stage(path,x,v,flux,step,identity,warm):
    if x.ndim!=1 or v.shape!=x.shape or flux.shape!=(4,) or warm.shape!=(2*len(x),) or not all(np.isfinite(a).all() for a in (x,v,flux,warm)) or type(step) is not int or step<0:raise ValueError('stage checkpoint state')
    digest=signature(dict(state=state_digest(x,v,flux,step,identity),warm=array_digest(warm)))
    _atomic_save(path,x=x,v=v,flux=flux,step=step,signature=identity,warm=warm,payload_sha256=digest)

def load_stage(path,identity,shape,end_step):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!={'x','v','flux','step','signature','warm','payload_sha256'}:raise ValueError('stage checkpoint schema')
        x=z['x'];v=z['v'];flux=z['flux'];warm=z['warm'];rawstep=z['step']
        if rawstep.shape!=() or rawstep.dtype.kind not in 'iu':raise ValueError('stage checkpoint step')
        step=int(rawstep)
        if str(z['signature'])!=identity or x.shape!=shape or v.shape!=shape or flux.shape!=(4,) or warm.shape!=(2*shape[0],) or not 0<=step<end_step:raise ValueError('stage checkpoint identity/dimensions')
        if not all(a.dtype.kind=='f' and np.isfinite(a).all() for a in (x,v,flux,warm)):raise ValueError('stage checkpoint nonfinite')
        expected=signature(dict(state=state_digest(x,v,flux,step,identity),warm=array_digest(warm)))
        if str(z['payload_sha256'])!=expected:raise ValueError('stage checkpoint payload changed')
    return x.copy(),v.copy(),flux.copy(),step,warm.copy()
