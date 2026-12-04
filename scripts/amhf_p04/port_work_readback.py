"""Independent whole-quadrature dual-work check on the qualified B22/B24 ports."""
import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from replay_physical_contributions import checked, pin, read, write


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def relative(a, b):
    return abs(a-b)/max(abs(a),abs(b),1.)


def side_actions(portset, probe, integrated_force):
    d = np.column_stack([m@probe for m in portset])
    pulled_force = sum((m.T@integrated_force[:,k] for k,m in enumerate(portset)))
    return d, pulled_force


def run(args):
    catalog = read(args.ports)
    files = catalog['generated_gradient_and_trace_files']
    maps = {side:[load_npz(checked(files[f'{side}_values_{i}'])) for i in range(3)] for side in ('floor','roof')}
    geometry_index=read(args.static)
    geometry_ref=geometry_index['geometry']
    with np.load(checked(geometry_ref),allow_pickle=False) as g, np.load(args.plan,allow_pickle=False) as plan:
        area=g['area_m2'].copy()
        normal=np.cross(g['floor_reference_tangents'][:,0],g['floor_reference_tangents'][:,1])
        normal/=np.linalg.norm(normal,axis=1)[:,None]
        area_plan=plan['area_m2'].copy()
        mass=plan['planned_mass_kg'].copy()
    count, width=maps['floor'][0].shape
    require(catalog['contact_quadrature_count']==count and area.shape==mass.shape==(count,), 'Contract quadrature changed')
    np.testing.assert_array_equal(area_plan,area)
    require(np.all(np.isfinite(normal)) and np.all(normal[:,2]>0.) and np.all(area>0.) and np.all(mass>0.),
            'Declared contact normals, quadrature or mass are invalid')
    # Fingerprint 3 independent signed virtual tractions. This does not close
    # the open roof or introduce tractions into a physical state.
    rng=np.random.default_rng(20261204)
    results=[]
    for _ in range(3):
        probe=rng.normal(size=width)
        tangential=rng.normal(size=(count,3))
        traction=normal*rng.normal(size=(count,1))+.25*tangential
        dual=area[:,None]*traction
        floor_u, floor_force=side_actions(maps['floor'],probe,dual)
        roof_u, roof_force=side_actions(maps['roof'],probe,dual)
        exact=float(np.sum(dual*(floor_u-roof_u)))
        pulled=float(probe@(floor_force-roof_force))
        f=-9.80665*np.asarray(maps['floor'][2].T@mass).ravel()
        expected=-9.80665*float(mass@floor_u[:,2])
        actual=float(f@probe)
        err=relative(exact,pulled)
        gravity_error=relative(expected,actual)
        require(err<=1e-12 and gravity_error<=1e-12,'Physical dual work check did not preserve the paired trace')
        results.append(dict(paired_exact_J=exact,paired_reduced_J=pulled,relative_work_error=err,gravity_exact_J=expected,
                            gravity_reduced_J=actual,gravity_relative_error=gravity_error))
    result=dict(status='PASS_SCOPED_B22_B24_NATIVE_QUADRATURE',scope='actual physical floor/roof trace basis, B24 hindsight static diagnostic',
                inputs=dict(trace_receipt=pin(args.ports),static_ports=pin(args.static),geometry=geometry_ref,accepted_birth_plan=pin(args.plan)),
                quadrature=count,free_width=width,area_m2=float(area.sum()),mass_kg=float(mass.sum()),
                unit_normal_z_minimum=float(normal[:,2].min()), virtual_probes_seed=20261204, work_tests=results,
                mechanical_model_changed=False, contact_tie=False, forecast_or_train_eligible=False)
    print(write(args.out,result))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('ports','static','plan','out'):
        cli.add_argument(f'--{key}',type=Path,required=True)
    run(cli.parse_args())
