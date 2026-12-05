"""Read-only provider replay and physical contribution provenance for B23/B24."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import shapely as sh
from scipy.sparse import block_diag, coo_matrix, diags, load_npz, save_npz


def pin(path):
    path = Path(path).resolve()
    with path.open('rb') as handle:
        return {'path': str(path), 'sha256': hashlib.file_digest(handle, 'sha256').hexdigest()}


def checked(ref):
    path = Path(ref['path'])
    if pin(path)['sha256'] != ref['sha256']:
        raise ValueError(f'Hash changed: {path.name}')
    return path


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return pin(path)


def actual_lines(function, marker):
    import inspect

    lines, start = inspect.getsourcelines(function)
    found = [i for i, line in enumerate(lines, start) if marker in line]
    if len(found) != 1:
        raise ValueError(f'Expected unique provider trace point: {marker}')
    return found[0]


def observe(function, observer, *args):
    """Observe locals only in the qualified provider, without changing its code or outputs."""
    if sys.gettrace() is not None:
        raise RuntimeError('Replay requires a process with no other trace observer')

    def local(frame, event, arg):
        if event == 'line':
            observer(frame.f_lineno, frame.f_locals)
        return local

    def start(frame, event, arg):
        if event == 'call' and frame.f_code is function.__code__:
            return local
        return None

    sys.settrace(start)
    try:
        return function(*args)
    finally:
        sys.settrace(None)


def sparse_metrics(left, right, probes):
    a, b = left.tocsr(), right.tocsr()
    error = a - b
    structure = np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)
    scale = np.linalg.norm(b.data)
    row_norm = float(np.asarray(abs(error).sum(axis=1)).max(initial=0.))
    actions = [float(np.linalg.norm(error @ u) / max(np.linalg.norm(b @ u), 1.)) for u in probes]
    works = [abs(float(u @ (error @ u))) / max(abs(float(u @ (b @ u))), 1.) for u in probes]
    return dict(shape=list(a.shape), nnz=int(a.nnz), error_nnz=int(error.nnz), same_csr_structure=bool(structure),
                bitwise_csr=bool(structure and np.array_equal(a.data.view(np.uint64), b.data.view(np.uint64))),
                max_abs=float(np.max(abs(error.data), initial=0.)), max_row_l1=row_norm,
                relative_frobenius=float(np.linalg.norm(error.data) / max(scale, 1.)),
                relative_action_max=max(actions), relative_work_max=max(works))


def vector_metrics(left, right, probes):
    error = left - right
    return {'size': len(left), 'bitwise': bool(np.array_equal(left.view(np.uint64), right.view(np.uint64))),
            'max_abs': float(np.max(abs(error), initial=0.)),
            'relative_l2': float(np.linalg.norm(error) / max(np.linalg.norm(right), 1.)),
            'relative_work_max': max(abs(float(error @ u)) / max(abs(float(right @ u)), 1.) for u in probes)}


def row_report(metrics, tolerance):
    for key, row in metrics.items():
        relative = [value for part, value in row.items() if part.startswith('relative_')]
        if max(relative) > tolerance:
            raise ValueError(f'Provider contribution reassembly failed: {key}: {row}')
    return metrics


def bind(args):
    sys.path[:0] = [str(args.public / 'scripts/amhf_p03'), str(args.public / 'src')]
    from native_forward import BoundInterval

    origin_index = read(args.p03 / 'a1/ORIGIN_INDEX.json')
    entry = next(row for row in origin_index['rows'] if row['year'] == 2004)
    solver = BoundInterval(args.archive, entry, args.deadline)
    return solver, entry


def b22_cells(args, solver, raw_probe):
    folder = args.out / 'b22'
    folder.mkdir()
    sys.path.insert(0, str(args.archive / 'b22_b25_mixed_ready'))
    cut = importlib.import_module('assemble_late_mixed_cut')
    provider = importlib.import_module('mixed_native')
    basis = cut.frozen_carrier()
    witness = cut.read(cut.FIXTURE)
    material_ref = witness['inputs']['named_A']
    material = cut.read(checked(material_ref))
    cards = [dict(young_pa=card['E_pa'], poisson=card['nu'], density_kg_m3=card['rho_kg_m3'])
             for card in material['body_cards']]
    geom_path = cut.b20_exterior.QA / 'work/assemble_03/geometry/H45X/GEOMETRY.npz'
    with np.load(geom_path, allow_pickle=False) as g:
        window = sh.coverage_union_all(sh.polygons(g['xy'][g['plan_tri']])).simplify(1e-10)
    # The archived integration failure recorder, if used, must target the new run.
    legacy_out = cut.b20_exterior.OUT
    capture_line = actual_lines(cut.one, 'np.add.at(forces,keep,F*scale)')
    entries = []

    def capture(line, local):
        if line != capture_line:
            return
        raw = local['keep'].copy()
        entry = dict(prism=int(local['cell']), material_card_index=int(local['layer']),
                     selected_creep_storage=bool(local['creep']), raw_dofs=raw, mass_kg=float(local['mass']),
                     volume_m3=float(local['volume']), force=local['F'] * local['scale'])
        for name in cut.KINDS:
            entry[name] = local['values'][name][-1].reshape((len(raw), len(raw))).copy()
        entries.append(entry)

    cut.b20_exterior.OUT = folder
    try:
        observed = observe(cut.one, capture, 'B22', witness['events']['B22'], basis, window, cards, folder, args.deadline)
    finally:
        cut.b20_exterior.OUT = legacy_out
    recipe = read(Path(solver.entry['interval_program']['path']))['operator']['accepted_rock_recipe']
    accepted = read(checked(recipe['signed_delta']))
    captured = [row['prism'] for row in entries]
    accepted_prisms = [row['prism'] for row in accepted['cells']]
    if sorted(captured) != sorted(accepted_prisms):
        raise ValueError(f'Observed B22 prisms {captured} differ from pinned prism list {accepted_prisms}')
    assert observed['mass_kg'] == accepted['mass_kg']
    offset = np.r_[0, np.cumsum([len(row['raw_dofs']) for row in entries])]
    offsets2 = np.r_[0, np.cumsum([len(row['raw_dofs']) ** 2 for row in entries])]
    raw_ids = np.concatenate([row['raw_dofs'] for row in entries])
    payload = folder / 'SIGNED_PRISM_BLOCKS.npz'
    np.savez_compressed(payload, prism_0=[row['prism'] for row in entries], material_card_index_0=[row['material_card_index'] for row in entries],
                        creep=[row['selected_creep_storage'] for row in entries], mass_kg=[row['mass_kg'] for row in entries],
                        volume_m3=[row['volume_m3'] for row in entries], raw_dofs=raw_ids, dof_offsets=offset,
                        square_offsets=offsets2, K=np.concatenate([row['K'].ravel() for row in entries]),
                        S=np.concatenate([row['S'].ravel() for row in entries]), M=np.concatenate([row['M'].ravel() for row in entries]),
                        F=np.concatenate([row['force'] for row in entries]))
    n = len(solver.model['D'])
    rows = np.concatenate([np.repeat(row['raw_dofs'], len(row['raw_dofs'])) for row in entries])
    cols = np.concatenate([np.tile(row['raw_dofs'], len(row['raw_dofs'])) for row in entries])
    actions = {name: coo_matrix((np.concatenate([row[name].ravel() for row in entries]), (rows, cols)), shape=(n,n)).tocsc()
               for name in cut.KINDS}
    for matrix in actions.values():
        matrix.eliminate_zeros()
    f = np.zeros(n)
    np.add.at(f, raw_ids, np.concatenate([row['force'] for row in entries]))
    actions['F'] = f
    expected = {key: load_npz(checked(accepted['forms'][f'Delta{key}'])) for key in cut.KINDS}
    with np.load(checked(accepted['forms']['DeltaF']), allow_pickle=False) as original:
        expected['F'] = original['DeltaF']
    cut_metrics = row_report({**{key:sparse_metrics(actions[key], expected[key], raw_probe) for key in cut.KINDS},
                              'F':vector_metrics(actions['F'], expected['F'], raw_probe)}, args.tolerance)
    # Independently replay the upstream B20 operator and apply the emitted positive removals with sign -1.
    previous = provider.engine.load_post_context(solver.store, recipe['retained_rock_recipe'])
    raw = {name: previous['raw_forms'][name] - actions[name] for name in ('K', 'S', 'F')}
    exact = solver.model['raw_forms']
    P = solver.model['P']
    free_probe = [u[solver.model['free']] for u in raw_probe]
    reduced = provider.engine.cut.mapped_operators(raw, P)
    frozen = solver.model['forms']
    reassembly = row_report({**{f'raw_{key}':sparse_metrics(raw[key], exact[key], raw_probe) for key in ('K','S')},
                            'raw_F':vector_metrics(raw['F'], exact['F'], raw_probe),
                            **{f'free_{key}':sparse_metrics(reduced[key], frozen[key], free_probe) for key in ('K','S')},
                            'free_F':vector_metrics(reduced['F'], frozen['F'], free_probe)}, args.tolerance)
    # Positive removed mass was audited by the provider for each exact prism. No B23 total dynamic M is claimed.
    return dict(provider=pin(cut.__file__), mixed_provider=pin(provider.__file__), contribution_artifact=pin(payload),
                material_cards=material_ref, accepted=recipe['signed_delta'], retained_b20=recipe['retained_rock_recipe'],
                count=len(entries), unique_raw_dofs=len(np.unique(raw_ids)), signed_application=-1,
                removed_mass_kg=observed['mass_kg'], cut_forms=cut_metrics, reassembly=reassembly,
                reference_full_mass_form='not an input to B23 authoritative fixed Maxwell rock K/S/F')


def b24_level(args, solver, core, geometry, level, info, probes):
    folder = args.out / f'b24_l{level}'
    folder.mkdir()
    emitted = []
    force_terms = []
    trace = actual_lines(core.capsule, 'evaluators[int(cell)]=')
    force_trace = actual_lines(core.capsule, 'force[OLD_SIZE+edge[2]]+=')
    old_size = core.OLD_SIZE

    def capture(line, loc):
        if line == trace:
            cell = int(loc['cell'])
            emitted.append((cell, int(loc['x']['mat'][cell]), bool(loc['x']['re'][cell]),
                            {name:tuple(field.copy() for field in loc['matrix'][name][-1]) for name in ('K','S')}))
        elif line == force_trace:
            row = int(old_size + loc['edge'][2])
            value = -9.80665 * loc['card']['rho_kg_m3'] * 4 * loc['m'][loc['ia'], loc['ib']]
            force_terms.append((int(loc['cell']), row, value))

    D = solver.model['D']
    variant = observe(core.capsule, capture, geometry, D, level)
    assert [row[0] for row in emitted] == variant['ids'].tolist()
    tail = variant['tail_D']
    n = old_size + len(tail)
    assert n == info['raw_size']
    diag = np.r_[np.ones(old_size), tail]
    scale = diags(diag)
    arrays = {'tet_0': np.array([row[0] for row in emitted]), 'material_card_index_0': np.array([row[1] for row in emitted]),
              'creep': np.array([row[2] for row in emitted]), 'tail_D':tail, 'edges':np.array(variant['edges'])}
    additions = {}
    for key in ('K','S'):
        r, c, data = [np.concatenate([row[3][key][j] for row in emitted]) for j in range(3)]
        offsets = np.r_[0, np.cumsum([len(row[3][key][2]) for row in emitted])]
        base = coo_matrix((data,(r,c)), shape=(n,n)).tocsc()
        additions[key] = (scale @ (.5 * (base + base.T)) @ scale).tocsc()
        arrays.update({f'{key}_rows': r, f'{key}_cols': c, f'{key}_unscaled':data, f'{key}_offsets':offsets})
    f = np.zeros(n)
    c, r, value = zip(*force_terms, strict=True)
    np.add.at(f, list(r), list(value))
    f[old_size:] *= tail
    additions['F'] = f
    arrays.update(F_tet_0=np.array(c),F_rows=np.array(r),F_unscaled=np.array(value))
    payload = folder / 'P2_TET_CORRECTION_BLOCKS.npz'
    np.savez_compressed(payload, **arrays)
    matrices = {key:load_npz(checked(info['additions'][key])) for key in ('K','S')}
    with np.load(checked(info['layout']), allow_pickle=False) as layout:
        for key in ('tail_D','edges'):
            np.testing.assert_array_equal(layout[key],arrays[key])
        np.testing.assert_array_equal(layout['corrected_tet_0based'],arrays['tet_0'])
        expected_f = layout['F']
        free = layout['new_free']
    # Add a probe on the correction DOFs as well as native old-basis probes.
    local = np.zeros(n)
    local[old_size:] = np.sin(np.arange(n-old_size) + 1)
    full_probes = [np.r_[u, np.zeros(n-old_size)] for u in probes] + [local]
    corrections = row_report({**{k:sparse_metrics(additions[k], matrices[k], full_probes) for k in ('K','S')},
                              'F':vector_metrics(additions['F'],expected_f,full_probes)},args.tolerance)
    p = block_diag((solver.model['P'],diags(np.ones(n-old_size))),format='csc')
    newraw = {k:block_diag((solver.model['raw_forms'][k],coo_matrix((n-old_size,n-old_size))),format='csc')+additions[k]
              for k in ('K','S')}
    newraw['F'] = np.r_[solver.model['raw_forms']['F'], np.zeros(n-old_size)] + additions['F']
    new_D=np.r_[D,tail]
    exact = core.base.cut.last_hash(newraw, new_D)
    if core.signature(info['raw_operator']) != core.signature(exact):
        raise ValueError('B24 assembled raw matrix certificate does not match the previously adopted operator')
    np.testing.assert_array_equal(np.r_[solver.model['free'],np.arange(old_size,n)],free)
    delta_f_reduced=np.asarray(p.T@additions['F']).ravel()
    held_force={item['tag']: float(np.linalg.norm(item['force'])) for item in solver.cohorts}
    return dict(level=level, provider=pin(core.__file__), layout=info['layout'], sources=geometry['sources'],
                contribution_artifact=pin(payload), conditional_hindsight=True, train_eligible=False,
                raw_size=n, free_size=len(free), tets=len(emitted), corrected_edges=len(tail)//3,
                static_reassembly=corrections, accepted_raw_hash_match=True, raw_KSF=exact,
                corrected_force_norm_reduced=float(np.linalg.norm(delta_f_reduced)), b23_cohort_force_norms=held_force,
                b24_installed_contact_rebind='separate B24 physical transaction, no raw contact tie inferred')


def probes(solver):
    D = solver.model['D']
    n = len(D)
    draws = [np.random.default_rng(20261204).standard_normal(n), np.ones(n), solver.initial_fields['U']/D]
    draws.extend(np.asarray(solver.model['raw_goals'])[:,i] for i in range(solver.model['raw_goals'].shape[1]))
    return draws


def run(args):
    args.out.mkdir(exist_ok=False)
    args.deadline = time.monotonic() + args.wall
    program = write(args.out/'PROGRAM.json',dict(scope='physical contribution observation; exact assembly only, no physical step',
                                                seed=20261204, relative_rounding_tolerance=args.tolerance,
                                                seconds=args.wall, archive=str(args.archive), p03=str(args.p03)))
    solver, _ = bind(args)
    raw_probes = probes(solver)
    b22 = b22_cells(args, solver, raw_probes)
    b22_ref = write(args.out/'B23_SIGNED_REASSEMBLY.json', b22)
    print('B23', b22_ref, flush=True)
    previous = read(args.p03/'a1/p0_b24_02/P0_B24_PROGRAM.json')
    sys.path.insert(0, str(args.archive / 'b24_retained_tet_143798'))
    sys.path.insert(0, str(args.archive / 'b20_research_ready'))
    sys.path.insert(0, str(args.archive / 'b21_b24_birth_ready'))
    core = importlib.import_module('coupled_retained_p2')
    geometry = core.scoped_geometry()
    b24 = []
    for level in (1,2):
        if time.monotonic() >= args.deadline:
            raise TimeoutError('P04 contribution replay budget exceeded')
        data = b24_level(args,solver,core,geometry,level,previous['operators'][str(level)],raw_probes)
        ref = write(args.out/f'B24_L{level}_REASSEMBLY.json',data)
        print(f'B24 L{level}',ref,flush=True)
        b24.append(ref)
    print(write(args.out/'REPLAY_RECEIPT.json',dict(status='PASS_SCOPED_SIGNED_AND_RETAINED_CORRECTIONS',program=program,
                                                 b23=b22_ref,b24=b24, full_physical_admission=False, elapsed_s=args.wall-(args.deadline-time.monotonic()))),flush=True)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for flag in ('archive','public','p03','out'):
        cli.add_argument(f'--{flag}',type=Path,required=True)
    cli.add_argument('--wall',type=float,default=1200.)
    cli.add_argument('--tolerance',type=float,default=1e-11)
    run(cli.parse_args())
