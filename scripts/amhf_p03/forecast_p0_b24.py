"""Resume P0 on its own lineage using the approved B24 P1-to-P2 correction."""

import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from native_forward import BoundInterval, clock, pin, put, read, require


FRONTIER = 2_410_211_700
TETS = {143032, 143798}


def factor_donor(record, level, name):
    refs = record['reused_unchanged_factors'][str(Path(f'L{level}') / name)]
    paths = [Path(pin(item['path'], item['sha256'])['path']) for item in refs.values()]
    require(len({p.parent for p in paths}) == 1, 'Cached B24 factor components diverge')
    return paths[0].parent


def protected_pair(engine, model, cohorts, fields, factor, require_time):
    import global_causal_verify as mechanics

    direct = factor['solve']
    matrix = factor['A']
    residuals = []

    def solve(rhs):
        value = direct(rhs)
        residual = rhs - matrix @ value
        initial = np.linalg.norm(residual)
        for _ in range(2):
            trial = value + direct(residual)
            after = rhs - matrix @ trial
            if np.linalg.norm(after) >= np.linalg.norm(residual):
                break
            value, residual = trial, after
        scale = max(1.0, np.linalg.norm(rhs))
        residuals.append([float(initial / scale), float(np.linalg.norm(residual) / scale)])
        return value

    half = engine.DT // 2
    strengthened = {**factor, 'solve': solve}
    with patch.object(mechanics, 'EQ', mechanics.EQ / 10.):
        require_time()
        mid, _ = engine.substep(model, cohorts, fields, half, strengthened)
        require_time()
        output, _ = engine.substep(model, cohorts, mid, half, strengthened)
    return output, residuals


def qualified_level(previous, fields, cohorts, level, out, program, variant,
                    operator, donor, model):
    import coupled_retained_p2 as core
    import b24_corrected_provider as provider
    import advance_b24_corrected_tail as accepted
    from run_coupled_b24_probe import metrics, narrow

    engine = model.engine
    extended, initial = core.extend(previous, fields, variant)
    reopened = provider.load_b24_corrected_model(model.store, previous, initial, operator)
    require(core.signature(core.base.cut.last_hash(extended['raw_forms'], extended['D']))
            == core.signature(core.base.cut.last_hash(reopened['raw_forms'], reopened['D'])),
            'Fresh assembly differs from archived qualified B24 static operator')
    integrated = accepted.install_cohorts(provider, operator, cohorts, previous, extended, initial)
    force = sum((item['force'] for item in integrated), start=np.zeros_like(initial['D']))

    def update(current_model, state):
        reference = previous['context']
        early, earlier, _ = core.base.b19.retained(
            reference, narrow(state), state['U'][:core.base.source.RAW_OLD]
        )
        late = [engine.birth.observe_installed(item, state) for item in integrated]
        engine.birth.verify_prior_contacts(state, late)
        moving = {**early, **{key: value for change, _ in late for key, value in change.items()}}
        contacts = {**earlier, **{item['tag']: values for item, (_, values) in zip(integrated, late, strict=True)}}
        require(all(np.isfinite(row['minimum_gap_m']) and row['minimum_gap_m'] > 0.
                    and np.isfinite(row['minimum_normal_reaction_lower_bound_N'])
                    and row['minimum_normal_reaction_lower_bound_N'] > 0. for row in contacts.values()),
                'B24 projection released an installed cohort from its qualified support')
        return moving, contacts

    frozen = factor_donor(donor, level, 'FACTORS')
    from run_coupled_b24_ports import take
    factor_files = {'FACTORS': {key: pin(frozen / key) for key in engine.FACTORS}}

    def verify_factor(_dest, matrix, active, indices, goals):
        data = take(frozen / 'MATRIX.mat', 'A', 'ix', 'goals')
        require((matrix[active][:, active] != data['A']).nnz == 0,
                'B24 frozen projection factor changes physical operator')
        np.testing.assert_array_equal(indices + 1, data['ix'])
        np.testing.assert_array_equal(goals[active], data['goals'])

    load_factor = core.base.b05.factor_data

    def open_factor(_dest, matrix, active, indices):
        return load_factor(frozen, matrix, active, indices)

    model.remaining()
    with patch.object(core, 'CLOCK', FRONTIER), patch.object(core.base.b05, 'build_factor', verify_factor),             patch.object(core.base.b05, 'factor_data', open_factor):
        corrected, pre, projection = core.project(previous, fields, variant, out, update, force)

    accepted.fixed_bridge(previous, corrected, fields, pre)
    for name in ('local_maxwell', 'ep', 'chi'):
        np.testing.assert_array_equal(pre[name], fields[name])
    for name, old in fields.items():
        if name in ('U', 'Q', 'D', 'active_global', 'local_displacement', 'epsilon', 'sigma')                 or name.endswith(('_floor_z_m', '_roof_z_m', '_roof_gap_m', '_floor_reaction_N')):
            continue
        np.testing.assert_array_equal(pre[name], old)
    proof = projection['metrics']
    require(proof['relative_quadratic_identity'] <= 1.e-7 and proof['relative_held_equilibrium'] <= 5.e-8
            and proof['physical_dissipation_J'] == proof['physical_actuator_work_J'] == 0.
            and proof['mechanics']['trace_m'] <= 1.e-9
            and proof['guard']['peak'] <= .05
            and set(proof['guard']['refined_target_strain']) == {str(tet) for tet in TETS},
            'B24 pre-projection numerical, energy or physical scope differs from accepted guard')

    pre_ref = engine.detached(out, 'OWN_PROJECTED_PRE.npz', pre, FRONTIER, 'P03 P0 own B24 projection', program)
    pre = engine.birth.b14.reopened(pre_ref)
    factors = {}
    for dt in (engine.DT, engine.DT // 2):
        model.remaining()
        name = f'BE_{dt}'
        frozen = factor_donor(donor, level, name)
        factor_files[name] = {key: pin(frozen / key) for key in engine.FACTORS}
        factors[dt] = engine.reopen_factor(corrected, dt, frozen)

    future, error, evidence = engine.paired(corrected, integrated, pre, engine.DT, factors.__getitem__, model.remaining)
    require(not np.array_equal(future['Q'], pre['Q']), 'B24 positive step did not evolve inherited memory')
    decision, why = engine.adjudicate(evidence, error, model.tally)
    require(decision == 'PASS', f'B24 first paired step rejected: {why}')
    solver_error = np.zeros(2)
    residuals = []
    if level == 2:
        tight, residuals = protected_pair(engine, corrected, integrated, pre, factors[engine.DT // 2], model.remaining)
        solver_error[:] = np.abs(metrics(corrected, future, tight))
    result = {
        'level': level,
        'projection': projection,
        'projection_receipt': pre_ref,
        'transfer_m': np.abs(metrics(corrected, initial, pre)).tolist(),
        'whole_to_successor_goal_m': metrics(corrected, initial, future).tolist(),
        'time_pair_m': error.tolist(),
        'solver_and_memory_m': solver_error.tolist(),
        'protected_solver_residuals': residuals,
        'physical_trial': evidence,
        'factor_bindings': factor_files,
        'first_step_end_s': FRONTIER + engine.DT,
        'no_new_material_exception': True,
    }
    receipt = put(out / 'OWN_LEVEL_RECEIPT.json', result)
    return corrected, integrated, factors, future, result, receipt


def run(archive, previous_hold, out, seconds):
    started = time.monotonic()
    hold = read(previous_hold)
    previous_program = read(hold['program'])
    origin = read(previous_program['dependencies']['origin'])
    protocol = read(previous_program['dependencies']['prefit_freeze'])
    require(hold['status'] == 'HOLD' and '0.05000503111414769' in hold['reason']
            and not protocol['evaluation_view_opened'], 'Unexpected previous physical HOLD or opened evaluation')
    year2009 = read(hold['last_resumable_year'])
    require(year2009['year'] == 2009, 'Forecast recovery requires accepted 2009 origin')
    index = read(read(origin['program'])['origin_index'])
    entry = next(row for row in index['rows'] if row['year'] == 2004)
    site = archive / 'b24_retained_tet_143798'
    sys.path[:0] = [str(archive), str(site)]
    import coupled_retained_p2 as core

    donor_ref = pin(site / 'coupled_actual_ports_01/B24_REBOUND_PORTS_AND_FACTORS.json',
                    '03a2def25d5dc0e815a67f994562e83ba3d3206732f02b877e722096edc001e9')
    static_catalog_ref = pin(site / 'coupled_actual_ports_01/RESUME.json',
                             '9e4d7f3bab79f6f5e1ded68ca2c645669de887bea7edca2ac99729fc7198498f')
    closed_scope = pin(site / 'bridge_contract_01/B24_LOCAL_REMAINDER_CONTRACT.json')
    static_catalog = read(static_catalog_ref)
    donor = read(donor_ref)
    require(static_catalog['status'] == 'MEASURED_B24_OWN_COUPLED_P2'
            and set(read(closed_scope)['explained_retained_tets']) == TETS,
            'Invalid prior acceptance scope for B24 representation')
    operators = {
        str(level): {**static_catalog['levels'][str(level)]['operator'],
                     'level': level,
                     'raw_operator': static_catalog['levels'][str(level)]['projection']['raw_operator'],
                     'rebound_port_readback': donor_ref}
        for level in (1, 2)
    }
    out.mkdir(parents=True, exist_ok=False)
    program = put(out / 'P0_B24_PROGRAM.json', {
        'task_id': 'P03-11B',
        'arm_id': 'P0',
        'scope': 'Retrospective conditional replay with pre-existing B24 representation. '
                 'The need for the historical B24 remedy is known in hindsight.',
        'earlier_p0_hold': previous_hold,
        'same_clock_projection_s': FRONTIER,
        'horizon_s': clock(2010),
        'latest_own_native': hold['last_resumable_year'],
        'prior_static_catalog_metadata_only': static_catalog_ref,
        'existing_bridge_contract': closed_scope,
        'operators': operators,
        'archived_future_state_payload_used': False,
        'new_material_exception': False,
        'code': pin(Path(__file__)),
        'owner_elapsed_limit_s': seconds,
    })
    try:
        model = BoundInterval(archive, entry, started + seconds)
        engine = model.engine
        require(model.recipe_sha256 == origin['operator_recipe_sha256'], 'Base operator differs')
        old = engine.birth.b14.reopened(year2009['native'])
        model.tally = engine.validate_budget(year2009['accuracy_budget'])
        current = year2009['clock_s']
        ledger = hold['executed_step_receipts']
        while current < FRONTIER:
            target = current + engine.DT
            old, _ = model.step(old, current, target, out)
            captured = next(ref for ref in ledger if ref['path'].endswith(f'STEP_{target}.json'))
            pin(out / f'STEP_{target}.json', captured['sha256'])
            current = target
        require(current == FRONTIER, 'B24 repair must start at latest own compatible state')
        own_frontier = engine.detached(out, 'P0_OWN_B24_FRONTIER.npz', old, current, 'P03 uncorrected forecast frontier', program)
        geometry = core.scoped_geometry()
        levels = {}
        for level in (1, 2):
            model.remaining()
            variant = core.capsule(geometry, old['D'], level)
            levels[level] = qualified_level(model.model, old, model.cohorts, level, out / f'L{level}',
                                            program, variant, operators[str(level)], donor, model)
        corrected, installed, factors, fields, fine, fine_receipt = levels[2]
        coarse = levels[1][4]
        changes = {
            'space': np.abs(np.asarray(coarse['whole_to_successor_goal_m']) - fine['whole_to_successor_goal_m']),
            'transfer': np.asarray(fine['transfer_m']),
            'solver_and_memory': np.asarray(fine['solver_and_memory_m']),
            'time': np.asarray(fine['time_pair_m']),
        }
        for key, value in changes.items():
            require(value.shape == (2,) and np.all(np.isfinite(value)) and np.max(value) <= engine.LIMITS[key],
                    f'B24 replay exhausted {key} budget')
            model.tally[key] += float(value[0])
        engine.budget_record(model.tally)
        current += engine.DT
        steps = [fine_receipt]
        while current < clock(2010):
            fields, error, evidence = engine.paired(corrected, installed, fields, engine.DT, factors.__getitem__, model.remaining)
            proposed = {**model.tally, 'time': model.tally['time'] + float(error[0])}
            decision, why = engine.adjudicate(evidence, error, proposed)
            target = current + engine.DT
            steps.append(put(out / f'CORRECTED_STEP_{target}.json', {
                'from_s': current, 'through_s': target, 'status': decision, 'errors': why,
                'time_pair_difference_m': error.tolist(), 'physical_trial': evidence,
            }))
            require(decision == 'PASS', f'Corrected B24 interval rejected: {why}')
            model.tally = proposed
            current = target
        require(current == clock(2010), 'Corrected P0 output landed on the wrong model epoch')
        final = engine.detached(out, 'P0_2010.npz', fields, current, 'P03 P0 unscored corrected forecast', program)
        earlier = next(ref for ref in year2009['earlier_year_receipts'] if read(ref)['year'] == 2007)
        return put(out / 'P0_PHYSICAL_FORECAST.json', {
            'task_id': 'P03-11B', 'arm_id': 'P0', 'status': 'SCOPED_PASS',
            'scope': 'numerical prediction only, conditional B24 representation hindsight made explicit',
            'year_2007': earlier, 'year_2010': final, 'own_frontier': own_frontier,
            'clock_s': current, 'research_cursor': 23, 'committed_ids': origin['committed_ids'],
            'program': program, 'changes_m': {key: value.tolist() for key, value in changes.items()},
            'spatial_control': levels[1][5], 'corrected_steps': steps,
            'accuracy_budget': engine.budget_record(model.tally),
            'wall_s': time.monotonic() - started,
        })
    except Exception as exc:
        put(out / 'P0_B24_HOLD.json', {'status': 'HOLD', 'reason': str(exc), 'program': program})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', required=True, type=Path)
    parser.add_argument('--previous-hold', required=True, type=Path)
    parser.add_argument('--previous-hold-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-wall-s', required=True, type=float)
    args = parser.parse_args()
    require(np.isfinite(args.max_wall_s) and args.max_wall_s > 0., 'Positive finite wall budget required')
    receipt = run(args.archive_root.resolve(), pin(args.previous_hold, args.previous_hold_sha256),
                  args.output.resolve(), args.max_wall_s)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
