"""Run unscored P0 from the qualified named_A numerical origin under a frozen P03 protocol."""

import argparse
import json
import math
import time
from pathlib import Path

from native_forward import BoundInterval, C1, TIME_CONVENTION, clock, pin, put, read, require


ORIGIN_YEAR = 2004
FINAL_YEAR = 2010
OUTPUT_YEARS = (2007, 2010)


def forecast(archive, origin_ref, protocol_ref, out, seconds, resume_ref=None):
    """Reuse the accepted late physical interval and its guards on the declared forecast support."""
    started = time.monotonic()
    origin = read(origin_ref)
    origin_program = read(origin['program'])
    index = read(origin_program['origin_index'])
    entry = next(row for row in index['rows'] if row['year'] == ORIGIN_YEAR)
    require(origin['status'] == 'SCOPED_PASS' and origin['geometry'] == C1
            and origin['clock_convention'] == TIME_CONVENTION and origin['clock_s'] == clock(ORIGIN_YEAR)
            and origin['research_cursor'] == entry['research_cursor'] == 23
            and origin['committed_ids'] == entry['committed_ids']
            and origin['physical_operator_sha256'] == entry['physical_operator_sha256']
            and origin['parent'] == entry['checkpoint'],
            'Origin provenance does not match the authorized B23→B24 interval')
    protocol = read(protocol_ref)
    require(protocol['protocol_id'] == 'P03-11A-PL12-RETROSPECTIVE-001'
            and protocol['origin_year'] == ORIGIN_YEAR
            and protocol['origin_cutoff_s'] == clock(ORIGIN_YEAR)
            and tuple(protocol['evaluation_epoch_years']) == OUTPUT_YEARS
            and 'P0' in protocol['planned_arms']
            and not protocol['evaluation_view_opened'],
            'P0 run requires the frozen prefit PL-12 origin, target epochs and untouched evaluation')
    require(seconds > 0 and math.isfinite(seconds), 'Wall budget must be positive and finite')

    dependencies = {
        'prefit_freeze': protocol_ref,
        'origin': origin_ref,
        'native_adapter': pin(Path(__file__).with_name('native_forward.py')),
        'forecast_program': pin(Path(__file__)),
    }
    out.mkdir(parents=True, exist_ok=False)
    program = put(out / 'PROGRAM.json', {
        'task': 'P03-P0',
        'variant': 'P0',
        'scope': 'unscored whole-mine dry named_A, fixed B23→B24 operator',
        'clock_convention': TIME_CONVENTION,
        'geometry': C1,
        'origin_clock_s': clock(ORIGIN_YEAR),
        'target_clock_s': {str(year): clock(year) for year in OUTPUT_YEARS},
        'dependencies': dependencies,
        'resume': resume_ref,
        'wall_budget_s': seconds,
    })
    progress = []
    step_receipts = []
    try:
        model = BoundInterval(archive, entry, started + seconds)
        engine = model.engine
        require(model.recipe_sha256 == origin['operator_recipe_sha256']
                and clock(FINAL_YEAR) < model.window.finish_s
                and all((clock(y) - clock(y - 1)) % engine.DT == 0
                        for y in range(ORIGIN_YEAR + 1, FINAL_YEAR + 1)),
                'Forecast clock or bound operator crosses an unqualified event or grid step')
        source = origin['native']
        current = clock(ORIGIN_YEAR)
        tally = origin['accuracy_budget']

        if resume_ref is not None:
            resume = read(resume_ref)
            previous_program = read(resume['program'])
            require(previous_program['dependencies'] == dependencies
                    and resume['status'] == 'YEAR_COMPLETE'
                    and ORIGIN_YEAR < resume['year'] <= FINAL_YEAR
                    and resume['clock_s'] == clock(resume['year']),
                    'Resume state differs from the frozen forecast program')
            source = resume['native']
            current = resume['clock_s']
            tally = resume['accuracy_budget']
            progress = list(resume['earlier_year_receipts']) + [resume_ref]
            step_receipts = list(resume['step_receipts'])
            require(len(step_receipts) == (current - clock(ORIGIN_YEAR)) // engine.DT,
                    'Resume ledger has inconsistent step count')
            for n, ref in enumerate(step_receipts):
                step = read(ref)
                start = clock(ORIGIN_YEAR) + n * engine.DT
                require(step['status'] == 'PASS' and step['from_s'] == start and step['through_s'] == start + engine.DT,
                        'Resume ledger is not a continuous PASS lineage')

        require(tally['criterion_met'] and source['clock_s'] == current and source['layout'] == origin['native']['layout'],
                'Cold source does not preserve the qualified native layout, budget or clock')
        engine.validate_budget(tally)
        model.tally = dict(tally['accumulated_observed_surface_m'])
        fields = engine.birth.b14.reopened(source)
        first_year = ORIGIN_YEAR + 1 + (current - clock(ORIGIN_YEAR)) // (clock(ORIGIN_YEAR + 1) - clock(ORIGIN_YEAR))
        for year in range(first_year, FINAL_YEAR + 1):
            while current < clock(year):
                target = current + engine.DT
                fields, _ = model.step(fields, current, target, out)
                step_receipts.append(pin(out / f'STEP_{target}.json'))
                current = target
            exact = engine.detached(out, f'P0_{year}.npz', fields, current, 'P03 P0 unscored native forecast', program)
            progress.append(put(out / f'YEAR_{year}.json', {
                'status': 'YEAR_COMPLETE',
                'year': year,
                'clock_s': current,
                'native': exact,
                'program': program,
                'accuracy_budget': engine.budget_record(model.tally),
                'earlier_year_receipts': progress.copy(),
                'step_receipts': step_receipts.copy(),
            }))

        targets = {str(year): ref for ref in progress if (year := read(ref)['year']) in OUTPUT_YEARS}
        require(set(targets) == {str(year) for year in OUTPUT_YEARS}, 'Missing target state')
        return put(out / 'P0_PHYSICAL_FORECAST.json', {
            'task': 'P03-P0',
            'status': 'SCOPED_PASS',
            'scope': 'physical-only numerical forecast, observation and scoring separate',
            'targets': targets,
            'year_receipts': progress,
            'committed_ids': origin['committed_ids'],
            'research_cursor': 23,
            'step_receipts': step_receipts,
            'verified_factor_bindings': model.factor_refs,
            'accuracy_budget': engine.budget_record(model.tally),
            'program': program,
            'wall_seconds': time.monotonic() - started,
        })
    except Exception as exc:
        put(out / 'P0_HOLD.json', {
            'task': 'P03-P0',
            'status': 'HOLD',
            'reason': str(exc),
            'program': program,
            'last_resumable_year': progress[-1] if progress else None,
            'executed_step_receipts': step_receipts,
        })
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', required=True, type=Path)
    parser.add_argument('--origin-receipt', required=True, type=Path)
    parser.add_argument('--origin-sha256', required=True)
    parser.add_argument('--prefit-freeze', required=True, type=Path)
    parser.add_argument('--prefit-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-wall-s', required=True, type=float)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--resume-sha256')
    args = parser.parse_args()
    require(bool(args.resume) == bool(args.resume_sha256), 'A resume receipt needs its expected SHA-256')
    receipt = forecast(
        args.archive_root.resolve(),
        pin(args.origin_receipt, args.origin_sha256),
        pin(args.prefit_freeze, args.prefit_sha256),
        args.output.resolve(),
        args.max_wall_s,
        pin(args.resume, args.resume_sha256) if args.resume else None,
    )
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
