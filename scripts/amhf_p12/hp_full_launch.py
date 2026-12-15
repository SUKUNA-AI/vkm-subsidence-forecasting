"""One owner-directed R3.2 amplitude run. All files and measurements stay local."""
import argparse
from dataclasses import asdict
import os
from pathlib import Path
import shutil
import sys
import time

from scripts.amhf_p12 import hp_r3_campaign as c, hp_r32_launch as pilot
from scripts.amhf_p12.hp_full_checkpoint import atomic, read
from scripts.amhf_p12.hp_schedule import CoveragePlateauConfig

DURATION = 36000
SCHEMA = 'amhf.r32.full.10h/1'
REQUEST = '34b34373cf5e0718e207eddbd1b5a04abcae74a9ae21062eadee2629c13a4378'
IDENTITY = '4e614105fe3842bf5fb797f0cec70e0988358703074b4aa6d352bc8e1c3e5c06'
PANEL = '2ff387eff9493d0c8482ef5af473f7b1e90b28684271b8187a0bc9df7a807500'
READY = '5e1edfa6eab3b9070c3b36f0a64d7eda812200590d58f620aa704881991238a3'
ACTION = 'AUTHORIZE_ONE_R32_AMPLITUDE_FULL_10H'
BASE = '9caf8126232d112a37da2131d393165d872afb94'


def inputs(root):
    runs = root.parent
    release = runs/'amhf-r32-amplitude-20261213'
    return dict(spec=runs/'amhf-r31-20261212/r31a.json', owner=root/'OWNER_REQUEST.txt',
                request=release/'WARM_REQUEST.json', reference=release/'zero/IDENTITY.json',
                ready=release/'PRETRAIN_READY.json', zero=release/'zero/ROWS.json',
                panel=runs/'amhf-final-20261214/EVAL_PLAN.json', bank=root/'bank/integral/BANK.json',
                audit=root/'bank/integral/AUDIT.json', tests=root/'qualification.json', ancestry=root/'ancestry.log')


def contract(root, kit, head):
    paths = inputs(root)
    if c.git('status', '--porcelain') or c.git('rev-parse', 'HEAD') != head:
        raise PermissionError('Unpinned launcher')
    for name in c.git('diff', '--name-only', BASE, head).splitlines():
        if not name.startswith(('scripts/amhf_p12/hp_full_', 'tests/world/test_hp_full_')):
            raise PermissionError('Unqualified change in a frozen dependency')
    spec = pilot._pinned(paths['spec'], pilot.R31_SPEC)
    if root.parent != Path(spec['jobs']['pilot']).resolve().parents[1]:
        raise PermissionError('Wrong RUNS_ROOT')
    request = pilot._pinned(paths['request'], REQUEST)
    ref = pilot._pinned(paths['reference'], IDENTITY)
    ready = pilot._pinned(paths['ready'], READY)
    if (ready['request_sha256'] != REQUEST or ready['independent_acceptance'] != 'PASS'
            or ready['blockers'] or ready['training_performed'] or ref['model_hash'] != pilot.WEIGHTS
            or paths['ancestry'].read_text(encoding='utf-8-sig').strip().split()[-4:]
            != [ref['head'], pilot.WEIGHTS, '120', '512']):
        raise PermissionError('Missing historical technical qualification')
    for name, digest in ref['route']['sources'].items():
        if c.sha(c.ROOT/name) != digest:
            raise PermissionError('Different mechanical dependency '+name)
    for pin in spec['pins'].values():
        if c.sha(pin['path']) != pin['sha256']:
            raise ValueError('Changed native or data pin')
    if c.sha(Path(spec['jobs']['pilot'])/'last.pt') != pilot.R31_WEIGHTS:
        raise ValueError('Source checkpoint changed')
    if c.sha(paths['panel']) != PANEL or c.sha(paths['zero']) != request['controls']['warm_baseline_sha256']:
        raise ValueError('Control changed')
    if c.sha(kit/'MANIFEST.json') != pilot.ARCHIVE:
        raise ValueError('Wrong historical archive')
    checks = read(paths['tests'])
    if (checks['head'] != head or checks['exit_code'] != 0 or checks['passed'] <= 0
            or c.sha(root/checks['log']) != checks['sha256'] or checks['review'] != 'PASS'
            or c.sha(root/'REVIEW_RU.md') != checks['review_sha256']):
        raise PermissionError('Tests or independent review missing')
    return dict(schema=SCHEMA, action=ACTION, head=head, tree=c.git('rev-parse', 'HEAD^{tree}'),
                inputs={k: c.sha(v) for k, v in paths.items()}, archive=str(kit),
                source_checkpoint=pilot.R31_WEIGHTS, model_sha256=pilot.WEIGHTS,
                architecture=ref['signature'], precision=ref['route']['lower_level'], pins=spec['pins'],
                objective=ref['objective'], amplitude=ref['amplitude'], optimizer=request['optimizer'],
                scheduler=asdict(CoveragePlateauConfig(warmup_updates=256, min_operator_links=20,
                                                       min_unique_parents=4096, min_presentations=8192,
                                                       evaluation_interval=2048, max_reductions=3)),
                schedule='single deterministic hierarchical TRAIN pass, one operator, 4 x 2, no repeats',
                seed=261221, sampler_seed=261222, controls='120 TRAIN and 64 previously seen TRAIN parents',
                qualification='exact 120 and paired baseline, four bitwise gradient replays, historical q90 clip',
                admission='compensated original and reanchored closure <1e-10. Reject whole unqualified input group',
                deadline_s=DURATION, cap='min(plan, ceil(remaining / (0.65 * median measured update)))',
                reserve='max(180, 1.35 * max measured evaluation + 60) plus update margin',
                checkpoint='every 32 updates or 180 s and both sides of each 256-update evaluation',
                recovery='same contract, verified generations, <=3 retries per technical failure; no numerical retry',
                stop='deadline, cap, exhausted pass, STOP, physical failure, corruption, plateau or severe drift',
                drift='three consecutive scheduled macro guarded q2 > 1.10 times initial',
                monitor='finite physically valid diagnostic score drives LR, never acceptance',
                selection='best_mechanical by paired rank, best_ranking by raw coverage@600. best only after '
                          'coverage quorum, two consecutive strict passes and raw coverage >= baseline. Otherwise HOLD',
                forecast_role='advisory_only', promotion=False)


def authorize(job, digest):
    owner = pilot._pinned(job/'OWNER_AUTHORIZATION.json', digest)
    receipt = pilot._pinned(job/'LAUNCH.json', owner['launch_sha256'])
    config = pilot._pinned(job/'CAMPAIGN_CONTRACT.json', owner['request_sha256'])
    now = time.time()
    if (owner['action'] != ACTION or config['schema'] != SCHEMA or config['action'] != ACTION
            or owner['source_sha256'] != config['inputs']['owner'] or owner['starts'] != 1
            or receipt['deadline'] != receipt['start']+DURATION or owner['valid_from'] != receipt['start']
            or owner['expires'] != receipt['deadline'] or not owner['valid_from'] <= now < owner['expires']
            or job != Path(config['pins']['prepared']['path']).resolve().parents[3]/'amhf-10h-20261215'/'run'):
        raise PermissionError('Invalid single-use owner direction or clock')
    pilot._equal(contract(job.parent, Path(config['archive']), config['head']), config, 'Changed campaign')
    return config, receipt


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for key in ('root', 'archive'):
        parser.add_argument('--'+key, type=Path, required=True)
    for key in ('head', 'owner-sha256', 'contract-sha256'):
        parser.add_argument('--'+key, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    job = root/'run'
    config = contract(root, args.archive.resolve(), args.head)
    if (args.owner_sha256 != config['inputs']['owner'] or (root/'STOP').exists()
            or root.name != 'amhf-10h-20261215' or shutil.disk_usage(root).free < 35*1024**3):
        raise PermissionError('Owner digest, stop or storage precondition')
    pilot._equal(config, pilot._pinned(root/'REQUEST.json', args.contract_sha256), 'Changed request')
    if job.exists():
        raise FileExistsError('Refusing to consume owner direction twice')
    job.mkdir()
    shutil.copyfile(root/'REQUEST.json', job/'CAMPAIGN_CONTRACT.json')
    start = time.time()
    c.record(job/'LAUNCH.json', dict(start=start, deadline=start+DURATION, seconds=DURATION,
                                     argv=sys.argv, python=sys.executable, cwd=str(c.ROOT)))
    # Transcript binding for this new mode only. No pilot signature or old training grant is issued.
    c.record(job/'OWNER_AUTHORIZATION.json', dict(
        action=ACTION, source='direct user message, exact attached UTF-8 bytes; unsigned',
        request_sha256=args.contract_sha256, source_sha256=args.owner_sha256, starts=1,
        launch_sha256=c.sha(job/'LAUNCH.json'), valid_from=start, expires=start+DURATION))
    digest = c.sha(job/'OWNER_AUTHORIZATION.json')
    config, receipt = authorize(job, digest)
    from scripts.amhf_p12.hp_full_supervisor import supervise
    norm = config['pins']['normalization']
    os.environ.update(AMHF_R3_NORMALIZATION_LIBRARY=norm['path'], AMHF_R3_NORMALIZATION_SHA256=norm['sha256'],
                      AMHF_NATIVE_GPU_TESTS='1', PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
    command = [sys.executable, '-B', '-u', '-m', 'scripts.amhf_p12.hp_full_worker', str(job), digest]
    atomic(job/'RESUME.json', dict(status='PREPARING', program='LAUNCH.json', inputs='CAMPAIGN_CONTRACT.json',
           run_id=SCHEMA, process=os.getpid(), result_paths=['TERMINAL.json','FINAL_EVALUATION.json'],
           next_action='Read TERMINAL.json on process exit. Never start a second campaign.', llm_usage=None))
    result = supervise(job, config['pins']['shared_gpu_lock_provider'], command, receipt['deadline'])
    print(result, flush=True)
    atomic(job/'RESUME.json', dict(read(job/'RESUME.json'), status=result['status'], event='supervisor_exit',
           checkpoint='CHECKPOINT_MANIFEST.json', next_action='Verify durable prefix, render and review results'))
    return 0 if result['status'] in {'COMPLETED','TIME_BUDGET_EXHAUSTED','EARLY_STOPPED','USER_STOPPED'} else 1


if __name__ == '__main__':
    sys.exit(main())
