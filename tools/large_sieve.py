"""The single Cognition relation-collection pipeline for every input size."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

from tools import finish, polyselect


def _helper():
    path = Path(__file__).parent / 'cado-gpu/collect-run.py'
    if path.is_file():
        return path
    from python.runfiles import runfiles
    return Path(runfiles.Create().Rlocation('_main/tools/cado-gpu/collect-run.py'))


def _check(path, job, primes, verify):
    # Validation needs only the count/hash, not a second in-memory shard copy.
    with open(os.devnull, 'wb') as sink:
        return finish.checked_shard(path, job, sink, primes, verify)


def profile(n, polynomial, settings, metadata, options, qrange, image):
    """Keep the bounded native tile/FB footprint; use CADO's side-specific LP/MFB."""
    values = metadata['values']
    rows = polyselect.parse_candidates(polynomial.read_text(), n)
    if len(rows) != 1:
        raise ValueError('expected one valid polynomial pair for Cognition collection')
    pair = rows[0]
    width, height = settings['width'], settings['height']
    if '--width' not in options and '--height' not in options and width < 4096:
        width, height = 4096, 2048
    if width < 4096 or width > 1 << 17 or width & (width - 1) or height * 2 != width:
        raise ValueError('Cognition collection requires power-of-two width in 2^12..2^17 and height=width/2')
    job = {key: 0 for key in finish.FIELDS}
    job.update(settings)
    job.update(n=n, degree=len([k for k in pair if k.startswith('c')]) - 1,
               y0=pair['Y0'], y1=pair['Y1'], collector='cognition', I=width.bit_length() - 1,
               width=width, height=height,
               qrange=qrange, sieve_image=image, power=settings['B'], q_tiles=1,
               chars=16, rho=1000, curves=4, ecm_b1=100)
    job['coefficients'] = [pair[f'c{i}'] for i in range(job['degree'] + 1)]
    explicit_lp, explicit_k = '--lp' in options, '--k' in options
    if explicit_lp and settings['lp'] & (settings['lp'] - 1):
        raise ValueError('Cognition --lp must be a power of two (CADO uses lpb)')
    for side in (0, 1):
        lpb = (settings['lp'] - 1).bit_length() if explicit_lp else int(values.get(f'tasks.lpb{side}', 31))
        mfb = min(120, lpb * settings.get('k', 2)) if explicit_lp or explicit_k else int(values.get(f'tasks.sieve.mfb{side}', lpb * 2))
        if not 1 <= lpb <= 63 or not 1 <= mfb <= 120:
            raise ValueError('Cognition supports 1..63-bit primes and 1..120-bit cofactors')
        job[f'lpb{side}'], job[f'mfb{side}'] = lpb, mfb
        job[f'lim{side}'] = settings['B']
        job[f'ncurves{side}'] = int(values.get(f'tasks.sieve.ncurves{side}', 20))
    job['lp'] = 1 << max(job['lpb0'], job['lpb1'])
    job['k'] = max(math.ceil(job[f'mfb{s}'] / job[f'lpb{s}']) for s in (0, 1))
    job['q_min'] = settings['q'] or settings['q_min'] or int(values.get('tasks.qmin', 10000))
    job['q_max'] = min(settings['q'] + 1 if settings['q'] else settings['q_max'] or job['lp'],
                       1 << job['lpb1'])
    if job['q_min'] >= job['q_max']:
        raise ValueError('Cognition special-q range is empty')
    job['reference_parameters'] = metadata['file']
    return job


def _run(cmd, args):
    container = cmd[cmd.index('--name') + 1]
    lock = getattr(args, 'work_lock', None)
    opts = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding='utf-8', errors='replace')
    proc = lock.popen(cmd, container=container, **opts) if lock else subprocess.Popen(cmd, **opts)
    try:
        for line in proc.stdout:
            finish.log_message(line)
        rc = proc.wait()
        if lock:
            lock.child_done()
        if rc:
            raise RuntimeError(f'Cognition collection exited {rc}')
    except BaseException:
        stopped = subprocess.run(['docker', 'stop', '-t', '5', container],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 timeout=15, check=False)
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
        if lock and stopped.returncode == 0:
            lock.child_done()
        raise


def collect(args, job, target, relation_count=0):
    work, directory = args.work_dir, args.relation_dir
    cursor_file = work / 'sieve-cursor.json'
    state = json.loads(cursor_file.read_text()) if cursor_file.exists() else dict(next_tile=0, reports=0)
    # A kill after shard publication but before cursor publication leaves at most
    # the already committed shard at next_tile. Never resieve or overwrite it.
    while (directory / f'tile-{state["next_tile"]}.rels').exists():
        path = directory / f'tile-{state["next_tile"]}.rels'
        record = _check(path, job, set(), False)
        state['reports'] += record['count']
        state['next_tile'] += 1
    finish.atomic_json(cursor_file, state)
    began, initial = time.monotonic(), state['reports']
    cpu = getattr(args, 'cpu', False)
    gpu_args = copy.copy(args)
    gpu_args.cado_backend = 'cognition'
    gpu_args.cado_hosts = None
    gpu_args.cado_mpi = '1x1'
    primes = set()
    while not target or state['next_tile'] < target:
        if relation_count and state['reports'] - initial >= relation_count:
            break
        tile = state['next_tile']
        q0 = job['q_min'] + tile * job['qrange']
        q1 = min(q0 + job['qrange'], job['q_max'])
        if q1 <= q0:
            raise RuntimeError('Cognition special-q range exhausted')
        raw = work / ('pending-' + uuid.uuid4().hex + '.rels')
        cmd = ['docker', 'run', '--rm', '--name', 'gnfs-collect-' + uuid.uuid4().hex,
               *([] if cpu else finish.cado_gpu_options(gpu_args)),
               '--mount', f'type=bind,source={work},target=/work', '--entrypoint', 'python3',
               job['sieve_image'], '/work/collect-run.py', '--q0', str(q0), '--q1', str(q1),
               '--threads', str(args.threads), '--output', '/work/' + raw.name]
        if cpu:
            cmd += ['--cpu']
        _run(cmd, args)
        pending, final = directory / f'tile-{tile}.tmp', directory / f'tile-{tile}.rels'
        count = 0
        with pending.open('wb') as dest, raw.open('rb') as source:
            dest.write(f'# GNFS-GPU tile {tile} q={q1-1} root=0 source=cognition-glas q0={q0} q1={q1}\n'.encode())
            for line in source:
                if line.startswith(b'#') or not line.strip():
                    continue
                dest.write(line)
                count += 1
            dest.write(f'# Total {count} reports [Cognition q interval]\n'.encode())
        # This external kernel path is checked independently before publication:
        # primitive coordinates, deterministic uint64 primality, both norm products.
        _check(pending, job, primes, True)
        finish._replace_file(pending, final)
        raw.unlink()
        state.update(next_tile=tile + 1, reports=state['reports'] + count)
        finish.atomic_json(cursor_file, state)
        elapsed = time.monotonic() - began
        log_every = getattr(args, 'log_every', 10)
        done = ((target and state['next_tile'] >= target) or
                (relation_count and state['reports'] - initial >= relation_count))
        if log_every and (state['next_tile'] == 1 or state['next_tile'] % log_every == 0 or done):
            finish.log_message(f'cognition tile={tile} q={q0}:{q1} verified={count} '
                               f'total={state["reports"]} rels_per_sec={(state["reports"]-initial)/max(elapsed,1e-9):.3f}')


def main(args, options, backend, base):
    allowed = {'--B', '--lp', '--k', '--width', '--height', '--q', '--q-min', '--q-max', '--degree'}
    for index in range(0, len(options), 2):
        if options[index] not in allowed or index + 1 == len(options):
            raise ValueError(f'unsupported Cognition option: {options[index]}')
    overrides = dict(zip(options[::2], map(int, options[1::2])))
    # Keep old native shards/checkpoints intact. Profiles with different LP/MFB
    # bounds must never silently reuse their imports or tile numbering.
    original = args.relation_dir or base / 'out' / ('gnfs-' + hashlib.sha256(args.n.encode()).hexdigest()[:12]) / 'relations'
    parent_work = args.work_dir or original.with_name(original.name + '.work')
    if ((original / 'manifest.txt').is_file() and
            (original / 'manifest.txt').read_text(encoding='utf-8').startswith('GNFS030 ')):
        directory, work = original, parent_work
        if args.work_dir is None and original.name == 'cognition':
            work = original.parent.with_name(original.parent.name + '.work') / 'cognition'
    else:
        work, directory = parent_work / 'cognition', original / 'cognition'
    work.mkdir(parents=True, exist_ok=True)
    directory.mkdir(parents=True, exist_ok=True)
    image = args.image if args.cado_backend == 'cognition' else 'cado-nfs-cognition'
    n = int(args.n)
    manifest = directory / 'manifest.txt'
    from tools.gnfs import save_job_polynomial
    with finish.FinishLock(work):
        if manifest.exists():
            if args.poly_file:
                save_job_polynomial(args.poly_file, work / 'job.poly')
            job = finish.read_job(directory, work / 'job.poly')
            if job['n'] != n:
                raise ValueError('N does not match the Cognition relation manifest')
            if args.poly_file:
                finish.read_job(directory, args.poly_file)
            if args.sieve_qrange is not None and args.sieve_qrange != job['qrange']:
                raise ValueError('qrange differs from the saved Cognition profile; use a new relation directory')
            for key, fields in {'--B': ('lim0', 'lim1'), '--width': ('width',),
                                '--height': ('height',), '--q': ('q_min',),
                                '--q-min': ('q_min',), '--q-max': ('q_max',),
                                '--degree': ('degree',)}.items():
                if key in overrides and any(job[field] != overrides[key] for field in fields):
                    raise ValueError(f'{key} differs from the saved Cognition profile')
            if '--lp' in overrides and any((1 << job[f'lpb{s}']) != overrides['--lp'] for s in (0, 1)):
                raise ValueError('--lp differs from the saved Cognition profile')
            if '--k' in overrides and any(job[f'mfb{s}'] != min(120, overrides['--k'] * job[f'lpb{s}']) for s in (0, 1)):
                raise ValueError('--k differs from the saved Cognition profile')
        else:
            if args.filter_only or args.prepare_only:
                raise ValueError('no Cognition relation manifest yet; collect once before prepare/filter-only')
            polynomial = args.poly_file
            if polynomial is None and (parent_work / 'job.poly').is_file():
                polynomial = parent_work / 'job.poly'
            settings = json.loads(subprocess.check_output([backend, args.n, *options, '--settings'], text=True))
            if '--width' not in options and '--height' not in options and settings['width'] < 4096:
                settings.update(width=4096, height=2048)
            metadata = polyselect.parameters(n, image)
            if polynomial is None and n.bit_length() <= 200:
                polynomial = work / 'seed.poly'
                subprocess.run([backend, args.n, *options, '--cpu', '--plan', '--write-poly', str(polynomial)],
                               check=True, capture_output=True, text=True)
            if polynomial is None:
                selection_settings = dict(settings, lp=1 << max(int(metadata['values'].get(f'tasks.lpb{s}', 31)) for s in (0, 1)))
                polynomial = polyselect.select(n, parent_work / 'polyselect', selection_settings, backend,
                                               image=image, threads=args.threads, seconds=args.poly_seconds)
            subprocess.run([backend, args.n, *options, '--cpu', '--poly-file', str(polynomial), '--plan'],
                           check=True, capture_output=True, text=True)
            snapshot = save_job_polynomial(polynomial, work / 'job.poly')
            job = profile(n, snapshot, settings, metadata, options, args.sieve_qrange or 1000, image)
            text = 'GNFS030 ' + json.dumps(job, sort_keys=True, separators=(',', ':'))
            temp = directory / 'manifest.tmp'
            temp.write_text(text + '\n', encoding='utf-8')
            finish._replace_file(temp, manifest)
        shutil.copyfile(_helper(), work / 'collect-run.py')
        finish.atomic_json(work / 'profile.json', {k: v for k, v in job.items() if k != 'manifest'})
        if args.write_poly:
            save_job_polynomial(work / 'job.poly', args.write_poly)
    finish.log_message(f'Cognition collection: relations={directory} work={work} '
                       f'lim={job["lim0"]}/{job["lim1"]} lpb={job["lpb0"]}/{job["lpb1"]} '
                       f'mfb={job["mfb0"]}/{job["mfb1"]} I={job["I"]}')
    if args.plan:
        print(json.dumps({k: v for k, v in job.items() if k != 'manifest'}, sort_keys=True))
        return 0
    if args.sieve_only:
        args.work_dir, args.relation_dir = work, directory
        with finish.FinishLock(work) as lock:
            args.work_lock = lock
            collect(args, job, args.tiles or 0, args.relations_target)
        return 0
    opts = ['--poly-file', str(work / 'job.poly'), '--relation-dir', str(directory),
            '--work-dir', str(work), '--threads', str(args.threads), '--image', args.image,
            '--cado-backend', args.cado_backend, '--cado-gpus', args.cado_gpus,
            '--cado-lingen', args.cado_lingen, '--cado-mpi', args.cado_mpi,
            '--tiles-per-round', str(args.tiles or 10), '--max-tiles', str(args.max_tiles),
            '--log-every', str(args.log_every)]
    if args.cpu:
        opts += ['--cpu']
    if args.cado_hosts:
        opts += ['--cado-hosts', args.cado_hosts]
    if args.prepare_only:
        opts += ['--prepare-only']
    elif args.filter_only:
        opts += ['--filter-only']
    if args.verify_relations:
        opts += ['--verify-relations']
    if args.recheck_imported:
        opts += ['--recheck-imported']
    return finish.main(opts)
