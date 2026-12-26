#!/usr/bin/env python3
"""Collect GNFS relations and finish the factorization through one command."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

try:
    from python.runfiles import runfiles
except ImportError:
    runfiles = None
from tools import finish, param_planner, polyselect
from tools.bench import peak_rss


def native_binary():
    name = '_main/gnfs_native' + ('.exe' if os.name == 'nt' else '')
    rf = runfiles.Create() if runfiles is not None else None
    resolved = rf.Rlocation(name) if rf is not None else None
    if not resolved or not Path(resolved).is_file():
        raise FileNotFoundError('native GNFS runfile missing; run bazel run //:gnfs')
    return str(Path(resolved).resolve())


def msieve_binary():
    name = 'msieve/msieve' + ('.exe' if os.name == 'nt' else '')
    rf = runfiles.Create() if runfiles is not None else None
    resolved = rf.Rlocation(name, source_repo='') if rf is not None else None
    if not resolved or not Path(resolved).is_file():
        raise FileNotFoundError('Msieve runfile missing; run bazel run //:gnfs')
    return str(Path(resolved).resolve())


def require_polyselect_docker():
    message = 'polynomial selection needs Docker; pass --poly-file to run without Docker'
    if shutil.which('docker') is None:
        raise ValueError(message)
    try:
        subprocess.run(['docker', 'info'], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=15)
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(message) from error


def collect_initial(command):
    with subprocess.Popen(command, stderr=subprocess.PIPE, text=True,
                          encoding='utf-8', errors='replace') as process:
        try:
            fb_info = finish._tee_collector_stderr(getattr(process, 'stderr', None))
            rc = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
        return rc, peak_rss(process) or 0, fb_info


def save_job_polynomial(source, snapshot):
    """Publish the exact input before native collection can create a manifest."""
    data = source.read_bytes()
    if snapshot.exists():
        if snapshot.read_bytes() != data:
            raise ValueError('polynomial differs from the existing work directory')
        return snapshot
    fd, name = tempfile.mkstemp(prefix='.job.poly.', suffix='.tmp', dir=snapshot.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, 'wb') as out:
            out.write(data)
        finish._replace_file(tmp, snapshot)
    finally:
        tmp.unlink(missing_ok=True)
    return snapshot


def _run_polyselect(args, n, work_dir, settings_cmd, backend):
    if args.polyselect_backend == 'cado':
        require_polyselect_docker()
        settings = json.loads(subprocess.check_output(settings_cmd, text=True))
        poly_file = polyselect.select(
            n, work_dir, settings, backend,
            image=args.image, threads=args.threads, seconds=args.poly_seconds,
            polyselect_backend='cado',
        )
        return poly_file, settings
    msieve_bin = msieve_binary()
    settings = json.loads(subprocess.check_output(settings_cmd, text=True))
    poly_file = polyselect.select(
        n, work_dir, settings, backend,
        threads=args.threads, seconds=args.poly_seconds,
        polyselect_backend='msieve', msieve_binary=msieve_bin,
        rng_seed=args.poly_seed,
    )
    return poly_file, settings


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, epilog=
        'Other sieve options (--B, --lp, --q-min, --q-max, --audit, etc.) are forwarded.')
    p.add_argument('n', nargs='?', help='decimal integer; may be omitted when resuming with --poly-file')
    p.add_argument('--poly-file', type=Path)
    p.add_argument('--poly-seconds', type=int, default=300,
                   help='polynomial-search budget in seconds for a new large job without --poly-file (native Msieve or CADO)')
    p.add_argument('--polyselect-backend', choices=('msieve', 'cado'), default='msieve',
                   help='polynomial selection backend when --poly-file is omitted (default: msieve, Docker-free)')
    p.add_argument('--poly-seed', type=int, default=None,
                   help='deterministic RNG seed for native Msieve polynomial selection')
    p.add_argument('--param-plan', type=Path,
                   help='apply validated native sieve parameters from a saved param_planner plan.json')
    p.add_argument('--auto-plan', action='store_true',
                   help='run empirical pilot parameter planning (tools.param_planner) before collection')
    p.add_argument('--plan-pilot-tiles', type=int, default=64,
                   help='tiles per pilot trial when --auto-plan is enabled (default: 64)')
    p.add_argument('--plan-max-trials', type=int, default=8,
                   help='maximum pilot trials when --auto-plan is enabled (default: 8)')
    p.add_argument('--plan-seed', type=int, default=42,
                   help='deterministic RNG seed for --auto-plan candidate search (default: 42)')
    p.add_argument('--budget-profile', default=param_planner.DEFAULT_BUDGET_PROFILE,
                   help='single-GPU budget profile for --auto-plan (from docs/budgets/m1-m2-budget.json)')
    p.add_argument('--relation-dir', type=Path)
    p.add_argument('--work-dir', type=Path, help='default: <relation-dir>.work')
    p.add_argument('--write-poly', type=Path)
    p.add_argument('--sieve-only', action='store_true', help='save relations and stop before filtering')
    p.add_argument('--tiles', '--tiles-per-round', dest='tiles', type=int,
                   help='tiles per collection round; in --sieve-only mode, total tile budget')
    p.add_argument('--max-tiles', type=int, default=0, help='total tile limit for factorization; 0=unlimited')
    p.add_argument('--log-every', type=int, default=10,
                   help='progress every N processed tiles (default 10; 0 disables progress)')
    p.add_argument('--threads', type=int, default=os.cpu_count() or 1,
                   help='Python import workers and postprocessor threads; default: all logical CPUs')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--plan', action='store_true')
    p.add_argument('--filter-only', action='store_true')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--recheck-imported', action='store_true', help='rehash already imported source shards')
    p.add_argument('--verify-relations', action='store_true',
                   help='fully recheck newly imported relations (for external data/audit)')
    p.add_argument('--feedback-policy', choices=('adaptive', 'legacy'), default=None,
                   help='collection-filtering feedback controller mode (default: adaptive or GNFS_FEEDBACK_POLICY)')
    finish.add_cado_options(p)
    p.add_argument('--gpu-binary', type=Path, help=argparse.SUPPRESS)  # legacy finish spelling
    p.add_argument('--native', action='store_true', help=argparse.SUPPRESS)
    args, other = p.parse_known_args(argv)
    finish.resolve_cado_options(args, p)
    if args.threads < 1 or args.poly_seconds < 1 or args.max_tiles < 0 or args.log_every < 0 or args.plan_pilot_tiles < 1 or args.plan_max_trials < 1 or (args.tiles is not None and args.tiles < 0):
        p.error('threads, poly-seconds, plan-pilot-tiles and plan-max-trials must be positive; tiles, max-tiles and log-every must be nonnegative')
    if args.param_plan and args.auto_plan:
        p.error('--param-plan and --auto-plan are mutually exclusive')
    if args.sieve_only and (args.filter_only or args.prepare_only):
        p.error('--sieve-only cannot be combined with --filter-only/--prepare-only')
    base = Path(os.environ.get('BUILD_WORKING_DIRECTORY', os.getcwd()))
    for key in ('poly_file', 'relation_dir', 'work_dir', 'write_poly', 'gpu_binary', 'param_plan'):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, (value if value.is_absolute() else base / value).resolve())
    if args.n is None and args.poly_file:
        match = re.search(r'^\s*n:\s*(\d+)\s*(?:#.*)?$', args.poly_file.read_text(), re.M)
        if match:
            args.n = match[1]
    if args.n is None or not re.fullmatch(r'[0-9]+', args.n) or int(args.n) < 4:
        p.error('provide N >= 4 as a decimal integer')
    return args, other, base


def configure_large(args, options, backend, base):
    """Native tiles with wider bounds, one metadata probe and one native process."""
    n = int(args.n)
    if len(str(n)) <= 150 or args.plan or args.native or n % 2 == 0 or math.isqrt(n) ** 2 == n:
        return options
    original = args.relation_dir or base / 'out' / ('gnfs-' + hashlib.sha256(args.n.encode()).hexdigest()[:12]) / 'relations'
    parent = args.work_dir or original.with_name(original.name + '.work')
    if original.name == 'native-large':
        args.relation_dir = original
        args.work_dir = args.work_dir or original.parent.with_name(original.parent.name + '.work') / 'native-large'
    else:
        args.relation_dir, args.work_dir = original / 'native-large', parent / 'native-large'
    args.work_dir.mkdir(parents=True, exist_ok=True)
    snapshot = args.work_dir / 'job.poly'
    if args.poly_file is None:
        if snapshot.is_file():
            args.poly_file = snapshot
        elif (parent / 'job.poly').is_file():
            args.poly_file = parent / 'job.poly'
    options = list(options)
    # Existing manifests already contain the selected bounds. Do not query an
    # image or select another polynomial just to resume/prepare an existing job.
    manifest = args.relation_dir / 'manifest.txt'
    if manifest.exists() and snapshot.is_file():
        job = finish.read_job(args.relation_dir, snapshot)
        for field in finish.FIELDS:
            flag = '--' + field.replace('_', '-')
            value = job[field]
            if flag in options or (field == 'q' and not value and job['q_min']) or (field in ('q_min','q_max') and not value):
                continue
            if field == 'all':
                if value: options.append(flag)
            else:
                options += [flag, str(value)]
    if not manifest.exists() and '--lp' not in options:
        values = (polyselect.parameters(n, args.image)['values']
                  if args.postprocessor == 'cado' else {})
        bounds = {}
        for side in (0, 1):
            for flag, key, default in ((f'--lpb{side}', f'tasks.lpb{side}', 39),
                                        (f'--mfb{side}', None, 128)):
                if flag not in options:
                    value = int(values.get(key, default))
                    options += [flag, str(value)]
                bounds[flag] = int(options[options.index(flag)+1])
        if '--k' not in options:
            options += ['--k', str(max(math.ceil(bounds[f'--mfb{s}']/bounds[f'--lpb{s}']) for s in (0,1)))]
    if args.poly_file is None and args.sieve_only:
        args.poly_file, _ = _run_polyselect(
            args, n, args.work_dir / 'polyselect',
            [backend, args.n, *options, '--settings'], backend,
        )
    if args.poly_file is not None:
        args.poly_file = save_job_polynomial(args.poly_file, snapshot)
    return options


def main(argv=None):
    args, other, base = parse_args(sys.argv[1:] if argv is None else argv)
    backend = native_binary()
    other = configure_large(args, other, backend, base)
    cmd = [backend, args.n, *other, '--log-every', str(args.log_every)]
    if args.poly_file:
        cmd += ['--poly-file', str(args.poly_file)]
    if args.cpu:
        cmd.append('--cpu')
    if args.write_poly:
        cmd += ['--write-poly', str(args.write_poly)]
    # Small ordinary inputs keep the native E2E; large jobs use scalable
    # postprocessing. Explicit raw collection always has the same semantics.
    n = int(args.n)
    native = (args.native or args.plan or args.sieve_only or n % 2 == 0 or math.isqrt(n) ** 2 == n or
              (int(args.n).bit_length() <= 200 and args.relation_dir is None and
               not args.filter_only and not args.prepare_only))
    if native:
        if args.plan:
            cmd.append('--plan')
        if args.sieve_only:
            cmd.append('--sieve-only')
        if args.relation_dir:
            cmd += ['--relation-dir', str(args.relation_dir)]
        if args.tiles is not None:
            cmd += ['--tiles', str(args.tiles)]
        return subprocess.run(cmd).returncode

    if args.relation_dir is None:
        key = hashlib.sha256(args.n.encode()).hexdigest()[:12]
        args.relation_dir = base / 'out' / ('gnfs-' + key) / 'relations'
    if args.work_dir is None:
        args.work_dir = args.relation_dir.with_name(args.relation_dir.name + '.work')
    manifest = args.relation_dir / 'manifest.txt'
    snapshot = args.work_dir / 'job.poly'
    collection_seconds = 0
    collection_peak = 0
    initial_fb = None
    batch = args.tiles or (256 if len(str(n)) > 150 else 10000)
    finish.log_message(f'factorization: relations={args.relation_dir} work={args.work_dir}')
    if not manifest.exists():
        if any(args.relation_dir.glob('tile-*.rels')):
            raise ValueError('relation shards exist but manifest.txt is missing; restore it or use a new directory')
        if args.filter_only or args.prepare_only:
            raise ValueError('no relation manifest; run without --filter-only/--prepare-only to collect first')
        args.work_dir.mkdir(parents=True, exist_ok=True)
        settings = None
        generated_polynomial = False
        if args.poly_file is None:
            if n.bit_length() > 200 and '--poly' not in other:
                args.poly_file, settings = _run_polyselect(
                    args, n, args.work_dir / 'polyselect',
                    [backend, args.n, *other, '--settings'], backend,
                )
                cmd += ['--poly-file', str(args.poly_file)]
            else:
                args.poly_file = args.write_poly or snapshot
                cmd += ['--write-poly', str(args.poly_file)]
                generated_polynomial = True
        if not generated_polynomial:
            args.poly_file = save_job_polynomial(args.poly_file, snapshot)
            cmd[cmd.index('--poly-file')+1] = str(args.poly_file)
            plan_path = args.param_plan
            if args.auto_plan:
                plan_work = args.work_dir / 'param_plan'
                planner_argv = [
                    '--binary', str(backend),
                    '--n', args.n,
                    '--poly-file', str(args.poly_file),
                    '--work-dir', str(plan_work),
                    '--budget-profile', str(args.budget_profile),
                    '--pilot-tiles', str(args.plan_pilot_tiles),
                    '--repeat', '1',
                    '--max-trials', str(args.plan_max_trials),
                    '--seed', str(args.plan_seed),
                    '--threads', str(args.threads),
                ]
                if args.cpu:
                    planner_argv.append('--cpu')
                if args.postprocessor == 'msieve':
                    planner_argv += ['--msieve-binary', str(msieve_binary())]
                planner_args = param_planner.build_parser().parse_args(planner_argv)
                param_planner.run_planner(planner_args)
                plan_path = plan_work / 'plan.json'
            if plan_path is not None:
                _, plan_flags = param_planner.load_plan_cli_flags(
                    plan_path, expected_n=n, poly_file=args.poly_file,
                )
                extra_flags = []
                i = 0
                while i < len(plan_flags):
                    flag = plan_flags[i]
                    val = plan_flags[i + 1] if i + 1 < len(plan_flags) else None
                    if flag not in other and val is not None:
                        extra_flags += [flag, val]
                    i += 2
                if extra_flags:
                    other = list(other) + extra_flags
                    cmd = cmd + extra_flags
                    settings = None
        if settings is None:
            settings = json.loads(subprocess.check_output([backend, args.n, *other, '--settings'], text=True))
        wanted = finish.relation_target(settings)
        explicit_tiles = args.tiles is not None
        initial_tiles = args.max_tiles
        if args.postprocessor == 'msieve':
            if explicit_tiles or len(str(n)) > 150 or wanted <= 0:
                initial_tiles = min(args.max_tiles, batch) if args.max_tiles else batch
                finish.log_message(f'initial collection: at most {initial_tiles} tiles; filtering determines sufficiency')
            else:
                finish.log_message(f'initial collection: raw relation target={wanted}, '
                                   f'tile limit={initial_tiles or "unlimited"}; filtering determines sufficiency')
        elif len(str(n)) > 150:
            initial_tiles = min(args.max_tiles, batch) if args.max_tiles else batch
            finish.log_message(f'large-input bootstrap: at most {initial_tiles} native tiles; relation target uncalibrated')
        else:
            finish.log_message(f'initial raw relation target={wanted}; filtering determines sufficiency')
        collection_started = time.perf_counter()
        collected = collect_initial(cmd + ['--sieve-only', '--relation-dir', str(args.relation_dir),
                                           '--tiles', str(initial_tiles), '--relations-target', str(wanted)])
        if len(collected) == 2:
            rc, collection_peak = collected
        else:
            rc, collection_peak, initial_fb = collected
        collection_seconds += time.perf_counter() - collection_started
        if rc or not manifest.exists():
            # Native pre-processing may already have printed verified factors.
            return rc
    elif args.poly_file is None:
        if not snapshot.is_file():
            raise ValueError('resuming this job needs --poly-file (no saved polynomial in the work directory)')
        args.poly_file = snapshot
    job = finish.read_job(args.relation_dir, args.poly_file)
    if job['n'] != int(args.n):
        raise ValueError('N does not match the relation manifest')
    # Validate explicit sieve overrides against the persisted job, and carry
    # audit options into every subsequent collection round.
    native_options = other + ['--log-every', str(args.log_every)] + (['--cpu'] if args.cpu else [])
    for field in finish.FIELDS:
        flag = '--' + field.replace('_', '-')
        if flag in other:
            value = 1 if field == 'all' else int(other[other.index(flag)+1])
            if job[field] != value:
                raise ValueError(f'{flag} differs from the saved native tile profile')
    opts = ['--poly-file', str(args.poly_file), '--relation-dir', str(args.relation_dir),
            '--work-dir', str(args.work_dir), '--threads', str(args.threads),
            '--tiles-per-round', str(batch), '--max-tiles', str(args.max_tiles)]
    if args.feedback_policy is not None:
        opts += ['--feedback-policy', args.feedback_policy]
    if args.postprocessor == 'cado':
        opts += ['--image', args.image, '--cado-backend', args.cado_backend,
                 '--cado-gpus', args.cado_gpus, '--cado-mpi', args.cado_mpi,
                 '--cado-lingen', args.cado_lingen]
    if args.cado_hosts:
        opts += ['--cado-hosts', args.cado_hosts]
    if args.recheck_imported:
        opts.append('--recheck-imported')
    if args.verify_relations:
        opts.append('--verify-relations')
    if args.filter_only:
        opts.append('--filter-only')
    elif args.prepare_only:
        opts.append('--prepare-only')
    elif args.postprocessor == 'msieve' or not args.cpu:
        opts += ['--gpu-binary', str(args.gpu_binary or backend)]
    return finish.main(opts, native_options=native_options,
                       collection_seconds=collection_seconds, collection_peak_rss_bytes=collection_peak,
                       auto_tiles=(args.postprocessor == 'msieve' and args.tiles is None),
                       fb_stats=initial_fb)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, sqlite3.Error, subprocess.SubprocessError) as error:
        finish.log_message(f'error: {error}')
        sys.exit(2)
