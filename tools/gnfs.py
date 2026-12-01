#!/usr/bin/env python3
"""Collect GNFS relations and finish the factorization through one command."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile

from python.runfiles import runfiles
from tools import finish, polyselect


def native_binary():
    name = '_main/gnfs_native' + ('.exe' if os.name == 'nt' else '')
    resolved = runfiles.Create().Rlocation(name)
    if not resolved or not Path(resolved).is_file():
        raise FileNotFoundError('native GNFS runfile missing; run bazel run //:gnfs')
    return str(Path(resolved).resolve())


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


def recover_job_polynomial(directory, work, n):
    """Recover old interrupted bootstraps only from a matching verified cache."""
    snapshot = work / 'job.poly'
    if snapshot.is_file():
        return snapshot
    cache = work / 'polyselect'
    metadata = cache / 'selection.json'
    if not metadata.is_file():
        raise ValueError('resuming this job needs --poly-file (no saved polynomial in the work directory)')
    saved = json.loads(metadata.read_text())
    if saved.get('n') != str(n):
        raise ValueError('polynomial selection cache belongs to different N')
    selected = (cache / saved['selected']).resolve()
    if not selected.is_relative_to(cache.resolve()):
        raise ValueError('selected polynomial path escapes the cache')
    if hashlib.sha256(selected.read_bytes()).hexdigest() != saved['selected_sha256']:
        raise ValueError('saved polynomial selection was modified')
    job = finish.read_job(directory, selected)
    if job['n'] != n:
        raise ValueError('N does not match the relation manifest')
    save_job_polynomial(selected, snapshot)
    finish.log_message(f'restored saved polynomial from {selected}')
    return snapshot


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, epilog=
        'Other sieve options (--B, --lp, --q-min, --q-max, --audit, etc.) are forwarded.')
    p.add_argument('n', nargs='?', help='decimal integer; may be omitted when resuming with --poly-file')
    p.add_argument('--poly-file', type=Path)
    p.add_argument('--poly-seconds', type=int, default=300,
                   help='CADO polynomial-search budget for a new large job without --poly-file')
    p.add_argument('--relation-dir', type=Path)
    p.add_argument('--work-dir', type=Path, help='default: <relation-dir>.work')
    p.add_argument('--write-poly', type=Path)
    p.add_argument('--sieve-only', action='store_true', help='save relations and stop before filtering')
    p.add_argument('--sieve-backend', choices=('auto', 'native', 'cognition'), default='auto',
                   help='auto uses Cognition for inputs above 150 decimal digits')
    p.add_argument('--sieve-qrange', type=int,
                   help='special-q interval per Cognition shard (default 1000)')
    p.add_argument('--tiles', '--tiles-per-round', dest='tiles', type=int,
                   help='tiles per collection round; in --sieve-only mode, total tile budget')
    p.add_argument('--max-tiles', type=int, default=0, help='total tile limit for factorization; 0=unlimited')
    p.add_argument('--log-every', type=int, default=10,
                   help='progress every N processed tiles (default 10; 0 disables progress)')
    p.add_argument('--threads', type=int, default=os.cpu_count() or 1,
                   help='Python import workers and CADO threads; default: all logical CPUs')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--plan', action='store_true')
    p.add_argument('--filter-only', action='store_true')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--recheck-imported', action='store_true', help='rehash already imported source shards')
    p.add_argument('--verify-relations', action='store_true',
                   help='fully recheck newly imported relations (for external data/audit)')
    finish.add_cado_options(p)
    p.add_argument('--gpu-binary', type=Path, help=argparse.SUPPRESS)  # legacy finish spelling
    p.add_argument('--native', action='store_true', help=argparse.SUPPRESS)
    args, other = p.parse_known_args(argv)
    finish.resolve_cado_options(args, p)
    if args.threads < 1 or args.poly_seconds < 1 or (args.sieve_qrange is not None and args.sieve_qrange < 1) or args.max_tiles < 0 or args.log_every < 0 or (args.tiles is not None and args.tiles < 0):
        p.error('threads and poly-seconds must be positive; tiles, max-tiles and log-every must be nonnegative')
    if args.sieve_only and (args.filter_only or args.prepare_only):
        p.error('--sieve-only cannot be combined with --filter-only/--prepare-only')
    base = Path(os.environ.get('BUILD_WORKING_DIRECTORY', os.getcwd()))
    for key in ('poly_file', 'relation_dir', 'work_dir', 'write_poly', 'gpu_binary'):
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


def main(argv=None):
    args, other, base = parse_args(sys.argv[1:] if argv is None else argv)
    backend = native_binary()
    cmd = [backend, args.n, *other, '--log-every', str(args.log_every)]
    if args.poly_file:
        cmd += ['--poly-file', str(args.poly_file)]
    if args.cpu:
        cmd.append('--cpu')
    if args.write_poly:
        cmd += ['--write-poly', str(args.write_poly)]
    # Small ordinary inputs keep the native E2E; large jobs use scalable CADO
    # postprocessing. Explicit raw collection always has the same semantics.
    n = int(args.n)
    large_sieve = (args.sieve_backend == 'cognition' or
                   (args.sieve_backend == 'auto' and len(str(n)) > 150))
    if large_sieve and not (args.plan or args.native or n % 2 == 0 or math.isqrt(n) ** 2 == n):
        from tools import large_sieve as cognition_sieve
        return cognition_sieve.main(args, other, backend, base)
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
    batch = args.tiles or 10000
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
                settings = json.loads(subprocess.check_output([backend, args.n, *other, '--settings'], text=True))
                args.poly_file = polyselect.select(n, args.work_dir / 'polyselect', settings, backend,
                                                  image=args.image, threads=args.threads,
                                                  seconds=args.poly_seconds)
                cmd += ['--poly-file', str(args.poly_file)]
            else:
                args.poly_file = args.write_poly or snapshot
                cmd += ['--write-poly', str(args.poly_file)]
                generated_polynomial = True
        if not generated_polynomial:
            args.poly_file = save_job_polynomial(args.poly_file, snapshot)
            cmd[cmd.index('--poly-file') + 1] = str(args.poly_file)
        if settings is None:
            settings = json.loads(subprocess.check_output([backend, args.n, *other, '--settings'], text=True))
        wanted = finish.relation_target(settings)
        finish.log_message(f'initial raw relation target={wanted}; filtering determines sufficiency')
        result = subprocess.run(cmd + ['--sieve-only', '--relation-dir', str(args.relation_dir),
                                       '--tiles', str(args.max_tiles), '--relations-target', str(wanted)])
        if result.returncode or not manifest.exists():
            # Native pre-processing may already have printed verified factors.
            return result.returncode
    elif args.poly_file is None:
        args.poly_file = recover_job_polynomial(args.relation_dir, args.work_dir, n)
    job = finish.read_job(args.relation_dir, args.poly_file)
    if job['n'] != int(args.n):
        raise ValueError('N does not match the relation manifest')
    # Validate explicit sieve overrides against the persisted job, and carry
    # audit options into every subsequent collection round.
    native_options = other + ['--log-every', str(args.log_every)] + (['--cpu'] if args.cpu else [])
    if other:
        check = argparse.Namespace(gpu_binary=backend, poly_file=args.poly_file,
                                   relation_dir=args.relation_dir, native_options=native_options)
        finish.collect(check, job, 1)
    opts = ['--poly-file', str(args.poly_file), '--relation-dir', str(args.relation_dir),
            '--work-dir', str(args.work_dir), '--threads', str(args.threads), '--image', args.image,
            '--cado-backend', args.cado_backend, '--cado-gpus', args.cado_gpus, '--cado-mpi', args.cado_mpi,
            '--cado-lingen', args.cado_lingen,
            '--tiles-per-round', str(batch), '--max-tiles', str(args.max_tiles)]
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
    elif not args.cpu:
        opts += ['--gpu-binary', str(args.gpu_binary or backend)]
    return finish.main(opts, native_options=native_options)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, sqlite3.Error, subprocess.SubprocessError) as error:
        finish.log_message(f'error: {error}')
        sys.exit(2)
