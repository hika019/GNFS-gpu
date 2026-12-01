#!/usr/bin/env python3
"""Collect GNFS relations and finish the factorization through one command."""
import argparse
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile

from python.runfiles import runfiles
from tools import finish


def planning_binary():
    name = '_main/gnfs_cpu' + ('.exe' if os.name == 'nt' else '')
    resolved = runfiles.Create().Rlocation(name)
    if not resolved or not Path(resolved).is_file():
        raise FileNotFoundError('polynomial planning helper missing; run bazel run //:gnfs')
    return str(Path(resolved).resolve())


def save_job_polynomial(source, snapshot):
    """Publish the exact polynomial before collection can create a manifest."""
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


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, epilog=
        'All relation collection uses Cognition; --cpu uses its CPU implementation.')
    p.add_argument('n', nargs='?', help='decimal integer; may be omitted when resuming with --poly-file')
    p.add_argument('--poly-file', type=Path)
    p.add_argument('--poly-seconds', type=int, default=300,
                   help='CADO polynomial-search budget for a new large job without --poly-file')
    p.add_argument('--relation-dir', type=Path)
    p.add_argument('--work-dir', type=Path, help='default: <relation-dir>.work')
    p.add_argument('--write-poly', type=Path)
    p.add_argument('--sieve-only', action='store_true', help='save relations and stop before filtering')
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
    p.add_argument('--relations-target', type=int, default=0, help='new reports to collect in sieve-only mode; 0=unlimited')
    for option in ('B', 'lp', 'k', 'width', 'height', 'q', 'q-min', 'q-max', 'degree'):
        p.add_argument('--' + option, type=int)
    args = p.parse_args(argv)
    other = []
    for option in ('B', 'lp', 'k', 'width', 'height', 'q', 'q-min', 'q-max', 'degree'):
        value = getattr(args, option.replace('-', '_'))
        if value is not None:
            other += ['--' + option, str(value)]
    finish.resolve_cado_options(args, p)
    if args.threads < 1 or args.poly_seconds < 1 or (args.sieve_qrange is not None and args.sieve_qrange < 1) or args.relations_target < 0 or args.max_tiles < 0 or args.log_every < 0 or (args.tiles is not None and args.tiles < 0):
        p.error('threads and poly-seconds must be positive; tiles, max-tiles and log-every must be nonnegative')
    if args.sieve_only and (args.filter_only or args.prepare_only):
        p.error('--sieve-only cannot be combined with --filter-only/--prepare-only')
    if args.relations_target and not args.sieve_only:
        p.error('--relations-target requires --sieve-only')
    base = Path(os.environ.get('BUILD_WORKING_DIRECTORY', os.getcwd()))
    for key in ('poly_file', 'relation_dir', 'work_dir', 'write_poly'):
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
    args, options, base = parse_args(sys.argv[1:] if argv is None else argv)
    n = int(args.n)
    # Trivial arithmetic does not invoke a second GNFS implementation.
    divisor = 2 if n % 2 == 0 else math.isqrt(n)
    if n % 2 == 0 or divisor * divisor == n:
        print(f'factor {divisor} {n // divisor}', flush=True)
        return 0
    backend = planning_binary()
    from tools import large_sieve
    return large_sieve.main(args, options, backend, base)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, sqlite3.Error, subprocess.SubprocessError) as error:
        finish.log_message(f'error: {error}')
        sys.exit(2)
