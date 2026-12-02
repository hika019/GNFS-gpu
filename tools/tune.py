#!/usr/bin/env python3
"""Benchmark the same sieve region and compare large-prime bounds on a job.

Keeps the source job untouched. Reports measured throughput and large-prime
support statistics; --filter also runs the real CADO singleton purge. Small
samples cannot predict the number of relations needed for factorization.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

if not __package__:
    # Direct script execution puts tools/ on sys.path. Import finish within its
    # package so its relative imports work, including outside the repository cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.finish import FIELDS, atomic_json, cado_command, prepare, read_job, run_cado


def relation_stats(directory, bound):
    seen, ideals, digest = set(), Counter(), hashlib.sha256()
    raw, smooth, parity_free = 0, 0, 0
    for path in sorted(directory.glob('tile-*.rels'), key=lambda p: int(p.stem[5:])):
        rows = [line.strip() for line in path.read_text().splitlines() if not line.startswith('#')]
        for line in sorted(rows):
            digest.update((line + '\n').encode('ascii'))
            raw += 1
            ab, rat, alg = line.split(':')
            a, b = map(int, ab.split(','))
            if (a, b) in seen:
                continue
            seen.add((a, b))
            full_smooth, odd_count = True, 0
            for side, text in enumerate((rat, alg)):
                factors = Counter(int(p, 16) for p in text.split(',') if p)
                for p, count in factors.items():
                    if p <= bound:
                        continue
                    full_smooth = False
                    if count % 2:
                        # Algebraic columns are prime ideals, not just primes.
                        root = (a * pow(b, -1, p)) % p if side and b % p else (p if side else 0)
                        ideals[side, p, root] += 1
                        odd_count += 1
            smooth += full_smooth
            parity_free += odd_count == 0
    singleton = sum(count == 1 for count in ideals.values())
    return dict(raw_reports=raw, unique_relations=len(seen), relation_sha256=digest.hexdigest(),
                full_smooth_relations=smooth, no_large_prime_parity_relations=parity_free,
                large_prime_ideals=len(ideals), singleton_large_prime_ideals=singleton,
                singleton_ideal_fraction=singleton / len(ideals) if ideals else 0,
                large_prime_occurrences=sum(ideals.values()))


def command(binary, n, poly, directory, job, tiles):
    cmd = [str(binary), str(n), '--poly-file', str(poly), '--relation-dir', str(directory),
           '--sieve-only', '--tiles', str(tiles)]
    for field in FIELDS:
        value = job[field]
        if field == 'all':
            if value:
                cmd.append('--all')
        elif field == 'q':
            if value or not job['q_min']:
                cmd += ['--q', str(value)]
        elif field not in ('q_min', 'q_max') or value:
            cmd += ['--' + field.replace('_', '-'), str(value)]
    return cmd


def run_sample(binary, poly, directory, job, tiles, env):
    if directory.exists():
        raise ValueError(f'benchmark directory already exists: {directory}; use a new --work-dir')
    directory.mkdir(parents=True)
    logfile = directory / 'sieve.log'
    started = time.perf_counter()
    with logfile.open('w', encoding='utf-8') as log:
        subprocess.run(command(binary, job['n'], poly, directory, job, tiles),
                       stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    process_seconds = time.perf_counter() - started
    text = logfile.read_text()
    wall = re.search(r'time backend_seconds=([\d.e+-]+) host_seconds=([\d.e+-]+) wall_seconds=([\d.e+-]+)', text)
    fb = re.search(r'factor base:.* seconds=([\d.e+-]+)', text)
    if not wall or not fb:
        raise ValueError(f'incomplete sieve timing: {logfile}')
    stats = relation_stats(directory, job['B'])
    stats.update(process_seconds=process_seconds, setup_seconds=float(fb[1]),
                 backend_seconds=float(wall[1]), sieve_seconds=float(wall[3]))
    stats['unique_per_sieve_second'] = stats['unique_relations'] / float(wall[3])
    stats['unique_per_process_second'] = stats['unique_relations'] / process_seconds
    stats['full_smooth_per_sieve_second'] = stats['full_smooth_relations'] / float(wall[3])
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--baseline-binary', type=Path)
    p.add_argument('--poly-file', type=Path, required=True)
    p.add_argument('--reference-dir', type=Path, required=True)
    p.add_argument('--work-dir', type=Path, required=True)
    p.add_argument('--tiles', type=int, default=220)
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--q-min', type=int)
    p.add_argument('--q-max', type=int)
    p.add_argument('--lp-values', type=int, nargs='+', help='defaults: current lp, lp/2, lp/4')
    p.add_argument('--filter', action='store_true', help='also measure real CADO purge for each bound')
    p.add_argument('--image', default='cado-nfs-local')
    p.add_argument('--threads', type=int, default=os.cpu_count() or 1)
    args = p.parse_args()
    if min(args.tiles, args.repeat, args.threads) < 1:
        p.error('tiles, repeat, threads must be positive')
    for key in ('binary', 'baseline_binary', 'poly_file', 'reference_dir', 'work_dir'):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).resolve())
    job = read_job(args.reference_dir, args.poly_file)
    if args.q_min is not None:
        job.update(q=0, q_min=args.q_min)
    if args.q_max is not None:
        job['q_max'] = args.q_max
    bounds = args.lp_values or [job['lp'], max(job['B'], job['lp'] // 2), max(job['B'], job['lp'] // 4)]
    if any(not job['B'] <= lp <= 0xffffffff for lp in bounds):
        p.error('lp values must fit uint32 and be >= B')
    args.work_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop('GNFS_PROFILE', None)
    env['GNFS_NVRTC_CACHE'] = str(args.work_dir / 'nvrtc-cache')
    records, summaries = [], []
    # Warm compilation/cubin caches separately. These runs are not measurements.
    for name, binary in [('after', args.binary)] + ([('before', args.baseline_binary)] if args.baseline_binary else []):
        run_sample(binary, args.poly_file, args.work_dir / ('warm-' + name), job, 1, env)
    for lp in dict.fromkeys(bounds):
        current = dict(job, lp=lp)
        if job['rho'] == int(max(1000, min(1 << 24, 8 * math.sqrt(job['lp'])))):
            current['rho'] = int(max(1000, min(1 << 24, 8 * math.sqrt(lp))))
        variants = [('after', args.binary)]
        if args.baseline_binary and lp == job['lp']:
            variants += [('before', args.baseline_binary)]
        first_directory = None
        for repeat in range(args.repeat):
            for name, binary in variants if repeat % 2 == 0 else list(reversed(variants)):
                directory = args.work_dir / f'lp-{lp}-{name}-{repeat}'
                stats = run_sample(binary, args.poly_file, directory, current, args.tiles, env)
                stats.update(lp=lp, variant=name, repeat=repeat)
                records.append(stats)
                if first_directory is None and name == 'after':
                    first_directory = directory
                print(json.dumps(stats), flush=True)
                atomic_json(args.work_dir / 'measurements.json', records)
        for name, _ in variants:
            runs = [r for r in records if r['lp'] == lp and r['variant'] == name]
            if len({r['relation_sha256'] for r in runs}) != 1:
                raise ValueError('relation output changed across repeated identical runs')
            summary = dict(runs[0])
            summary.pop('repeat')
            summary['repeats'] = len(runs)
            for key in ('process_seconds', 'setup_seconds', 'backend_seconds', 'sieve_seconds',
                        'unique_per_sieve_second', 'unique_per_process_second',
                        'full_smooth_per_sieve_second'):
                summary[key] = statistics.median(r[key] for r in runs)
            summaries.append(summary)
        if args.baseline_binary and lp == job['lp']:
            if len({r['relation_sha256'] for r in records if r['lp'] == lp}) != 1:
                raise ValueError('optimization changed the relation set')
        if args.filter:
            actual = read_job(first_directory, args.poly_file)
            work = args.work_dir / f'filter-lp-{lp}'
            work.mkdir()
            (work / 'job.poly').write_bytes(args.poly_file.read_bytes())
            _, qnext = prepare(first_directory, work, actual, args.threads)
            cargs = argparse.Namespace(work_dir=work, image=args.image, threads=args.threads,
                                      gpu_binary=None, filter_only=True)
            run_cado(cado_command(cargs, actual, qnext), work / 'finish.log', actual['n'])
            summaries[-len(variants)]['cado_filter'] = json.loads((work / 'filtering.json').read_text())
        atomic_json(args.work_dir / 'summary.json', summaries)
    print(f'results: {args.work_dir / "summary.json"}', flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as error:
        print(f'error: {error}', file=sys.stderr)
        sys.exit(2)
