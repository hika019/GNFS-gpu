"""Repeat one native command and record environment, timings, memory and relation output.

Usage: bench.py --out DIR [--runs 3] [--label warm] -- gnfs_native N ... --relation-dir {rels}

Each run gets a fresh DIR/run-<i>/rels substituted for {rels}. Results go to
DIR/bench.json (manifest, runs, median/min/max per numeric metric) and DIR/bench.csv.
Standard library only.
"""
import argparse
import csv
import ctypes
import datetime
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

STAMP = re.compile(r'^\[[^\]]*\] ')
PAIR = re.compile(r'([A-Za-z_][\w-]*)=(\S+)')
# Progress-line counters summed over the whole run.
PROGRESS = ('batch_tiles', 'points', 'residual_candidates', 'rejected', 'gpu_cofactor_sides',
            'gpu_rejected_sides', 'cpu_cofactor_sides', 'verified')


def number(text):
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def parse_log(text):
    """Fields of the native stderr log that describe one run."""
    out = {}
    sums = dict.fromkeys(PROGRESS, 0)
    lines = 0
    for line in text.splitlines():
        line = STAMP.sub('', line.strip())
        fields = dict(PAIR.findall(line))
        if line.startswith('factor base:'):
            out['fb_rational'] = int(fields['rational'])
            out['fb_algebraic'] = int(fields['algebraic'])
            out['fb_seconds'] = float(fields['seconds'])
            for key in ('fb_hash0', 'fb_hash1'):
                if key in fields:
                    out[key] = fields[key]
        elif line.startswith('time backend_seconds='):
            for key in ('backend_seconds', 'host_seconds', 'wall_seconds', 'progress_log_seconds'):
                out[key] = float(fields[key])
        elif line.startswith('gpu_memory '):
            out.update({'gpu_memory_' + k: number(v) for k, v in fields.items()})
        elif line.startswith('sieve-only:'):
            out['new_relations'] = int(fields['relations'])
            out['duplicates_skipped'] = int(fields['duplicates_skipped'])
            if 'dedup' in fields:
                out['dedup'] = fields['dedup']
        elif line.startswith('tile=') and 'batch_tiles' in fields:
            lines += 1
            for key in PROGRESS:
                sums[key] += int(fields[key])
    if lines:
        out['progress_lines'] = lines
        out.update({'progress_' + k: v for k, v in sums.items()})
    return out


def relation_stats(directory):
    """Raw count, distinct canonical (a,b), SHA-256 of the sorted distinct keys, shard bytes."""
    raw, keys, size, tiles = 0, set(), 0, 0
    for shard in sorted(Path(directory).glob('tile-*.rels')):
        tiles += 1
        size += shard.stat().st_size
        with shard.open('r', encoding='ascii') as source:
            for line in source:
                if not line.strip() or line.startswith('#'):
                    continue
                a, b = map(int, line.split(':', 1)[0].split(','))
                if b < 0:
                    a, b = -a, -b
                keys.add((a, b))
                raw += 1
    digest = hashlib.sha256()
    for a, b in sorted(keys):
        digest.update(f'{a},{b}\n'.encode())
    return {'tiles': tiles, 'raw_relations': raw, 'unique_relations': len(keys),
            'unique_sha256': digest.hexdigest(), 'shard_bytes': size}


def summarize(runs):
    """median/min/max of each metric that is numeric in every run."""
    stats = {}
    for key in runs[0]:
        if key == 'run':
            continue
        values = [r.get(key) for r in runs]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            stats[key] = {'median': statistics.median(values), 'min': min(values),
                          'max': max(values), 'n': len(values)}
    return stats


def output(command):
    try:
        return subprocess.run(command, text=True, capture_output=True, timeout=30, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_model():
    if sys.platform == 'win32':
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        except OSError:
            return platform.processor()
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def total_ram():
    if sys.platform == 'win32':
        class Status(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                        ('total_phys', ctypes.c_ulonglong), ('avail_phys', ctypes.c_ulonglong),
                        ('total_page', ctypes.c_ulonglong), ('avail_page', ctypes.c_ulonglong),
                        ('total_virtual', ctypes.c_ulonglong), ('avail_virtual', ctypes.c_ulonglong),
                        ('avail_extended', ctypes.c_ulonglong)]
        status = Status()
        status.length = ctypes.sizeof(Status)
        return status.total_phys if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
    try:
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    except (ValueError, OSError, AttributeError):
        return None


def gpus():
    text = output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'])
    if not text:
        return []
    return [dict(zip(('name', 'driver', 'memory_total'), (x.strip() for x in line.split(','))))
            for line in text.splitlines()]


def manifest(repo, command, label):
    sha = output(['git', '-C', str(repo), 'rev-parse', 'HEAD'])
    status = output(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'])
    return {'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
            'git_commit': sha, 'git_dirty': None if status is None else bool(status),
            'os': platform.platform(), 'python': platform.python_version(),
            'cpu': cpu_model(), 'cpu_threads': os.cpu_count(), 'ram_bytes': total_ram(),
            'gpus': gpus(), 'argv': command, 'label': label,
            'env': {k: v for k, v in sorted(os.environ.items()) if k.startswith('GNFS_')}}


class Counters(ctypes.Structure):
    _fields_ = [('cb', ctypes.c_ulong), ('page_faults', ctypes.c_ulong),
                ('peak_working_set', ctypes.c_size_t), ('working_set', ctypes.c_size_t),
                ('peak_paged_pool', ctypes.c_size_t), ('paged_pool', ctypes.c_size_t),
                ('peak_nonpaged_pool', ctypes.c_size_t), ('nonpaged_pool', ctypes.c_size_t),
                ('pagefile', ctypes.c_size_t), ('peak_pagefile', ctypes.c_size_t)]


def peak_rss(process=None):
    """Windows lifetime peak working set; None when this API is unavailable."""
    if sys.platform != 'win32':
        return None
    if process is not None and not isinstance(getattr(process, '_handle', None), int):
        return None
    handle = ctypes.c_void_p(int(process._handle)) if process is not None else ctypes.c_void_p(-1)
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    ok = ctypes.windll.kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    return counters.peak_working_set if ok else None


def execute(command, stdout, stderr):
    """Run to completion; return (exit code, wall seconds, child peak RSS bytes or None)."""
    start = time.perf_counter()
    with open(stdout, 'wb') as out, open(stderr, 'wb') as err:
        process = subprocess.Popen(command, stdout=out, stderr=err)
        if sys.platform == 'win32':
            # Read the counters through Popen's process handle after exit, before it is closed.
            while process.poll() is None:
                time.sleep(0.01)
            wall = time.perf_counter() - start
            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            ok = ctypes.windll.kernel32.K32GetProcessMemoryInfo(
                ctypes.c_void_p(int(process._handle)), ctypes.byref(counters), counters.cb)
            return process.returncode, wall, counters.peak_working_set if ok else None
        # wait4 reports this child's own ru_maxrss (KiB on Linux).
        _, status, usage = os.wait4(process.pid, 0)
        wall = time.perf_counter() - start
        process.returncode = os.waitstatus_to_exitcode(status)
        return process.returncode, wall, usage.ru_maxrss * 1024


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--label', default='unspecified', help='e.g. NVRTC cache warm/cold')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or args.runs < 1:
        parser.error('a command and --runs >= 1 are required')
    base = Path(os.environ.get('BUILD_WORKING_DIRECTORY', os.getcwd()))
    out = args.out if args.out.is_absolute() else base / args.out
    for i in range(1, args.runs + 1):
        if (out / f'run-{i}').exists():
            raise SystemExit(f'{out / f"run-{i}"} exists; use a new --out directory')
    os.chdir(base)
    if Path(command[0]).is_file():  # CreateProcess does not resolve every relative form
        command = [str(Path(command[0]).resolve())] + command[1:]
    out.mkdir(parents=True, exist_ok=True)
    info = manifest(base, command, args.label)
    runs = []
    for i in range(1, args.runs + 1):
        folder = out / f'run-{i}'
        folder.mkdir()
        rels = folder / 'rels'
        argv_i = [str(rels) if part == '{rels}' else part for part in command]
        code, wall, peak = execute(argv_i, folder / 'stdout.txt', folder / 'stderr.log')
        record = {'run': i, 'exit_code': code, 'process_wall_seconds': wall, 'peak_rss_bytes': peak}
        record.update(parse_log((folder / 'stderr.log').read_text(encoding='utf-8', errors='replace')))
        if '{rels}' in command and rels.is_dir():
            record.update(relation_stats(rels))
        runs.append(record)
        print(json.dumps(record), flush=True)
        if code:
            break
    result = {'manifest': info, 'runs': runs, 'stats': summarize(runs)}
    (out / 'bench.json').write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    keys = list(dict.fromkeys(k for r in runs for k in r))
    with (out / 'bench.csv').open('w', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fieldnames=keys)
        writer.writeheader()
        writer.writerows(runs)
        for name in ('median', 'min', 'max'):
            writer.writerow({k: (result['stats'][k][name] if k in result['stats'] else '') for k in keys} | {'run': name})
    if runs[-1]['exit_code']:
        raise SystemExit(f'run {len(runs)} exited with {runs[-1]["exit_code"]}; see {out}')
    return result


if __name__ == '__main__':
    main()
