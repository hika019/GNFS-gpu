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
import tempfile
import threading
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
    kernels = []
    for line in text.splitlines():
        line = STAMP.sub('', line.strip())
        fields = dict(PAIR.findall(line))
        if line.startswith('factor base:'):
            out['fb_rational'] = int(fields['rational'])
            out['fb_algebraic'] = int(fields['algebraic'])
            out['fb_seconds'] = float(fields['seconds'])
            if 'fb_cache' in fields:
                out['fb_cache'] = fields['fb_cache']
            if 'fb_setup_seconds' in fields:
                out['fb_setup_seconds'] = float(fields['fb_setup_seconds'])
            for key in ('fb_hash0', 'fb_hash1'):
                if key in fields:
                    out[key] = fields[key]
        elif line.startswith('stage_rss ') and 'stage' in fields:
            stage_name = fields['stage']
            if 'current_rss_bytes' in fields:
                out[f'stage_rss_{stage_name}_current_bytes'] = int(fields['current_rss_bytes'])
            if 'peak_rss_bytes' in fields:
                out[f'stage_rss_{stage_name}_peak_bytes'] = int(fields['peak_rss_bytes'])
        elif line.startswith('time backend_seconds='):
            for key in ('backend_seconds', 'host_seconds', 'wall_seconds', 'progress_log_seconds',
                        'verify_seconds', 'commit_seconds', 'queue_wait_seconds', 'host_other_seconds',
                        'async_writer_seconds'):
                if key in fields:
                    out[key] = float(fields[key])
            for key in ('async_writer_queue_peak', 'out_of_order_completions',
                        'reorder_queue_peak', 'proactive_splits'):
                if key in fields:
                    out[key] = int(fields[key])
        elif line.startswith('budget_scheduler '):
            out.update({'budget_scheduler_' + k: number(v) for k, v in fields.items()})
        elif line.startswith('staged_dataflow '):
            out.update({'staged_dataflow_' + k: (v if k == 'mode' else number(v))
                        for k, v in fields.items()})
        elif line.startswith('nvrtc '):
            out['nvrtc_cache'] = fields['cache']
            for key in ('compile_seconds', 'setup_seconds'):
                out['nvrtc_' + key] = out.get('nvrtc_' + key, 0) + float(fields[key])
        elif line.startswith('kernel_timing '):
            out.update({'gpu_timing_' + k: number(v) for k, v in fields.items()})
        elif line.startswith('kernel_time '):
            kernels.append({k: number(v) if k not in ('stage', 'kernel') else v for k, v in fields.items()})
        elif line.startswith('gpu_memory '):
            out.update({'gpu_memory_' + k: number(v) for k, v in fields.items()})
        elif line.startswith('gpu_dispatch '):
            out.update({'gpu_dispatch_' + k: number(v) for k,v in fields.items()})
        elif line.startswith('gpu_pool '):
            out.update({'gpu_pool_' + k: number(v) for k, v in fields.items()})
        elif line.startswith('gpu_pool_group '):
            out.setdefault('gpu_pool_groups', []).append({k: number(v) if k not in ('purpose', 'stream') else v for k,v in fields.items()})
        elif line.startswith('entry_sharing '):
            out.update({'entry_sharing_' + k: int(v) for k, v in fields.items()})
        elif line.startswith('cofactor_compaction '):
            out.update({'cofactor_compaction_' + k: int(v) for k, v in fields.items()})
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
    if kernels:
        out['kernel_times'] = kernels
        out['gpu_event_sum_ms'] = sum(k['sample_ms'] for k in kernels)
        out['gpu_estimated_sum_ms'] = sum(k['estimated_ms'] for k in kernels)
        out['gpu_sample_max_ms'] = max(k['max_ms'] for k in kernels)
        out['gpu_timing_samples'] = sum(k['samples'] for k in kernels)
        out['gpu_timing_dropped'] = sum(k['dropped'] for k in kernels)
        for stage in sorted({k['stage'] for k in kernels}):
            total = sum(k['estimated_ms'] for k in kernels if k['stage'] == stage)
            out['gpu_stage_' + stage + '_ms'] = total
            out['gpu_stage_' + stage + '_work_share'] = total / out['gpu_estimated_sum_ms'] if out['gpu_estimated_sum_ms'] else 0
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
    fields = ('name', 'driver_version', 'memory.total', 'memory.used', 'utilization.gpu',
              'temperature.gpu', 'clocks.current.sm', 'power.draw', 'driver_model.current')
    text = output(['nvidia-smi', '--query-gpu=' + ','.join(fields), '--format=csv,noheader'])
    if not text:
        return []
    devices = [dict(zip(fields, (x.strip() for x in line.split(',')))) for line in text.splitlines()]
    for device in devices:
        device.update(driver=device['driver_version'], memory_total=device['memory.total'])
    return devices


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


def process_rss_bytes(process=None):
    """Return (current_rss_bytes, peak_rss_bytes) for current or given process, or (None, None)."""
    if sys.platform == 'win32':
        if process is not None and not isinstance(getattr(process, '_handle', None), int):
            return None, None
        handle = ctypes.c_void_p(int(process._handle)) if process is not None else ctypes.c_void_p(-1)
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        ok = ctypes.windll.kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            return None, None
        return int(counters.working_set), int(counters.peak_working_set)
    if process is not None:
        return None, None
    current, peak = None, None
    status_path = Path('/proc/self/status')
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding='utf-8', errors='replace').splitlines():
                if line.startswith('VmRSS:'):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        current = int(parts[1]) * 1024
                elif line.startswith('VmHWM:'):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        peak = int(parts[1]) * 1024
        except OSError:
            pass
    if peak is None:
        try:
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak = int(rss if sys.platform == 'darwin' else rss * 1024)
        except (ImportError, OSError):
            pass
    return current, peak


def peak_rss(process=None):
    """Lifetime peak working set / RSS bytes; None when unavailable."""
    _, peak = process_rss_bytes(process)
    return peak


def locate_wddm_memory_script():
    """Locate tools/wddm_memory.ps1 via module path, runfiles, or workspace relative path."""
    candidates = [
        Path(__file__).resolve().parent / 'wddm_memory.ps1',
        Path('tools/wddm_memory.ps1'),
    ]
    runfiles_dir = os.environ.get('RUNFILES_DIR')
    if runfiles_dir:
        candidates.append(Path(runfiles_dir) / '_main' / 'tools' / 'wddm_memory.ps1')
    manifest_file = os.environ.get('RUNFILES_MANIFEST_FILE')
    if manifest_file and Path(manifest_file).is_file():
        try:
            for line in Path(manifest_file).read_text(encoding='utf-8', errors='replace').splitlines():
                if ' ' not in line:
                    continue
                key, val = line.split(' ', 1)
                if key.endswith('/tools/wddm_memory.ps1') or key == 'tools/wddm_memory.ps1':
                    candidates.insert(0, Path(val.strip()))
        except OSError:
            pass
    for path in candidates:
        if path.is_file():
            return path.resolve()
    return None


def aggregate_process_vram_samples(samples, *, method):
    """Aggregate numeric byte samples into the standard process VRAM record."""
    valid = [int(v) for v in samples if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0]
    return {
        'process_vram_peak_bytes': max(valid) if valid else None,
        'process_vram_samples': len(valid),
        'process_vram_method': method,
        'process_vram_is_lifetime_upper_bound': False,
    }


def parse_wddm_process_vram_csv(path, pid=None):
    """Parse Dedicated Usage byte samples from wddm_memory.ps1 CSV output."""
    samples = []
    csv_path = Path(path)
    if not csv_path.is_file():
        return samples
    try:
        with csv_path.open('r', encoding='utf-8-sig', newline='') as source:
            for row in csv.DictReader(source):
                if pid is not None:
                    try:
                        if int(row.get('pid', '')) != int(pid):
                            continue
                    except ValueError:
                        continue
                raw = row.get('dedicated_usage_bytes')
                if raw is None:
                    continue
                try:
                    val = int(float(raw))
                except ValueError:
                    continue
                if val >= 0:
                    samples.append(val)
    except OSError:
        return samples
    return samples


def parse_nvml_compute_apps(text, pid):
    """Parse `nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits`."""
    total = 0
    matched = False
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 2:
            continue
        try:
            row_pid = int(parts[0])
            mib = float(parts[1])
        except ValueError:
            continue
        if row_pid == int(pid) and mib >= 0:
            total += int(mib * 1024 * 1024)
            matched = True
    return total if matched else None


def execute(command, stdout, stderr, env=None):
    """Run to completion; return (exit code, wall seconds, child peak RSS bytes or None)."""
    start = time.perf_counter()
    with open(stdout, 'wb') as out, open(stderr, 'wb') as err:
        process = subprocess.Popen(command, stdout=out, stderr=err, env=env)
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


def execute_with_vram_sampling(command, stdout, stderr, env=None, work_dir=None):
    """Run to completion while sampling child process VRAM.

    Returns (exit_code, wall_seconds, child_peak_rss_bytes, vram_metrics_dict).
    Never crashes if VRAM sampling fails or yields zero samples on short-lived processes.
    """
    method = 'pdh_sampled' if sys.platform == 'win32' else 'nvml_sampled'
    start = time.perf_counter()
    with open(stdout, 'wb') as out, open(stderr, 'wb') as err:
        process = subprocess.Popen(command, stdout=out, stderr=err, env=env)
        if sys.platform == 'win32':
            ps1 = locate_wddm_memory_script()
            sampler_proc = None
            tmp_ctx = None
            vram_dir = Path(work_dir) / 'vram' if work_dir is not None else None
            if vram_dir is not None:
                vram_dir.mkdir(parents=True, exist_ok=True)
            else:
                tmp_ctx = tempfile.TemporaryDirectory(prefix='gnfs-vram-')
                vram_dir = Path(tmp_ctx.name)
            try:
                status_path = vram_dir / 'status.json'
                if ps1 is not None:
                    status_path.write_text(
                        json.dumps({'active_pids': {'native': process.pid}, 'end_utc': None}),
                        encoding='utf-8',
                    )
                    deadline = (
                        datetime.datetime.now(datetime.timezone.utc)
                        + datetime.timedelta(hours=24)
                    ).isoformat()
                    try:
                        sampler_proc = subprocess.Popen(
                            ['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass',
                             '-File', str(ps1), '-RunDirectory', str(vram_dir),
                             '-DeadlineUtc', deadline],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                    except OSError:
                        sampler_proc = None
                while process.poll() is None:
                    time.sleep(0.01)
                wall = time.perf_counter() - start
                counters = Counters()
                counters.cb = ctypes.sizeof(Counters)
                ok = ctypes.windll.kernel32.K32GetProcessMemoryInfo(
                    ctypes.c_void_p(int(process._handle)), ctypes.byref(counters), counters.cb)
                peak = counters.peak_working_set if ok else None
                if sampler_proc is not None:
                    try:
                        status_path.write_text(
                            json.dumps({
                                'active_pids': {'native': process.pid},
                                'end_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            }),
                            encoding='utf-8',
                        )
                    except OSError:
                        pass
                    try:
                        sampler_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        sampler_proc.terminate()
                        try:
                            sampler_proc.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            sampler_proc.kill()
                            sampler_proc.wait()
                samples = parse_wddm_process_vram_csv(vram_dir / 'process-vram.csv', pid=process.pid)
                vram_info = aggregate_process_vram_samples(samples, method=method)
            finally:
                if tmp_ctx is not None:
                    tmp_ctx.cleanup()
            return process.returncode, wall, peak, vram_info

        # Linux / POSIX: background nvidia-smi compute-apps polling thread.
        stop_event = threading.Event()
        samples = []

        def _poll_nvml():
            while not stop_event.is_set():
                text = output([
                    'nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                    '--format=csv,noheader,nounits',
                ])
                if text:
                    val = parse_nvml_compute_apps(text, process.pid)
                    if val is not None:
                        samples.append(val)
                stop_event.wait(0.2)

        poller = threading.Thread(target=_poll_nvml, daemon=True)
        poller.start()
        try:
            _, status, usage = os.wait4(process.pid, 0)
            wall = time.perf_counter() - start
            process.returncode = os.waitstatus_to_exitcode(status)
            peak = usage.ru_maxrss * 1024
        finally:
            stop_event.set()
            poller.join(timeout=2.0)
        vram_info = aggregate_process_vram_samples(samples, method=method)
        return process.returncode, wall, peak, vram_info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--label', default='unspecified', help='e.g. NVRTC cache warm/cold')
    parser.add_argument('--cache-state', choices=('inherit', 'cold', 'warm'), default='inherit',
                        help='manage fresh NVRTC CUBIN caches; disable CUDA driver disk cache')
    parser.add_argument('--kernel-timing', choices=('inherit', 'off', 'on'), default='inherit')
    parser.add_argument('--sample-every', type=int, default=1)
    parser.add_argument('--warm-cache-dir', type=Path, help='share a controlled warm cache across paired runs')
    parser.add_argument('--sample-process-vram', action='store_true', default=False,
                        help='periodically sample child process VRAM (WDDM PDH / Linux NVML)')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or args.runs < 1 or args.sample_every < 1:
        parser.error('a command, --runs >= 1 and --sample-every >= 1 are required')
    if args.cache_state != 'inherit' and os.environ.get('GNFS_NVRTC'):
        parser.error('managed cache requires runfiles; unset GNFS_NVRTC (which disables CUBIN caching)')
    if args.warm_cache_dir and args.cache_state != 'warm':
        parser.error('--warm-cache-dir requires --cache-state warm')
    if (args.cache_state != 'inherit' or args.kernel_timing != 'inherit') and 'GNFS_PROFILE' in os.environ:
        parser.error('unset synchronous GNFS_PROFILE for timing studies')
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
    info.update(cache_state=args.cache_state, kernel_timing=args.kernel_timing,
                sample_every=args.sample_every, sample_process_vram=args.sample_process_vram)
    if Path(command[0]).is_file():
        with Path(command[0]).open('rb') as source:
            info['executable_sha256'] = hashlib.file_digest(source, 'sha256').hexdigest()
    info['input_files'] = {}
    for index, item in enumerate(command[:-1]):
        if item == '--poly-file':
            path = Path(command[index+1])
            info['input_files'][str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    env = dict(os.environ)
    if args.kernel_timing != 'inherit':
        env['GNFS_KERNEL_TIMING'] = '1' if args.kernel_timing == 'on' else '0'
        env['GNFS_KERNEL_SAMPLE_EVERY'] = str(args.sample_every)
    if args.cache_state != 'inherit':
        env['CUDA_CACHE_DISABLE'] = '1'
    if args.cache_state == 'warm':
        env['GNFS_NVRTC_CACHE'] = str((base / args.warm_cache_dir).resolve() if args.warm_cache_dir else out / 'cache' / 'warm')
        warmup = out / 'warmup'
        warmup.mkdir()
        argv_warm = [str(warmup / 'rels') if part == '{rels}' else part for part in command]
        code, wall, _ = execute(argv_warm, warmup / 'stdout.txt', warmup / 'stderr.log', env)
        info['warmup_wall_seconds'] = wall
        if code:
            raise SystemExit(f'warmup exited {code}; see {warmup}')
    runs = []
    for i in range(1, args.runs + 1):
        folder = out / f'run-{i}'
        folder.mkdir()
        rels = folder / 'rels'
        argv_i = [str(rels) if part == '{rels}' else part for part in command]
        if args.cache_state == 'cold':
            env['GNFS_NVRTC_CACHE'] = str(out / 'cache' / f'run-{i}')
        if args.sample_process_vram:
            code, wall, peak, vram_info = execute_with_vram_sampling(
                argv_i, folder / 'stdout.txt', folder / 'stderr.log', env, work_dir=folder)
        else:
            code, wall, peak = execute(argv_i, folder / 'stdout.txt', folder / 'stderr.log', env)
            vram_info = None
        record = {'run': i, 'exit_code': code, 'process_wall_seconds': wall, 'peak_rss_bytes': peak}
        if vram_info is not None:
            record.update(vram_info)
        record['effective_env'] = {k: v for k, v in sorted(env.items()) if k.startswith('GNFS_') or k == 'CUDA_CACHE_DISABLE'}
        record.update(parse_log((folder / 'stderr.log').read_text(encoding='utf-8', errors='replace')))
        if '{rels}' in command and rels.is_dir():
            record.update(relation_stats(rels))
            if 'wall_seconds' in record and record['wall_seconds'] > 0:
                record['unique_relations_per_second'] = record['unique_relations'] / record['wall_seconds']
        expected = {'warm': 'hit', 'cold': 'miss'}.get(args.cache_state)
        if not code and expected and record.get('nvrtc_cache') != expected:
            raise SystemExit(f'expected NVRTC {expected}, got {record.get("nvrtc_cache")}; see {folder}')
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
        writer.writerows({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in runs)
        for name in ('median', 'min', 'max'):
            writer.writerow({k: (result['stats'][k][name] if k in result['stats'] else '') for k in keys} | {'run': name})
    if runs[-1]['exit_code']:
        raise SystemExit(f'run {len(runs)} exited with {runs[-1]["exit_code"]}; see {out}')
    return result


if __name__ == '__main__':
    main()
