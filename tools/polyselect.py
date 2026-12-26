"""Bounded CADO polynomial selection, with independently checked common roots."""
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid

from .bench import peak_rss
from .finish import _measure_dir_bytes, atomic_json, log_message

_STAGE_PEAK_RSS_BYTES = {}
_DOCKER_MEM_RE = re.compile(r'^\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?i?B)\b', re.I)
_MEM_MULTIPLIERS = {
    'b': 1,
    'kb': 1000,
    'kib': 1024,
    'mb': 1000 ** 2,
    'mib': 1024 ** 2,
    'gb': 1000 ** 3,
    'gib': 1024 ** 3,
    'tb': 1000 ** 4,
    'tib': 1024 ** 4,
}


def parse_docker_mem_bytes(text):
    """Parse the usage side of `docker stats --format '{{.MemUsage}}'` into bytes."""
    if not text:
        return None
    head = str(text).split('/', 1)[0].strip()
    match = _DOCKER_MEM_RE.match(head)
    if not match:
        return None
    unit = match.group(2).lower()
    mult = _MEM_MULTIPLIERS.get(unit)
    if mult is None:
        return None
    return int(float(match.group(1)) * mult)


def _sample_docker_container_memory(container):
    """Read Linux cgroup peak memory inside a running container, falling back to `docker stats`."""
    try:
        out = subprocess.check_output(
            ['docker', 'exec', container, 'sh', '-c',
             'cat /sys/fs/cgroup/memory.peak 2>/dev/null || '
             'cat /sys/fs/cgroup/memory/memory.max_usage_in_bytes 2>/dev/null'],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        if out.isdigit():
            val = int(out)
            if val > 0:
                return val
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        out = subprocess.check_output(
            ['docker', 'stats', '--no-stream', '--format', '{{.MemUsage}}', container],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        return parse_docker_mem_bytes(out)
    except (OSError, subprocess.SubprocessError):
        return None


def validate(poly, n):
    """Reject truncated, nonprimitive or wrong-N candidates before GPU use."""
    if poly.get('n') != n or not all(k in poly for k in ('Y0', 'Y1')):
        raise ValueError('polynomial N/Y0/Y1 mismatch')
    degrees = [int(k[1:]) for k in poly if re.fullmatch(r'c\d+', k)]
    if not degrees or not 3 <= max(degrees) <= 64:
        raise ValueError('unsupported polynomial degree')
    degree = max(degrees)
    c = [poly.get(f'c{i}', 0) for i in range(degree + 1)]
    y0, y1 = poly['Y0'], poly['Y1']
    if not c[-1] or math.gcd(*c) != 1 or math.gcd(y0, y1) != 1 or math.gcd(y1, n) != 1:
        raise ValueError('nonprimitive or noninvertible polynomial')
    if c[-1] < 0:
        c = [-x for x in c]
    if y1 < 0:
        y0, y1 = -y0, -y1
    root = -y0 * pow(y1, -1, n) % n
    value = 0
    for coefficient in reversed(c):
        value = (value * root + coefficient) % n
    if value:
        raise ValueError('polynomial pair has no common root modulo N')
    skew = poly.get('skew', 1.0)
    if not math.isfinite(skew) or skew <= 0:
        raise ValueError('invalid skew')
    return dict(n=n, Y0=y0, Y1=y1, skew=skew,
                **{f'c{i}': x for i, x in enumerate(c)},
                exp_E=poly.get('exp_E'), murphy_E=poly.get('murphy_E'))


def parse_candidates(text, n):
    candidates, current = [], None

    def append():
        if current:
            try:
                candidates.append(validate(current, n))
            except ValueError:
                pass  # The final candidate can be interrupted by the time limit.

    for line in text.splitlines():
        if re.match(r'\s*#\s*n:', line):
            append()
            current = None  # commented input/best summaries are not new results
            continue
        match = re.fullmatch(r'\s*(n|Y0|Y1|c\d+|skew):\s*([-+\d.eE]+)\s*', line)
        if match:
            key, value = match.groups()
            if key == 'n':
                append()
                current = {}
            if current is not None:
                current[key] = float(value) if key == 'skew' else int(value)
        elif current is not None:
            match = re.search(r'# exp_E\s+([\d.eE+-]+).*skew\s+([\d.eE+-]+)', line)
            if match:
                current['exp_E'], current['skew'] = map(float, match.groups())
            match = re.search(r'MurphyE.*\)\s*=\s*([\d.eE+-]+)', line)
            if match:
                current['murphy_E'] = float(match[1])
    append()
    # Output summaries can repeat a candidate. Deduplicate by its actual pair.
    unique = {}
    for poly in candidates:
        key = render(poly)
        if key not in unique or (poly['murphy_E'] or 0) > (unique[key]['murphy_E'] or 0):
            unique[key] = poly
    return list(unique.values())


def render(poly):
    keys = ['n', 'Y0', 'Y1', 'skew'] + sorted(
        (k for k in poly if re.fullmatch(r'c\d+', k)), key=lambda k: int(k[1:]))
    return ''.join(f'{key}: {poly[key]}\n' for key in keys)


def cado_command(image, work, *command):
    return ['docker', 'run', '--rm', '--name', 'gnfs-poly-' + uuid.uuid4().hex[:12],
            '--hostname', 'buildkitsandbox', '--mount', f'type=bind,source={work},target=/work',
            image, *map(str, command)]


def stage(image, work, binary, options, seconds, logfile):
    # CADO's -maxtime is not a reliable hard deadline for all builds. Enforce
    # an external deadline, and line-buffer completed candidates for recovery.
    command = cado_command(image, work, 'timeout', '--kill-after=5', seconds, 'stdbuf', '-oL', '-eL',
                           '/cado/build/buildkitsandbox/polyselect/' + binary, *options)
    container = command[command.index('--name') + 1] if '--name' in command else None
    log_message(f'polyselect: {binary}, budget={seconds}s, log={logfile}')
    stop_poll = threading.Event()
    sampled_peaks = []

    def _poll():
        if not container:
            return
        while not stop_poll.is_set():
            val = _sample_docker_container_memory(container)
            if val is not None and val > 0:
                sampled_peaks.append(val)
            stop_poll.wait(0.5)

    with logfile.open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        poller = threading.Thread(target=_poll, daemon=True) if container else None
        if poller is not None:
            poller.start()
        try:
            rc = process.wait()
        except BaseException:
            if container:
                subprocess.run(['docker', 'stop', '-t', '5', container],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
            process.wait()
            raise
        finally:
            stop_poll.set()
            if poller is not None:
                poller.join(timeout=2.0)
        child_peak = peak_rss(process)
        peak = max(sampled_peaks) if sampled_peaks else child_peak
        _STAGE_PEAK_RSS_BYTES[str(logfile)] = peak
    if rc not in (0, 124, 137):
        raise RuntimeError(f'{binary} exited {rc}; see {logfile}')
    return rc


def parameters(n, image):
    image_id = subprocess.check_output(
        ['docker', 'image', 'inspect', '--format', '{{.Id}}', image], text=True).strip()
    script = r'''
import json,re,subprocess,sys
from pathlib import Path
digits=len(sys.argv[1])
files=[p for p in Path('/cado/parameters/factor').glob('params.c*') if re.fullmatch(r'params\.c\d+',p.name)]
path=min(files,key=lambda p:(abs(int(p.name[8:])-digits),int(p.name[8:])<digits))
values={}
for line in path.read_text().splitlines():
 line=line.split('#',1)[0]
 if '=' in line:
  key,value=map(str.strip,line.split('=',1)); values[key]=value
print(json.dumps(dict(file=str(path),values=values,revision=subprocess.check_output(['git','-C','/cado','rev-parse','HEAD'],text=True).strip())))
'''
    metadata = json.loads(subprocess.check_output(
        # CUDA images print a banner from their default entrypoint. This is a
        # machine-readable probe: run Python directly so stdout contains JSON.
        ['docker', 'run', '--rm', '--entrypoint', 'python3', image,
         '-c', script, str(n)], text=True))
    metadata['image_id'] = image_id
    return metadata


def select(n, work, settings, backend, image='cado-nfs-local', threads=1, seconds=300,
           seed=None, reuse_size_log=None, p_override=None):
    """Return the highest-scoring validated candidate under common E conditions.

    Every candidate is checked by the native irreducibility witness before use.
    Actual GPU throughput must still be benchmarked when replacing a saved pair.
    """
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if (work / 'selection.json').exists():
        saved = json.loads((work / 'selection.json').read_text())
        if saved['n'] != str(n) or saved['settings'] != settings:
            raise ValueError('polynomial selection cache belongs to different N/settings')
        candidate = work / saved['selected']
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != saved['selected_sha256']:
            raise ValueError('saved polynomial selection was modified')
        return candidate
    began = time.monotonic()
    metadata = parameters(n, image)
    values = metadata['values']
    def number(key, default):
        from decimal import Decimal
        return int(Decimal(values.get('tasks.polyselect.' + key, str(default))))
    size_log = work / 'size.log'
    _STAGE_PEAK_RSS_BYTES.pop(str(size_log), None)
    if reuse_size_log:
        size_log.write_bytes(Path(reuse_size_log).read_bytes())
        size_rc = None
        size_peak_rss = None
    else:
        size_rc = stage(image, work, 'polyselect', [
            '-n', n, '-degree', settings['degree'], '-P', p_override or number('P', 65000),
            '-admin', number('admin', 0), '-admax', number('admax', 38000),
            '-incr', number('incr', 210), '-nq', number('nq', 78125), '-t', threads],
            max(1, seconds * 2 // 5), size_log)
        size_peak_rss = _STAGE_PEAK_RSS_BYTES.pop(str(size_log), None)
    raw = parse_candidates(size_log.read_text(encoding='utf-8', errors='replace'), n)
    raw = sorted((p for p in raw if p['exp_E'] is not None), key=lambda p: p['exp_E'])[:8]
    inputs = []
    if seed:
        inputs += parse_candidates(Path(seed).read_text(encoding='utf-8'), n)
    inputs += raw
    if not inputs:
        raise RuntimeError(f'no valid size-optimized polynomial; increase --poly-seconds (see {size_log})')
    (work / 'root-input.poly').write_text('\n'.join(render(p) for p in inputs), encoding='utf-8')
    area = settings['width'] * settings['height'] * (settings.get('q') or settings['q_min'] or 1)
    root_log = work / 'root.log'
    _STAGE_PEAK_RSS_BYTES.pop(str(root_log), None)
    root_rc = stage(image, work, 'polyselect_ropt', [
        '-inputpolys', '/work/root-input.poly', '-t', threads, '-ropteffort', 8,
        '-area', area, '-Bf', settings['lp'], '-Bg', settings['lp']],
        max(1, seconds * 3 // 5), root_log)
    root_peak_rss = _STAGE_PEAK_RSS_BYTES.pop(str(root_log), None)
    ranked = sorted((p for p in parse_candidates(root_log.read_text(encoding='utf-8', errors='replace'), n)
                     if p['murphy_E'] is not None and p['murphy_E'] > 0),
                    key=lambda p: p['murphy_E'], reverse=True)
    accepted = []
    for i, poly in enumerate(ranked):
        path = work / f'candidate-{i}.poly'
        path.write_text(render(poly), encoding='utf-8')
        check = subprocess.run([str(backend), str(n), '--poly-file', str(path), '--plan'],
                               capture_output=True, text=True)
        if check.returncode == 0:
            accepted.append(dict(file=path.name, murphy_E=poly['murphy_E'],
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        else:
            (work / f'candidate-{i}.check.log').write_text(check.stderr, encoding='utf-8')
    if not accepted:
        raise RuntimeError(f'no root-optimized polynomial passed validation; see {root_log}')
    selected = accepted[0]
    stage_peaks = [v for v in (size_peak_rss, root_peak_rss) if isinstance(v, int) and v > 0]
    overall_peak_rss = max(stage_peaks) if stage_peaks else peak_rss()
    disk_bytes = _measure_dir_bytes(work)
    metadata.update(n=str(n), settings=settings, candidates=accepted,
                    size_log_sha256=hashlib.sha256(size_log.read_bytes()).hexdigest(),
                    size_log_reused=bool(reuse_size_log),
                    seed_sha256=hashlib.sha256(Path(seed).read_bytes()).hexdigest() if seed else None,
                    selected=selected['file'], selected_sha256=selected['sha256'],
                    size_exit_code=size_rc, root_exit_code=root_rc,
                    wall_seconds=time.monotonic() - began,
                    peak_rss_bytes=overall_peak_rss,
                    stage_peak_rss_bytes={'size': size_peak_rss, 'root': root_peak_rss},
                    disk_bytes=disk_bytes)
    atomic_json(work / 'selection.json', metadata)
    log_message(f'polyselect: selected MurphyE={selected["murphy_E"]:.6g}, {len(accepted)} valid candidates')
    return work / selected['file']
