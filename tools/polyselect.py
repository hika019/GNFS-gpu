"""Bounded CADO polynomial selection, with independently checked common roots."""
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

from .finish import atomic_json
from . import msieve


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


def parse_msieve_candidates(text, n):
    blocks = re.split(r'(?m)^# norm ', text)
    candidates = []
    for block in blocks[1:]:
        score = re.search(r' alpha [-+\d.eE]+ e ([-+\d.eE]+)', block.splitlines()[0])
        classic = f'n: {n}\n' + '\n'.join(block.splitlines()[1:])
        parsed = parse_candidates(classic, n)
        for poly in parsed:
            poly['murphy_E'] = float(score[1]) if score else 0.0
            candidates.append(poly)
    return candidates


def select(n, work, settings, backend, msieve_binary=None, threads=1, seconds=300):
    """Search with the bundled native backend; recover complete timed-out output."""
    msieve.preflight(n, settings['degree'])
    if not 4 <= settings['degree'] <= 6:
        raise ValueError('native polynomial search supports degree 4..6; import another pair with --poly-file')
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    cache = work / 'selection.json'
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved['n'] != str(n) or saved['settings'] != settings:
            raise ValueError('polynomial selection cache belongs to different N/settings')
        path = work / saved['selected']
        if hashlib.sha256(path.read_bytes()).hexdigest() != saved['selected_sha256']:
            raise ValueError('saved polynomial selection was modified')
        return path
    executable = msieve.binary(msieve_binary)
    began = time.monotonic()
    command = [str(executable), '-np', '-s', 'search', '-nf', 'best.fb',
               '-l', 'backend.log', '-t', str(threads), '-v', str(n),
               f'polydegree={settings["degree"]} poly_deadline={seconds}']
    print(f'polyselect: native Msieve budget={seconds}s work={work}', file=sys.stderr, flush=True)
    rc = msieve.run_process(command, work, work / 'search.log', timeout=seconds + 5)
    if rc not in (0, 124):
        raise RuntimeError(f'native polynomial search exited {rc}; see {work / "search.log"}')
    saved_polys = work / 'search.p'
    candidates = parse_msieve_candidates(saved_polys.read_text() if saved_polys.exists() else '', n)
    fb = work / 'best.fb'
    if fb.exists():
        classic = []
        for line in fb.read_text().splitlines():
            fields = line.split(maxsplit=1)
            if len(fields) != 2:
                continue
            key, value = fields
            key = {'N': 'n', 'SKEW': 'skew', 'R0': 'Y0', 'R1': 'Y1'}.get(key, key)
            if re.fullmatch(r'A\d+', key):
                key = 'c' + key[1:]
            classic.append(f'{key}: {value}')
        candidates += parse_candidates('\n'.join(classic), n)
    unique = {}
    for poly in candidates:
        key = render(poly)
        if key not in unique or (poly['murphy_E'] or 0) > (unique[key]['murphy_E'] or 0):
            unique[key] = poly
    ranked = sorted(unique.values(), key=lambda p: p['murphy_E'] or 0, reverse=True)
    accepted = []
    for i, poly in enumerate(ranked):
        path = work / f'candidate-{i}.poly'
        path.write_text(render(poly), encoding='ascii')
        check = subprocess.run([str(backend), str(n), '--poly-file', str(path), '--plan'],
                               capture_output=True, text=True)
        if check.returncode == 0:
            accepted.append(dict(file=path.name, murphy_E=poly['murphy_E'],
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        else:
            (work / f'candidate-{i}.check.log').write_text(check.stderr, encoding='utf-8')
    if not accepted:
        raise RuntimeError(f'no valid polynomial; increase --poly-seconds or provide --poly-file (see {work})')
    best = accepted[0]
    atomic_json(cache, dict(n=str(n), settings=settings, backend='native-msieve',
                           revision=msieve.REVISION, candidates=accepted,
                           selected=best['file'], selected_sha256=best['sha256'],
                           executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),
                           exit_code=rc, wall_seconds=time.monotonic() - began))
    return work / best['file']
