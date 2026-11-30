"""Native, disk-backed NFS postprocessing shared by Windows and Linux."""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

REVISION = 'c1e7422a3aa51bb0d20206d39dd10bdc973cffc5'
MAX_INPUT_BITS = 1024
MAX_DEGREE = 8
# Relation IDs are uint32. Reserve space for the backend's free relations.
MAX_RAW_REPORTS = (1 << 32) - (1 << 28) - 1
MAX_LINE_BYTES = 8191  # patched LINE_BUF_SIZE=8192 in the pinned build


def binary(override=None):
    if override:
        path = Path(override).resolve()
    else:
        from python.runfiles import runfiles
        name = 'msieve/msieve' + ('.exe' if os.name == 'nt' else '')
        path = Path(runfiles.Create().Rlocation(name, source_repo='_main') or '')
    if not path.is_file():
        raise FileNotFoundError('Msieve runfile missing; build //:gnfs or pass --msieve-binary')
    return path.resolve()


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def preflight(n, degree):
    if not 4 <= n or n.bit_length() > MAX_INPUT_BITS:
        raise ValueError(f'Msieve input limit is {MAX_INPUT_BITS} bits')
    if not 3 <= degree <= MAX_DEGREE:
        raise ValueError(f'Msieve supports polynomial degree 3..{MAX_DEGREE}')


def write_polynomial(path, job):
    preflight(job['n'], job['degree'])
    text = f'N {job["n"]}\nR0 {job["y0"]}\nR1 {job["y1"]}\n'
    text += ''.join(f'A{i} {c}\n' for i, c in enumerate(job['coefficients']))
    if path.exists() and path.read_text() != text:
        raise ValueError('Msieve work directory contains a different polynomial')
    path.write_text(text, encoding='ascii')


def _check_bundle(path):
    count = 0
    with gzip.open(path, 'rb') as source:
        for line in iter(lambda: source.readline(MAX_LINE_BYTES + 1), b''):
            if line.startswith(b'#'):
                continue
            if len(line) > MAX_LINE_BYTES or not line.endswith(b'\n'):
                raise ValueError(f'Msieve relation line exceeds {MAX_LINE_BYTES} bytes: {path}')
            ab = line.split(b':', 1)[0]
            a, b = map(int, ab.split(b','))
            if not -(1 << 63) <= a < (1 << 63) or not 0 < b < (1 << 32):
                raise ValueError(f'Msieve requires int64 a and uint32 b: {path}')
            count += 1
    return count


def prepare_input(work, job):
    """Append immutable gzip members without materializing all relations.

    A committed byte offset allows rollback after an interrupted append. Phase
    checkpoints are bound to both the bundle inventory and backend executable.
    The filtering phase may append its own free relations; seal() commits those.
    """
    directory = work / 'msieve'
    directory.mkdir(exist_ok=True)
    write_polynomial(directory / 'job.fb', job)
    inventory = json.loads((work / 'imports.json').read_text())
    bundles = inventory['bundles']
    total = sum(row['count'] for row in inventory['sources'].values())
    if total > MAX_RAW_REPORTS:
        raise ValueError(f'Msieve relation-ID capacity exceeded: {total} > {MAX_RAW_REPORTS}')
    state_file, data = directory / 'state.json', directory / 'job.dat.gz'
    state = json.loads(state_file.read_text()) if state_file.exists() else dict(
        manifest=job['manifest'], bundles=[], committed_bytes=0)
    if state['manifest'] != job['manifest'] or bundles[:len(state['bundles'])] != state['bundles']:
        raise ValueError('Msieve state does not match the imported relation history')
    if data.exists():
        if data.stat().st_size < state['committed_bytes']:
            raise ValueError('Msieve relation file was truncated')
        if data.stat().st_size > state['committed_bytes']:
            with data.open('r+b') as target:
                target.truncate(state['committed_bytes'])
    elif state['committed_bytes']:
        raise ValueError('Msieve relation file is missing')
    else:
        data.write_bytes(gzip.compress(f'N {job["n"]}\n'.encode('ascii'), mtime=0))
        state['committed_bytes'] = data.stat().st_size
        atomic_json(state_file, state)
    for bundle in bundles[len(state['bundles']):]:
        source = work / bundle
        _check_bundle(source)
        with data.open('ab') as target, source.open('rb') as original:
            shutil.copyfileobj(original, target, 1 << 20)
        state.update(committed_bytes=data.stat().st_size, filter_complete=False,
                     la_complete=False, sqrt_complete=False)
        state['bundles'].append(bundle)
        atomic_json(state_file, state)
    state['raw_reports'] = total
    atomic_json(state_file, state)
    return directory, state


def terminate(process):
    if process.poll() is not None:
        return
    if os.name == 'nt':
        # Only the process tree created by this invocation is terminated.
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_process(command, directory, logfile, timeout=None):
    options = dict(cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                   text=True, encoding='utf-8', errors='replace')
    if os.name == 'nt':
        options['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options['start_new_session'] = True
    # Polynomial searches use a file plus wait(timeout), so a silent child cannot
    # defeat the deadline. The pinned executable explicitly flushes stdout.
    with logfile.open('w', encoding='utf-8') as log:
        if timeout is not None:
            options['stdout'], options['stderr'] = log, subprocess.STDOUT
            process = subprocess.Popen(command, **options)
            try:
                return process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                terminate(process)
                return 124
            except BaseException:
                terminate(process)
                raise
        process = subprocess.Popen(command, **options)
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end='', file=sys.stderr, flush=True)
            return process.wait()
        except BaseException:
            terminate(process)
            raise


def postprocess(work, job, executable, threads, memory_mb=0):
    directory, state = prepare_input(work, job)
    executable_hash = hashlib.sha256(executable.read_bytes()).hexdigest()
    if state.get('executable_sha256') != executable_hash:
        state.update(executable_sha256=executable_hash, filter_complete=False,
                     la_complete=False, sqrt_complete=False)
    options = []
    if memory_mb:
        options.append(f'filter_mem_mb={memory_mb}')
    summary = dict(raw_reports=state['raw_reports'], product_verified=False,
                   backend='msieve', revision=REVISION)
    for phase, flag in [('filter', '-nc1'), ('la', '-nc2'), ('sqrt', '-nc3')]:
        if state.get(phase + '_complete'):
            continue
        if phase == 'la':
            checkpoint = directory / 'job.dat.chk'
            if checkpoint.is_file() and state.get('filter_complete'):
                flag = '-ncr'
        if phase == 'filter':
            # A changed input invalidates previous matrix/checkpoint files.
            for suffix in ('.cyc', '.mat', '.dep', '.chk', '.bak.chk'):
                (directory / ('job.dat' + suffix)).unlink(missing_ok=True)
        command = [str(executable), flag, '-s', 'job.dat', '-nf', 'job.fb',
                   '-l', 'backend.log', '-t', str(threads), '-v', str(job['n'])]
        if options:
            command.append(' '.join(options))
        print(f'Msieve phase={phase} threads={threads} work={directory}', file=sys.stderr, flush=True)
        log = directory / (phase + '.log')
        rc = run_process(command, directory, log)
        text = log.read_text(encoding='utf-8')
        if rc != 0 or re.search(r'error .*reading relation|skipped \d+ relations with b', text):
            raise RuntimeError(f'Msieve {phase} failed (exit {rc}); see {log}')
        # Filtering may append free relations. Commit only after clean exit.
        state['committed_bytes'] = (directory / 'job.dat.gz').stat().st_size
        if phase == 'filter':
            unique = re.search(r'found (\d+) duplicates and (\d+) unique relations', text)
            if unique:
                summary['unique_relations_including_free'] = int(unique[2])
            wanted = re.search(r'filtering wants (\d+) more relations', text)
            if wanted:
                summary.update(needs_more_relations=True, requested_additional=int(wanted[1]))
                atomic_json(directory / 'state.json', state)
                atomic_json(work / 'filtering.json', summary)
                return None, True
            if not (directory / 'job.dat.cyc').is_file():
                raise RuntimeError(f'Msieve did not produce a cycle file; see {log}')
        if phase == 'la' and not (directory / 'job.dat.dep').is_file():
            raise RuntimeError(f'Msieve did not produce dependency vectors; see {log}')
        if phase == 'sqrt':
            factors = [int(m[1]) for m in re.finditer(r'^(?:p|prp)\d+:\s*(\d+)\s*$', text, re.M)]
            if len(factors) < 2 or any(not 1 < f < job['n'] for f in factors) or math.prod(factors) != job['n']:
                raise RuntimeError(f'Msieve returned no product-verified factorization; see {log}')
            summary.update(product_verified=True, needs_more_relations=False)
            atomic_json(work / 'filtering.json', summary)
            return factors, False
        state[phase + '_complete'] = True
        atomic_json(directory / 'state.json', state)
    raise RuntimeError('Msieve state has no unfinished phase and no verified result')
