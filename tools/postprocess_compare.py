"""Compare postprocessors on identical exact relations and an identical GF(2) matrix.

This is an opt-in experiment, never a production backend selector. An insufficient
relation set is recorded as an incomplete comparison, not a successful benchmark.
"""
import argparse
from array import array
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import uuid

from tools import finish, msieve


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def words(source, count):
    data = source.read(count * 4)
    if len(data) != count * 4:
        raise ValueError('truncated Msieve matrix')
    result = array('I')
    result.frombytes(data)
    if sys.byteorder != 'little':
        result.byteswap()
    return result


def columns(path):
    """r1136 Readme.nfs / common/lanczos/lanczos_io.c dump_matrix format."""
    with path.open('rb') as source:
        rows, dense, cols = words(source, 3)
        if not 0 <= dense <= rows or not rows or not cols:
            raise ValueError('invalid matrix dimensions')
        yield rows, dense, cols
        for _ in range(cols):
            weight, = words(source, 1)
            if weight > rows - dense:
                raise ValueError('invalid sparse column weight')
            sparse = list(words(source, weight))
            if any(r < dense or r >= rows for r in sparse) or len(set(sparse)) != weight:
                raise ValueError('invalid sparse row index')
            for i, bits in enumerate(words(source, (dense + 31) // 32)):
                while bits:
                    bit = (bits & -bits).bit_length() - 1
                    row = 32 * i + bit
                    if row >= dense:
                        raise ValueError('nonzero dense padding')
                    sparse.append(row)
                    bits &= bits - 1
            yield sorted(sparse)
        if source.read(1):
            raise ValueError('trailing Msieve matrix bytes')


def export_matrix(source, target):
    """Emit M^T as CADO binary rows; left dependencies are Msieve's M*x=0.

    No row/column permutation or filtering is applied. Memory is one column plus
    a uint32 weight per ideal. Emit CADO's row and column weight sidecars too.
    """
    iterator = columns(source)
    rows, dense, cols = next(iterator)
    nnz = 0
    col_weights = array('I', [0]) * rows
    with target.open('wb') as output, target.with_suffix('.rw.bin').open('wb') as weights:
        for indices in iterator:
            output.write(struct.pack('<I', len(indices)))
            weights.write(struct.pack('<I', len(indices)))
            for row in indices:
                col_weights[row] += 1
            values = array('I', indices)
            if sys.byteorder != 'little':
                values.byteswap()
            output.write(values.tobytes())
            nnz += len(indices)
    if sys.byteorder != 'little':
        col_weights.byteswap()
    target.with_suffix('.cw.bin').write_bytes(col_weights.tobytes())
    return dict(rows=rows, cols=cols, dense_rows=dense, nnz=nnz,
                msieve_sha256=digest(source), cado_transpose_sha256=digest(target))


def verify_dependencies(matrix, dependency):
    """Check every bit-sliced vector independently against the original matrix."""
    iterator = columns(matrix)
    rows, _, cols = next(iterator)
    if dependency.stat().st_size != cols * 8:
        raise ValueError('dependency length differs from matrix columns')
    syndrome = array('Q', [0]) * rows
    pivots = {}
    active = 0
    with dependency.open('rb') as source:
        for indices in iterator:
            value, = struct.unpack('<Q', source.read(8))
            active |= value
            for row in indices:
                syndrome[row] ^= value
            while value:
                bit = value.bit_length() - 1
                if bit not in pivots:
                    pivots[bit] = value
                    break
                value ^= pivots[bit]
    if any(syndrome):
        raise ValueError('dependency has nonzero GF(2) syndrome')
    if not active:
        raise ValueError('all dependencies are zero')
    return dict(nonzero_vectors=active.bit_count(), rank=len(pivots),
                syndrome_zero=True, sha256=digest(dependency))


def stop_container(command):
    if command[0] == 'docker' and '--name' in command:
        subprocess.run(['docker', 'stop', '-t', '2', command[command.index('--name') + 1]],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)


def run_logged(command, log, timeout=600):
    started = time.monotonic()
    with log.open('w', encoding='utf-8') as output:
        try:
            result = subprocess.run(list(map(str, command)), stdout=output, stderr=subprocess.STDOUT,
                                    timeout=timeout)
        except BaseException:
            stop_container(command)
            raise
    if result.returncode:
        raise RuntimeError(f'command exited {result.returncode}: see {log}')
    return time.monotonic() - started


def compare_matrix(directory, executable, image, threads, timeout=600):
    """Solve Msieve's saved reduced matrix with CADO; reuse its exact cycle map."""
    original = directory / 'msieve'
    trial = directory / 'same-matrix'
    trial.mkdir()
    matrix = original / 'job.dat.mat'
    result = export_matrix(matrix, trial / 'matrix.bin')
    result['msieve_dependencies'] = verify_dependencies(matrix, original / 'job.dat.dep')
    command = ['docker', 'run', '--rm', '--hostname', 'buildkitsandbox',
               '--name', 'gnfs-compare-matrix-' + uuid.uuid4().hex[:12],
               '-v', f'{trial}:/work', '--entrypoint',
               '/cado/build/buildkitsandbox/linalg/bwc/bwc.pl', image,
               ':complete', 'matrix=/work/matrix.bin', 'wdir=/work/bwc',
               'nullspace=left', 'm=64', 'n=64', 'solutions=0-64',
               f'thr=1x{threads}', 'seed=42', 'interleaving=0']
    result['cado_la_seconds'] = run_logged(command, trial / 'bwc.log', timeout)
    dependency = trial / 'bwc/W.sols0-64'
    result['cado_dependencies'] = verify_dependencies(matrix, dependency)
    # A separate sqrt trial leaves the original Msieve dependencies/checkpoints intact.
    for name in ('job.dat', 'job.fb', 'job.dat.cyc'):
        shutil.copyfile(original / name, trial / name)
    shutil.copyfile(dependency, trial / 'job.dat.dep')
    command = [executable, '-nc3', '-z', '-s', trial / 'job.dat', '-nf', trial / 'job.fb',
               '-l', trial / 'backend.log', '-t', str(threads), '-v', str(directory_job(directory)['n'])]
    result['sqrt_seconds'] = run_logged(command, trial / 'sqrt.log', timeout)
    n = directory_job(directory)['n']
    factors, _ = msieve.parse_output((trial / 'sqrt.log').read_text())
    factors = msieve.complete_factors(factors, n)
    result['product_verified'] = msieve.verified_factors(factors, n)
    result['factors'] = list(map(str, factors))
    if not result['product_verified']:
        raise ValueError('CADO dependencies did not produce verified factors')
    return result


def directory_job(directory):
    return json.loads((directory / 'comparison-job.json').read_text())


def cado_metrics(directory):
    text = (directory / 'finish.log').read_text(encoding='utf-8')
    phases = {}
    for name, cpu, wall in re.findall(r'Total cpu/real time for (\w+): ([\d.e+-]+)/([\d.e+-]+)', text):
        phases[name] = dict(cpu_seconds=float(cpu), wall_seconds=float(wall))
    for name, wall in re.findall(r'Total real time for (\w+): ([\d.e+-]+)', text):
        phases[name] = dict(wall_seconds=float(wall))
    result = dict(phases=phases)
    matrix = directory / 'cado/gnfs.sparse.bin'
    if matrix.is_file():
        with matrix.with_suffix('.rw.bin').open('rb') as source:
            weights = words(source, matrix.with_suffix('.rw.bin').stat().st_size // 4)
        result['matrix'] = dict(rows=len(weights),
                                cols=matrix.with_suffix('.cw.bin').stat().st_size // 4,
                                nnz=sum(weights), sha256=digest(matrix))
    return result


def compare(args):
    began = time.monotonic()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    job = finish.read_job(args.relation_dir, args.poly_file)
    finish.atomic_json(output / 'comparison-job.json', job)
    result = dict(n=str(job['n']), digits=len(str(job['n'])), threads=args.threads,
                  complete=False, polynomial_sha256=digest(args.poly_file))
    try:
        result['cado_image_id'] = subprocess.check_output(
            ['docker', 'image', 'inspect', '--format', '{{.Id}}', args.image], text=True).strip()
        result['cado_revision'] = subprocess.check_output(
            ['docker', 'run', '--rm', '--entrypoint', 'git', args.image,
             '-C', '/cado', 'rev-parse', 'HEAD'], text=True).strip()
        result['msieve_binary_sha256'] = digest(args.msieve_binary)
        finish.prepare(args.relation_dir, output, job, threads=args.threads)
        store = msieve.ExactRelationStore(output, job['manifest'])
        try:
            result['relations'] = store.update()
            store.publish(output / 'canonical.dat', job['n'])
        finally:
            store.close()
        result['canonical_relations_sha256'] = digest(output / 'canonical.dat')
        finish.atomic_json(output / 'comparison.json', result)
        # Both engines receive precisely this sorted unique input (no CPU top-up).
        cado = output / 'cado-reference'
        cado.mkdir()
        shutil.copyfile(args.poly_file, cado / 'job.poly')
        with (output / 'canonical.dat').open('rb') as source, gzip.open(cado / 'relations.gz', 'wb') as dest:
            source.readline()  # Msieve's N header is not a CADO relation.
            shutil.copyfileobj(source, dest)
            dest.write(f'# Total {result["relations"]["distinct_relations"]} reports [0.00s/r, 0.00r/sq]\n'.encode('ascii'))
        (cado / 'relations.list').write_text('/work/relations.gz\n')
        factors, more = msieve.postprocess(output, job, args.msieve_binary, args.threads)
        result['msieve'] = json.loads((output / 'filtering.json').read_text())
        result['msieve']['factors'] = list(map(str, factors or []))
        finish.atomic_json(output / 'comparison.json', result)
        opts = argparse.Namespace(work_dir=cado, image=args.image, threads=args.threads,
                                  gpu_binary=None, filter_only=True, cado_backend='cpu')
        command = finish.cado_command(opts, job, max(job['B'], job.get('q_min', 0)))
        result['cado_command'] = command
        # Bound BWC prep retries on tiny matrices. Stop the container, not only
        # its Docker client, so no experiment continues after a timeout.
        timer = threading.Timer(args.cado_timeout, stop_container, args=(command,))
        timer.daemon = True
        timer.start()
        try:
            cado_factors, cado_more = finish.run_cado(command, cado / 'finish.log', job['n'])
        finally:
            timer.cancel()
        result['cado'] = json.loads((cado / 'filtering.json').read_text())
        result['cado']['factors'] = list(map(str, cado_factors or []))
        result['cado'].update(cado_metrics(cado))
        if not more:
            result['same_matrix'] = compare_matrix(output, args.msieve_binary, args.image, args.threads,
                                                  args.cado_timeout)
            result['complete'] = bool(not cado_more and result['msieve']['product_verified'] and
                                      result['cado']['product_verified'] and
                                      result['same_matrix']['product_verified'])
        return result
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        result['wall_seconds'] = time.monotonic() - began
        finish.atomic_json(output / 'comparison.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--relation-dir', type=Path, required=True)
    parser.add_argument('--poly-file', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='must be new')
    parser.add_argument('--msieve-binary', type=Path, required=True)
    parser.add_argument('--image', default='cado-nfs-local')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--cado-timeout', type=int, default=600, help='seconds per CADO trial (default 600)')
    args = parser.parse_args()
    if args.threads < 1 or args.cado_timeout < 1:
        parser.error('--threads and --cado-timeout must be positive')
    args.msieve_binary = args.msieve_binary.resolve()
    result = compare(args)
    print(json.dumps(result, indent=2))
    return 0 if result['complete'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
