"""Container side of the saved-matrix trial; all new output goes under /work."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--threads', type=int, required=True)
    parser.add_argument('--after-bwc', action='store_true', help='retry characters/sqrt after a completed BWC run')
    args = parser.parse_args()
    source = Path('/input/cado')
    work = Path('/work/cado')
    work.mkdir(exist_ok=args.after_bwc)
    required = ('sparse.bin', 'sparse.rw.bin', 'sparse.cw.bin', 'dense.bin', 'dense.rw.bin', 'dense.cw.bin',
                'poly', 'purged.gz', 'index.gz')
    for suffix in required:
        dest = work / ('gnfs.' + suffix)
        target = source / dest.name
        if args.after_bwc and dest.is_symlink() and dest.readlink() == target:
            continue
        dest.symlink_to(target)
    poly = (work / 'gnfs.poly').read_text()
    n = int(re.search(r'^n:\s*(\d+)', poly, re.M)[1])
    # Imported polynomials normally have no sieve parameters. Use the original
    # run's generated parameter snapshot rather than guessing the large primes.
    params = sorted(source.glob('gnfs.parameters_snapshot.*'), key=lambda p: int(p.suffix[1:]))
    text = params[-1].read_text() if params else ''
    bounds = {}
    for side in (0, 1):
        matches = re.findall(rf'^\s*(?:tasks\.)?(?:sieve\.)?lpb{side}\s*=\s*(\d+)', text, re.M)
        if not matches:
            raise ValueError(f'lpb{side} not found in original CADO parameter snapshot')
        bounds[side] = matches[-1]
    timings = json.loads(Path('/work/timings.json').read_text()) if args.after_bwc else {}
    prefix = '/cado/build/buildkitsandbox'

    def run(phase, command):
        print(f'BEGIN {phase}: {command}', flush=True)
        started = time.monotonic()
        lines = []
        with (Path('/work') / f'{phase}.log').open('w') as log:
            proc = subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for line in proc.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
                lines.append(line)
            rc = proc.wait()
        timings[phase] = time.monotonic() - started
        Path('/work/timings.json').write_text(json.dumps(timings, indent=2) + '\n')
        if rc:
            raise subprocess.CalledProcessError(rc, command)
        print(f'END {phase}: {timings[phase]:.3f}s', flush=True)
        return ''.join(lines)

    if not args.after_bwc:
        run('bwc', ['/usr/local/bin/cognition-bwc', ':complete', 'm=64', 'n=64',
                    'nullspace=left', 'matrix=/work/cado/gnfs.sparse.bin',
                    'wdir=/work/cado/gnfs.bwc', 'interleaving=0'])
    run('characters', [prefix + '/linalg/characters', '-poly', str(work / 'gnfs.poly'),
                      '-purged', str(work / 'gnfs.purged.gz'), '-index', str(work / 'gnfs.index.gz'),
                      '-heavyblock', str(work / 'gnfs.dense.bin'), '-out', str(work / 'gnfs.kernel'),
                      '-ker', str(work / 'gnfs.bwc/W'), '-lpb0', bounds[0], '-lpb1', bounds[1],
                      '-nchar', '50', '-t', str(args.threads)])
    sqrt = [prefix + '/sqrt/sqrt', '-poly', str(work / 'gnfs.poly'),
            '-prefix', str(work / 'gnfs.dep.gz')]
    run('dependencies', sqrt + ['-purged', str(work / 'gnfs.purged.gz'),
                               '-index', str(work / 'gnfs.index.gz'),
                               '-ker', str(work / 'gnfs.kernel'), '-t', '1', '-ab'])
    for dep in range(8):
        output = run(f'sqrt-{dep}', sqrt + ['-dep', str(dep), '-t', '1', '-side0', '-side1', '-gcd'])
        numbers = [int(line) for line in output.splitlines() if re.fullmatch(r'\d+', line)]
        factors = sorted(set(f for f in numbers if 1 < f < n and n % f == 0))
        if len(factors) == 1 and n % factors[0] == 0:
            factors.append(n // factors[0])
        if len(factors) == 2 and math.prod(factors) == n:
            print(' '.join(map(str, factors)), flush=True)
            return
    raise RuntimeError('no verified factors in the first eight dependencies')


if __name__ == '__main__':
    main()
