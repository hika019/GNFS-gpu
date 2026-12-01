"""Smoke test of the pinned Msieve build: version, QS factoring, and NFS
filter/LA/sqrt (-nc1/-nc2/-nc3) on relations from the native CPU siever."""
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REVISION = '1136'


def locate(name):
    path = Path(name)
    if not path.is_file():
        from python.runfiles import runfiles
        path = Path(runfiles.Create().Rlocation(name))
    return path.resolve()


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):  # deterministic below 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def next_prime(n):
    while not is_prime(n):
        n += 1
    return n


def factors(text):
    return [int(m[1]) for m in re.finditer(r'^p(?:rp)?\d+(?: factor)?:\s*(\d+)\s*$', text, re.M)]


def run(command, cwd, timeout=300):
    r = subprocess.run([str(c) for c in command], cwd=cwd, text=True, capture_output=True, timeout=timeout)
    print(r.stdout[-3000:], r.stderr[-3000:], sep='\n')
    assert r.returncode == 0, (command, r.returncode)
    return r.stdout


def main():
    msieve, gnfs = locate(sys.argv[1]), locate(sys.argv[2])
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        usage = run([msieve, '-h'], temp)
        assert f'Msieve v. 1.54 (SVN {REVISION})' in usage, usage[:200]
        print('version OK')

        # QS / small-number path on a 34-digit semiprime of fixed primes.
        p, q = next_prime(10**16 + 12345), next_prime(3 * 10**17 + 6789)
        n = p * q
        found = factors(run([msieve, '-q', n], temp))
        assert sorted(found) == [p, q] and math.prod(found) == n, found
        print(f'QS: {n} = {p} * {q}')

        # NFS postprocessing of native exact relations (degree 3, 60-bit N).
        n = 1000000016000000063
        rels, poly = temp / 'rels', temp / 'job.poly'
        run([gnfs, n, '--cpu', '--B', 3000, '--lp', 60000, '--width', 256, '--height', 128,
             '--q-min', 1000, '--q-max', 1400, '--tiles', 0, '--relation-dir', rels, '--write-poly', poly], temp)
        values = dict(line.split(': ', 1) for line in poly.read_text().splitlines())
        degree = max(int(k[1:]) for k in values if re.fullmatch(r'c\d+', k))
        fb = f'N {n}\nR0 {values["Y0"]}\nR1 {values["Y1"]}\n'
        fb += ''.join(f'A{i} {values[f"c{i}"]}\n' for i in range(degree + 1))
        (temp / 'job.fb').write_text(fb)
        lines = [line for shard in sorted(rels.glob('tile-*.rels'))
                 for line in shard.read_text().splitlines() if line and not line.startswith('#')]
        distinct = {tuple(map(int, line.split(':', 1)[0].split(','))) for line in lines}
        (temp / 'job.dat').write_text(f'N {n}\n' + '\n'.join(lines) + '\n')
        common = ['-z', '-s', 'job.dat', '-nf', 'job.fb', '-l', 'job.log', '-t', '2', '-v', n]
        out = run([msieve, '-nc1', *common], temp)
        free = int(re.search(r'added (\d+) free relations', out)[1])
        dups, unique = map(int, re.search(r'found (\d+) duplicates and (\d+) unique relations', out).groups())
        assert dups == len(lines) - len(distinct) and unique == len(distinct) + free, (dups, unique, free)
        assert not re.search(r'error|skipped \d+ relations', out), 'relation read error'
        run([msieve, '-nc2', *common], temp)
        found = factors(run([msieve, '-nc3', *common], temp))
        # NFS-only mode reports the divisor found by sqrt, without necessarily
        # listing its complement. Exact division recovers it without an oracle.
        product = math.prod(found)
        if found and 1 < product < n and n % product == 0:
            found.append(n // product)
        assert found and all(1 < f < n for f in found) and math.prod(found) == n, found
        print(f'NFS -nc1/-nc2/-nc3: {len(lines)} raw, {len(distinct)} distinct (Msieve: {dups} duplicates), '
              f'{n} = {" * ".join(map(str, sorted(found)))}')
    print('msieve smoke OK')


if __name__ == '__main__':
    main()
