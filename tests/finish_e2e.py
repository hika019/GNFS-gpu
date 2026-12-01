"""Manual integration: bulk GPU collection, CADO block Wiedemann and square root."""
import argparse
import json
import math
import re
from pathlib import Path
import subprocess
import tempfile

from python.runfiles import runfiles
from tools.finish import read_inventory
from tools import polyselect


def binary(path):
    p = Path(path)
    return p.resolve() if p.is_file() else Path(runfiles.Create().Rlocation(path)).resolve()


p = argparse.ArgumentParser()
p.add_argument('cpu')
p.add_argument('gpu')
p.add_argument('--cado-backend', choices=('cpu', 'cognition'), default='cpu')
p.add_argument('--sieve-backend', choices=('native', 'cognition'), default='native')
a = p.parse_args()
n = 1000000016000000063
# Exercise the fresh-job parameter probe even though the factorization fixture
# supplies its own polynomial. CUDA image entrypoints must not corrupt its JSON.
metadata = polyselect.parameters(n, 'cado-nfs-cognition' if a.cado_backend == 'cognition' else 'cado-nfs-local')
assert metadata['file'].startswith('/cado/parameters/factor/params.c') and metadata['values']
with tempfile.TemporaryDirectory(prefix='gnfs-handoff-') as temp:
    root = Path(temp)
    poly, rels, work = root / 'test.poly', root / 'rels', root / 'rels.work'
    subprocess.run([str(binary(a.cpu)), str(n), '--cpu', '--B', '3000', '--lp', '60000',
                    '--width', '512', '--height', '256', '--q-min', '3001', '--q-max', '3200',
                    '--plan', '--write-poly', str(poly)],
                   check=True, timeout=120)
    # One public command: no --work-dir, --gpu-binary, --sieve-only or second stage.
    result = subprocess.run([str(binary(a.gpu)), str(n), '--poly-file', str(poly),
                             '--relation-dir', str(rels), '--threads', '4',
                             '--cado-backend', a.cado_backend,
                             '--sieve-backend', a.sieve_backend, '--sieve-qrange', '20',
                             '--B', '3000', '--lp', '65536' if a.sieve_backend == 'cognition' else '60000',
                             '--width', '4096' if a.sieve_backend == 'cognition' else '512',
                             '--height', '2048' if a.sieve_backend == 'cognition' else '256',
                             '--q-min', '3001', '--q-max', '3200', '--tiles', '3', '--max-tiles', '60'],
                            text=True, capture_output=True, timeout=300)
    if a.sieve_backend == 'cognition':
        work = work / 'cognition'
    print(result.stderr)
    print(result.stdout)
    if result.returncode:
        cado_dir = work / ('cado-cognition' if a.cado_backend == 'cognition' else 'cado')
        for path in sorted(cado_dir.glob('gnfs.bwc.*')):
            if path.is_file():
                print(f'BWC diagnostic: {path.name}\n{path.read_text(errors="replace")}')
    assert result.returncode == 0
    assert 'verification=structure' in result.stderr
    assert 'imported raw reports=' in result.stderr
    assert 'validated raw reports=' not in result.stderr
    record = json.loads((work / 'factors.json').read_text())
    assert record['product_verified'] and int(record['n']) == n
    assert record['cado_backend'] == a.cado_backend
    if a.cado_backend == 'cognition':
        bwc_logs = '\n'.join(path.read_text(errors='replace') for path in
                             (work / 'cado-cognition').glob('gnfs.bwc.*') if path.is_file())
        for token in ('mm_impl=cuda', 'gkrylov', 'gmksol', 'Lingen='):
            assert token in bwc_logs, f'GPU program missing: {token}'
    factors = list(map(int, record['factors']))
    assert sorted(factors) == [1000000007, 1000000009] and math.prod(factors) == n
    assert 'Linear Algebra: Starting' in result.stderr and 'Square Root: finished' in result.stderr
    logged = (work / 'finish.log').read_text().splitlines()
    assert logged and all(re.match(r'^\[\d{4}-\d{2}-\d{2} .*?[+-]\d{2}:\d{2}\] ', line)
                          for line in logged)
    assert all(line in result.stderr for line in logged)
    target = re.search(r'initial raw relation target=(\d+)', result.stderr)
    assert target and record['imported_raw_reports'] >= int(target[1])
    collection_log = 'cognition tile=' if a.sieve_backend == 'cognition' else 'sieve-only: new relations='
    assert result.stderr.index(collection_log) < result.stderr.index('running CADO')
    state = read_inventory(work)
    assert len(state['sources']) > (0 if a.sieve_backend == 'cognition' else 3)
    summary = json.loads((work / 'filtering.json').read_text())
    assert summary['product_verified'] and summary['excess'] > 0
    # Exercise real Windows spawn from the public Bazel zip, with enough shards
    # for three independent bundles. No CADO/GPU work is needed in prepare-only.
    fixture = root / 'parallel-rels'
    fixture.mkdir()
    fixture_poly = root / 'parallel.poly'
    fixture_poly.write_text('n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
    (fixture / 'manifest.txt').write_text(
        'GNFS029 10763 degree=3 m=5388 Y0=-13 Y1=2 skew_log2=0 '
        'coefficients=-5,3,-1,5, '
        '100 300 2 64 16 4096 0 0 0 1 16 0 0 1000 4 100 0 raw-v1\n')
    for tile in range(258):
        (fixture / f'tile-{tile}.rels').write_text(
            f'# GNFS-GPU tile {tile} q=0 root=0 a0=1 b0=0 a1=0 b1=1 lo=-32 j0=1 w=64 h=16\n'
            '2,1:3,3:25\n3,1:7:2,5,d\n# Total 2 reports [0s/r, 2r/sq]\n')
    result = subprocess.run([str(binary(a.gpu)), '10763', '--poly-file', str(fixture_poly),
                             '--relation-dir', str(fixture), '--threads', '3', '--prepare-only'],
                            text=True, capture_output=True, timeout=90)
    print(result.stderr)
    assert result.returncode == 0
    assert 'workers=3 requested_threads=3' in result.stderr
    assert 'verification=structure' in result.stderr
    imported = read_inventory(root / 'parallel-rels.work')
    assert sum(r['count'] for r in imported['sources'].values()) == 516
    assert len(imported['bundles']) == 3
    assert not (root / 'parallel-rels.work/finish.lock').exists()
    audited = root / 'audited.work'
    result = subprocess.run([str(binary(a.gpu)), '10763', '--poly-file', str(fixture_poly),
                             '--relation-dir', str(fixture), '--work-dir', str(audited),
                             '--threads', '3', '--prepare-only', '--verify-relations'],
                            text=True, capture_output=True, timeout=90)
    print(result.stderr)
    assert result.returncode == 0
    assert 'verification=full' in result.stderr and 'validated raw reports=' in result.stderr
    assert imported == read_inventory(audited)
    for bundle in imported['bundles']:
        assert (root / 'parallel-rels.work' / bundle).read_bytes() == (audited / bundle).read_bytes()
print('GPU collection -> CADO filter -> block Wiedemann -> sqrt -> verified factors OK')
print('Public CLI spawn -> structural/full import -> identical committed bundles OK')
