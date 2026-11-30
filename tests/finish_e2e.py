"""Manual integration: GPU feedback, CADO block Wiedemann and square root."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

from python.runfiles import runfiles


def binary(path):
    p = Path(path)
    return p.resolve() if p.is_file() else Path(runfiles.Create().Rlocation(path)).resolve()


p = argparse.ArgumentParser()
p.add_argument('cpu')
p.add_argument('gpu')
a = p.parse_args()
n = 1000000016000000063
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
                             '--B', '3000', '--lp', '60000', '--width', '512', '--height', '256',
                             '--q-min', '3001', '--q-max', '3200', '--tiles', '3', '--max-tiles', '60'],
                            text=True, capture_output=True, timeout=300)
    print(result.stderr)
    print(result.stdout)
    assert result.returncode == 0
    record = json.loads((work / 'factors.json').read_text())
    assert record['product_verified'] and int(record['n']) == n
    factors = list(map(int, record['factors']))
    assert sorted(factors) == [1000000007, 1000000009] and math.prod(factors) == n
    assert 'Linear Algebra: Starting' in result.stderr and 'Square Root: finished' in result.stderr
    assert 'Need to sieve more' in result.stderr
    state = json.loads((work / 'imports.json').read_text())
    assert len(state['sources']) > 3, 'must actually collect additional GPU tiles'
    summary = json.loads((work / 'filtering.json').read_text())
    assert summary['product_verified'] and summary['excess'] > 0
print('GPU collection -> CADO filter -> block Wiedemann -> sqrt -> verified factors OK')
