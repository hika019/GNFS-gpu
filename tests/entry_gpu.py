"""Packed entries: normal/exception roots, bounded overflow, streams and chunks."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile
from python.runfiles import runfiles

p = argparse.ArgumentParser()
p.add_argument('binary')
a = p.parse_args()
binary = Path(a.binary)
if not binary.is_file():
    binary = Path(runfiles.Create().Rlocation(a.binary))
binary = binary.resolve()

with tempfile.TemporaryDirectory(prefix='gnfs-entry-cache-') as tmp:
    root = Path(tmp)
    poly = root / 'nonmonic.poly'
    poly.write_text('n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('GNFS_ENTRY_', 'GNFS_CANDIDATE_', 'GNFS_PROFILE', 'GNFS_KERNEL_'))}
    env.update(GNFS_NVRTC_CACHE=str(root / 'cache'), GNFS_FUSED_SIEVE='1')
    for qtiles in (1, 4, 16):
        for coord in (0, 1, 2):
            reference = None
            variants = [('normal', {'GNFS_PROFILE': '1'}),
                        ('exceptions', {'GNFS_PROFILE': '1', 'GNFS_ENTRY_EXCEPTION_CAP': '1'}),
                        ('streams', {'GNFS_KERNEL_TIMING': '1'}),
                        ('chunks', {'GNFS_CANDIDATE_CHUNK': '8', 'GNFS_PROFILE': '1'})]
            for name, flags in variants:
                output = root / f'{qtiles}-{coord}-{name}'
                cmd = [str(binary), '10763', '--poly-file', str(poly), '--B', '100', '--lp', '300',
                       '--width', '63', '--height', '15', '--tiles', '16', '--q-min', '101',
                       '--q-max', '181', '--q-tiles', str(qtiles), '--gpu-inflight', '6',
                       '--audit', '--exact-audit', '--sieve-only', '--relation-dir', str(output)]
                r = subprocess.run(cmd, env=dict(env, GNFS_RESIEVE_COORD=str(coord), **flags),
                                   capture_output=True, text=True, timeout=120)
                assert r.returncode == 0, (cmd, r.stderr)
                rows = [[x for x in f.read_text().splitlines() if not x.startswith('#')]
                        for f in sorted(output.glob('tile-*.rels'), key=lambda f: int(f.stem[5:]))]
                assert len(rows) == 16 and any(rows), r.stderr
                if reference is None:
                    reference = rows
                assert rows == reference, (qtiles, coord, name)
                counts = {k: int(v) for k, v in re.findall(r'profile count=(\w+) total=(\d+)', r.stderr)}
                if counts:
                    assert counts['entry_normal'] + counts['entry_exceptions'] == counts['entry_generated'], counts
                if name == 'exceptions':
                    assert counts.get('entry_exception_fallbacks', 0) > 0, counts
                elif name == 'streams':
                    timing = re.search(r'kernel_timing .*streams=(\d+)', r.stderr)
                    assert timing and int(timing[1]) > 1, r.stderr
                elif name == 'chunks':
                    assert counts.get('candidate_chunk_splits', 0) > 0, counts
            print(f'q-tiles={qtiles}, dense={coord}: packed/overflow/streams/chunks exact audits agree')
print('packed entry charts, overflow and exact certificates OK')
