"""Collect the synchronous GNFS_PROFILE experiments of step 5b into experiments.csv/json.

Usage: py -I validation/step5b/export_experiments.py OUT_DIR EXP_DIR
Each EXP_DIR/<name>/ is one tools.bench run (stderr has 'profile kernel=... seconds=...'
and 'profile count=... total=...'). Kernel seconds are serialized wall times of one tile
at a time (GNFS_PROFILE synchronizes every launch), not pipelined throughput.
"""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

BIN = {'3c292b89': 'base (origin/master d8cedb5)', 'exp1': 'exp1 (variant bits, kernel name bucket_walk/bucket_walk0)',
       'exp2': 'exp2 (variant bits, per side/group kernels bw1r bw1f bw0r bw0f)', 'new1': 'new1', 'new2': 'new2',
       'expA': 'new2 + 64 KiB opt-in shared', 'new3': 'new3 (committed)'}


def certificates(directory):
    digest = hashlib.sha256()
    for shard in sorted(directory.glob('tile-*.rels'), key=lambda p: int(p.stem[5:])):
        digest.update(shard.name.encode() + b'\n')
        with shard.open('rb') as source:
            for line in source:
                if not line.startswith(b'# Total '):
                    digest.update(line)
    return digest.hexdigest()


out, rows = Path(sys.argv[1]), []
for run in sorted(Path(sys.argv[2]).iterdir()):
    bench = run / 'bench.json'
    if not bench.exists():
        continue
    data = json.loads(bench.read_text())
    record, manifest = data['runs'][0], data['manifest']
    log = (run / 'run-1' / 'stderr.log').read_text(encoding='utf-8', errors='replace')
    if 'GNFS_PROFILE' not in record['effective_env']:
        continue
    argv = manifest['argv'] if 'argv' in manifest else []
    width = argv[argv.index('--width') + 1] if '--width' in argv else ''
    tiles = argv[argv.index('--tiles') + 1] if '--tiles' in argv else ''
    row = {'name': run.name, 'binary_sha256': manifest.get('executable_sha256', ''), 'width': width, 'tiles': tiles,
           'env': ' '.join(f'{k}={v}' for k, v in record['effective_env'].items() if k not in ('CUDA_CACHE_DISABLE', 'GNFS_NVRTC_CACHE', 'GNFS_KERNEL_SAMPLE_EVERY', 'GNFS_KERNEL_TIMING', 'GNFS_PROFILE')),
           'native_wall_seconds': record.get('wall_seconds'), 'certificate_sha256': certificates(run / 'run-1' / 'rels')}
    for name, seconds, launches in re.findall(r'profile kernel=(.+?) seconds=([\d.]+) launches=(\d+)', log):
        row['k:' + name] = float(seconds)
    for name, total in re.findall(r'profile count=(\w+) total=(\d+)', log):
        row['c:' + name] = int(total)
    rows.append(row)
keys = list(dict.fromkeys(k for r in rows for k in r))
with (out / 'experiments.csv').open('w', newline='', encoding='utf-8') as target:
    writer = csv.DictWriter(target, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)
(out / 'experiments.json').write_text(json.dumps(rows, indent=1) + '\n', encoding='utf-8')
print(len(rows), 'experiments')
