"""Collect the synchronous GNFS_PROFILE experiments of step 5c into experiments.csv/json
and the resieve metrics of #15/#4 into resieve-metrics.json.

Usage: py -I validation/step5c/export_experiments.py OUT_DIR EXP_DIR
Each EXP_DIR/<name>/ is one tools.bench run (stderr has 'profile kernel=... seconds=...'
and 'profile count=... total=...'). Kernel seconds are serialized wall times of one tile
at a time (GNFS_PROFILE synchronizes every launch), not pipelined throughput.
Per-candidate hit counts come from the histogram counters rh<side>_<hits>.
"""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path


def certificates(directory):
    digest = hashlib.sha256()
    for shard in sorted(directory.glob('tile-*.rels'), key=lambda p: int(p.stem[5:])):
        digest.update(shard.name.encode() + b'\n')
        with shard.open('rb') as source:
            for line in source:
                if not line.startswith(b'# Total '):
                    digest.update(line)
    return digest.hexdigest()


def distribution(counts, side):
    hist = {int(k.split('_')[1]): v for k, v in counts.items() if k.startswith(f'rh{side}_')}
    total = sum(hist.values())
    if not total:
        return None
    mean = sum(h * n for h, n in hist.items()) / total
    seen, p95 = 0, None
    for h in sorted(hist):
        seen += hist[h]
        if p95 is None and seen >= 0.95 * total:
            p95 = h
    return {'candidates': total, 'mean': round(mean, 3), 'p95': p95, 'max': max(hist)}


RESIEVE = ('walk', 'walk_fk', 'trial_hits', 'wide_strip_csr', 'slots_csr', 'queue_csr', 'bucket_hits', 'wide_pack', 'bits_list', 'coarse_bits')
out, rows, metrics = Path(sys.argv[1]), [], {}
for run in sorted(Path(sys.argv[2]).iterdir()):
    bench = run / 'bench.json'
    if not bench.exists():
        continue
    data = json.loads(bench.read_text())
    record, manifest = data['runs'][0], data['manifest']
    if 'GNFS_PROFILE' not in record['effective_env']:
        continue
    log = (run / 'run-1' / 'stderr.log').read_text(encoding='utf-8', errors='replace')
    argv = manifest.get('argv', [])
    row = {'name': run.name, 'binary_sha256': manifest.get('executable_sha256', ''),
           'width': argv[argv.index('--width') + 1] if '--width' in argv else '',
           'tiles': argv[argv.index('--tiles') + 1] if '--tiles' in argv else '',
           'env': ' '.join(f'{k}={v}' for k, v in record['effective_env'].items() if k not in ('CUDA_CACHE_DISABLE', 'GNFS_NVRTC_CACHE', 'GNFS_KERNEL_SAMPLE_EVERY', 'GNFS_KERNEL_TIMING', 'GNFS_PROFILE')),
           'native_wall_seconds': record.get('wall_seconds'), 'certificate_sha256': certificates(run / 'run-1' / 'rels')}
    kernels = {name: float(s) for name, s, _ in re.findall(r'profile kernel=(.+?) seconds=([\d.]+) launches=(\d+)', log)}
    counts = {name: int(v) for name, v in re.findall(r'profile count=(\S+) total=(\d+)', log)}
    row['resieve_kernel_seconds'] = round(sum(kernels.get(k, 0) for k in RESIEVE), 4)
    row.update({'k:' + k: v for k, v in kernels.items()})
    row.update({'c:' + k: v for k, v in counts.items() if not k.startswith('rh')})
    rows.append(row)
    if 'resieve_candidates0' in counts:
        m = {}
        for side in (0, 1):
            s = str(side)
            nc = counts['resieve_candidates' + s]
            hits = counts.get('hits' + s, 0)
            slots = counts.get('resieve_slot_total' + s, 0)
            m['side' + s] = {'hits_per_candidate': distribution(counts, side), 'hits': hits,
                             'duplicate_hits': counts.get('resieve_dup' + s), 'duplicate_rate': round(counts.get('resieve_dup' + s, 0) / hits, 5) if hits else None,
                             'slot_fill_rate': round(counts.get('resieve_slot_used' + s, 0) / slots, 4) if slots else None,
                             'queued_pairs': counts.get('resieve_queued' + s), 'queue_peak_per_tile': counts.get('resieve_queue_peak' + s),
                             'csr_bytes_per_tile': round(counts.get('resieve_csr_bytes' + s, 0) / counts['fused_tiles'], 1) if counts.get('fused_tiles') else None,
                             'bucket_records_scanned_per_candidate': round(counts['fused_bucket_records0'] / nc, 3) if side == 0 and 'k:bucket_hits' in ''.join('k:' + k for k in kernels) else None}
        m['resieve_fallback'] = counts.get('resieve_fallback', 0)
        m['tiles'] = counts.get('fused_tiles')
        m['candidates_per_tile'] = round(counts['marked'] / counts['fused_tiles'], 1) if counts.get('fused_tiles') else None
        metrics[run.name] = m
keys = list(dict.fromkeys(k for r in rows for k in r))
with (out / 'experiments.csv').open('w', newline='', encoding='utf-8') as target:
    writer = csv.DictWriter(target, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)
(out / 'experiments.json').write_text(json.dumps(rows, indent=1) + '\n', encoding='utf-8')
(out / 'resieve-metrics.json').write_text(json.dumps(metrics, indent=1) + '\n', encoding='utf-8')
print(len(rows), 'experiments,', len(metrics), 'with resieve metrics')
