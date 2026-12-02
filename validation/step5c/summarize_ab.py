"""Summarize the alternating base/new A/B runs of step 5c (out/step5c/ab/<region>/r<k>-<binary>).

Usage: py -I validation/step5c/summarize_ab.py OUT_JSON OUT_CSV REGION_DIR...
Per run: process/native wall, unique relations (and per native second), relation and
certificate hashes, allocator requested/reserved peak. Per binary: median [min,max].
"""
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path


def certificates(directory):  # same digest as tools/timing_study.py
    digest = hashlib.sha256()
    for shard in sorted(directory.glob('tile-*.rels'), key=lambda p: int(p.stem[5:])):
        digest.update(shard.name.encode() + b'\n')
        with shard.open('rb') as source:
            for line in source:
                if not line.startswith(b'# Total '):
                    digest.update(line)
    return digest.hexdigest()


KEYS = ('process_wall_seconds', 'wall_seconds', 'unique_relations_per_second', 'gpu_memory_requested_peak',
        'gpu_memory_reserved_peak', 'peak_rss_bytes')
rows, summary = [], {}
for region_dir in map(Path, sys.argv[3:]):
    for run in sorted(region_dir.glob('r*-*')):
        record = json.loads((run / 'bench.json').read_text())['runs'][0]
        rnd, binary = run.name.split('-', 1)
        row = dict(region=region_dir.name, round=int(rnd[1:]), binary=binary, exit_code=record['exit_code'],
                   nvrtc_cache=record.get('nvrtc_cache'), tiles=record['tiles'], raw_relations=record['raw_relations'],
                   unique_relations=record['unique_relations'], unique_sha256=record['unique_sha256'],
                   certificate_sha256=certificates(run / 'run-1' / 'rels'), executable_sha256=json.loads((run / 'bench.json').read_text())['manifest']['executable_sha256'])
        row.update({k: record.get(k) for k in KEYS})
        rows.append(row)
    for binary in sorted({r['binary'] for r in rows if r['region'] == region_dir.name}):
        sel = [r for r in rows if r['region'] == region_dir.name and r['binary'] == binary]
        summary.setdefault(region_dir.name, {})[binary] = {k: {'median': statistics.median(r[k] for r in sel), 'min': min(r[k] for r in sel), 'max': max(r[k] for r in sel), 'n': len(sel)} for k in KEYS}
    sel = [r for r in rows if r['region'] == region_dir.name]
    summary[region_dir.name]['identical_relations_and_certificates'] = len({(r['unique_sha256'], r['certificate_sha256'], r['raw_relations'], r['tiles']) for r in sel}) == 1
    summary[region_dir.name]['all_exit_zero_and_warm'] = all(r['exit_code'] == 0 and r['nvrtc_cache'] == 'hit' for r in sel)
    s = summary[region_dir.name]
    binaries = [b for b in sorted({r['binary'] for r in sel}) if b != 'base']
    for k in ('process_wall_seconds', 'wall_seconds', 'unique_relations_per_second', 'gpu_memory_requested_peak', 'gpu_memory_reserved_peak'):
        for b in binaries:
            s.setdefault(b + '_over_base_median', {})[k] = s[b][k]['median'] / s['base'][k]['median']
Path(sys.argv[1]).write_text(json.dumps({'runs': rows, 'summary': summary}, indent=1) + '\n', encoding='utf-8')
with open(sys.argv[2], 'w', newline='', encoding='utf-8') as out:
    w = csv.DictWriter(out, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(json.dumps(summary, indent=1))
