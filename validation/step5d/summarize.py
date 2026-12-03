"""Export the selected implementation and rejected cache's measured evidence."""
import csv
import io
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'out/step5d'
DEST = Path(__file__).resolve().parent
names = {'selected_ab': 'selected-ab', 'selected_full': 'selected-full',
         'selected_profile': 'selected-profile', 'selected_pressure': 'selected-pressure',
         'cache_ab': 'ab-final', 'cache_full': 'full-s3',
         'cache_profile': 'profile-production', 'cache_pressure': 'profile-pressure'}
result = {'base_commit': '069bf775e53f12a360b84f2cabd3d516cb2cef20',
          'selected': '16-byte GPU descriptors + bounded 28-byte exception table; no shared cache',
          'cache_prototype': 'Rejected: full S3 native wall median increased in its interleaved A/B',
          'tests': ['unit', 'wide_unit', 'advanced_unit', 'cpu_e2e', 'nvrtc_smoke', 'entry_gpu', 'fused_gpu'],
          'tests_result': 'PASS; unchanged CPU targets include valid Bazel cache results',
          'conditions': {'CUDA_CACHE_DISABLE': '1', 'GNFS_KERNEL_TIMING': '0',
                         'GNFS_NVRTC_CACHE': 'out/step5d/warm-cache',
                         'profile': 'GNFS_PROFILE=1 only for separate profiles',
                         'pressure': 'GNFS_ENTRY_EXCEPTION_CAP=1',
                         'off': 'cache prototype GNFS_ENTRY_CACHE_MIB=0 control',
                         'clocks': 'not fixed; background applications left running'},
          'experiments': {}}
for label, folder in names.items():
    source = json.loads((OUT / folder / 'results.json').read_text(encoding='utf-8'))
    rows = []
    certificates = {}
    commands = {}
    for run in source['runs']:
        shape = (run['qtiles'], run['tiles'])
        previous = certificates.setdefault(shape, run['ordered_certificates_sha256'])
        assert previous == run['ordered_certificates_sha256'], (label, shape)
        command = run['argv'][:]
        command[0] = '{binary}'
        command[-1] = '{rels}'
        commands[str((run['qtiles'], run['inflight'], run['warmup']))] = command
        row = {k: v for k, v in run.items() if k not in ('argv', 'profile_counts', 'profile_kernels')}
        if 'profile_counts' in run:
            counts = {k: v for k, v in run['profile_counts'].items() if k.startswith('entry_')}
            row['entry_counts'] = counts
            if counts:
                row['normal_fraction'] = counts['entry_normal'] / counts['entry_generated']
                row['requested_entry_bytes_per_build'] = counts['entry_requested_bytes'] / counts['entry_builds']
                row['rounded_entry_bytes_per_build'] = counts['entry_rounded_bytes'] / counts['entry_builds']
            wanted = ('make_entries', 'entry_stats', 'entry_tile', 'bucket_walk', 'row_pre_mark', 'dense_prep')
            row['profile_kernels'] = {k: v for k, v in run['profile_kernels'].items() if k in wanted}
        rows.append(row)
    result['experiments'][label] = dict(manifest=source['manifest'], commands=commands, runs=rows,
                                       wall_summary=json.loads((OUT / folder / 'summary.json').read_text()))

result['ncu'] = {}
certificates = {}
for label, folder in (('base', 'ncu-base'), ('cache', 'ncu-new'), ('selected', 'ncu-selected')):
    raw = (OUT / folder / 'metrics.csv').read_text(encoding='utf-8')
    (DEST / f'ncu-{label}.csv').write_text(raw, encoding='utf-8')
    rows = [r for r in csv.DictReader(io.StringIO(raw[raw.index('"ID",'):])) if r.get('Metric Name')]
    metrics = {}
    for key in sorted({r['Metric Name'] for r in rows}):
        values = [float(r['Metric Value'].replace(',', '')) for r in rows if r['Metric Name'] == key]
        metrics[key] = dict(unit=next(r['Metric Unit'] for r in rows if r['Metric Name'] == key),
                            values=values, min=min(values), max=max(values), mean=statistics.mean(values))
        if '.sum' in key:
            metrics[key]['sum'] = sum(values)
    lines = []
    for shard in sorted((OUT / folder / 'rels').glob('tile-*.rels'), key=lambda p: int(p.stem[5:])):
        lines.extend(x for x in shard.read_text().splitlines() if not x.startswith('#'))
    certificates[label] = lines
    result['ncu'][label] = dict(kernel='bucket_walk', launches=len({r['ID'] for r in rows}),
                               metrics=metrics, reports=len(lines))
assert certificates['base'] == certificates['selected'] == certificates['cache']
result['ncu']['same_ordered_certificates'] = True
(DEST / 'measurements.json').write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
for label in ('selected_full', 'cache_full'):
    exp = result['experiments'][label]
    print(label, exp['wall_summary'])
    for version in ('base', 'new'):
        subset = [r for r in exp['runs'] if not r['warmup'] and r['label'] == version and r['inflight'] == 6]
        print(version, 'reserved median', statistics.median(r['gpu_memory_reserved_peak'] for r in subset),
              'requested median', statistics.median(r['gpu_memory_requested_peak'] for r in subset))
print('Exported measurements.json and ncu CSVs; all certificate comparisons passed')
