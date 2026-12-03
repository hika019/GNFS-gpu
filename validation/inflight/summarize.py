"""Export immutable run records and compact summaries after measurement."""
import argparse
import json
from pathlib import Path
import statistics

p = argparse.ArgumentParser()
p.add_argument('--short', type=Path, required=True)
p.add_argument('--full', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
result = {}
for name, folder in [('short', a.short), ('full', a.full)]:
    data = json.loads((folder / 'results.json').read_text())
    groups = {}
    references = {}
    for run in data['runs']:
        assert run['exit_code'] == 0, run
        if run['warmup']:
            continue
        key = run['qtiles']
        reference = references.setdefault(key, run['ordered_certificates_sha256'])
        assert reference == run['ordered_certificates_sha256'], run
        if run['label'] != 'base':
            assert run['sharing']['live_bytes'] == 0, run
        groups.setdefault((run['label'], run['qtiles'], run['inflight']), []).append(run)
    summaries = []
    for (label, qtiles, inflight), runs in groups.items():
        entry = dict(label=label, qtiles=qtiles, inflight=inflight, runs=len(runs))
        for metric in ('wall_seconds', 'gpu_memory_requested_peak', 'gpu_memory_reserved_peak'):
            values = [r[metric] for r in runs]
            entry[metric] = dict(median=statistics.median(values), min=min(values), max=max(values))
        if label != 'base':
            entry['sharing_runs'] = [r['sharing'] for r in runs]
            entry['hit_fractions'] = [r['sharing']['hits'] / (r['sharing']['hits'] + r['sharing']['builds'])
                                      if r['sharing']['hits'] + r['sharing']['builds'] else 0 for r in runs]
        summaries.append(entry)
    result[name] = dict(**data, summaries=summaries)
a.out.write_text(json.dumps(result, indent=1) + '\n')
for name, data in result.items():
    for summary in data['summaries']:
        print(name, json.dumps(summary))
