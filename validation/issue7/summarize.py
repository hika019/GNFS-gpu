"""Summarize sharing comparisons without mixing different q_tiles or search domains."""
import argparse
import json
from pathlib import Path
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    result = {}
    fields = ('wall_seconds', 'process_wall_seconds', 'gpu_memory_requested_peak', 'gpu_memory_reserved_peak',
              'entry_sharing_hits', 'entry_sharing_builds', 'entry_sharing_bypass', 'entry_sharing_raw_builds',
              'entry_sharing_generated_roots', 'entry_sharing_lock_wait_ns', 'entry_sharing_resident_lock_calls',
              'entry_sharing_resident_wait_ns', 'entry_sharing_resident_hold_ns', 'entry_sharing_peak_bytes', 'sharing_hit_rate')
    for mode in ('matrix', 'overhead', 'chunks'):
        data = json.loads((args.directory / f'{mode}.json').read_text())
        result[mode] = {}
        references = {}
        for row in data['runs']:
            requested = int(row['command'][row['command'].index('--tiles') + 1])
            assert row['tiles'] == requested
            key = (row['qtiles'], requested, row['candidate_chunk'])
            assert row['certificate_sha256'] == references.setdefault(key, row['certificate_sha256'])
            assert row['entry_sharing_live_bytes'] == 0
        for qtiles in sorted({r['qtiles'] for r in data['runs']}):
            result[mode][str(qtiles)] = {}
            for label in sorted({r['label'] for r in data['runs']}):
                rows = [r for r in data['runs'] if not r['warmup'] and r['qtiles'] == qtiles and r['label'] == label]
                assert len(rows) == 3
                summary = dict(tiles=rows[0]['tiles'], certificate_sha256=rows[0]['certificate_sha256'])
                for field in fields:
                    values = [r.get(field) for r in rows]
                    if all(isinstance(x, (int, float)) for x in values):
                        summary[field] = dict(median=statistics.median(values), min=min(values), max=max(values))
                result[mode][str(qtiles)][label] = summary
        if mode == 'overhead':
            # This PR changes host telemetry only. Validate transfer counters as well
            # as certificates against the uninstrumented master in the bypass path.
            rows = [r for r in data['runs'] if not r['warmup']]
            for field in ('gpu_memory_h2d_bytes', 'gpu_memory_d2h_bytes'):
                assert len({r[field] for r in rows}) == 1, (field, [r[field] for r in rows])
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
