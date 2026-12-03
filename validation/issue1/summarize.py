"""Summarize the fixed-domain evidence for issue 1; keep profiling separate from wall benchmarks."""
import argparse
import json
from pathlib import Path
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    data = {name: json.loads((args.directory / f'{name}.json').read_text()) for name in ('ab', 'ncu', 'audit', 'fallbacks')}
    result = dict(ab={}, ncu={}, bitmap_audits=[], fallbacks={})
    for label in ('old', 'fused', 'current'):
        rows = [r for r in data['ab']['runs'] if r['label'] == label and not r['warmup']]
        assert len(rows) == 3
        result['ab'][label] = {}
        for field in ('wall_seconds', 'process_wall_seconds', 'gpu_memory_requested_peak', 'gpu_memory_reserved_peak'):
            values = [r[field] for r in rows]
            result['ab'][label][field] = dict(median=statistics.median(values), min=min(values), max=max(values))
        values = [r['unique_relations'] / r['wall_seconds'] for r in rows]
        result['ab'][label]['unique_per_native_second'] = dict(median=statistics.median(values), min=min(values), max=max(values))
        result['ab'][label]['unique_relations'] = rows[0]['unique_relations']
        result['ab'][label]['certificate_sha256'] = rows[0]['certificate_sha256']
        result['ncu'][label] = [dict(qmin=r['qmin'], raw_relations=r['raw_relations'],
                                   dram_read_bytes=r['ncu']['dram_read_bytes'], dram_write_bytes=r['ncu']['dram_write_bytes'])
                               for r in data['ncu']['runs'] if r['label'] == label]
        result['fallbacks'][label] = next(r['fallback_counts'] for r in data['fallbacks']['runs'] if r['label'] == label)
    for r in data['audit']['runs']:
        if r['label'] == 'audit':
            result['bitmap_audits'].append(dict(qmin=r['qmin'], matched_words=r['matched_bitmap_words'], certificate_sha256=r['certificate_sha256']))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
