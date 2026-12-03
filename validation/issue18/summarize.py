"""Summarize paired runs and exact bitmap scan/resieve Nsight kernel groups."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def ncu(path):
    lines = path.read_text(encoding='utf-8-sig').splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('"ID","Process ID"'))
    kernels = {}
    for row in csv.DictReader(lines[start:]):
        if not row.get('ID', '').isdigit():
            continue
        kernel = kernels.setdefault(int(row['ID']), dict(name=row['Kernel Name'], metrics={}))
        kernel['metrics'][row['Metric Name']] = float(row['Metric Value'].replace(',', ''))
    first = next(i for i in sorted(kernels) if kernels[i]['name'] in ('bit_counts', 'bit_scan_block'))
    end = next(i for i in sorted(kernels) if i > first and kernels[i]['name'] == 'bits_list')
    groups = dict(bitmap_scan=[v for i, v in kernels.items() if first <= i < end],
                  bit_rank_consumers=[v for v in kernels.values() if v['name'] in ('walk', 'walk_fk')])
    result = {}
    for name, launches in groups.items():
        assert launches, name
        result[name] = dict(launches=len(launches),
                            time_ns=sum(k['metrics']['gpu__time_duration.sum'] for k in launches),
                            dram_read_bytes=sum(k['metrics']['dram__bytes_read.sum'] for k in launches),
                            dram_write_bytes=sum(k['metrics']['dram__bytes_write.sum'] for k in launches),
                            l2_hit_pct_range=[min(k['metrics']['lts__t_sector_hit_rate.pct'] for k in launches),
                                              max(k['metrics']['lts__t_sector_hit_rate.pct'] for k in launches)])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ab', type=Path, required=True)
    p.add_argument('--events', type=Path, required=True)
    p.add_argument('--ncu-old', type=Path, required=True)
    p.add_argument('--ncu-new', type=Path, required=True)
    args = p.parse_args()
    result = dict(ab={}, events={}, ncu=dict(old=ncu(args.ncu_old), new=ncu(args.ncu_new)))
    for name, path in [('ab', args.ab), ('events', args.events)]:
        runs = [r for r in json.loads(path.read_text())['runs'] if not r['warmup']]
        for geometry in ('s3', '16k'):
            result[name][geometry] = {}
            for label in ('old', 'new'):
                rows = [r for r in runs if r['geometry'] == geometry and r['label'] == label]
                fields = ['wall_seconds', 'process_wall_seconds', 'gpu_memory_requested_peak', 'gpu_memory_reserved_peak']
                summary = {field: dict(median=statistics.median(r[field] for r in rows),
                                       min=min(r[field] for r in rows), max=max(r[field] for r in rows)) for field in fields}
                if name == 'events':
                    summary['all_scan_ms'] = sum(k['sample_ms'] for k in rows[0]['kernel_times']
                                                if k['kernel'] in ('bit_counts', 'bit_scan_block', 'scan_block32', 'scan_add32'))
                result[name][geometry][label] = summary
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
