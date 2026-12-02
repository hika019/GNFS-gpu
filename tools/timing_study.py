"""Paired off/on, cold/warm kernel-timing study on a fixed native command.

Interleave off/on order across rounds; report overhead, certificate equality and
stage GPU work shares. GPU work sums overlap across streams and are NOT E2E shares.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tools import bench


def certificates(directory):
    digest = hashlib.sha256()
    for shard in sorted(directory.glob('tile-*.rels'), key=lambda p: int(p.stem[5:])):
        digest.update(shard.name.encode() + b'\n')
        with shard.open('rb') as source:
            for line in source:
                if not line.startswith(b'# Total '):
                    digest.update(line)
    return digest.hexdigest()


def summarize(records):
    groups = {}
    for cache in ('cold', 'warm'):
        for mode in ('off', 'on'):
            groups[cache + '-' + mode] = bench.summarize([
                r for r in records if r['cache_state'] == cache and r['timing'] == mode])
    overhead = {}
    for cache in ('cold', 'warm'):
        overhead[cache] = {}
        for metric in ('process_wall_seconds', 'wall_seconds'):
            a, b = groups[cache+'-off'][metric]['median'], groups[cache+'-on'][metric]['median']
            overhead[cache][metric] = b/a-1 if a else None
    equal = len({(r['unique_sha256'], r['certificate_sha256'], r['raw_relations'], r['tiles']) for r in records}) == 1
    complete = all(r['gpu_timing_pending']==0 and r['gpu_timing_dropped']==0 and
                   r['gpu_timing_extra_syncs']==0 and r['gpu_timing_samples']>0
                   for r in records if r['timing']=='on')
    return dict(groups=groups, overhead=overhead, identical_relations_and_certificates=equal,
                complete_timing_samples=complete,
                overhead_target_met=all(v is not None and v <= .05 for c in overhead.values() for v in c.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--sample-every', type=int, default=1)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if args.runs < 3 or args.sample_every < 1 or '{rels}' not in command:
        parser.error('at least 3 rounds, positive sample period, and a command containing {rels} are required')
    base = Path(os.environ.get('BUILD_WORKING_DIRECTORY', os.getcwd()))
    out = (base / args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for round_index in range(args.runs):
        caches = ('cold', 'warm') if round_index%2==0 else ('warm', 'cold')
        modes = ('off', 'on') if round_index%2==0 else ('on', 'off')
        for cache in caches:
            for mode in modes:
                folder = out / f'round-{round_index+1}-{cache}-{mode}'
                result = bench.main(['--out', str(folder), '--runs', '1', '--cache-state', cache,
                                     '--kernel-timing', mode, '--sample-every', str(args.sample_every),
                                     '--label', f'{cache};timing-{mode}',
                                     *(['--warm-cache-dir', str(out/'warm-cache')] if cache=='warm' else []),
                                     '--', *command])
                record = dict(result['runs'][0], cache_state=cache, timing=mode, round=round_index+1,
                              certificate_sha256=certificates(folder/'run-1/rels'))
                records.append(record)
                report = dict(command=command, runs=records, sample_every=args.sample_every)
                if len(records)==4*args.runs:
                    report.update(summarize(records))
                (out/'study.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    keys = sorted({key for r in records for key, value in r.items() if not isinstance(value,(dict,list))})
    with (out/'study.csv').open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    if not report['identical_relations_and_certificates'] or not report['complete_timing_samples']:
        raise SystemExit('relation/certificate mismatch or dropped/pending timing samples; see study.json')
    print(json.dumps({k:v for k,v in report.items() if k not in ('runs','command','groups')}, indent=2))
    return report


if __name__ == '__main__':
    main()
