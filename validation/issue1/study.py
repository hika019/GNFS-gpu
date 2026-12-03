"""Complete issue 1 evidence: fixed 16K domains, kernel DRAM counters and exact bitmap audit."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.bench import execute, manifest, parse_log, relation_stats
from tools.timing_study import certificates

N = '114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541'


def kernel_metrics(path):
    lines = path.read_text(encoding='utf-8-sig').splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith('"ID","Process ID"'))
    kernels = {}
    for row in csv.DictReader(lines[first:]):
        if not row.get('ID', '').isdigit():
            continue
        item = kernels.setdefault(int(row['ID']), dict(name=row['Kernel Name'], metrics={}))
        item['metrics'][row['Metric Name']] = float(row['Metric Value'].replace(',', ''))
    assert kernels
    return dict(launches=len(kernels), dram_read_bytes=sum(k['metrics']['dram__bytes_read.sum'] for k in kernels.values()),
                dram_write_bytes=sum(k['metrics']['dram__bytes_write.sum'] for k in kernels.values()),
                gpu_time_ns=sum(k['metrics']['gpu__time_duration.sum'] for k in kernels.values()), kernels=list(kernels.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['ncu', 'ab', 'audit', 'fallbacks'], required=True)
    p.add_argument('--old', type=Path, default=ROOT / 'out/step5b/base/gnfs_native.exe')
    p.add_argument('--fused', type=Path, default=ROOT / 'out/step5b/new3/gnfs_native.exe')
    p.add_argument('--current', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--ncu', type=Path, default=Path('C:/Program Files/NVIDIA Corporation/Nsight Compute 2026.3.1/target/windows-desktop-win7-x64/ncu.exe'))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    binaries = dict(old=args.old.resolve(), fused=args.fused.resolve(), current=args.current.resolve())
    historical = json.loads((ROOT / 'validation/step5b/manifest.json').read_text())
    info = manifest(ROOT, sys.argv, 'issue1: original 16K geometry, fixed polynomial/seed/budget')
    info['binaries'] = {k: dict(path=str(v), sha256=hashlib.sha256(v.read_bytes()).hexdigest()) for k, v in binaries.items()}
    assert info['binaries']['old']['sha256'] == historical['base_binary']['sha256']
    assert info['binaries']['fused']['sha256'] == historical['new_binary']['sha256']
    info['runs'] = []
    env = {k: v for k, v in os.environ.items() if not k.startswith('GNFS_')}
    env.update(GNFS_NVRTC_CACHE=str(ROOT / 'out/issue1/cache'), GNFS_KERNEL_TIMING='0', CUDA_CACHE_DISABLE='1', GNFS_GEOMETRIC_DEDUP='0')
    reference = {}
    plan = []
    if args.mode == 'ab':
        for repeat in range(-1, args.rounds):
            for label in (['old', 'fused', 'current'] if repeat % 2 == 0 else ['current', 'fused', 'old']):
                plan.append((label, 1000000, repeat, 2 if repeat < 0 else 440, {}))
    elif args.mode == 'fallbacks':
        plan = [(label, 1000000, 0, 220, dict(GNFS_PROFILE='1')) for label in binaries]
    else:
        for qmin in (1000000, 1001500, 1002900):
            labels = ['old', 'fused', 'current'] if args.mode == 'ncu' else ['current', 'audit']
            for label in labels:
                settings = dict(GNFS_PROFILE='1') if args.mode == 'audit' else {}
                if label == 'audit':
                    settings['GNFS_SIEVE_BITMAP_AUDIT'] = '1'
                plan.append((label, qmin, 0, 1, settings))
    for label, qmin, repeat, tiles, settings in plan:
        folder = args.out / f'{label}-{qmin}-{repeat}'
        folder.mkdir()
        width, height, qtiles = (8192, 4096, 8) if args.mode == 'fallbacks' else (16384, 8192, 2)
        command = [str(binaries['current' if label == 'audit' else label]), N, '--poly-file', str(ROOT / 'polys/rsa129.poly'),
                   '--B', '6000000', '--lp', '268435456', '--k', '2', '--width', str(width), '--height', str(height),
                   '--q-min', str(qmin), '--q-max', '1003000', '--q-tiles', str(qtiles), '--tiles', str(tiles),
                   '--gpu-inflight', '6' if args.mode == 'ab' else '1', '--log-every', '100',
                   '--relation-dir', str((folder / 'rels').resolve())]
        executed = command
        if args.mode == 'ncu':
            executed = [str(args.ncu), '--clock-control', 'none', '--metrics',
                        'dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum', '--csv', *command]
        output = folder / ('metrics.csv' if args.mode == 'ncu' else 'stdout.log')
        code, wall, peak = execute(executed, output, folder / 'stderr.log', dict(env, **settings))
        assert code == 0, (label, qmin, code)
        log = (folder / 'stderr.log').read_text()
        record = dict(label=label, qmin=qmin, repeat=repeat, tiles=tiles, warmup=repeat < 0, command=executed,
                      env=settings, process_wall_seconds=wall, peak_rss_bytes=peak, certificate_sha256=certificates(folder / 'rels'))
        record.update(parse_log(log))
        record.update(relation_stats(folder / 'rels'))
        assert record['raw_relations'] > 0
        signature = (record['certificate_sha256'], record['unique_sha256'])
        assert signature == reference.setdefault((qmin, tiles), signature), (label, qmin, signature)
        if label == 'audit':
            assert 'sieve_bitmap_audit width=16384 height=8192 matched_words=4194304 points=134217728' in log
            assert 'count=fused_tiles total=1' in log
            record['matched_bitmap_words'] = 4194304
        if args.mode == 'ncu':
            record['ncu'] = kernel_metrics(output)
        if args.mode in ('audit', 'fallbacks'):
            record['fallback_counts'] = {k: int(v) for k, v in re.findall(r'profile count=(\w*fallback\w*) total=(\d+)', log)}
            if label != 'old':
                assert not any(v for k, v in record['fallback_counts'].items() if k.startswith('fused_')), record['fallback_counts']
        info['runs'].append(record)
        (args.out / 'results.json').write_text(json.dumps(info, indent=2) + '\n')
        print(args.mode, label, qmin, repeat, record.get('wall_seconds'), record.get('ncu', {}).get('dram_read_bytes'), flush=True)


if __name__ == '__main__':
    main()
