"""Compare immutable Entry/trial sharing ON/OFF with fixed q_tiles and internal splits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.bench import execute, manifest, parse_log, relation_stats
from tools.timing_study import certificates

N = '114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--mode', choices=['matrix', 'chunks', 'overhead'], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=3)
    args = p.parse_args()
    if args.mode == 'overhead' and not args.baseline:
        p.error('--baseline is required for overhead comparison')
    args.out.mkdir(parents=True, exist_ok=False)
    binaries = dict(on=args.binary.resolve(), off=args.binary.resolve())
    if args.mode == 'overhead':
        binaries['baseline'] = args.baseline.resolve()
    info = manifest(ROOT, sys.argv, 'issue7: same region per ON/OFF pair; no profiling/event timing')
    info['binaries'] = {k: dict(path=str(v), sha256=hashlib.sha256(v.read_bytes()).hexdigest()) for k, v in binaries.items()}
    info['runs'] = []
    env = {k: v for k, v in os.environ.items() if not k.startswith('GNFS_')}
    env.update(GNFS_NVRTC_CACHE=str(ROOT / 'out/issue7/cache'), GNFS_KERNEL_TIMING='0', CUDA_CACHE_DISABLE='1', GNFS_GEOMETRIC_DEDUP='0')
    cases = [(q, 220 * q, None) for q in (1, 4, 16)] if args.mode == 'matrix' else [(1, 8, 4096)] if args.mode == 'chunks' else [(1, 1760, None)]
    references = {}
    for qtiles, full, chunk in cases:
        for repeat in range(-1, args.rounds):
            labels = list(binaries)
            if repeat % 2:
                labels.reverse()
            for label in labels:
                tiles = min(2 if chunk else 64, full) if repeat < 0 else full
                folder = args.out / f'q{qtiles}-{label}-{repeat}'
                folder.mkdir()
                settings = dict(env, GNFS_ENTRY_SHARING='0' if label == 'off' else '1')
                if chunk:
                    settings['GNFS_CANDIDATE_CHUNK'] = str(chunk)
                command = [str(binaries[label]), N, '--poly-file', str(ROOT / 'polys/rsa129.poly'),
                           '--B', '6000000', '--lp', '268435456', '--k', '2', '--width', '8192', '--height', '4096',
                           '--q-min', '1000000', '--q-max', '1030000' if args.mode == 'overhead' else '1003000', '--q-tiles', str(qtiles), '--tiles', str(tiles),
                           '--gpu-inflight', '6', '--log-every', '100', '--relation-dir', str((folder / 'rels').resolve())]
                code, wall, peak = execute(command, folder / 'stdout.log', folder / 'stderr.log', settings)
                assert code == 0, (command, code)
                log = (folder / 'stderr.log').read_text()
                record = dict(label=label, qtiles=qtiles, repeat=repeat, warmup=repeat < 0, candidate_chunk=chunk,
                              command=command, sharing_enabled=label != 'off', process_wall_seconds=wall, peak_rss_bytes=peak)
                record.update(parse_log(log))
                record.update(relation_stats(folder / 'rels'))
                assert record['tiles'] == tiles, (label, qtiles, record['tiles'], tiles)
                record['certificate_sha256'] = certificates(folder / 'rels')
                assert record['raw_relations'] > 0
                signature = (record['certificate_sha256'], record['unique_sha256'])
                assert signature == references.setdefault((qtiles, tiles, chunk), signature), (qtiles, label, signature)
                assert record['entry_sharing_live_bytes'] == 0
                if not record['warmup']:
                    assert record['nvrtc_cache'] == 'hit', record['nvrtc_cache']
                if label != 'baseline':
                    assert record['entry_sharing_raw_builds'] == record['entry_sharing_builds'] + record['entry_sharing_bypass']
                    assert record['entry_sharing_generated_roots'] > 0
                    assert record['entry_sharing_resident_lock_calls'] >= record['entry_sharing_raw_builds']
                    assert record['entry_sharing_resident_hold_ns'] > 0
                if label == 'off' or (qtiles == 1 and not chunk):
                    for field in ('hits', 'builds', 'peak_bytes', 'lock_wait_ns'):
                        assert record['entry_sharing_' + field] == 0, (label, field, record)
                elif not record['warmup']:
                    assert record['entry_sharing_hits'] > 0
                accesses = record['entry_sharing_hits'] + record['entry_sharing_builds']
                record['sharing_hit_rate'] = record['entry_sharing_hits'] / accesses if accesses else None
                info['runs'].append(record)
                (args.out / 'results.json').write_text(json.dumps(info, indent=2) + '\n')
                print(args.mode, qtiles, label, repeat, record['wall_seconds'], record.get('entry_sharing_raw_builds'), record['sharing_hit_rate'], flush=True)


if __name__ == '__main__':
    main()
