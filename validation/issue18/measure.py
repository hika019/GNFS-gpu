"""Fixed S3/16K domains: interleaved bitmap-rank A/B and separate event diagnostics."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.bench import execute, manifest, parse_log
from tools.timing_study import certificates


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old', type=Path, required=True)
    p.add_argument('--new', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=['ab', 'events'], default='ab')
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--tiles', type=int)
    p.add_argument('--inflight', type=int, default=6)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    binaries = dict(old=args.old.resolve(), new=args.new.resolve())
    info = manifest(ROOT, sys.argv, 'issue18: same logical tile, q, polynomial, seed and cofactor budget')
    info['binaries'] = {k: dict(path=str(v), sha256=hashlib.sha256(v.read_bytes()).hexdigest()) for k, v in binaries.items()}
    info['runs'] = []
    env = {k: v for k, v in os.environ.items() if not k.startswith('GNFS_')}
    env.update(GNFS_NVRTC_CACHE=str(ROOT / 'out/issue18/cache'), CUDA_CACHE_DISABLE='1', GNFS_KERNEL_TIMING='0')
    number = '114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541'
    for geometry, width, height, full in [('s3', 8192, 4096, 1760), ('16k', 16384, 8192, 440)]:
        reference = {}
        for repeat in range(-1, args.rounds if args.mode == 'ab' else 1):
            for label in (['old', 'new'] if repeat % 2 == 0 else ['new', 'old']):
                warmup = repeat < 0
                tiles = 64 if warmup or args.mode == 'events' else args.tiles or full
                folder = args.out / f'{geometry}-{label}-{repeat}'
                folder.mkdir()
                command = [str(binaries[label]), number, '--poly-file', str(ROOT / 'polys/rsa129.poly'),
                           '--B', '6000000', '--lp', '268435456', '--k', '2', '--width', str(width),
                           '--height', str(height), '--q-min', '1000000', '--q-max', '1003000', '--q-tiles', '8',
                           '--tiles', str(tiles), '--gpu-inflight', str(args.inflight), '--log-every', '100',
                           '--relation-dir', str((folder / 'rels').resolve())]
                settings = dict(env)
                if args.mode == 'events' and not warmup:
                    settings['GNFS_KERNEL_TIMING'] = '1'
                code, wall, peak = execute(command, folder / 'stdout.log', folder / 'stderr.log', settings)
                assert code == 0, (command, code)
                record = dict(geometry=geometry, label=label, repeat=repeat, warmup=warmup, tiles=tiles,
                              command=command, process_wall_seconds=wall, peak_rss_bytes=peak,
                              certificate_sha256=certificates(folder / 'rels'))
                record.update(parse_log((folder / 'stderr.log').read_text()))
                key = tiles
                assert record['certificate_sha256'] == reference.setdefault(key, record['certificate_sha256'])
                info['runs'].append(record)
                (args.out / 'results.json').write_text(json.dumps(info, indent=2) + '\n')
                print(geometry, label, repeat, record.get('wall_seconds'), record.get('gpu_memory_reserved_peak'), flush=True)


if __name__ == '__main__':
    main()
