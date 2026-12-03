"""Compare an unchanged dense CPU oracle and the bounded reference on identical tiles."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import bench


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old', type=Path, required=True)
    p.add_argument('--new', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--case', help='run only the named fixture')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, GNFS_GEOMETRIC_DEDUP='0')
    cases = [
        ('band-tail', 1024, 513, []),
        ('row-split', 262145, 1, ['--all']),
        ('exact-tail', 65, 3, ['--all', '--exact-audit']),
        ('special-q', 1024, 257, ['--q-min', '3001', '--q-max', '3100']),
        ('large-band', 4096, 2049, []),
        ('sparse-large', 16384, 1024, ['--poly-file', str(Path('polys/rsa129.poly').resolve())]),
    ]
    results = dict(binaries={k: dict(path=str(v.resolve()), sha256=hashlib.sha256(v.read_bytes()).hexdigest())
                            for k, v in [('old', args.old), ('new', args.new)]}, runs=[])
    reference = {}
    for name, width, height, extra in cases:
        if args.case and args.case != name:
            continue
        number = '1000000016000000063'
        if '--poly-file' in extra:
            poly = Path(extra[extra.index('--poly-file') + 1]).read_text()
            number = re.search(r'^n:\s*(\d+)', poly, re.M)[1]
        for repeat in range(args.runs):
            for label in (['old', 'new'] if repeat % 2 == 0 else ['new', 'old']):
                folder = args.out / f'{name}-{repeat}-{label}'
                folder.mkdir()
                binary = args.old if label == 'old' else args.new
                command = [str(binary.resolve()), number, '--cpu',
                           '--B', '3000', '--lp', '60000', '--width', str(width),
                           '--height', str(height), '--tiles', '1', '--sieve-only',
                           '--relation-dir', str((folder / 'rels').resolve()), *extra]
                rc, wall, peak = bench.execute(command, folder / 'stdout.txt', folder / 'stderr.txt', env)
                assert rc == 0, (command, rc)
                text = (folder / 'stderr.txt').read_text()
                shard = (folder / 'rels' / 'tile-0.rels').read_text()
                # Preserve order and every factor certificate, ignoring only timing footer.
                records = '\n'.join(s for s in shard.splitlines() if not s.startswith('# Total '))
                counters = re.findall(r'(?:residual_candidates|rejected|verified|exact|backend|both|missed_by_sieve|missed_by_cofactor|backend_only)=\d+', text)
                signature = dict(sha256=hashlib.sha256(records.encode()).hexdigest(), counters=counters)
                assert signature == reference.setdefault(name, signature), (name, label, signature, reference[name])
                results['runs'].append(dict(case=name, label=label, repeat=repeat, wall_seconds=wall,
                                            peak_rss_bytes=peak, command=command, **signature))
                (args.out / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
                print(name, repeat, label, round(wall, 3), peak, flush=True)


if __name__ == '__main__':
    main()
