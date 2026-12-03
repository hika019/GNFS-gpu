"""Interleaved fixed-region inflight sharing comparison; run with a bundled Python.

python validation/inflight/measure.py --mode ab --out out/inflight/ab
python validation/inflight/measure.py --mode profile --out out/inflight/profile
Outputs are new directories. No saved relation directory is reused or deleted.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.bench import execute, manifest, parse_log, relation_stats

N = '114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541'
p = argparse.ArgumentParser()
p.add_argument('--mode', choices=('ab', 'profile'), required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--base', type=Path, default=REPO / 'out/step5d/selected/gnfs_native.exe')
p.add_argument('--new', type=Path, default=REPO / 'out/inflight/new/gnfs_native.exe')
p.add_argument('--rounds', type=int, default=3)
p.add_argument('--tiles', type=int, default=256)
p.add_argument('--qtiles', type=int, nargs='+', default=[1, 4, 16])
p.add_argument('--exception-cap', type=int)
p.add_argument('--include-off', action='store_true', help='include sharing-off control')
a = p.parse_args()
a.out.mkdir(parents=True)
env = {k: v for k, v in os.environ.items() if not k.startswith('GNFS_')}
env.update(CUDA_CACHE_DISABLE='1', GNFS_NVRTC_CACHE=str(REPO / 'out/inflight/warm-cache'), GNFS_KERNEL_TIMING='0')
binaries = {'base': a.base.resolve(), 'new': a.new.resolve(), 'off': a.new.resolve()}
info = manifest(REPO, sys.argv, 'inflight: fixed q range and logical tile geometry')
info['binary_sha256'] = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in binaries.items()}
runs = []
references = {}

def run(label, qtiles, inflight, round_no, warmup=False):
    folder = a.out / f'{label}-q{qtiles}-i{inflight}-r{round_no}'
    folder.mkdir()
    cmd = [str(binaries[label]), N, '--poly-file', str(REPO / 'polys/rsa129.poly'),
           '--B', '6000000', '--lp', '268435456', '--k', '2', '--q-min', '1000000',
           '--q-max', '1003000', '--width', '8192', '--height', '4096', '--q-tiles', str(qtiles),
           '--tiles', '64' if a.mode == 'profile' or warmup else str(a.tiles),
           '--gpu-inflight', str(inflight), '--log-every', '100', '--relation-dir', str(folder / 'rels')]
    settings = dict(env)
    if label == 'off':
        settings['GNFS_ENTRY_SHARING'] = '0'
    if a.exception_cap is not None:
        settings['GNFS_ENTRY_EXCEPTION_CAP'] = str(a.exception_cap)
    if a.mode == 'profile' and not warmup:
        settings['GNFS_PROFILE'] = '1'
    code, wall, peak = execute(cmd, folder / 'stdout.log', folder / 'stderr.log', settings)
    log = (folder / 'stderr.log').read_text()
    record = dict(label=label, qtiles=qtiles, inflight=inflight, round=round_no, warmup=warmup,
                  exit_code=code, process_wall_seconds=wall, peak_rss_bytes=peak, argv=cmd)
    record.update(parse_log(log))
    sharing = re.search(r'entry_sharing (.*)', log)
    if sharing:
        record['sharing'] = {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', sharing[1])}
        assert record['sharing']['live_bytes'] == 0, record
    if label != 'base':
        assert sharing, log
    if code:
        raise RuntimeError(log)
    record.update(relation_stats(folder / 'rels'))
    cert = hashlib.sha256()
    for shard in sorted((folder / 'rels').glob('tile-*.rels'), key=lambda f: int(f.stem[5:])):
        for line in shard.read_text().splitlines():
            if not line.startswith('#'):
                cert.update((line + '\n').encode())
    record['ordered_certificates_sha256'] = cert.hexdigest()
    if a.mode == 'profile' and not warmup:
        record['profile_counts'] = {k: int(v) for k, v in re.findall(r'profile count=(\w+) total=(\d+)', log)}
        record['profile_kernels'] = {k: dict(seconds=float(s), launches=int(n)) for k, s, n in
                                     re.findall(r'profile kernel=(.*?) seconds=([0-9.]+) launches=(\d+)', log)}
        counts = record['profile_counts']
        if label != 'base':
            assert counts['entry_normal'] + counts['entry_exceptions'] == counts['entry_generated'], counts
    if not warmup:
        key = qtiles
        reference = references.setdefault(key, cert.hexdigest())
        assert reference == cert.hexdigest(), (label, qtiles, inflight, 'certificate mismatch')
    runs.append(record)
    (a.out / 'results.json').write_text(json.dumps(dict(manifest=info, runs=runs), indent=1) + '\n')
    print(json.dumps({k: record.get(k) for k in ('label', 'qtiles', 'inflight', 'round', 'warmup',
                                              'wall_seconds', 'gpu_memory_requested_peak', 'ordered_certificates_sha256')}), flush=True)

for label in ('base', 'new'):
    run(label, 4, 6, 0, warmup=True)
for qtiles in a.qtiles:
    if a.mode == 'profile':
        for label in (('base', 'off', 'new') if a.include_off else ('base', 'new')):
            run(label, qtiles, 1, 1)
    else:
        for i in range(1, a.rounds + 1):
            for label in (('base', 'new', 'off') if a.include_off and i % 2 else ('off', 'new', 'base') if a.include_off else ('base', 'new') if i % 2 else ('new', 'base')):
                run(label, qtiles, 6, i)
        for inflight in (1, 4):
            run('new', qtiles, inflight, 1)
summary = []
for qtiles in a.qtiles:
    for label in ('base', 'off', 'new'):
        selected = [r for r in runs if not r['warmup'] and r['qtiles'] == qtiles and r['label'] == label
                    and r['inflight'] == (1 if a.mode == 'profile' else 6)]
        if selected:
            values = [r['wall_seconds'] for r in selected]
            summary.append(dict(qtiles=qtiles, label=label, wall_median=statistics.median(values),
                                wall_min=min(values), wall_max=max(values), runs=len(values)))
(a.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
print(json.dumps(summary), flush=True)
