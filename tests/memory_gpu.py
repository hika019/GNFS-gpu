"""Actual allocation caps, cross-stream reuse, fallback and exact certificates."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from python.runfiles import runfiles

import sys
binary = Path(sys.argv[1])
if not binary.is_file():
    binary = Path(runfiles.Create().Rlocation(sys.argv[1]))
binary = binary.resolve()

with tempfile.TemporaryDirectory(prefix='gnfs-memory-') as tmp:
    root = Path(tmp)
    poly = root/'nonmonic.poly'
    poly.write_text('n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
    env = {k:v for k,v in os.environ.items() if not k.startswith('GNFS_')}
    env['GNFS_NVRTC_CACHE'] = str(root/'cache')
    def run(name, flags, overrides=None, large=False):
        output = root/name
        cmd = [str(binary), '10763', '--poly-file', str(poly), '--B', '100', '--lp', '300',
               '--width', '1024' if large else '127', '--height', '64' if large else '31',
               '--tiles', '2' if large else '16', '--q-min', '101', '--q-max', '181',
               '--q-tiles', '16', '--audit', '--exact-audit', '--sieve-only',
               '--relation-dir', str(output)] + flags
        r = subprocess.run(cmd, env=dict(env, **(overrides or {})), capture_output=True, text=True, timeout=180)
        assert r.returncode == 0, (cmd, r.stderr)
        rows = [[x for x in f.read_text().splitlines() if not x.startswith('#')]
                for f in sorted(output.glob('tile-*.rels'), key=lambda f:int(f.stem[5:]))]
        assert len(rows) == (2 if large else 16) and any(rows), r.stderr
        metrics = {}
        for line in r.stderr.splitlines():
            if re.search(r'\bgpu_(pool|memory) ', line):
                metrics.update({k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)})
        assert metrics['reserved_peak'] <= metrics['budget'], metrics
        assert metrics['current_reserved'] == metrics['current_live_rounded'] + metrics['free_cached'], metrics
        assert metrics['free_cached'] <= metrics['cache_limit'], metrics
        metrics['wall_seconds'] = float(re.search(r'\bwall_seconds=([\d.]+)',r.stderr)[1])
        metrics['hit_rate'] = metrics['cache_hits'] / (metrics['allocs'] + metrics['cache_hits'])
        print(json.dumps(dict(name=name, **metrics)), flush=True)
        return rows, metrics
    reference, _ = run('reference', ['--gpu-inflight','1'])
    for streams in (1,2,4,6):
        for fallback in (False,True):
            overrides = {'GNFS_FUSED_SIEVE':'1'}
            if fallback:
                overrides.update(GNFS_FUSED_SPILL_CAP='1', GNFS_FUSED_BUCKET_CAP='1',
                                 GNFS_FUSED_LIST_CAP='1', GNFS_RESIEVE_SLOTS='0')
            rows, _ = run(f'streams-{streams}-fallback-{fallback}', ['--gpu-inflight',str(streams)], overrides)
            assert rows == reference
    reference, _ = run('large-reference', ['--gpu-inflight','1','--all'], large=True)
    rows, metrics = run('budget-1mib', ['--gpu-inflight','6','--gpu-memory-budget-mib','1','--all'], large=True)
    assert rows == reference and metrics['reserved_peak'] <= 1024*1024 and metrics['budget_retries'] > 0, metrics
    print('1/2/4/6 streams, forced fallback, minimum-budget chunk splits: exact certificates agree')
