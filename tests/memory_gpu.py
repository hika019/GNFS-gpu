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
    def run(name, flags, overrides=None, large=False, tiles=None):
        output = root/name
        tile_count = tiles if tiles is not None else (2 if large else 16)
        cmd = [str(binary), '10763', '--poly-file', str(poly), '--B', '100', '--lp', '300',
               '--width', '1024' if large else '127', '--height', '64' if large else '31',
               '--tiles', str(tile_count), '--q-min', '101', '--q-max', '181',
               '--q-tiles', '16', '--audit', '--exact-audit', '--sieve-only',
               '--relation-dir', str(output)] + flags
        r = subprocess.run(cmd, env=dict(env, **(overrides or {})), capture_output=True, text=True, timeout=180)
        assert r.returncode == 0, (cmd, r.stderr)
        rows = [[x for x in f.read_text().splitlines() if not x.startswith('#')]
                for f in sorted(output.glob('tile-*.rels'), key=lambda f:int(f.stem[5:]))]
        assert len(rows) == tile_count and any(rows), r.stderr
        metrics = {}
        for line in r.stderr.splitlines():
            if re.search(r'\bgpu_(pool|memory) ', line):
                metrics.update({k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)})
                m = re.search(r'\bpool_mode=(\w+)', line)
                if m:
                    metrics['pool_mode'] = m.group(1)
        assert metrics['reserved_peak'] <= metrics['budget'], metrics
        assert metrics['current_reserved'] == metrics['current_live_rounded'] + metrics['free_cached'], metrics
        assert metrics['free_cached'] <= metrics['cache_limit'], metrics
        assert 'event_queries' in metrics and 'pool_mode' in metrics, metrics
        metrics['wall_seconds'] = float(re.search(r'\bwall_seconds=([\d.]+)',r.stderr)[1])
        ps = re.search(r'\bproactive_splits=(\d+)', r.stderr)
        metrics['proactive_splits'] = int(ps[1]) if ps else 0
        metrics['hit_rate'] = metrics['cache_hits'] / (metrics['allocs'] + metrics['cache_hits'])
        print(json.dumps(dict(name=name, **metrics)), flush=True)
        return rows, metrics
    reference, ref_metrics = run('reference', ['--gpu-inflight','1'])
    assert ref_metrics['pool_mode'] == 'event', ref_metrics
    for streams in (1,2,4,6):
        for fallback in (False,True):
            overrides = {'GNFS_FUSED_SIEVE':'1'}
            if fallback:
                overrides.update(GNFS_FUSED_SPILL_CAP='1', GNFS_FUSED_BUCKET_CAP='1',
                                 GNFS_FUSED_LIST_CAP='1', GNFS_RESIEVE_SLOTS='0')
            rows, _ = run(f'streams-{streams}-fallback-{fallback}', ['--gpu-inflight',str(streams)], overrides)
            assert rows == reference
    reference, large_event_1 = run('large-reference', ['--gpu-inflight','1','--all'], large=True)
    rows, metrics = run('budget-1mib', ['--gpu-inflight','6','--gpu-memory-budget-mib','1','--all'], large=True)
    assert large_event_1['reserved_peak'] > 1024*1024, large_event_1
    assert rows == reference and metrics['reserved_peak'] <= 1024*1024 and (metrics['budget_retries'] > 0 or metrics['proactive_splits'] > 0), metrics
    # Same-condition A/B comparison: event vs legacy (and async when driver supports it).
    legacy_1_rows, large_legacy_1 = run('large-legacy-1', ['--gpu-inflight','1','--all'], {'GNFS_GPU_POOL_MODE':'legacy'}, large=True)
    assert legacy_1_rows == reference and large_legacy_1['pool_mode'] == 'legacy', large_legacy_1
    assert large_event_1['padding_peak'] < large_legacy_1['padding_peak'], (large_event_1, large_legacy_1)
    assert large_event_1['reserved_peak'] < large_legacy_1['reserved_peak'], (large_event_1, large_legacy_1)
    multi_ref, event_multi = run('mode-event-multi', ['--gpu-inflight','4','--all'], {'GNFS_GPU_POOL_MODE':'event'}, large=True, tiles=6)
    legacy_rows, legacy_multi = run('mode-legacy-multi', ['--gpu-inflight','4','--all'], {'GNFS_GPU_POOL_MODE':'legacy'}, large=True, tiles=6)
    assert event_multi['pool_mode'] == 'event' and legacy_multi['pool_mode'] == 'legacy', (event_multi, legacy_multi)
    assert legacy_rows == multi_ref
    assert event_multi['padding_peak'] < legacy_multi['padding_peak'], (event_multi, legacy_multi)
    assert event_multi['reserved_peak'] < legacy_multi['reserved_peak'], (event_multi, legacy_multi)
    if ref_metrics.get('mem_pools_supported', 0) == 1:
        async_rows, async_multi = run('mode-async-multi', ['--gpu-inflight','4','--all'], {'GNFS_GPU_POOL_MODE':'async'}, large=True, tiles=6)
        assert async_multi['pool_mode'] == 'async' and async_rows == multi_ref, async_multi
        assert async_multi['padding_peak'] == 0 and 'driver_reserved_current' in async_multi and 'driver_used_current' in async_multi, async_multi
        async_b_rows, async_b_metrics = run('mode-async-budget-1mib', ['--gpu-inflight','6','--gpu-memory-budget-mib','1','--all'], {'GNFS_GPU_POOL_MODE':'async'}, large=True)
        assert async_b_rows == reference and async_b_metrics['reserved_peak'] <= 1024*1024 and (async_b_metrics['budget_retries'] > 0 or async_b_metrics['proactive_splits'] > 0), async_b_metrics
    print('1/2/4/6 streams, forced fallback, event/legacy/async modes, minimum-budget chunk splits: exact certificates agree')
